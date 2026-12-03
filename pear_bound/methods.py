"""The context methods, as small functions the loop (loop.py) calls each round, and the settings that switch them on.

Every method is off by default; with all of them off the loop gives PEAR's own prompt, token for token.

    method            settings                      what changes                                        loop.py calls
    evict reasoning   CTX_K, CTX_SUMMARY            old rounds lose their reasoning (actions and        keeps_reasoning
                                                    observations stay); optional one-line progress note
    window            CTX_CAP, CTX_CAP_KEEP         past CTX_CAP tokens, old rounds are cut:            sliding, stepped
                                                    sliding (oldest out, every round) or stepped (cut
                                                    once to CTX_CAP_KEEP; 0 = reset to the newest
                                                    observation)
    early stop        CTX_STOP_LONG                 the episode ends after N rounds of >= T reasoning   long_stopped
                                                    tokens ("Tx N", e.g. 16000x2)
    reasoning cap     CTX_THINK_CAP                 a round's reasoning is closed after this many       ThinkCap
                                                    tokens and the round acts
    self-management   CTX_MANAGER                   a manager rewrites the history each round           self_manage.py
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

THINK_END = "</think>"


# ---- settings: the CTX_* environment variables (eval_long.sbatch passes them to PEAR's workers) ----

def _stop_long(value: str) -> tuple[int, int] | None:
    """"16000x2" -> (16000, 2); empty: off."""
    tokens, _, rounds = value.partition("x")
    return (int(tokens), int(rounds)) if tokens else None


SETTINGS = {
    # variable: (loop attribute, parse, default)
    "CTX_K": ("k", int, "-1"),                   # rounds whose reasoning is kept, newest first; -1: all
    "CTX_SUMMARY": ("summary", lambda v: v == "1", "0"),  # 1: ask for a "Progress:" line, kept without the reasoning
    "CTX_CAP": ("cap", int, "0"),                # window size in tokens; 0: no window
    "CTX_CAP_KEEP": ("cap_keep", int, "-1"),     # -1: sliding window; else stepped, cut to this many tokens
    "CTX_STOP_LONG": ("stop_long", _stop_long, ""),  # early stop, "<tokens>x<rounds>"
    "CTX_THINK_CAP": ("reasoning_cap", int, "0"),    # reasoning tokens per round; 0: no cap
    "CTX_MANAGER": ("manager_mode", str, ""),    # self | clm: self-management (self_manage.py)
    "CTX_GEN_CAP": ("gen_cap", int, "1000000"),  # generated tokens per episode (evicting frees the 256k budget)
    "CTX_SPEND_CAP": ("spend_cap", int, "0"),    # tokens per episode counted as PEAR counts them; 0: PEAR's rule
}


def read_settings(env: dict | None = None) -> dict[str, Any]:
    """The loop's attributes from the CTX_* variables, checked."""
    env = os.environ if env is None else env
    s = {attr: parse(env.get(var) or default) for var, (attr, parse, default) in SETTINGS.items()}
    if s["cap_keep"] >= 0 and not s["cap_keep"] < s["cap"]:
        raise ValueError(f"CTX_CAP_KEEP needs CTX_CAP above it: keep {s['cap_keep']}, cap {s['cap']}")
    if s["manager_mode"] and (s["cap_keep"] >= 0 or s["reasoning_cap"]):
        raise ValueError("CTX_MANAGER does not combine with CTX_CAP_KEEP or CTX_THINK_CAP")
    return s


# ---- evict reasoning (CTX_K, CTX_SUMMARY) ----

SUMMARY_RULE = """

## PROGRESS NOTE

Your reasoning from earlier turns is removed from your context; your actions and these notes remain. After your \
thinking and before the json block, write one line that starts with "Progress:" and says in one sentence what the \
last action achieved and what remains to be done."""


def keeps_reasoning(i: int, n: int, k: int) -> bool:
    """Whether round i of n keeps its reasoning: the newest k rounds do (k < 0: all)."""
    return k < 0 or i >= n - k


# ---- window (CTX_CAP, CTX_CAP_KEEP) ----
# render(first, from_observation=False) is the loop's: the prompt with rounds first.. kept (from_observation: round
# `first` keeps only its observation), as (token ids, images).

Render = Callable[..., tuple[list[int], list]]


def sliding(render: Render, n: int, cap: int) -> tuple[list[int], list, int]:
    """Whole rounds out, oldest first, until the prompt fits the cap; the last round stays. Returns the prompt, its
    images and the number of rounds evicted."""
    first = 0
    ids, images = render(first)
    while cap and len(ids) > cap and n - first > 1:
        first += 1
        ids, images = render(first)
    return ids, images, first


def stepped(render: Render, n: int, cap_keep: int, cut: int | None,
            cut_now: Callable[[int], bool]) -> tuple[list[int], list, int | None, dict | None]:
    """The last cut while the context fits the cap, else a new one: the earliest observation to resume at whose prompt
    fits cap_keep, the newest one if none does. Returns the prompt, its images, the round the context resumes at, and
    the record of a new cut (None if there was none)."""
    ids, images = render(0) if cut is None else render(cut, True)
    if not cut_now(len(ids)):
        return ids, images, cut, None
    cut = n - 1
    ids, images = render(cut, True)
    while cut > 0:
        earlier = render(cut - 1, True)
        if len(earlier[0]) > cap_keep:
            break
        cut, (ids, images) = cut - 1, earlier
    return ids, images, cut, {"round": n, "context": len(ids), "rounds_kept": n - 1 - cut}


# ---- early stop (CTX_STOP_LONG) ----

def long_stopped(reasoning: list[int], rule: tuple[int, int]) -> bool:
    """Whether an episode with these reasoning tokens per round has met the rule (it ends before its next round)."""
    tokens, rounds = rule
    return sum(r >= tokens for r in reasoning) >= rounds


# ---- reasoning cap (CTX_THINK_CAP) ----

class ThinkCap:
    """PEAR's server manager with a cap on one round's reasoning: a round still reasoning after `cap` tokens has its
    reasoning closed (the closing's tokens count as generated) and is continued on the same prefix. A round that closes
    its reasoning in time is generated as without a cap. max_tokens, the episode's remaining budget, holds for the
    whole round. For evaluation: top-k heads are not joined."""

    CLOSING = "\n</think>\n\n"  # as the model closes its own reasoning

    def __init__(self, server_manager: Any, tokenizer: Any, cap: int) -> None:
        if cap < 1:
            raise ValueError(f"CTX_THINK_CAP must be at least 1 token: {cap}")
        self.server_manager, self.cap = server_manager, cap
        self.think_end_id: int = tokenizer.convert_tokens_to_ids(THINK_END)
        self.closing_ids: list[int] = list(tokenizer.encode(self.CLOSING, add_special_tokens=False))
        self.end_ids = {tokenizer.eos_token_id} - {None}
        self.forced = 0  # closing tokens added to the last round (0: it closed its reasoning itself)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.server_manager, name)

    async def generate(self, request_id: str, *, prompt_ids: list[int], sampling_params: dict[str, Any], **kwargs):
        self.forced = 0
        budget = sampling_params["max_tokens"]
        limit = min(self.cap, budget)
        first = await self.server_manager.generate(
            request_id, prompt_ids=prompt_ids, sampling_params={**sampling_params, "max_tokens": limit}, **kwargs)
        ids = list(first.token_ids)
        end_ids = self.end_ids | set(sampling_params.get("stop_token_ids") or [])
        # the round ended by itself (or was aborted), or the episode's budget cut it: nothing to add
        if len(ids) < limit or limit == budget or ids[-1] in end_ids or first.stop_reason == "aborted":
            return first
        closing = [] if self.think_end_id in ids else self.closing_ids[: budget - len(ids)]
        self.forced = len(closing)
        room = budget - len(ids) - len(closing)
        rest = None
        if room >= 1:
            rest = await self.server_manager.generate(
                request_id, prompt_ids=list(prompt_ids) + ids + closing,
                sampling_params={**sampling_params, "max_tokens": room}, **kwargs)
        return self._joined(first, closing, rest)

    @staticmethod
    def _joined(first: Any, closing: list[int], rest: Any):
        if any("topk" in key for out in (first, rest) if out is not None for key in out.extra_fields):
            raise NotImplementedError("CTX_THINK_CAP does not join the sampler's top-k heads")
        log_probs = None
        if first.log_probs is not None:  # the closing was not sampled
            log_probs = [*first.log_probs, *[0.0] * len(closing), *((rest.log_probs if rest else None) or [])]
        last = rest if rest is not None else first
        preempted = None
        if first.num_preempted is not None:
            preempted = first.num_preempted + ((rest.num_preempted or 0) if rest else 0)
        return first.model_copy(update={
            "token_ids": [*first.token_ids, *closing, *(rest.token_ids if rest is not None else [])],
            "log_probs": log_probs, "routed_experts": last.routed_experts, "stop_reason": last.stop_reason,
            "num_preempted": preempted})

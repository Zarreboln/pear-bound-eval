"""Early stop and the reasoning cap: methods that end or shorten the policy's thinking.

    CTX_STOP_LONG  "<tokens>x<rounds>": the episode ends (budget) after that many rounds of at least that many reasoning
                   tokens; the last of them still acts (long_stopped, checked by context_loop.py before each round).
                   Offline, on a recorded full-context run: score/score_eval.py --stop-long (same result).
    CTX_THINK_CAP  reasoning tokens per round: ThinkCap closes a round's reasoning after that many and lets it answer.
Page: experiments/early_stop.md.
"""
from __future__ import annotations

from typing import Any

THINK_END = "</think>"
THINK_CLOSING = "\n</think>\n\n"  # what closes a capped round's reasoning, as the model closes its own


def parse_stop_long(value: str) -> tuple[int, int] | None:
    """CTX_STOP_LONG's value, "16000x2", as (tokens, rounds); empty: off."""
    tokens, _, rounds = value.partition("x")
    return (int(tokens), int(rounds)) if tokens else None


def long_stopped(reasoning: list[int], rule: tuple[int, int]) -> bool:
    """Whether an episode with these reasoning tokens per round has met the rule (and ends before its next round)."""
    tokens, rounds = rule
    return sum(r >= tokens for r in reasoning) >= rounds


class ThinkCap:
    """The loop's server manager with a cap on one round's reasoning: a round whose reasoning is still open after `cap`
    tokens has it closed (the closing's tokens count as generated) and is continued on the same prefix. A round that
    closes its reasoning in time is generated as without a cap (an answer the first request cut off is continued).
    max_tokens, the episode's remaining budget, holds for the whole round. For evaluation: top-k heads are not joined.
    """

    def __init__(self, server_manager: Any, tokenizer: Any, cap: int) -> None:
        if cap < 1:
            raise ValueError(f"CTX_THINK_CAP must be at least 1 token: {cap}")
        self.server_manager, self.cap = server_manager, cap
        self.think_end_id: int = tokenizer.convert_tokens_to_ids(THINK_END)
        self.closing_ids: list[int] = list(tokenizer.encode(THINK_CLOSING, add_special_tokens=False))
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

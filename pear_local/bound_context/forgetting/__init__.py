"""What a stepped cut keeps, and replaying recorded rounds up to a cut: the window-forgetting experiments (research).

    CTX_SURVIVE  with CTX_CAP_KEEP: what a cut keeps (SURVIVE; recent = the stepped window itself)
    CTX_REPLAY   a branches.json (make_branch_points.py): listed episodes replay their recorded rounds, then are cut
SurviveMixin is part of context_loop.py's ContextAgentLoop. Pages: experiments/window_forgetting.md,
experiments/window_observations.md.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from verl.workers.rollout.replica import TokenOutput

SURVIVE = ("recent", "none", "full", "reasoning", "oldest-reasoning", "actions", "observations", "history")


class Replay:
    """The loop's server manager that answers with an episode's recorded rounds, then asks the model."""

    def __init__(self, server_manager: Any, tokenizer: Any) -> None:
        self.server_manager, self.tokenizer = server_manager, tokenizer
        self.end_id: int = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.start([])

    def start(self, rounds: list[str]) -> None:
        self.rounds, self.played = rounds, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.server_manager, name)

    async def generate(self, request_id: str, *, prompt_ids: list[int], sampling_params: dict[str, Any], **kwargs):
        if self.played == len(self.rounds):
            return await self.server_manager.generate(
                request_id, prompt_ids=prompt_ids, sampling_params=sampling_params, **kwargs)
        ids = list(self.tokenizer.encode(self.rounds[self.played], add_special_tokens=False)) + [self.end_id]
        self.played += 1
        log_probs = [0.0] * len(ids) if sampling_params.get("logprobs") else None
        return TokenOutput(token_ids=ids, log_probs=log_probs, stop_reason="completed", num_preempted=0)


def env_key(env: dict[str, Any]) -> str:
    return json.dumps({"suite": env["suite"], "task_id": int(env["task_id"]), "trial_id": int(env["trial_id"])},
                      sort_keys=True)


class SurviveMixin:
    """CTX_SURVIVE's rebuild and cut; uses the loop's tokenizer, ctx_builder, cap_keep, ctx, kept and _assistant."""

    def _render(self, messages: list[dict]) -> tuple[list[int], list]:
        images = [b["image"] for m in messages if isinstance(m["content"], list)
                  for b in m["content"] if b.get("type") == "image"]
        return self.ctx_builder.build_initial_tokens(messages, tools=[], images=images), images

    def _rebuild_surviving(self, prefix: list[dict], rounds: list[list[dict]], cut_now: bool,
                           over_cap: Callable[[int], bool]) -> tuple[list[int], list]:
        """The prompt under CTX_SURVIVE: the last cut's messages and every round since, or a new cut when over the cap."""

        def whole(since: int) -> list[dict]:
            return [m for assistant, user in rounds[since:] for m in (self._assistant(assistant, True), user)]

        kept, since = self.kept if self.kept is not None else ([], 0)
        ids, images = self._render(prefix + kept + whole(since))
        if over_cap(len(ids)) or cut_now:
            kept = self._survivors(prefix, rounds)
            self.kept = (kept, len(rounds))
            ids, images = self._render(prefix + kept)
            self.ctx["cuts"].append({"round": len(rounds), "context": len(ids),
                                     "messages_kept": len(kept) - 1})  # beside the newest observation
        return ids, images

    def _survivors(self, prefix: list[dict], rounds: list[list[dict]]) -> list[dict]:
        """The messages CTX_SURVIVE keeps of all rounds so far, in their order, with the newest observation last."""
        mode, newest = self.survive_now, rounds[-1][1]

        def size(groups: list[list[dict]]) -> int:
            return len(self._render(prefix + [m for group in groups for m in group] + [newest])[0])

        def split(message: dict) -> tuple[str, str]:
            rendered = self._assistant(message, True)
            return rendered["reasoning_content"], rendered["content"]

        n = len(rounds)
        if mode == "none":
            return [newest]
        if mode in ("reasoning", "oldest-reasoning"):
            order = range(n) if mode == "oldest-reasoning" else range(n - 1, -1, -1)
            kept: list[list[dict]] = []  # in the order they were taken
            in_order = (lambda groups: groups) if mode == "oldest-reasoning" else (lambda groups: groups[::-1])
            for i in order:
                text = split(rounds[i][0])[0]
                if not text:
                    continue
                message = {"role": "assistant", "reasoning_content": text, "content": ""}
                if size(in_order(kept + [[message]])) <= self.cap_keep:
                    kept.append([message])
                    continue
                ids = self.tokenizer(text, add_special_tokens=False).input_ids
                length = self.cap_keep - size(in_order(kept)) - 16  # the tokens of the turn around the text
                while length >= 32:
                    part = ids[:length] if mode == "oldest-reasoning" else ids[-length:]
                    message = {**message, "reasoning_content": self.tokenizer.decode(part).strip("\n")}
                    over = size(in_order(kept + [[message]])) - self.cap_keep
                    if over <= 0:
                        kept.append([message])
                        break
                    length -= over
                break
            return [m for group in in_order(kept) for m in group] + [newest]

        group = {  # per round the part that survives
            "actions": lambda i: [self._assistant(rounds[i][0], False)],
            "observations": lambda i: [rounds[i][1]] if i < n - 1 else [],
            "history": lambda i: [self._assistant(rounds[i][0], False)] + ([rounds[i][1]] if i < n - 1 else []),
        }[mode]
        # newest first while the prompt fits; in order again at the end
        taken: list[list[dict]] = []
        for i in range(n - 1, -1, -1):
            trial = [group(i)] + taken
            if group(i) and size(trial) > self.cap_keep:
                break
            taken = trial
        return [m for messages in taken for m in messages] + [newest]

"""PEAR's agent loop with managed context: before every generation the prompt is rebuilt from the message list, with
the reasoning of old rounds removed, an optional one-line progress note per round, and an optional context cap.

Settings come from the workers' environment (eval_long.sbatch passes them as Ray runtime env vars):
    CTX_K        rounds whose reasoning is kept, the most recent ones; -1 keeps all (the rebuild path itself, which
                 reproduces the official prompt token for token)
    CTX_SUMMARY  1: the system prompt asks for a "Progress:" line after the thinking, kept when the reasoning goes
    CTX_CAP      tokens; when the rebuilt context is longer, whole rounds are evicted, oldest first (0: no cap)
    CTX_CAP_KEEP tokens, below CTX_CAP; -1 (default): the cap slides as above. Otherwise the cap moves in steps: a
                 context over CTX_CAP is cut once to at most this many tokens (0: to the newest observation alone, a
                 fresh start), and the cut stays where it is until the context outgrows CTX_CAP again
    CTX_GEN_CAP  generated tokens per episode; the episode ends (budget) once it has written this many
    CTX_SPEND_CAP  response tokens per episode, counted as the official loop counts them: every token after the
                 initial prompt, generated or injected (reasoning, actions, observations), whether or not it is still
                 in the context. The episode ends (budget) at this many. 0 (default): no such cap
    CTX_THINK_CAP  reasoning tokens per round; a round still thinking after this many has its reasoning closed and goes on
                 to its answer on the same prefix. 0 (default): no cap
    CTX_STOP_LONG  "<tokens>x<rounds>", e.g. 16000x2: the episode ends (budget) after that many rounds of at least that
                 many reasoning tokens; the last of them still acts. Empty (default): off
Without CTX_SPEND_CAP the 256k budget applies to the context the model sees (for the full context, the same as the
official rule), and CTX_GEN_CAP bounds what an episode may generate in total. With CTX_SPEND_CAP=256000 every setting
gets the full context's amount of work: evicting frees memory, not budget.

The system prompt, the task and the first observation are never evicted. The rebuild renders assistant turns with
reasoning_content and preserve_thinking, which matches the official incremental tokens exactly (ctx_probe.py); a
round without its reasoning renders as an empty <think></think> block, as Qwen's template renders past turns.

Each episode's record gets "ctx": the settings, peak context, generated and reasoning tokens per turn, the context
length at every rebuild, and per turn the spend count (spent_rounds) and the context length (context_rounds) once the
turn is generated. An episode run under the visible-context rule can so be scored under any smaller spend cap too
(score_eval.py --spend-cap): the model is never told its budget, so a smaller cap only cuts the same episode short.
"""
from __future__ import annotations

import os
from typing import Any

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason
from pear.utils.logging_utils import get_logger
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

logger = get_logger(__name__)

THINK_END = "</think>"
SUMMARY_RULE = """

## PROGRESS NOTE

Your reasoning from earlier turns is removed from your context; your actions and these notes remain. After your \
thinking and before the json block, write one line that starts with "Progress:" and says in one sentence what the \
last action achieved and what remains to be done."""


THINK_CLOSING = "\n</think>\n\n"  # what closes a capped round's reasoning, as the model closes its own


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


class ContextAgentLoop(PearAgentLoop):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k = int(os.environ.get("CTX_K", "-1"))
        self.summary = os.environ.get("CTX_SUMMARY", "0") == "1"
        self.cap = int(os.environ.get("CTX_CAP", "0"))
        self.gen_cap = int(os.environ.get("CTX_GEN_CAP", "1000000"))
        self.cap_keep = int(os.environ.get("CTX_CAP_KEEP", "-1"))
        self.spend_cap = int(os.environ.get("CTX_SPEND_CAP", "0"))
        self.reasoning_cap = int(os.environ.get("CTX_THINK_CAP", "0"))
        if self.reasoning_cap:
            self.server_manager = ThinkCap(self.server_manager, self.tokenizer, self.reasoning_cap)
        tokens, _, rounds = os.environ.get("CTX_STOP_LONG", "").partition("x")
        self.stop_long = (int(tokens), int(rounds)) if tokens else None
        if self.cap_keep >= 0 and not self.cap_keep < self.cap:
            raise ValueError(f"CTX_CAP_KEEP needs CTX_CAP above it: keep {self.cap_keep}, cap {self.cap}")
        # the rebuild renders past reasoning itself (reasoning_content), so the template must keep it
        self.ctx_builder = create_continuous_token_builder(
            self.tokenizer,
            hf_model_type=kwargs.get("hf_model_type"),
            chat_template_kwargs={**self.apply_chat_template_kwargs, "preserve_thinking": True},
            mm_processor_kwargs=self.mm_processor_kwargs,
            processor=self.processor,
        )
        self.im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.ctx: dict[str, Any] = {}
        self.initial_ids: list[int] = []

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        output = await super().run(sampling_params, **kwargs)
        output.extra_fields["episode"]["ctx"] = self.ctx
        return output

    def _start_episode(self) -> None:
        """The episode's record and counts; also when the base loop starts a lost episode over."""
        self.ctx = {"k": self.k, "summary": self.summary, "cap": self.cap, "gen_cap": self.gen_cap, "peak": 0,
                    "generated": [], "reasoning": [], "rebuilt": [], "evicted_rounds": 0, "gen_capped": False,
                    "cap_keep": self.cap_keep, "spend_cap": self.spend_cap, "spent": 0, "spend_capped": False,
                    "spent_rounds": [], "context_rounds": [],
                    "think_cap": self.reasoning_cap, "think_forced": [],
                    "stop_long": self.stop_long, "long_stopped": False}
        self.spent = 0  # response tokens of the rounds already rebuilt away from the mask
        self.mask_base = 0  # the mask's length right after the last rebuild
        self.cut: int | None = None  # with CTX_CAP_KEEP: the round whose observation the context resumes at

    def _spent(self, agent_data: AgentData) -> int:
        """The episode's response tokens so far, evicted or not: what the official loop's mask would hold."""
        return self.spent + len(agent_data.response_mask or ()) - self.mask_base

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        self._start_episode()
        state = await super()._handle_pending_state(agent_data, sampling_params)
        if self.summary:  # the rule joins the system prompt before anything is generated
            agent_data.messages[0] = {**agent_data.messages[0],
                                      "content": agent_data.messages[0]["content"] + SUMMARY_RULE}
            agent_data.prompt_ids = await self.ct_build_initial_tokens(
                agent_data.messages, tools=[], images=agent_data.image_data)
        self.initial_ids = list(agent_data.prompt_ids)
        self.ctx["peak"] = len(self.initial_ids)
        return state

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        if agent_data.assistant_turns:  # the first prompt is the initial one
            await self.loop.run_in_executor(None, self._rebuild, agent_data)

        if self.stop_long:  # checked before a new round, so the round that meets the rule has acted
            tokens, rounds = self.stop_long
            if sum(r >= tokens for r in self.ctx["reasoning"]) >= rounds:
                self.ctx["long_stopped"] = True
                self.end_reason = EndReason.BUDGET
                return AgentState.TERMINATED

        budget = self.response_budget
        if self.spend_cap:
            left = self.spend_cap - self._spent(agent_data)
            if left <= 0:  # the last observation used it up (the official loop ends there too)
                self.ctx["spent"], self.ctx["spend_capped"] = self._spent(agent_data), True
                self.end_reason = EndReason.BUDGET
                return AgentState.TERMINATED
            # the base loop sizes the round and ends the episode by budget - mask: give it what the episode has left
            self.response_budget = min(budget, len(agent_data.response_mask) + left)
        try:
            state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        finally:
            self.response_budget = budget

        text = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
        reasoning = text.partition(THINK_END)[0] if THINK_END in text else text
        self.ctx["generated"].append(len(agent_data.response_ids))
        self.ctx["reasoning"].append(len(self.tokenizer(reasoning, add_special_tokens=False).input_ids))
        self.ctx["peak"] = max(self.ctx["peak"], len(agent_data.prompt_ids))

        self.ctx["spent"] = self._spent(agent_data)
        self.ctx["spent_rounds"].append(self.ctx["spent"])
        self.ctx["context_rounds"].append(len(agent_data.prompt_ids))
        if self.reasoning_cap:
            self.ctx["think_forced"].append(self.server_manager.forced)
        if self.spend_cap and self.ctx["spent"] >= self.spend_cap:
            self.ctx["spend_capped"] = True
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        if state != AgentState.TERMINATED and sum(self.ctx["generated"]) >= self.gen_cap:
            self.ctx["gen_capped"] = True
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        return state

    def _rebuild(self, agent_data: AgentData) -> None:
        """Rebuilds agent_data's prompt (and images) from its messages under the settings."""
        # this round's response tokens (generated + observation) join the episode's count before the mask is resized
        self.spent += len(agent_data.response_mask or ()) - self.mask_base
        messages = agent_data.messages
        prefix, rounds = messages[:2], [messages[i:i + 2] for i in range(2, len(messages), 2)]
        n = len(rounds)

        def render(first: int, from_observation: bool = False) -> tuple[list[int], list]:
            """The prompt with rounds first.. kept; from_observation: round first keeps its observation only."""
            out = list(prefix)
            for i in range(first, n):
                assistant, user = rounds[i]
                if from_observation and i == first:
                    out.append(user)
                else:
                    out += [self._assistant(assistant, self.k < 0 or i >= n - self.k), user]
            images = [b["image"] for m in out if isinstance(m["content"], list)
                      for b in m["content"] if b.get("type") == "image"]
            return self.ctx_builder.build_initial_tokens(out, tools=[], images=images), images

        if self.cap and self.cap_keep >= 0:  # stepped: the last cut while the context fits the cap, else a new one
            ids, images = render(0) if self.cut is None else render(self.cut, True)
            if len(ids) > self.cap:
                # the earliest observation to resume at that fits cap_keep; the newest one if none does
                self.cut = n - 1
                ids, images = render(self.cut, True)
                while self.cut > 0:
                    earlier = render(self.cut - 1, True)
                    if len(earlier[0]) > self.cap_keep:
                        break
                    self.cut, (ids, images) = self.cut - 1, earlier
            evicted = 0 if self.cut is None else self.cut + 1
        else:
            first = 0
            ids, images = render(first)
            while self.cap and len(ids) > self.cap and n - first > 1:  # whole rounds, oldest first; the last one stays
                first += 1
                ids, images = render(first)
            evicted = first
        self.ctx["evicted_rounds"] = max(self.ctx["evicted_rounds"], evicted)

        # the fixed prefix: the initial prompt up to its generation prompt (<|im_start|>assistant\n<think>\n), which a
        # rebuilt round renders differently (<think>\n\n</think> without its reasoning)
        cut = len(self.initial_ids) - self.initial_ids[::-1].index(self.im_start) - 1
        if ids[:cut] != self.initial_ids[:cut]:
            logger.warning("CTX_PREFIX_MISMATCH env=%s turn=%d", self.episode.env_args, n)
        agent_data.prompt_ids = ids
        agent_data.image_data = images
        # verl's response = every token after the initial prompt; an eval trains on nothing, so the mask only sizes it
        agent_data.response_mask = [1] * (len(ids) - len(self.initial_ids))
        self.mask_base = len(agent_data.response_mask)
        if agent_data.response_logprobs:
            agent_data.response_logprobs = [0.0] * len(agent_data.response_mask)
        self.ctx["rebuilt"].append(len(ids))
        self.ctx["peak"] = max(self.ctx["peak"], len(ids))

    @staticmethod
    def _assistant(message: dict, keep_reasoning: bool) -> dict:
        """An assistant message as the template renders it: reasoning in reasoning_content, the answer in content.
        verl's tool_calls entry is left out: the official prompt carries the generated text only, never a rendered
        <tool_call> block."""
        text = message["content"]
        if THINK_END not in text:  # a turn cut off inside its thinking: all of it is reasoning
            reasoning, answer = text, ""
        else:
            reasoning, _, answer = text.partition(THINK_END)
        return {"role": "assistant", "reasoning_content": reasoning.strip("\n") if keep_reasoning else "",
                "content": answer.lstrip("\n")}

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
    CTX_MANAGER  clm | self: a context manager edits the history after every round instead (ctx_manager.py; CTX_K,
                 CTX_SUMMARY and CTX_CAP are then not used); clm: the CLM-9B at CTX_MGR_URL, self: PEAR itself
    CTX_MGR_BUDGET (28672, the CLM's training window), CTX_MGR_MAX_TOKENS (per manager turn; 4096 for clm, 16384 for
                 self), CTX_MGR_URL, CTX_MGR_MODEL
    CTX_SPEND_CAP  response tokens per episode, counted as the official loop counts them: every token after the
                 initial prompt, generated or injected (reasoning, actions, observations), whether or not it is still
                 in the context. The episode ends (budget) at this many. 0 (default): no such cap
    CTX_THINK_CAP  reasoning tokens per round; a round still thinking after this many has its reasoning closed and goes on
                 to its answer on the same prefix. 0 (default): no cap
    CTX_STOP_LONG  "<tokens>x<rounds>", e.g. 16000x2: the episode ends (budget) after that many rounds of at least that
                 many reasoning tokens; the last of them still acts. Empty (default): off
    CTX_SURVIVE  with CTX_CAP_KEEP: what a cut keeps, next to the fixed prefix and the newest observation, up to
                 CTX_CAP_KEEP tokens in all. recent (default): the most recent whole rounds, as above. The others take
                 one part of every round, in order, and leave out the rest:
                   reasoning         the newest reasoning; the one that does not fit whole keeps its end
                   oldest-reasoning  the episode's first reasoning; the one that does not fit whole keeps its start
                   actions           the answers (json blocks), newest first
                   observations      the observations, newest first
                   history           answers with the observations they led to, newest first, no reasoning
                 and two controls: none (the newest observation alone, as CTX_CAP_KEEP=0) and full (no cut at all)
    CTX_REPLAY   a branches.json (make_branch_points.py): an episode listed there replays its recorded rounds instead
                 of generating them, and is cut right after them (its context is over the cap there), whatever the
                 tokenizer makes of the recorded texts. An entry may carry "survive", over CTX_SURVIVE. An episode not
                 listed fails the run. Empty (default): off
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

Within-episode resume (CTX_CKPT, on unless '0'): after every round whose action the simulator carried out, the
episode's state is saved in <run>/ckpt/<episode>/ (state.pkl + the frames as PNG): its native actions (LIBERO's env
is stateless: every call replays them from the initial state), the messages, the turn counts, the "ctx" record, the
spend count, the window's place (CTX_CAP_KEEP) and the manager's state. A run that starts an episode with such a state
(a requeued job) continues it from the next generation instead of opening it anew; the state is removed once the
episode ends. Saving never ends an episode, and a state that cannot be restored starts the episode anew.
Resume is off with CTX_SURVIVE or CTX_REPLAY (their state is not saved). CTX_MANAGER does not combine with
CTX_CAP_KEEP, CTX_SURVIVE, CTX_REPLAY or CTX_THINK_CAP.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason
from pear.utils.logging_utils import get_logger
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
from verl.workers.rollout.replica import TokenOutput

logger = get_logger(__name__)

THINK_END = "</think>"
SUMMARY_RULE = """

## PROGRESS NOTE

Your reasoning from earlier turns is removed from your context; your actions and these notes remain. After your \
thinking and before the json block, write one line that starts with "Progress:" and says in one sentence what the \
last action achieved and what remains to be done."""


SURVIVE = ("recent", "none", "full", "reasoning", "oldest-reasoning", "actions", "observations", "history")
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


class ContextAgentLoop(PearAgentLoop):
    # the class defaults keep the loop as it is without these options
    survive = "recent"
    survive_now = "recent"  # this episode's
    branches: dict[str, dict] | None = None
    replay: Replay | None = None
    manager_mode = ""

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
        self.survive = os.environ.get("CTX_SURVIVE") or "recent"
        if self.survive not in SURVIVE:
            raise ValueError(f"CTX_SURVIVE is one of {SURVIVE}: {self.survive}")
        if self.survive != "recent" and not (self.cap and self.cap_keep >= 0):
            raise ValueError("CTX_SURVIVE needs CTX_CAP and CTX_CAP_KEEP")
        if os.environ.get("CTX_REPLAY"):
            with open(os.environ["CTX_REPLAY"]) as f:
                self.branches = {env_key(p["env"]): p for p in json.load(f)["points"]}
            self.replay = self.server_manager = Replay(self.server_manager, self.tokenizer)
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
        self.manager_mode = os.environ.get("CTX_MANAGER", "")
        self.mgr = None
        # within-episode resume; not for the research options whose state it does not save (CTX_SURVIVE, CTX_REPLAY)
        self.ckpt_on = os.environ.get("CTX_CKPT", "1") != "0" and self.survive == "recent" and self.replay is None
        self.ckpt_dir: Path | None = None  # this episode's state directory (run)
        self.restore: dict | None = None  # a saved state to continue from (run), applied at the pending state
        self.saved_images: dict[int, str] = {}  # id of a frame already saved -> its file name

    # an episode's own settings (mixed runs): the episode file's "ctx" key, e.g. {"k": 1, "summary": 1}, overrides
    # the workers' CTX_* for that episode; it is taken out of the env args (the simulator's constructor kwargs) and put
    # back into the episode's record, so the dump and resume tell the configurations apart
    CONFIG_KEYS = {"k": int, "summary": lambda v: bool(int(v)), "cap": int, "gen_cap": int, "manager": str}

    def _episode_config(self, kwargs: dict) -> tuple[dict, dict, dict | None]:
        """Returns the run kwargs with the env args the simulator takes, those env args and the episode's settings."""
        env = json.loads(kwargs["extra_info"]["env"])
        cfg = env.pop("ctx", None)
        if cfg is None:
            return kwargs, env, None
        unknown = set(cfg) - set(self.CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown ctx settings {sorted(unknown)} (known: {sorted(self.CONFIG_KEYS)})")
        for key, cast in self.CONFIG_KEYS.items():
            if key in cfg:
                setattr(self, "manager_mode" if key == "manager" else key, cast(cfg[key]))
        return {**kwargs, "extra_info": {**kwargs["extra_info"], "env": json.dumps(env)}}, env, cfg

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        kwargs, env, cfg = self._episode_config(kwargs)
        self.saved_images, self.restore = {}, None
        if self.ckpt_on:
            named = {**env, **({"ctx": json.dumps(cfg, sort_keys=True)} if cfg is not None else {})}
            name = re.sub(r"[^A-Za-z0-9_.-]", "", "_".join(f"{k}-{named[k]}" for k in sorted(named)))
            self.ckpt_dir = Path(os.environ["PEAR_LOG_DIR"]).parent / "ckpt" / name
            self.restore = await self.loop.run_in_executor(None, self._load_ckpt)
        output = await super().run(sampling_params, **kwargs)
        if self.mgr is not None:
            self.ctx["mgr_log"] = self.mgr.log
        output.extra_fields["episode"]["ctx"] = self.ctx
        if cfg is not None:  # the record's env args as the episode file has them: resume and scoring split by it
            output.extra_fields["episode"]["env"] = {**output.extra_fields["episode"]["env"], "ctx": cfg}
        if self.ckpt_dir is not None:  # the episode ended: its record goes to the dump, its state is not needed
            shutil.rmtree(self.ckpt_dir, ignore_errors=True)
        return output

    def _start_episode(self) -> None:
        """The episode's record and counts; also when the base loop starts a lost episode over."""
        if self.manager_mode and (self.cap_keep >= 0 or self.survive != "recent" or self.replay is not None
                                  or self.reasoning_cap):
            raise ValueError("CTX_MANAGER does not combine with CTX_CAP_KEEP, CTX_SURVIVE, CTX_REPLAY or CTX_THINK_CAP")
        self.ctx = {"k": self.k, "summary": self.summary, "cap": self.cap, "gen_cap": self.gen_cap, "peak": 0,
                    "generated": [], "reasoning": [], "rebuilt": [], "evicted_rounds": 0, "gen_capped": False,
                    "cap_keep": self.cap_keep, "spend_cap": self.spend_cap, "spent": 0, "spend_capped": False,
                    "spent_rounds": [], "context_rounds": [],
                    "think_cap": self.reasoning_cap, "think_forced": [],
                    "stop_long": self.stop_long, "long_stopped": False,
                    "survive": self.survive, "replayed_rounds": 0, "cuts": []}
        if self.manager_mode:
            self.ctx.update(manager=self.manager_mode, mgr_budget=int(os.environ.get("CTX_MGR_BUDGET", "28672")),
                            mgr_prompt=[], mgr_generated=[], mgr_log=[])
        self.spent = 0  # response tokens of the rounds already rebuilt away from the mask
        self.mask_base = 0  # the mask's length right after the last rebuild
        self.cut: int | None = None  # with CTX_CAP_KEEP: the round whose observation the context resumes at
        # with CTX_SURVIVE: what the last cut kept (messages, the newest observation last), and how many rounds it saw
        self.kept: tuple[list[dict], int] | None = None
        self.survive_now = self.survive
        if self.replay is not None:
            point = self.branches.get(env_key(self.episode.env_args))
            if point is None:
                raise ValueError(f"CTX_REPLAY lists no branch point of {self.episode.env_args}")
            self.replay.start(point["rounds"])
            self.survive_now = point.get("survive", self.survive)
            if self.survive_now not in SURVIVE:
                raise ValueError(f"survive is one of {SURVIVE}: {self.survive_now}")
            self.ctx["survive"], self.ctx["replayed_rounds"] = self.survive_now, len(point["rounds"])

    def _spent(self, agent_data: AgentData) -> int:
        """The episode's response tokens so far, evicted or not: what the official loop's mask would hold."""
        return self.spent + len(agent_data.response_mask or ()) - self.mask_base

    async def _start_manager(self, agent_data: AgentData) -> None:
        """The episode's context manager (ctx_manager.py), given PEAR's system prompt and first observation."""
        sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))  # pear_local, where this file lives
        import ctx_manager as cm

        if self.manager_mode == "clm":
            backend = cm.openai_backend(os.environ["CTX_MGR_URL"], os.environ.get("CTX_MGR_MODEL", "clm-9b"),
                                        int(os.environ.get("CTX_MGR_MAX_TOKENS", "4096")),
                                        api_key=os.environ.get("CTX_MGR_KEY", "none"))
        elif self.manager_mode == "self":
            backend = cm.self_backend(self.server_manager, self.tokenizer,
                                      int(os.environ.get("CTX_MGR_MAX_TOKENS", "16384")),
                                      request_id=agent_data.request_id,
                                      chat_template_kwargs=self.apply_chat_template_kwargs)
        else:
            raise ValueError(f"CTX_MANAGER={self.manager_mode!r}")
        workdir = Path(os.environ["PEAR_LOG_DIR"]).parent / "mgr" / self.episode.uid
        self.mgr = cm.ContextManager(backend, workdir, budget=self.ctx["mgr_budget"])
        self.cm = cm
        self.turn_map: dict[str, dict] = {}
        self.obs_map: dict[str, dict] = {}
        self.unmanaged = 0
        messages = agent_data.messages
        await self.mgr.start(messages[0]["content"], cm.observation_text(messages[1]["content"]))

    async def _manage(self, agent_data: AgentData) -> None:
        """Hands PEAR's last round to the manager, lets it edit, and rebuilds PEAR's prompt from the managed history."""
        cm, messages = self.cm, agent_data.messages
        turn, obs = messages[-2], messages[-1]
        text = turn["content"]
        reasoning, _, answer = text.partition(THINK_END) if THINK_END in text else (text, "", "")
        reasoning, answer = reasoning.strip(), answer.strip()
        state = cm.observation_text(obs["content"])
        turn_text, obs_text = cm.pear_turn_text(reasoning, answer), f"{state}\n\n{cm.FRAMES}"
        self.turn_map[turn_text] = self._assistant(turn, keep_reasoning=True)
        self.obs_map[obs_text] = {"role": "user", "content": obs_text}
        self.mgr.add_round(reasoning, answer, state)
        self.unmanaged += cm.tk.count_tokens([{"role": "assistant", "content": turn_text},
                                              {"role": "user", "content": obs_text}])[0]
        entry = await self.mgr.manage(len(self.ctx["generated"]), self.unmanaged)

        def build():
            out = list(messages[:2]) + cm.pear_history(self.mgr.history, self.turn_map, self.obs_map, obs, obs_text)
            images = [b["image"] for m in out if isinstance(m["content"], list)
                      for b in m["content"] if b.get("type") == "image"]
            return self.ctx_builder.build_initial_tokens(out, tools=[], images=images), images

        ids, images = await self.loop.run_in_executor(None, build)
        self._install(agent_data, ids, images, len(self.ctx["generated"]))
        entry["pear_context"] = len(ids)
        self.ctx["mgr_prompt"].append(sum(t.get("prompt_tokens", 0) for t in entry["turns"]))
        self.ctx["mgr_generated"].append(sum(t.get("completion_tokens", 0) for t in entry["turns"]))

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        self._start_episode()
        if self.restore is not None:
            state, self.restore = self.restore, None
            try:
                return await self._apply_ckpt(agent_data, state)
            except Exception as exc:  # noqa: BLE001  the episode starts anew instead
                logger.warning("CTX_RESUME_FAILED env=%s: %r", self.episode.env_args, exc)
                self._reset_after_failed_restore(agent_data)
                self._start_episode()
        state = await super()._handle_pending_state(agent_data, sampling_params)
        if self.summary:  # the rule joins the system prompt before anything is generated
            agent_data.messages[0] = {**agent_data.messages[0],
                                      "content": agent_data.messages[0]["content"] + SUMMARY_RULE}
            agent_data.prompt_ids = await self.ct_build_initial_tokens(
                agent_data.messages, tools=[], images=agent_data.image_data)
        self.initial_ids = list(agent_data.prompt_ids)
        self.ctx["peak"] = len(self.initial_ids)
        if self.manager_mode:
            await self._start_manager(agent_data)
        return state

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        if agent_data.assistant_turns and self.manager_mode:
            await self._manage(agent_data)
        elif agent_data.assistant_turns:  # the first prompt is the initial one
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
        # the context this round's model call saw, its response included: summed over rounds = the episode's
        # cumulative tokens (every round of the episode, success or not). context_rounds is the same, kept for
        # score_eval.py and the analyses of the window runs
        self.ctx.setdefault("context", []).append(len(agent_data.prompt_ids))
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

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        state = await super()._handle_processing_tools_state(agent_data)
        if state == AgentState.GENERATING and self.ckpt_dir is not None:  # a round done, the next one to generate
            try:
                await self.loop.run_in_executor(None, self._save_ckpt, agent_data)
            except Exception as exc:  # noqa: BLE001  a diagnostic aid: it never ends an episode
                logger.warning("CTX_CKPT_SAVE_FAILED env=%s: %r", self.episode.env_args, exc)
        return state

    # ---- within-episode resume ----
    MGR_ENV_FIELDS = ("tokens_at_last_edit", "turns_since_edit", "n_ctx_syncs", "n_ctx_syncs_real", "n_ctx_grew",
                      "n_ctx_rejected")

    def _save_ckpt(self, agent_data: AgentData) -> None:
        """Saves the episode's state after a round (state.pkl, written atomically; each frame once, as PNG)."""
        d = self.ckpt_dir
        d.mkdir(parents=True, exist_ok=True)
        messages = []
        for m in agent_data.messages:
            content = m["content"]
            if isinstance(content, list):
                blocks = []
                for b in content:
                    if b.get("type") == "image":
                        name = self.saved_images.get(id(b["image"]))
                        if name is None:
                            name = f"img_{len(self.saved_images):05d}.png"
                            b["image"].save(d / name)
                            self.saved_images[id(b["image"])] = name
                        b = {**{k: v for k, v in b.items() if k != "image"}, "image_file": name}
                    blocks.append(b)
                m = {**m, "content": blocks}
            messages.append(m)
        state = {
            "version": 1,
            "env": self.episode.env_args,
            "episode": {"uid": self.episode.uid, "actions": self.episode.actions, "num_chunks": self.episode.num_chunks,
                        "chunk_rewards": self.episode.chunk_rewards},
            "messages": messages,
            "user_turns": agent_data.user_turns,
            "assistant_turns": agent_data.assistant_turns,
            "initial_ids": self.initial_ids,
            "ctx": {k: v for k, v in self.ctx.items() if k != "mgr_log"},
            # the window's place and the spend count: the response tokens so far, the last observation included
            "loop": {"spent": self._spent(agent_data), "cut": self.cut},
            "mgr": None if self.mgr is None else {
                "head": self.mgr.head, "history": self.mgr.history, "log": self.mgr.log, "budget": self.mgr.budget,
                "env": {k: getattr(self.mgr.ctx, k) for k in self.MGR_ENV_FIELDS if hasattr(self.mgr.ctx, k)},
                "turn_map": self.turn_map, "obs_map": self.obs_map, "unmanaged": self.unmanaged},
        }
        tmp = d / "state.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, d / "state.pkl")

    def _load_ckpt(self) -> dict | None:
        path = self.ckpt_dir / "state.pkl"
        if not path.exists():
            return None
        # a manager's state holds clm_harness objects (its BudgetController): their modules must import before
        # unpickling, as _start_manager makes them importable
        for p in (os.environ.get("CTX_CLM_PATH"), os.path.dirname(os.path.realpath(__file__))):
            if p and p not in sys.path:
                sys.path.insert(0, p)
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
            for m in state["messages"]:
                if isinstance(m["content"], list):
                    for b in m["content"]:
                        if "image_file" in b:
                            with Image.open(self.ckpt_dir / b["image_file"]) as img:
                                b["image"] = img.convert("RGB")
                            b["type"] = "image"
            return state
        except Exception as exc:  # noqa: BLE001
            logger.warning("CTX_CKPT_LOAD_FAILED %s: %r", path, exc)
            return None

    async def _apply_ckpt(self, agent_data: AgentData, state: dict) -> AgentState:
        """Continues the episode from a saved state: the simulator's replay history, the messages, the counts, the
        window's place and the manager; the next generation rebuilds the prompt from them."""
        if state["env"] != self.episode.env_args:
            raise ValueError(f"state of {state['env']}, episode of {self.episode.env_args}")
        client = self.tool.client
        if not hasattr(client, "replay_by_uid"):
            raise ValueError(f"{type(client).__name__} keeps no replay history: a stateful env cannot be resumed")
        ep = state["episode"]
        self.episode.uid = ep["uid"]
        self.episode.actions = list(ep["actions"])
        self.episode.num_chunks = ep["num_chunks"]
        self.episode.chunk_rewards = list(ep["chunk_rewards"])
        client.replay_by_uid[self.episode.uid] = (self.episode.env_args, list(ep["actions"]))

        agent_data.messages = []
        agent_data.image_data = []
        for m in state["messages"]:
            if isinstance(m["content"], list):
                for b in m["content"]:
                    if "image_file" in b:  # already on disk: the next saves keep its file
                        self.saved_images[id(b["image"])] = b["image_file"]
                m = {**m, "content": [{k: v for k, v in b.items() if k != "image_file"} for b in m["content"]]}
            self._add_messages(agent_data, m)
        agent_data.user_turns = state["user_turns"]
        agent_data.assistant_turns = state["assistant_turns"]
        self.initial_ids = list(state["initial_ids"])
        agent_data.prompt_ids = list(self.initial_ids)
        agent_data.response_mask = []
        self.ctx = {**state["ctx"], "resumed": state["ctx"].get("resumed", 0) + 1}
        loop = state.get("loop") or {}
        self.spent, self.mask_base = loop.get("spent", 0), 0  # the mask is empty until the next rebuild
        self.cut = loop.get("cut")
        if self.manager_mode:
            self.ctx["mgr_log"] = []
            await self._start_manager(agent_data)
            mg = state["mgr"]
            self.mgr.head, self.mgr.history, self.mgr.log = mg["head"], mg["history"], mg["log"]
            self.mgr.budget = self.mgr.ctx.budget = mg["budget"]
            for k, v in mg["env"].items():
                setattr(self.mgr.ctx, k, v)
            self.turn_map, self.obs_map, self.unmanaged = mg["turn_map"], mg["obs_map"], mg["unmanaged"]
        logger.warning("CTX_RESUMED env=%s rounds=%d steps=%d", self.episode.env_args, self.episode.num_chunks,
                       len(self.episode.actions))
        return AgentState.GENERATING

    def _reset_after_failed_restore(self, agent_data: AgentData) -> None:
        """Undoes a partial restore: the episode opens anew (the caller starts its record again)."""
        if hasattr(self.tool.client, "replay_by_uid"):
            self.tool.client.replay_by_uid.pop(self.episode.uid, None)
        self.episode.actions, self.episode.num_chunks, self.episode.chunk_rewards = [], 0, []
        agent_data.messages, agent_data.image_data = [], []
        agent_data.user_turns = agent_data.assistant_turns = 0
        agent_data.prompt_ids, agent_data.response_mask = [], []
        self.saved_images, self.mgr = {}, None
        shutil.rmtree(self.ckpt_dir, ignore_errors=True)

    def _rebuild(self, agent_data: AgentData) -> None:
        """Rebuilds agent_data's prompt (and images) from its messages under the settings."""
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

        # an episode that replays recorded rounds is cut right after them, and not before
        replayed = len(self.replay.rounds) if self.replay is not None else 0
        branch, over_cap = n == replayed > 0, lambda length: length > self.cap and n >= replayed
        if self.survive_now == "full":
            ids, images = render(0)
            evicted = 0
        elif self.cap and self.cap_keep >= 0 and self.survive_now != "recent":
            ids, images = self._rebuild_surviving(prefix, rounds, branch, over_cap)
            evicted = 0 if self.kept is None else self.kept[1]
        elif self.cap and self.cap_keep >= 0:  # stepped: the last cut while the context fits the cap, else a new one
            ids, images = render(0) if self.cut is None else render(self.cut, True)
            if over_cap(len(ids)) or branch:
                # the earliest observation to resume at that fits cap_keep; the newest one if none does
                self.cut = n - 1
                ids, images = render(self.cut, True)
                while self.cut > 0:
                    earlier = render(self.cut - 1, True)
                    if len(earlier[0]) > self.cap_keep:
                        break
                    self.cut, (ids, images) = self.cut - 1, earlier
                self.ctx["cuts"].append({"round": n, "context": len(ids), "rounds_kept": n - 1 - self.cut})
            evicted = 0 if self.cut is None else self.cut + 1
        else:
            first = 0
            ids, images = render(first)
            while self.cap and len(ids) > self.cap and n - first > 1:  # whole rounds, oldest first; the last one stays
                first += 1
                ids, images = render(first)
            evicted = first
        self.ctx["evicted_rounds"] = max(self.ctx["evicted_rounds"], evicted)
        self._install(agent_data, ids, images, n)

    def _install(self, agent_data: AgentData, ids: list[int], images: list, n: int) -> None:
        """Makes `ids` (and their `images`) the prompt of the next generation."""
        # this round's response tokens (generated + observation) join the episode's count before the mask is resized
        self.spent += len(agent_data.response_mask or ()) - self.mask_base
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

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
from pathlib import Path
from typing import Any

from PIL import Image

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason
from pear.utils.logging_utils import get_logger
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

# the method packages sit next to this file (pear_local/); PEAR imports this file through a symlink, so take the real path
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from bound_context import sliding, stepped  # noqa: E402
from bound_context.forgetting import SURVIVE, Replay, SurviveMixin, env_key  # noqa: E402,F401
from early_stop import THINK_END, ThinkCap, long_stopped, parse_stop_long  # noqa: E402,F401
from evict_reasoning import SUMMARY_RULE, keeps_reasoning  # noqa: E402
from self_manage import SelfManageMixin  # noqa: E402

logger = get_logger(__name__)


class ContextAgentLoop(SelfManageMixin, SurviveMixin, PearAgentLoop):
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
        self.stop_long = parse_stop_long(os.environ.get("CTX_STOP_LONG", ""))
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
            if long_stopped(self.ctx["reasoning"], self.stop_long):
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
                    out += [self._assistant(assistant, keeps_reasoning(i, n, self.k)), user]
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
        elif self.cap and self.cap_keep >= 0:  # stepped (bound_context.stepped)
            ids, images, self.cut, record = stepped(render, n, self.cap_keep, self.cut,
                                                    lambda length: over_cap(length) or branch)
            if record is not None:
                self.ctx["cuts"].append(record)
            evicted = 0 if self.cut is None else self.cut + 1
        else:  # sliding, or no cap (bound_context.sliding)
            ids, images, evicted = sliding(render, n, self.cap)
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

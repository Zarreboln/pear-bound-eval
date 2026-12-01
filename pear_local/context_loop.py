"""PEAR's agent loop with managed context: before every generation the prompt is rebuilt from the message list, with
the reasoning of old rounds removed, an optional one-line progress note per round, and an optional context cap.

Settings come from the workers' environment (eval_long.sbatch passes them as Ray runtime env vars):
    CTX_K        rounds whose reasoning is kept, the most recent ones; -1 keeps all (the rebuild path itself, which
                 reproduces the official prompt token for token)
    CTX_SUMMARY  1: the system prompt asks for a "Progress:" line after the thinking, kept when the reasoning goes
    CTX_CAP      tokens; when the rebuilt context is longer, whole rounds are evicted, oldest first (0: no cap)
    CTX_GEN_CAP  generated tokens per episode; the episode ends (budget) once it has written this many
    CTX_MANAGER  clm | self: a context manager edits the history after every round instead (ctx_manager.py; CTX_K,
                 CTX_SUMMARY and CTX_CAP are then not used); clm: the CLM-9B at CTX_MGR_URL, self: PEAR itself
    CTX_MGR_BUDGET (28672, the CLM's training window), CTX_MGR_MAX_TOKENS (per manager turn; 4096 for clm, 16384 for
                 self), CTX_MGR_URL, CTX_MGR_MODEL
The 256k budget applies to the context the model sees (for the full context, the same as the official rule), and
CTX_GEN_CAP bounds what an episode may generate in total (PEAR's own turns; a manager's tokens are counted apart).

The system prompt, the task and the first observation are never evicted. The rebuild renders assistant turns with
reasoning_content and preserve_thinking, which matches the official incremental tokens exactly (ctx_probe.py); a
round without its reasoning renders as an empty <think></think> block, as Qwen's template renders past turns.

Each episode's record gets "ctx": the settings, peak context, generated and reasoning tokens per turn, and the
context length at every rebuild.

Within-episode resume (CTX_CKPT, on unless '0'): after every round whose action the simulator carried out, the
episode's state is saved in <run>/ckpt/<episode>/ (state.pkl + the frames as PNG): its native actions (LIBERO's env
is stateless: every call replays them from the initial state), the messages, the turn counts, the "ctx" record and
the manager's state. A run that starts an episode with such a state (a requeued job) continues it from the next
generation instead of opening it anew; the state is removed once the episode ends. Saving never ends an episode, and
a state that cannot be restored starts the episode anew.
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

logger = get_logger(__name__)

THINK_END = "</think>"
SUMMARY_RULE = """

## PROGRESS NOTE

Your reasoning from earlier turns is removed from your context; your actions and these notes remain. After your \
thinking and before the json block, write one line that starts with "Progress:" and says in one sentence what the \
last action achieved and what remains to be done."""


class ContextAgentLoop(PearAgentLoop):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k = int(os.environ.get("CTX_K", "-1"))
        self.summary = os.environ.get("CTX_SUMMARY", "0") == "1"
        self.cap = int(os.environ.get("CTX_CAP", "0"))
        self.gen_cap = int(os.environ.get("CTX_GEN_CAP", "1000000"))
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
        self.ckpt_on = os.environ.get("CTX_CKPT", "1") != "0"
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
        self.ctx = {"k": self.k, "summary": self.summary, "cap": self.cap, "gen_cap": self.gen_cap, "peak": 0,
                    "generated": [], "reasoning": [], "rebuilt": [], "evicted_rounds": 0, "gen_capped": False}
        if self.manager_mode:
            self.ctx.update(manager=self.manager_mode, mgr_budget=int(os.environ.get("CTX_MGR_BUDGET", "28672")),
                            mgr_prompt=[], mgr_generated=[], mgr_log=[])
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
        if self.restore is not None:
            state, self.restore = self.restore, None
            try:
                return await self._apply_ckpt(agent_data, state)
            except Exception as exc:  # noqa: BLE001  the episode starts anew instead
                logger.warning("CTX_RESUME_FAILED env=%s: %r", self.episode.env_args, exc)
                self._reset_after_failed_restore(agent_data)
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

        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)

        text = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
        reasoning = text.partition(THINK_END)[0] if THINK_END in text else text
        self.ctx["generated"].append(len(agent_data.response_ids))
        self.ctx["reasoning"].append(len(self.tokenizer(reasoning, add_special_tokens=False).input_ids))
        self.ctx["peak"] = max(self.ctx["peak"], len(agent_data.prompt_ids))
        # the context this round's model call saw, its response included: summed over rounds = the episode's
        # cumulative tokens (every round of the episode, success or not)
        self.ctx.setdefault("context", []).append(len(agent_data.prompt_ids))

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
        """Continues the episode from a saved state: the simulator's replay history, the messages, the counts and the
        manager; the next generation rebuilds the prompt from them."""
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
        """Undoes a partial restore: the episode opens anew."""
        if hasattr(self.tool.client, "replay_by_uid"):
            self.tool.client.replay_by_uid.pop(self.episode.uid, None)
        self.episode.actions, self.episode.num_chunks, self.episode.chunk_rewards = [], 0, []
        agent_data.messages, agent_data.image_data = [], []
        agent_data.user_turns = agent_data.assistant_turns = 0
        agent_data.prompt_ids, agent_data.response_mask = [], []
        self.saved_images, self.mgr = {}, None
        self.ctx = {k: ([] if isinstance(v, list) else v) for k, v in self.ctx.items() if k != "resumed"}
        self.ctx.update(peak=0, evicted_rounds=0, gen_capped=False)
        shutil.rmtree(self.ckpt_dir, ignore_errors=True)

    def _rebuild(self, agent_data: AgentData) -> None:
        """Rebuilds agent_data's prompt (and images) from its messages under the settings."""
        messages = agent_data.messages
        prefix, rounds = messages[:2], [messages[i:i + 2] for i in range(2, len(messages), 2)]
        n = len(rounds)

        def render(kept: list[list[dict]]) -> tuple[list[int], list]:
            out = list(prefix)
            first = n - len(kept)  # index of the first kept round
            for j, (assistant, user) in enumerate(kept):
                keep_reasoning = self.k < 0 or first + j >= n - self.k
                out += [self._assistant(assistant, keep_reasoning), user]
            images = [b["image"] for m in out if isinstance(m["content"], list)
                      for b in m["content"] if b.get("type") == "image"]
            return self.ctx_builder.build_initial_tokens(out, tools=[], images=images), images

        kept = rounds
        ids, images = render(kept)
        while self.cap and len(ids) > self.cap and len(kept) > 1:  # whole rounds, oldest first; the last one stays
            kept = kept[1:]
            ids, images = render(kept)
        self.ctx["evicted_rounds"] = max(self.ctx["evicted_rounds"], n - len(kept))
        self._install(agent_data, ids, images, n)

    def _install(self, agent_data: AgentData, ids: list[int], images: list, n: int) -> None:
        """Makes `ids` (and their `images`) the prompt of the next generation."""
        # the fixed prefix: the initial prompt up to its generation prompt (<|im_start|>assistant\n<think>\n), which a
        # rebuilt round renders differently (<think>\n\n</think> without its reasoning)
        cut = len(self.initial_ids) - self.initial_ids[::-1].index(self.im_start) - 1
        if ids[:cut] != self.initial_ids[:cut]:
            logger.warning("CTX_PREFIX_MISMATCH env=%s turn=%d", self.episode.env_args, n)
        agent_data.prompt_ids = ids
        agent_data.image_data = images
        # verl's response = every token after the initial prompt; an eval trains on nothing, so the mask only sizes it
        agent_data.response_mask = [1] * (len(ids) - len(self.initial_ids))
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

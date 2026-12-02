"""Self-management: after every round a context manager (PEAR itself, or the CLM) edits the policy's history
(ctx_manager.py). CTX_MANAGER = self | clm; CTX_MGR_BUDGET, CTX_MGR_MAX_TOKENS, CTX_MGR_URL, CTX_MGR_MODEL, CTX_CLM_PATH.
SelfManageMixin is part of context_loop.py's ContextAgentLoop. Page: experiments/test_set.md.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from verl.experimental.agent_loop.tool_agent_loop import AgentData

THINK_END = "</think>"


class SelfManageMixin:
    """The manager's start and its edit after each round; uses the loop's ctx, episode, ctx_builder and _install."""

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

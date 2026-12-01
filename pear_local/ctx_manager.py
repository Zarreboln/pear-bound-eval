"""A Context Language Model (CLM, arXiv 2609.37725) as PEAR's context manager, in the closed loop (context_loop.py,
CTX_MANAGER). The offline version of the same setup is clm_replay/clm_replay.py; this file reuses its prompts.

After every PEAR round (its turn and the robot's next observation), the manager gets up to `max_edits` turns in which
it may edit a mirror file of the history with bash, exactly as in the CLM harness (clm_harness: system prompt,
mirror rendering and parsing, edit gate, budget nudges). PEAR's next prompt is then rebuilt from the managed history.

Two managers:
    clm   the CLM-9B RL checkpoint, served by its own vLLM (OpenAI API, CTX_MGR_URL)
    self  PEAR itself, through the agent loop's own replicas, with the same prompts (the CLM paper reports that large
          models manage their own context zero-shot)

Differences from the CLM harness (as in clm_replay.py, plus the closed loop):
- The managed agent is PEAR, which acts with its own prompt. The mirror holds PEAR's turns (THOUGHT + action) and the
  observations (camera frames as a placeholder: the CLM checkpoints are text-only).
- The manager's own turns (commands, outputs, nudges) are kept for the rest of its round only, not in the mirror: the
  mirror holds the history PEAR sees, and nothing else.
- PEAR's prompt: the fixed prefix (system prompt, task, first frames), then the managed history, then the current
  observation with its frames. A turn or observation the manager kept verbatim is rendered as PEAR saw it (a kept
  turn keeps its reasoning; an older kept observation is text only); an edited or new text (a note) is rendered as
  plain text in its role.
- There is no fallback when the manager leaves the context over its budget: PEAR's own 256k rule still applies.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import types
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml

sys.path.insert(0, os.environ.get("CTX_CLM_PATH", os.path.expanduser("~/code/context-language-models/clm")))
import clm_harness  # noqa: E402
from clm_harness.context_env.env import ContextEnv  # noqa: E402
from clm_harness.context_env.paths import Paths  # noqa: E402
from clm_harness.utils import tokens as tk  # noqa: E402
from clm_harness.utils.budget import BudgetController  # noqa: E402
from clm_harness.utils.tool_schemas import BASH_TOOL  # noqa: E402

PROMPTS = yaml.safe_load(open(Path(clm_harness.__file__).parent / "clm_agent" / "prompts.yaml"))
SANDBOX_CTX_DIR, SANDBOX_STATE_DIR = "/tmp/.live_ctx", "/tmp/.bash_ctx_state"
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
FRAMES = "[agentview: camera image not shown] [wrist: camera image not shown]"

# clm_replay.py's INSTANCE_V2, with "has ALREADY been sent" kept: in the closed loop too the manager acts between
# rounds, after the action of the round has been carried out
INSTANCE = """You are the context manager of a robot arm controller. The controller's earlier turns (each a \
THOUGHT and the action it sent) and the robot's observations are in your context, as if they were your own.

How this works:
- Every robot action in your context has ALREADY been sent and carried out. You never send robot actions: an \
action JSON run as a bash command does nothing.
- After each round you get one bash command to manage your context file. Its output is thrown away and not \
remembered: `echo` of a note keeps nothing. A note is kept only if you write it INTO the context file.
- If nothing needs to change now, run `true`.

What a good edit looks like:
- Replace older turns with ONE note that keeps what the controller still needs: the task and which parts of it are \
done, object and target positions, camera axis conventions, what failed and why (e.g. a move blocked at some \
height), and the plan for what remains.
- Keep the most recent turn and its observation verbatim.
- When a note already exists, update it: replace the old note and the turns after it with one updated note, instead \
of adding a second note.
- When your context is over budget you MUST compact on this turn; `true` there is a failure.

Example (turns 1-8 become one note, turn 9 onwards stays verbatim):
    python3 - <<'PY'
    p="/tmp/.live_ctx/LIVE_CTX_MAIN.txt"; s=open(p).read()
    note="[[CTX_TURN 1 role=user]]\\nNOTE: <task status, positions, failures, plan>\\n\\n"
    open(p,"w").write(note + s[s.index("[[CTX_TURN 9 "):])
    PY

The robot's instructions and the task, as the controller received them:

<robot_instructions>
{system}
</robot_instructions>

The first observation:

{first}"""
OVER_BUDGET = ("[CONTEXT OVER BUDGET: ~{tokens}/{target} tokens, and your last command did not change the context "
               "file. Compact it now: replace older turns with one note.]")

TOOL_CALL_XML = re.compile(r"<tool_call>\s*<function=([\w.-]+)>(.*?)</function>", re.S)
PARAM_XML = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
TOOL_CALL_JSON = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def observation_text(content: Any) -> str:
    """The robot's quantities of a PEAR observation (a user turn's content), without the reminder and the frames."""
    if isinstance(content, str):
        text = content
    else:
        text = next((b["text"] for b in content if b.get("type") == "text"), "")
    return text.split("\n\n" + REMINDER, 1)[0].split(REMINDER, 1)[0].rstrip()


def pear_turn_text(reasoning: str, answer: str) -> str:
    return f"THOUGHT: {reasoning}\n\n{answer}"


def parse_tool_call(text: str) -> list[dict]:
    """The bash call of a generated text in the Qwen3 coder (XML) or Hermes (JSON) format, as OpenAI tool_calls."""
    calls = []
    for name, body in TOOL_CALL_XML.findall(text):
        args = {k: v for k, v in PARAM_XML.findall(body)}
        calls.append((name, args))
    if not calls:
        for raw in TOOL_CALL_JSON.findall(text):
            try:
                obj = json.loads(raw)
                calls.append((obj.get("name", ""), obj.get("arguments") or {}))
            except json.JSONDecodeError:
                continue
    return [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
             "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls[:1]]


class LocalSandbox:
    """clm_replay.py's sandbox: bash in a per-episode directory, mirror paths rewritten, a timeout, and no network
    when user namespaces are available."""

    def __init__(self, root: Path, timeout: int) -> None:
        self.root, self.timeout = root, timeout
        self.ctx_dir, self.state_dir = root / "live_ctx", root / "bash_state"
        self.ctx_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.unshare = subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0
        except FileNotFoundError:
            self.unshare = False
        self.timeout_bin = shutil.which("timeout")

    def local(self, text: str) -> str:
        return text.replace(SANDBOX_CTX_DIR, str(self.ctx_dir)).replace(SANDBOX_STATE_DIR, str(self.state_dir))

    async def exec(self, command: str, timeout_sec: int | None = None):
        argv = [self.timeout_bin, str(min(timeout_sec or self.timeout, self.timeout))] if self.timeout_bin else []
        argv += (["unshare", "-rn"] if self.unshare else []) + ["bash", "-c", self.local(command)]
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(self.root), "LANG": "C.UTF-8"}
        p = await asyncio.create_subprocess_exec(*argv, cwd=self.root, env=env, stdout=subprocess.PIPE,
                                                 stderr=subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(p.communicate(), self.timeout + 10)
        except asyncio.TimeoutError:
            p.kill()
            out, err = b"", b"timeout"
        return types.SimpleNamespace(stdout=out.decode(errors="replace"), stderr=err.decode(errors="replace"),
                                     return_code=p.returncode if p.returncode is not None else 124)

    async def upload_file(self, src: str, dst: str) -> None:
        Path(self.local(dst)).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")

    async def download_file(self, src: str, dst: str) -> None:
        Path(dst).write_text(Path(self.local(src)).read_text(encoding="utf-8", errors="replace"), encoding="utf-8")


def bash_command(msg: dict) -> str | None:
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        if fn.get("name") == "bash":
            try:
                return json.loads(fn.get("arguments") or "{}").get("command")
            except json.JSONDecodeError:
                return None
    return None


# a backend: messages -> (assistant message with content and tool_calls, prompt tokens, completion tokens)
Backend = Callable[[list[dict]], Awaitable[tuple[dict, int, int]]]


def openai_backend(base_url: str, model: str, max_tokens: int, api_key: str = "none") -> Backend:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=1800)

    async def call(messages: list[dict]) -> tuple[dict, int, int]:
        resp = await client.chat.completions.create(model=model, messages=messages, tools=[BASH_TOOL],
                                                    tool_choice="auto", temperature=0.7, top_p=0.95,
                                                    max_tokens=max_tokens)
        msg = resp.choices[0].message.model_dump(exclude_none=True)
        msg["content"] = msg.get("content") or ""
        return msg, resp.usage.prompt_tokens, resp.usage.completion_tokens

    return call


def self_backend(server_manager, tokenizer, max_tokens: int, request_id: str,
                 chat_template_kwargs: dict | None = None) -> Backend:
    """PEAR through the agent loop's own replicas: the chat template with the bash tool, the call parsed from the text
    (the Qwen3 coder format the replay's vLLM parser read)."""
    loop = asyncio.get_event_loop()

    def render(messages: list[dict]) -> list[int]:
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):  # the template takes the arguments as a mapping
                m["tool_calls"] = [{**c, "function": {**c["function"],
                                                      "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                                   for c in m["tool_calls"]]
            msgs.append(m)
        return tokenizer.apply_chat_template(msgs, tools=[BASH_TOOL], add_generation_prompt=True, tokenize=True,
                                             **(chat_template_kwargs or {}))

    async def call(messages: list[dict]) -> tuple[dict, int, int]:
        ids = await loop.run_in_executor(None, render, messages)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        out = await server_manager.generate(request_id=request_id, prompt_ids=ids,  # the episode's replica
                                            sampling_params={"temperature": 0.7, "top_p": 0.95,
                                                             "max_tokens": max_tokens},
                                            image_data=None)
        text = await loop.run_in_executor(None, lambda: tokenizer.decode(out.token_ids, skip_special_tokens=True))
        reasoning, _, answer = text.partition("</think>") if "</think>" in text else ("", "", text)
        calls = parse_tool_call(answer)
        content = TOOL_CALL_XML.sub("", TOOL_CALL_JSON.sub("", answer)).replace("</tool_call>", "").strip()
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning.strip()}
        if calls:
            msg["tool_calls"] = calls
        return msg, len(ids), len(out.token_ids)

    return call


class ContextManager:
    """One episode's manager: the history it manages (`history`, the mirror's turns) and its turns."""

    def __init__(self, backend: Backend, workdir: Path, budget: int = 28672, max_edits: int = 3,
                 max_prompt: int = 120000, gate: str = "fit", retry_over_budget: bool = True) -> None:
        self.backend, self.max_edits, self.max_prompt = backend, max_edits, max_prompt
        self.retry_over_budget = retry_over_budget
        self.budget = BudgetController(budget, reserve_tokens=2048, nudge_ratios=[0.25, 0.5, 0.75],
                                       persistent_nudge_ratio=0.9, max_num_retry_on_limit=0)
        self.sandbox = LocalSandbox(workdir, timeout=120)
        self.ctx = ContextEnv(paths=Paths(types.SimpleNamespace(_CTX_DIR=SANDBOX_CTX_DIR,
                                                                _CTX_FILE=f"{SANDBOX_CTX_DIR}/LIVE_CTX_MAIN.txt",
                                                                _STATE_DIR=SANDBOX_STATE_DIR)),
                              budget=self.budget, protect=2, persistent_bash=True, command_timeout=120,
                              observation_max_chars=60000, obs_cfg=PROMPTS["observation"],
                              allow_edit_growth=gate == "fit", context_budget_tokens=budget)
        self.head: list[dict] = []
        self.history: list[dict] = []
        self.log: list[dict] = []
        self.ready = False

    async def start(self, system: str, first: str) -> None:
        await self.ctx.setup_dirs(self.sandbox)
        system_prompt = (PROMPTS["system_template"].replace("{{context_budget}}", f"{self.budget.strict_target} tokens")
                         .replace("{{finish_instructions}}", ""))
        self.head = [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": INSTANCE.format(system=system, first=f"{first}\n\n{FRAMES}")}]
        self.ready = True

    def add_round(self, reasoning: str, answer: str, state: str) -> None:
        self.history.append({"role": "assistant", "content": pear_turn_text(reasoning, answer)})
        self.history.append({"role": "user", "content": f"{state}\n\n{FRAMES}"})

    async def manage(self, round_no: int, unmanaged: int) -> dict:
        """The manager's turns after a round: edits change `history`; its own turns are dropped afterwards."""
        base = self.head + self.history                    # what the mirror renders (protect=2: the head is hidden)
        extra: list[dict] = []                             # the manager's turns in this round
        entry = {"round": round_no, "unmanaged": unmanaged, "turns": []}
        for _ in range(self.max_edits):
            dec = self.budget.evaluate(base)
            extra += dec.messages
            if dec.log:
                entry.setdefault("budget", []).append(dec.log)
            if self.budget.count(base + extra) > self.max_prompt:
                entry["skipped_too_long"] = True
                break
            try:
                msg, pt, ct = await self.backend(base + extra)
            except Exception as exc:  # noqa: BLE001  a failed call leaves the context as it is
                entry["turns"].append({"error": f"{type(exc).__name__}: {exc}"[:500]})
                break
            command = bash_command(msg)
            turn = {"prompt_tokens": pt, "completion_tokens": ct, "command": (command or "")[:1500],
                    "content": (msg.get("content") or "")[:500]}
            entry["turns"].append(turn)
            obs = None
            if command:
                obs = await self.ctx.step(command, base, environment=self.sandbox, pending=msg)  # edits base in place
                turn.update(changed=obs.ctx_changed, return_code=obs.result.return_code, note=obs.notes.strip()[:300])
            if obs is None or not obs.ctx_changed:
                tokens = self.budget.count(base)
                if self.retry_over_budget and tokens > self.budget.strict_target:  # as clm_replay.py: ask again
                    extra.append({"role": "user", "content": OVER_BUDGET.format(tokens=tokens,
                                                                                target=self.budget.strict_target)})
                    continue
                break
            extra += [msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": obs.render()}]
            if obs.result.stdout.strip() or obs.result.stderr.strip() or obs.result.return_code:
                break  # not a free turn: the round's turn is spent
        self.history = base[2:]
        entry["managed"] = self.budget.count(base)
        entry["over_budget"] = entry["managed"] > self.budget.strict_target
        self.log.append(entry)
        return entry


def pear_history(history: list[dict], turns: dict[str, dict], observations: dict[str, dict],
                 latest: dict, latest_text: str) -> list[dict]:
    """PEAR's messages for the managed history. `turns` maps a turn's mirror text to PEAR's assistant message (with
    its reasoning), `observations` an observation's mirror text to its text-only user message, `latest` is the current
    observation (with its frames) and `latest_text` its mirror text."""
    out: list[dict] = []
    for m in history:
        text = m.get("content") if isinstance(m.get("content"), str) else str(m.get("content"))
        if m["role"] == "assistant":
            out.append(turns.get(text) or {"role": "assistant", "reasoning_content": "", "content": text})
        elif text == latest_text:
            out.append(latest)
        elif text.endswith("\n\n" + latest_text):  # a note merged with the current observation (parse_back)
            out += [{"role": "user", "content": text[: -len(latest_text)].rstrip()}, latest]
        else:
            out.append(observations.get(text) or {"role": "user", "content": text})
    if not out or out[-1] is not latest:
        out = [m for m in out if m is not latest] + [latest]
    return out

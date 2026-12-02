"""CPU test of the generating path of ContextAgentLoop and of ThinkCap, with stand-ins for the server and the base loop
(no model, no Ray).

    python ctx_methods_test.py
Checks: a round over the reasoning cap is closed and continued within its token allowance, a round within it is
untouched; the spend cap ends an episode at exactly its tokens and one run under the visible-context rule records the
same trajectory (so score_eval.py --spend-cap may cut it).
"""
import asyncio
import sys
import types
from pathlib import Path

from pear.agent_loop import context_loop
from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.context_loop import ContextAgentLoop, ThinkCap
from pear.agent_loop.episode import EndReason
from verl.experimental.agent_loop.tool_agent_loop import AgentState

END, EOS = 900, 901
CLOSING = [10, END, 11]
tok = types.SimpleNamespace(eos_token_id=EOS, convert_tokens_to_ids=lambda t: END, encode=lambda t, **kw: list(CLOSING),
                            decode=lambda ids: "x" * len(ids))


class Out(types.SimpleNamespace):
    def model_copy(self, update):
        return Out(**{**vars(self), **update})


class Server:
    """Plays one scripted round: the token list a request would go on to write."""

    def __init__(self, script, rest=()):
        self.scripts, self.calls = [list(script), list(rest)], []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
        script = self.scripts[len(self.calls)]
        self.calls.append((list(prompt_ids), sampling_params["max_tokens"]))
        ids = script[: sampling_params["max_tokens"]]
        return Out(token_ids=ids, log_probs=[-1.0] * len(ids), routed_experts=None, stop_reason="stop",
                   num_preempted=0, extra_fields={})


def capped(script, rest, cap, budget):
    server = Server(script, rest)
    think = ThinkCap(server, tok, cap)
    out = asyncio.run(think.generate("r", prompt_ids=[1, 2], sampling_params={"max_tokens": budget}))
    return out, think, server


out, think, server = capped([5] * 50, [7, 8, EOS], cap=20, budget=1000)
assert out.token_ids == [5] * 20 + CLOSING + [7, 8, EOS] and think.forced == 3
assert server.calls[1] == ([1, 2] + [5] * 20 + CLOSING, 1000 - 23) and len(out.log_probs) == len(out.token_ids)
out, think, server = capped([5] * 4 + [END, 7, EOS], [], cap=20, budget=1000)
assert out.token_ids == [5] * 4 + [END, 7, EOS] and think.forced == 0 and len(server.calls) == 1
out, think, server = capped([5] * 4 + [END] + [7] * 40, [8, EOS], cap=20, budget=1000)  # closed, long answer: continued
assert out.token_ids == [5] * 4 + [END] + [7] * 15 + [8, EOS] and think.forced == 0
out, think, server = capped([5] * 50, [7], cap=20, budget=12)  # the episode's budget is the smaller limit
assert out.token_ids == [5] * 12 and len(server.calls) == 1
out, think, server = capped([5] * 50, [7], cap=20, budget=22)  # no room for the whole closing or an answer
assert len(out.token_ids) == 22 and len(server.calls) == 1
print("reasoning cap: ok")


# ---- the generating path: the base loop writes rounds[i] tokens (at most its allowance), the observation adds 100 ----
class Tok:
    def decode(self, ids):
        return "".join("t" for _ in ids)

    def __call__(self, text, **kw):
        return types.SimpleNamespace(input_ids=[0] * len(text))


async def base_generate(self, data, sampling_params, ignore_termination=False):
    room = self.response_budget - len(data.response_mask)
    n = min(self.rounds[self.round], room)
    self.round += 1
    data.response_ids = [1] * n
    data.response_mask = data.response_mask + [1] * n
    data.prompt_ids = data.prompt_ids + [1] * n
    data.assistant_turns += 1
    if len(data.response_mask) >= self.response_budget:
        self.end_reason = EndReason.BUDGET
        return AgentState.TERMINATED
    return AgentState.PROCESSING_TOOLS


PearAgentLoop._handle_generating_state = base_generate


def episode(rounds, observation=100, visible=256000, reset_at=None, **settings):
    """Plays the rounds; with reset_at the rebuild keeps 50 tokens once the mask passes it. -> (loop, rounds played)"""
    loop = ContextAgentLoop.__new__(ContextAgentLoop)
    loop.k, loop.summary, loop.cap, loop.cap_keep = -1, False, 0, -1
    loop.spend_cap = loop.reasoning_cap = 0
    loop.gen_cap, loop.stop_long = 1_000_000, None
    for name, value in settings.items():
        setattr(loop, name, value)
    loop.response_budget, loop.rounds, loop.round, loop.end_reason, loop.tokenizer = visible, rounds, 0, None, Tok()
    loop.initial_ids = [0] * 10
    loop._start_episode()

    def rebuild(data):
        loop.spent += len(data.response_mask) - loop.mask_base
        if reset_at and len(data.response_mask) > reset_at:
            data.response_mask = [1] * 50
            data.prompt_ids = [0] * 10 + [1] * 50
        loop.mask_base = len(data.response_mask)

    loop._rebuild = rebuild
    data = types.SimpleNamespace(response_mask=[], prompt_ids=[0] * 10, response_ids=[], assistant_turns=0)

    async def play():
        loop.loop = asyncio.get_running_loop()
        for _ in rounds:
            state = await loop._handle_generating_state(data, {})
            if state == AgentState.TERMINATED:
                return
            data.response_mask = data.response_mask + [1] * observation
            data.prompt_ids = data.prompt_ids + [1] * observation

    asyncio.run(play())
    return loop


loop = episode([1000] * 50, spend_cap=10_000)
assert loop.ctx["spent"] == 10_000 and loop.end_reason == EndReason.BUDGET and loop.ctx["spend_capped"]
assert len(loop.ctx["generated"]) == 10 and loop.ctx["generated"][-1] == 100  # 9 x 1100, then what is left
a = episode([1000] * 50, spend_cap=10_000, reset_at=3000)
b = episode([1000] * 50, reset_at=3000)
assert a.ctx["spent"] == 10_000 and b.ctx["spent_rounds"][-1] == 50 * 1000 + 49 * 100
n = len(a.ctx["spent_rounds"]) - 1
assert a.ctx["spent_rounds"][:n] == b.ctx["spent_rounds"][:n] and b.ctx["spent_rounds"][n] >= 10_000 > b.ctx["spent_rounds"][n - 1]
assert b.response_budget == 256000 == a.response_budget  # the run's budget is put back after each round
loop = episode([1000, 1000], spend_cap=2000, observation=1000)  # the observation uses up the rest: no second round
assert loop.ctx["generated"] == [1000] and loop.end_reason == EndReason.BUDGET
loop = episode([600] * 5, gen_cap=1500)
assert loop.ctx["gen_capped"] and len(loop.ctx["generated"]) == 3
print("spend cap and per-round record: ok")

loop = episode([100, 900, 100, 900, 100, 100], stop_long=(800, 2))
assert loop.ctx["long_stopped"] and loop.ctx["generated"] == [100, 900, 100, 900] and loop.end_reason == EndReason.BUDGET
loop = episode([100, 900, 100, 700, 100], stop_long=(800, 2))
assert not loop.ctx["long_stopped"] and len(loop.ctx["generated"]) == 5
print("early stop: ok")

# ---- scoring a visible-rule run under a smaller budget = running it with that budget ----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "score"))  # pear_local/score
from score_eval import cut  # noqa: E402


def row(loop):
    c = loop.ctx
    return {"success": loop.end_reason is None, "end_reason": "env", "rounds": len(c["generated"]), "prompt_tokens": 10,
            "generated": sum(c["generated"]), "generated_rounds": c["generated"], "reasoning": sum(c["reasoning"]),
            "reasoning_rounds": c["reasoning"], "spent_rounds": c["spent_rounds"], "gen_capped": c["gen_capped"],
            "context_rounds": c["context_rounds"], "peak_context_tokens": c["peak"]}


rounds = [100, 900, 100, 1000, 300, 900, 50] * 3
for settings in ({}, {"reset_at": 1500}):
    recorded = row(episode(rounds, **settings))
    for cap in range(50, 8000, 37):
        ran = episode(rounds, spend_cap=cap, **settings)
        scored = cut(recorded, cap, None)
        assert scored["success"] == (not ran.ctx["spend_capped"]), cap
        # a run stopped by an observation has no record of the round that never began
        assert scored["generated"] == sum(ran.ctx["generated"]), cap
        assert scored["peak_context_tokens"] >= ran.ctx["peak"], cap
    for rule in ((800, 2), (800, 1), (1000, 3)):
        ran = episode(rounds, stop_long=rule, **settings)
        scored = cut(recorded, 0, rule)
        assert scored["success"] == (not ran.ctx["long_stopped"]) and scored["generated"] == sum(ran.ctx["generated"])
print("scoring under a smaller budget: ok")

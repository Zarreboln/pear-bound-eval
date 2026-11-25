"""CPU test of CTX_SURVIVE and CTX_REPLAY on a real development episode (dummy frames), without Ray or a server.

    python forgetting_test.py <model dir> <val dump jsonl> <base context_loop.py>
The dump is a full-context development run; the first recorded episode whose context passes 32k is used. Checks:
with the options off, the prompts equal the base version's (bounded-context-methods) token for token at every round,
for the full context, the sliding cap and the stepped caps; every mode's cut keeps the fixed prefix, stays within
CTX_CAP_KEEP (except recent, whose newest observation may exceed it), keeps what it names and ends in the newest
observation; later rounds are appended without re-cutting; a full (uncut) condition is unchanged; the replay manager
plays the recorded rounds, then hands over; the replayed context is cut right after them.
"""
import asyncio
import importlib.util
import json
import sys
import types

from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

import make_branch_points
from pear.agent_loop import context_loop
from pear.agent_loop.context_loop import ContextAgentLoop, Replay
from pear.agent_loop.episode import EndReason  # noqa: F401  (imports as the loop does)
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

model, dump, base_path = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(model)
proc = AutoProcessor.from_pretrained(model)
hf_type = json.load(open(f"{model}/config.json"))["model_type"]
spec = importlib.util.spec_from_file_location("base_context_loop", base_path)
base_loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base_loop)  # the version before CTX_SURVIVE and CTX_REPLAY

REMINDER = make_branch_points.REMINDER
record = next(r for r in map(json.loads, open(dump)) if make_branch_points.branch(r))
parts = make_branch_points.SPLIT.split(record["output"])
answers, states = parts[0::2], parts[1::2]
# rounds before the recorded cut, and up to two after it (the recorded episode goes on)
cut_round = len(make_branch_points.branch(record)[1])
n_rounds = min(len(answers) - 1, cut_round + 3)
answers, states = answers[:n_rounds], states[:n_rounds]
system = record["input"].split("system\n", 1)[1].split("\nuser\n", 1)[0]
first_state = record["input"].split("\nuser\n", 1)[1].split("\n\n", 1)[0]
official = create_continuous_token_builder(tok, hf_model_type=hf_type, chat_template_kwargs={"enable_thinking": True},
                                           processor=proc)
builder = create_continuous_token_builder(tok, hf_model_type=hf_type,
                                          chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True},
                                          processor=proc)
END = tok.convert_tokens_to_ids("<|im_end|>")


def obs(text):
    frame = lambda c: Image.new("RGB", (512, 512), c)
    return [{"type": "text", "text": f"{text}\n\n{REMINDER}"}, {"type": "text", "text": "[agentview]"},
            {"type": "image", "image": frame("gray")}, {"type": "text", "text": "[wrist]"},
            {"type": "image", "image": frame("white")}]


messages = [{"role": "system", "content": system}, {"role": "user", "content": obs(first_state)}]
ids = official.build_initial_tokens(messages, images=[b["image"] for b in messages[1]["content"] if b["type"] == "image"])
initial = list(ids)
generated = []  # per round: the model's tokens (with the turn's end), as the real server returns them
incremental_lengths = []
for i in range(n_rounds):
    gen = tok.encode(answers[i], add_special_tokens=False) + [END]
    generated.append(gen)
    ids = official.merge_assistant_tokens(ids, gen).token_ids
    messages.append({"role": "assistant", "content": tok.decode(gen, skip_special_tokens=True)})
    user = {"role": "user", "content": obs(states[i])}
    ids = official.merge_context_tokens(messages, messages + [user], ids).token_ids
    messages.append(user)
    incremental_lengths.append(len(ids))
print(f"episode with {n_rounds} rounds, the context passes {make_branch_points.CAP} after round {cut_round} "
      f"(incremental {incremental_lengths[cut_round - 1]} tokens)")


def new(cls, cap=0, cap_keep=-1, **settings):
    loop = cls.__new__(cls)
    loop.k, loop.cap, loop.cap_keep, loop.tokenizer, loop.im_start = -1, cap, cap_keep, tok, tok.convert_tokens_to_ids("<|im_start|>")
    loop.ctx_builder = builder
    loop.summary, loop.gen_cap, loop.spend_cap, loop.reasoning_cap, loop.stop_long = False, 1_000_000, 0, 0, None
    loop.initial_ids, loop.episode = initial, types.SimpleNamespace(env_args={"suite": "x", "task_id": 0, "trial_id": 1000})
    for name, value in settings.items():
        setattr(loop, name, value)
    loop._start_episode()
    return loop


def prompts(loop, count=n_rounds):
    """The prompt after each round's rebuild (as the agent meets them)."""
    data = types.SimpleNamespace(messages=messages[:2], prompt_ids=list(initial), image_data=None, response_mask=[],
                                 response_logprobs=None)
    out, before = [], 0
    for i in range(count):
        data.response_mask = data.response_mask + [1] * (incremental_lengths[i] - before - (len(initial) if i == 0 else 0))
        before = incremental_lengths[i] if i else incremental_lengths[0]
        data.messages = messages[:2 + 2 * (i + 1)]
        loop._rebuild(data)
        out.append((list(data.prompt_ids), len(data.image_data)))
    return out


# ---- options off: the same prompts as before, for every condition the plan compares against ----
for name, cap, keep in (("full", 0, -1), ("sliding", 12000, -1), ("stepped 32k to 8k", 32000, 8000), ("stepped 16k to 4k", 16000, 4000),
                        ("reset", 32000, 0)):
    old = prompts(new(base_loop.ContextAgentLoop, cap, keep))
    now = prompts(new(ContextAgentLoop, cap, keep))
    assert old == now, name
print("options off: prompts equal the base version's at every round, all settings: ok")

# ---- each survivor at its cut ----
CAP, KEEP = 32000, 8000


def modes(keep=KEEP):
    results = {}
    for mode in ("none", "recent", "reasoning", "oldest-reasoning", "actions", "observations", "history"):
        loop = new(ContextAgentLoop, CAP, keep, survive=mode)
        loop.replay = types.SimpleNamespace(rounds=answers[:cut_round])  # cut here, whatever the dummy frames weigh
        rows = prompts(loop, cut_round)
        assert loop.ctx["cuts"], mode
        results[mode] = (rows, loop)
    return results


results = modes()
at_cut = {mode: rows[-1] for mode, (rows, _) in results.items()}
im_start = tok.convert_tokens_to_ids("<|im_start|>")
fixed = initial[: len(initial) - initial[::-1].index(im_start) - 1]
for mode, (prompt, images) in at_cut.items():
    assert len(prompt) <= KEEP + (2000 if mode == "recent" else 0), (mode, len(prompt))
    assert prompt[: len(fixed)] == fixed, mode
    text = tok.decode(prompt)
    assert states[cut_round - 1].split("\n")[0][:60] in text, mode  # the newest observation's text
    if mode in ("reasoning", "oldest-reasoning"):  # these two are filled: matched in length to within a few tokens
        assert len(prompt) > KEEP - 100, (mode, len(prompt))
    print(f"  {mode:18s} {len(prompt):6d} tokens, {images} images, messages kept {results[mode][1].ctx['cuts'][0]}")
reset = new(ContextAgentLoop, CAP, 0)  # the existing reset (CTX_CAP_KEEP=0)
reset.replay = types.SimpleNamespace(rounds=answers[:cut_round])
assert at_cut["none"][1] == 4 and at_cut["none"][0] == prompts(reset, cut_round)[-1][0]
text_actions = tok.decode(at_cut["actions"][0])
assert at_cut["actions"][1] == 4 and text_actions.count("<think>") > 2 and text_actions.count("</think>") > 2
blocks = text_actions.count('"arm"')  # each kept action carries a pose change; the newest observation and first do not
assert blocks >= 5, blocks
for mode in ("reasoning", "oldest-reasoning"):  # no action and no observation beside the newest
    kept = results[mode][1].kept[0]
    assert all(m["role"] == "assistant" and m["content"] == "" and m["reasoning_content"] for m in kept[:-1])
    assert at_cut[mode][1] == 4
assert all(m["role"] == "user" for m in results["observations"][1].kept[0])
assert all(not m["reasoning_content"] for m in results["history"][1].kept[0] if m["role"] == "assistant")
assert at_cut["observations"][1] >= at_cut["history"][1] > 4
# the kept reasoning is the newest for "reasoning" and the oldest for "oldest-reasoning"
def kept_reasoning(mode):
    out = results[mode][1].kept[0][:-1]
    return [m["reasoning_content"] for m in out]


think_parts = [a.partition("</think>")[0].strip("\n") for a in answers]
latest = kept_reasoning("reasoning")[-1]
oldest = kept_reasoning("oldest-reasoning")[0]
assert latest and (think_parts[cut_round - 1].endswith(latest.strip("\n")[-40:]) or think_parts[cut_round - 1] == latest)
assert oldest and think_parts[0][:40] in oldest[:60]
print("cuts: prefix kept, newest observation last, size within bounds, the named parts and nothing else: ok")

# ---- after the cut: new rounds are appended whole, no new cut until over the cap ----
for mode in ("reasoning", "history"):
    loop = new(ContextAgentLoop, CAP, KEEP, survive=mode)
    loop.replay = types.SimpleNamespace(rounds=answers[:cut_round])
    rows = prompts(loop)  # beyond the cut
    contexts = [len(p) for p, _ in rows]
    cut_index = cut_round - 1
    assert loop.ctx["cuts"][0]["round"] == cut_round
    for j in range(cut_index + 1, n_rounds):
        if any(c["round"] == j + 1 for c in loop.ctx["cuts"]):  # a long round: cut again
            break
        grew = contexts[j] - contexts[j - 1]
        assert grew > 0, (mode, contexts)
        head = len(rows[j - 1][0]) - rows[j - 1][0][::-1].index(im_start) - 1
        assert rows[j][0][:head] == rows[j - 1][0][:head], mode
    print(f"  {mode}: context per round after the cut {contexts[cut_index:]}")
print("after the cut: appended in full, prefix stable: ok")

# ---- full never cuts; forced cut when the replay ends below the cap ----
loop = new(ContextAgentLoop, CAP, KEEP)
loop.survive_now = "full"
rows = prompts(loop)
assert not loop.ctx["cuts"] and [len(p) for p, _ in rows] == [len(p) for p, _ in prompts(new(ContextAgentLoop))]
print("full condition: never cut: ok")



class Server:
    def __init__(self):
        self.calls = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
        self.calls.append(list(prompt_ids))
        return types.SimpleNamespace(token_ids=[1, 2], stop_reason="stop")


server = Server()
replay = Replay(server, tok)
replay.start([answers[0], answers[1]])
out = [asyncio.run(replay.generate("r", prompt_ids=[0], sampling_params={})) for _ in range(3)]
for j in (0, 1):
    assert out[j].token_ids == tok.encode(answers[j], add_special_tokens=False) + [END]
assert out[2].token_ids == [1, 2] and len(server.calls) == 1
print("replay: recorded rounds, then the model: ok")

# the branch forces the cut after the replayed rounds even when the context is under the cap (here a small cap would not
# apply anyway: a cap far above the context never cuts, the branch still does)
for mode in ("recent", "reasoning", "none"):
    loop = new(ContextAgentLoop, 10_000_000, KEEP, survive=mode)
    loop.survive_now = mode
    loop.replay = types.SimpleNamespace(rounds=answers[:3])  # the episode replays three rounds
    rows = prompts(loop, 5)
    cuts = [c["round"] for c in loop.ctx["cuts"]]
    assert cuts == [3], (mode, cuts)
    if mode != "recent":
        assert len(rows[2][0]) <= KEEP
    if mode == "recent":
        assert 0 < len(rows[2][0]) and loop.ctx["cuts"][0]["rounds_kept"] >= 0
# and never before them: a cap that the replayed rounds already pass waits for the branch
loop = new(ContextAgentLoop, incremental_lengths[0] - 1, 1500, survive="none")
loop.replay = types.SimpleNamespace(rounds=answers[:3])
prompts(loop, 3)
assert [c["round"] for c in loop.ctx["cuts"]] == [3], loop.ctx["cuts"]
print("branch: cut right after the replayed rounds, at any context length: ok")
print("all checks: ok")

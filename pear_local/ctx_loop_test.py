"""CPU test of ContextAgentLoop._rebuild on a real episode of a val dump (dummy frames), without Ray or a server.

    python ctx_loop_test.py <model dir> <val dump jsonl> [rounds]
Builds the official incremental tokens of the first rounds (as ctx_probe.py), then calls _rebuild on the message list
(with verl's tool_calls entries, as the loop holds them) under several settings and checks:
k=-1 reproduces the official tokens; k=0 and k=1 shrink the context; a cap evicts whole rounds and keeps the prefix.
Then it replays the rounds one at a time, as the loop meets them (the mask grows by each round's generated and
observation tokens between two rebuilds), and checks: the spend count equals the official loop's response length at
every round, whatever is evicted; a stepped cap (CTX_CAP_KEEP) cuts only when the context is over the cap, to at most
the kept size, and between two cuts each prompt starts with the previous one.
"""
import json
import re
import sys
import types

from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from pear.agent_loop.context_loop import ContextAgentLoop
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

model, dump = sys.argv[1], sys.argv[2]
n_rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
tok = AutoTokenizer.from_pretrained(model)
proc = AutoProcessor.from_pretrained(model)
hf_type = json.load(open(f"{model}/config.json"))["model_type"]
official = create_continuous_token_builder(tok, hf_model_type=hf_type, chat_template_kwargs={"enable_thinking": True},
                                           processor=proc)

r = json.loads(open(dump).readline())
system = r["input"].split("system\n", 1)[1].split("\nuser\n", 1)[0]
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


def obs(state_text):
    frame = lambda c: Image.new("RGB", (512, 512), c)
    return [{"type": "text", "text": f"{state_text}\n\n{REMINDER}"},
            {"type": "text", "text": "[agentview]"}, {"type": "image", "image": frame("gray")},
            {"type": "text", "text": "[wrist]"}, {"type": "image", "image": frame("white")}]


first_state = r["input"].split("\nuser\n", 1)[1].split("\n\n", 1)[0]
parts = re.split(r"\nuser\n(.*?)\n\n" + re.escape(REMINDER) + r"\[agentview\]\[wrist\]\nassistant\n<think>\n", r["output"],
                 flags=re.S)
answers, states = parts[0::2], parts[1::2]
messages = [{"role": "system", "content": system}, {"role": "user", "content": obs(first_state)}]
images = [b["image"] for b in messages[1]["content"] if b.get("type") == "image"]
ids = official.build_initial_tokens(messages, images=images)
initial = list(ids)
cut = len(initial) - initial[::-1].index(tok.convert_tokens_to_ids("<|im_start|>")) - 1
end = tok.convert_tokens_to_ids("<|im_end|>")
official_response = []  # the official loop's response length after each round = what an episode has spent
for i in range(n_rounds):
    gen = tok.encode(answers[i], add_special_tokens=False) + [end]
    ids = official.merge_assistant_tokens(ids, gen).token_ids
    messages.append({"role": "assistant", "content": tok.decode(gen, skip_special_tokens=True),
                     "tool_calls": [{"type": "function", "function": {"name": "act", "arguments": "{}"}}]})
    user = {"role": "user", "content": obs(states[i])}
    ids = official.merge_context_tokens(messages, messages + [user], ids).token_ids
    messages.append(user)
    official_response.append(len(ids) - len(initial))


def new_loop(k, cap=0, cap_keep=-1):
    loop = ContextAgentLoop.__new__(ContextAgentLoop)
    loop.k, loop.cap, loop.cap_keep, loop.tokenizer = k, cap, cap_keep, tok
    loop.im_start = tok.convert_tokens_to_ids("<|im_start|>")
    loop.ctx_builder = create_continuous_token_builder(
        tok, hf_model_type=hf_type, chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True},
        processor=proc)
    loop.summary, loop.gen_cap, loop.spend_cap, loop.reasoning_cap, loop.stop_long = False, 1_000_000, 0, 0, None
    loop.initial_ids = initial
    loop.episode = types.SimpleNamespace(env_args={})
    loop._start_episode()
    return loop


def rebuild(k, cap=0):
    loop = new_loop(k, cap)
    data = types.SimpleNamespace(messages=messages, prompt_ids=None, image_data=None, response_mask=None,
                                 response_logprobs=None)
    loop._rebuild(data)
    return data, loop.ctx


data, _ = rebuild(-1)
print(f"k=-1: {len(data.prompt_ids)} tokens, identical to official {len(ids)}: {data.prompt_ids == ids}, "
      f"images {len(data.image_data)}, mask {len(data.response_mask)} = {len(ids) - len(initial)}")
for k in (0, 1):
    data, _ = rebuild(k)
    print(f"k={k}: {len(data.prompt_ids)} tokens, prefix kept: {data.prompt_ids[:cut] == initial[:cut]}")
    if k == 1:
        text = tok.decode(data.prompt_ids)
        print("  think blocks with content:", len(re.findall(r"<think>\n(?!\n</think>)", text)) - 0,
              "| empty think blocks:", text.count("<think>\n\n</think>"),
              "| <tool_call> rendered:", "<tool_call>" in text)
cap = len(rebuild(0)[0].prompt_ids) - 1500
data, ctx = rebuild(0, cap)
print(f"k=0 cap {cap}: {len(data.prompt_ids)} tokens, evicted rounds {ctx['evicted_rounds']}, images {len(data.image_data)}, "
      f"prefix kept: {data.prompt_ids[:cut] == initial[:cut]}")


im_start = tok.convert_tokens_to_ids("<|im_start|>")


def replay(k, cap=0, cap_keep=-1):
    """The rounds one at a time: per round the context length, the spend count and the stepped cap's cut."""
    loop = new_loop(k, cap, cap_keep)
    data = types.SimpleNamespace(messages=messages[:2], prompt_ids=list(initial), image_data=None, response_mask=[],
                                 response_logprobs=None)
    rows, before = [], 0
    for i in range(n_rounds):
        grown = official_response[i] - before  # this round's generated + observation tokens, as the base loop adds them
        before = official_response[i]
        data.response_mask = data.response_mask + [1] * grown
        spent_before_rebuild = loop._spent(data)
        data.messages = messages[:2 + 2 * (i + 1)]
        previous = data.prompt_ids
        loop._rebuild(data)
        rows.append({"context": len(data.prompt_ids), "spent": loop._spent(data), "cut": loop.cut,
                     "spent_before_rebuild": spent_before_rebuild, "previous": previous, "ids": data.prompt_ids})
    return rows


for k, cap, keep in ((-1, 0, -1), (0, 0, -1), (1, 0, -1)):
    rows = replay(k, cap, keep)
    ok = all(r["spent"] == r["spent_before_rebuild"] == official_response[i] for i, r in enumerate(rows))
    print(f"spend count, k={k}: equals the official response length at every round: {ok} "
          f"(last round: spent {rows[-1]['spent']}, context {rows[-1]['context'] - len(initial)} after the initial prompt)")

full = [r["context"] for r in replay(-1)]
cap = full[len(full) // 2]  # a cap the full context passes about halfway
for keep in (0, cap // 2):
    rows = replay(-1, cap, keep)
    spend_ok = all(r["spent"] == official_response[i] for i, r in enumerate(rows))
    cuts, checks, last_cut = 0, [], None
    for i, r in enumerate(rows):
        if r["cut"] != last_cut:  # a new cut: the uncut context was over the cap, and the cut one is within keep
            cuts += 1
            newest_only = r["cut"] == i  # nothing but the newest observation is left to drop
            checks.append(full[i] > cap and (r["context"] <= max(keep, 1) or newest_only))
            if keep == 0:
                checks.append(newest_only)
        elif i:  # no new cut: within the cap, and the previous prompt (up to its generation prompt) is a prefix
            head = len(r["previous"]) - r["previous"][::-1].index(im_start) - 1
            checks.append(r["context"] <= cap and r["ids"][:head] == r["previous"][:head])
        checks.append(r["ids"][:cut] == initial[:cut])
        last_cut = r["cut"]
    print(f"stepped cap {cap} keep {keep}: contexts {[r['context'] for r in rows]}, cuts at rounds "
          f"{sorted({r['cut'] for r in rows if r['cut'] is not None})} ({cuts} cuts), all checks hold: {all(checks)}, "
          f"spend count still official: {spend_ok}")
rows = replay(-1, cap, -1)
print(f"sliding cap {cap}: contexts {[r['context'] for r in rows]}, spend count still official: "
      f"{all(r['spent'] == official_response[i] for i, r in enumerate(rows))}")

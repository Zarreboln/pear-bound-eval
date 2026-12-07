"""Token sequence of a rebuilt episode (build_episode.py's meta.json + frames) for teacher forcing, with a label per
token, as the agent loop built it: the chat template renders the system prompt, the first user turn and the generation
prompt ("<|im_start|>assistant\n<think>\n"); each assistant turn is its generated text and <|im_end|>; each later user
turn is "\n<|im_start|>user\n...<|im_end|>\n" and the generation prompt again. Pieces are tokenized one at a time
(they meet at special tokens, so this equals tokenizing the whole); a re-encoded generated text can differ from the
sampled ids, so the check is on text: the decoded sequence without special tokens must equal the dump's input+output.

    assemble.py EP_DIR [MODEL_DIR]  ->  EP_DIR/tokens.pt
tokens.pt: input_ids [T], pixel_values, image_grid_thw, seg [T] (SEGMENTS index), round [T] (turn index of the token's
round: the first user turn and the system prompt are round 0's), action [T] (1 on the tokens of each json action block)
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

SEGMENTS = ["system", "state", "image", "reasoning", "answer", "template"]
EFFORT_HEADER_END = "clarity in the final answer.\n\n"

ep = Path(sys.argv[1])
model = sys.argv[2] if len(sys.argv) > 2 else "<bath_data>/pear_work/models/Qwen3.8-27B-PEAR-LIBERO_only"
proc = AutoProcessor.from_pretrained(model)
tok = proc.tokenizer
meta = json.load(open(ep / "meta.json"))
system = meta["system"]
assert EFFORT_HEADER_END in system, "the system prompt lost its effort header"
system = system.split(EFFORT_HEADER_END, 1)[1]  # the template writes the effort header itself

ids, seg, rnd, act = [], [], [], []
pix, grids = [], []


def add(piece_ids, label, r, action_mask=None):
    ids.extend(piece_ids); seg.extend([SEGMENTS.index(label)] * len(piece_ids)); rnd.extend([r] * len(piece_ids))
    act.extend(action_mask if action_mask is not None else [0] * len(piece_ids))


def add_text(text, label, r):
    add(tok.encode(text, add_special_tokens=False), label, r)


def add_user(turn, r):
    """state text, then [camera] and its frame per camera; image tokens labelled image"""
    state_text, rest = turn["text"].split("[agentview]", 1)
    add_text(state_text, "state", r)
    for cam, png in zip(("agentview", "wrist"), turn["images"]):
        add_text(f"[{cam}]", "state", r)
        img = Image.open(ep / png).convert("RGB")
        out = proc.image_processor(images=[img], return_tensors="pt")
        n = int(out["image_grid_thw"].prod()) // (proc.image_processor.merge_size ** 2)
        add([tok.convert_tokens_to_ids("<|vision_start|>")], "template", r)
        add([tok.convert_tokens_to_ids("<|image_pad|>")] * n, "image", r)
        add([tok.convert_tokens_to_ids("<|vision_end|>")], "template", r)
        pix.append(out["pixel_values"]); grids.append(out["image_grid_thw"])


turns = meta["turns"]
assert turns[0]["role"] == "user"
# system + generation-prompt framing from the template itself (text only), the first user turn's content inserted
head = proc.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": "\x00"}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
pre, post = head.split("\x00")
sys_part, user_open = pre.rsplit("<|im_start|>user\n", 1)
add_text(sys_part, "system", 0)
add_text("<|im_start|>user\n" + user_open, "template", 0)
add_user(turns[0], 0)
add_text(post, "template", 0)  # <|im_end|>\n<|im_start|>assistant\n<think>\n
r = 0
for i, t in enumerate(turns[1:], 1):
    if t["role"] == "assistant":
        text = t["text"]
        assert text.startswith("<think>\n"), text[:40]
        gen = text[len("<think>\n"):]
        think, sep, answer = gen.partition("</think>")
        add_text(think, "reasoning", r)
        a_ids = tok.encode(sep + answer, add_special_tokens=False)
        # the action: the tokens of the ```json block
        jstart = (sep + answer).find("```json")
        mask = [0] * len(a_ids)
        if jstart >= 0:
            pre_ids = len(tok.encode((sep + answer)[:jstart], add_special_tokens=False))
            mask = [0] * pre_ids + [1] * (len(a_ids) - pre_ids)
        add(a_ids, "answer", r, mask)
        add_text("<|im_end|>", "template", r)
    else:
        r += 1
        add_text("\n<|im_start|>user\n", "template", r)
        add_user(t, r)
        add_text("<|im_end|>\n<|im_start|>assistant\n<think>\n", "template", r)

input_ids = torch.tensor(ids)
decoded = tok.decode(input_ids, skip_special_tokens=True)
want = "system\n" + meta["system"] + "\n" + "\n".join(f"{t['role']}\n{t['text']}" for t in turns)
ok = decoded == want
if not ok:
    k = next((i for i, (a, b) in enumerate(zip(decoded, want)) if a != b), min(len(decoded), len(want)))
    print("TEXT MISMATCH at char", k, repr(decoded[k - 80:k + 80]), "\n vs", repr(want[k - 80:k + 80]))
torch.save({"input_ids": input_ids, "pixel_values": torch.cat(pix), "image_grid_thw": torch.cat(grids),
            "seg": torch.tensor(seg, dtype=torch.int8), "round": torch.tensor(rnd, dtype=torch.int16),
            "action": torch.tensor(act, dtype=torch.int8), "segments": SEGMENTS, "text_ok": ok}, ep / "tokens.pt")
counts = {s: int((torch.tensor(seg) == i).sum()) for i, s in enumerate(SEGMENTS)}
print(f"{ep.name}: {len(ids)} tokens, {r + 1} rounds, text {'OK' if ok else 'MISMATCH'}, action tokens {sum(act)}, {counts}")

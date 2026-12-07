"""Rebuild one recorded PEAR episode for teacher forcing (CPU; LIBERO's Python, Mesa rendering as tools/replay.sh).

The val dump holds the whole conversation as text (input + output, special tokens dropped) and the episode's native
actions; videos/specs/<ep>.rounds holds each model action's steps_before/executed. LiberoEnv.rollout(history, None)
replays history from the initial state and returns the frames and state of the next user turn, so every observation
the model saw is rebuilt exactly; each rebuilt state must equal the JSON of its user turn in the dump (checked).

    build_episode.py RUN_DIR TASK TRIAL OUT_DIR
OUT_DIR/meta.json: {"system": str, "turns": [{"role": "user", "text": str, "images": [png, png]} |
                                             {"role": "assistant", "text": str}], "success": bool, ...}
"""
import json
import re
import sys
from pathlib import Path

from pear.envs.libero.env import LiberoEnv

run, task, trial, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
rec = None
for line in open(run / "val_dumps" / "eval_0.jsonl"):
    x = json.loads(line)
    e = x["extra_fields"]["episode"]["env"]
    if e["task_id"] == task and e["trial_id"] == trial:
        rec = x
        break
assert rec is not None, "episode not in the dump"
ep = rec["extra_fields"]["episode"]
suite = ep["env"]["suite"]
actions = json.loads(ep["actions"]) if isinstance(ep["actions"], str) else ep["actions"]
rounds = json.load(open(run / "videos" / "specs" / f"{suite}_t{task}_r{trial}.rounds"))

text = rec["input"] + rec["output"]
assert text.startswith("system\n")
# role headers as the detokenized text shows them: "\nuser\n" before a state JSON, "\nassistant\n" before a turn
parts = re.split(r"\n(user|assistant)\n(?=\{\"arm\"|<think>)", text[len("system\n"):])
system, rest = parts[0], parts[1:]
turns = [{"role": rest[i], "text": rest[i + 1]} for i in range(0, len(rest), 2)]
users = [t for t in turns if t["role"] == "user"]
n_assist = sum(t["role"] == "assistant" for t in turns)
print(f"{suite} t{task} r{trial}: {len(users)} user turns, {n_assist} assistant turns, {len(rounds)} logged actions, "
      f"{len(actions)} native actions, success={ep['success']}")

env = LiberoEnv(suite, task, trial)
mismatch = 0
for u, turn in enumerate(users):
    steps = 0 if u == 0 else rounds[u - 1]["steps_before"] + rounds[u - 1]["executed"]
    res = env.rollout(actions[:steps], None)
    state = json.loads(turn["text"].split("\n\n", 1)[0])
    if state != res["state"]:
        mismatch += 1
        print(f"  turn {u}: state differs: dump {state} replay {res['state']}")
    names = []
    for cam, img in zip(LiberoEnv.CAMERAS, res["images"]):
        p = out / f"u{u:03d}_{cam}.png"
        img.save(p)
        names.append(p.name)
    turn["images"] = names
    turn["history_steps"] = steps
json.dump({"suite": suite, "task": task, "trial": trial, "success": ep["success"], "system": system, "turns": turns,
           "state_mismatches": mismatch}, open(out / "meta.json", "w"), indent=1)
print(f"saved {out}; state mismatches: {mismatch}/{len(users)}")

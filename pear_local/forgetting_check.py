"""Checks a forgetting run: replay fidelity, cuts, parse failures, tokens. Reads outputs only.

    python forgetting_check.py <run dir> <branches.json>
Per condition: episodes, replayed rounds whose simulator report (outcome, executed steps, arm pose) equals the recorded
one, context after the first cut, parse failures, tokens generated after the cut.
"""
import collections
import glob
import json
import sys

run, branches = sys.argv[1:3]
points = {json.dumps(p["env"], sort_keys=True): p for p in json.load(open(branches))["points"]}
rows = collections.defaultdict(list)
for path in sorted(glob.glob(f"{run}/val_dumps/eval_*.jsonl") + glob.glob(f"{run}/val_dumps/part_*.jsonl")):
    for line in open(path):
        extra = json.loads(line)["extra_fields"]
        episode, ctx, stats = extra["episode"], extra["ctx"] if "ctx" in extra else extra["episode"]["ctx"], extra["episode_stats"]
        point = points[json.dumps(episode["env"], sort_keys=True)]
        n, same, compared = ctx["replayed_rounds"], 0, 0
        for old, new in zip(point["replayed"], stats["turns"][:n]):
            compared += 1
            same += all(old[k] == new.get(k) for k in ("outcome", "executed_steps", "arm"))
        rows[ctx["survive"]].append({
            "env": episode["env"], "replayed": n, "compared": compared, "same": same, "cuts": ctx["cuts"],
            "first_generated_prompt": ctx["rebuilt"][n - 1] if len(ctx["rebuilt"]) >= n else None,
            "end": stats["end_reason"], "success": episode["success"], "generated": ctx["generated"][n:],
        })
for mode, items in sorted(rows.items()):
    compared = sum(r["compared"] for r in items)
    print(f"{mode}: {len(items)} episodes | replayed rounds equal {sum(r['same'] for r in items)}/{compared} | "
          f"prompt after the cut {[r['first_generated_prompt'] for r in items]} | "
          f"parse failures {sum(r['end'] == 'parse' for r in items)} | "
          f"generated after the cut {[sum(r['generated']) for r in items]} | success {sum(r['success'] for r in items)}")

"""Results of the window-forgetting runs: the two primary tests, the secondary comparisons, outcomes per condition.

    python forgetting_analyze.py <folder with runs/<condition>/val_dumps> <forgetting_states.json> <out.json>
Success per start state is averaged over its samples; differences are paired by start state. p from a sign-flip
permutation over states (200k random flips, fixed seed), 95% interval from a bootstrap over states (20k). The primary
tests are Holm-corrected over the two; everything else is uncorrected and exploratory. Reads outputs only.
"""
import glob
import json
import random
import sys
from collections import Counter, defaultdict

MODES = ("full", "none", "recent", "reasoning", "oldest-reasoning", "actions", "observations", "history")
PRIMARY = (("none", "full"), ("reasoning", "none"))
SECONDARY = ([(m, "none") for m in MODES if m not in ("none", "full", "reasoning")]
             + [(m, "full") for m in MODES if m not in ("full", "none")]
             + [("history", "reasoning"), ("reasoning", "oldest-reasoning")])
folder, states_file, out = sys.argv[1:4]
key = lambda env: (env["suite"], env["task_id"], env["trial_id"])
visibility = {key(s["env"]): s["visibility"] for s in json.load(open(states_file))["states"]}

episodes = defaultdict(list)  # mode -> records
for mode in MODES:
    for path in sorted(glob.glob(f"{folder}/runs/{mode}/val_dumps/eval_*.jsonl")):
        for line in open(path):
            d = json.loads(line)
            e, stats = d["extra_fields"]["episode"], d["extra_fields"]["episode_stats"]
            c = e["ctx"]
            r = c["replayed_rounds"]
            spent_at_cut = c["spent_rounds"][r - 1] if r else 0
            episodes[mode].append({
                "state": key(e["env"]), "success": bool(e["success"]), "end": stats["end_reason"],
                "steps": e["executed_steps"], "rounds_after": len(c["generated"]) - r,
                "generated_after": c["spent"] - spent_at_cut, "kept": (c["cuts"] or [{}])[0].get("context"),
                "uid": d["uid"]})

rate = {m: defaultdict(list) for m in MODES}
for m in MODES:
    for x in episodes[m]:
        rate[m][x["state"]].append(x["success"])
states = sorted(set.intersection(*(set(rate[m]) for m in MODES)))
mean = lambda v: sum(v) / len(v)
per_state = {m: {s: mean(rate[m][s]) for s in states} for m in MODES}


def compare(a, b, subset=None):
    ss = [s for s in states if subset is None or visibility[s] == subset]
    d = [per_state[a][s] - per_state[b][s] for s in ss]
    t = mean(d)
    rng = random.Random(0)
    hits = sum(abs(mean([x if rng.random() < 0.5 else -x for x in d])) >= abs(t) - 1e-12 for _ in range(200000))
    boot = sorted(mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(20000))
    return {"a": a, "b": b, "states": len(ss), "diff": t, "p": (hits + 1) / 200001,
            "ci": [boot[499], boot[19499]], "a_rate": mean([per_state[a][s] for s in ss]),
            "b_rate": mean([per_state[b][s] for s in ss]),
            "a_better": sum(x > 0 for x in d), "b_better": sum(x < 0 for x in d)}


primary = [compare(a, b) for a, b in PRIMARY]
order = sorted(range(2), key=lambda i: primary[i]["p"])
running = 0
for rank, i in enumerate(order):
    running = max(running, min(1, primary[i]["p"] * (2 - rank)))
    primary[i]["p_holm"] = running
secondary = [compare(a, b) for a, b in SECONDARY]
moderator = [compare(m, ref, v) for v in ("visible", "occluded") for m, ref in
             [("none", "full"), ("recent", "full"), ("reasoning", "none"), ("observations", "full")]]
outcomes = {}
for m in MODES:
    xs = episodes[m]
    ok = [x for x in xs if x["end"] != "parse"]
    outcomes[m] = {
        "episodes": len(xs), "samples": len(xs) // max(1, len(states)), "success": sum(x["success"] for x in xs),
        "rate": mean([per_state[m][s] for s in states]), "ends": dict(Counter(x["end"] for x in xs)),
        "rate_without_parse_failures": mean([x["success"] for x in ok]) if ok else None,
        "generated_after_mean": mean([x["generated_after"] for x in xs]),
        "rounds_after_mean": mean([x["rounds_after"] for x in xs]),
        "kept_mean": mean([x["kept"] for x in xs if x["kept"] is not None] or [0])}
result = {"states": len(states), "visibility": dict(Counter(visibility[s] for s in states)), "primary": primary,
          "secondary": secondary, "moderator": moderator, "outcomes": outcomes,
          "per_state": {m: {"/".join(map(str, s)): per_state[m][s] for s in states} for m in MODES}}
json.dump(result, open(out, "w"), indent=1)

pct = lambda x: f"{100 * x:+.1f}"
print(f"{len(states)} states, visibility {result['visibility']}")
for m, o in outcomes.items():
    print(f"{m:17s} {o['episodes']:4d} ep  rate {100 * o['rate']:5.1f}%  ends {o['ends']}  "
          f"gen after {o['generated_after_mean']:7.0f}  rounds after {o['rounds_after_mean']:5.1f}  kept {o['kept_mean']:6.0f}")
for name, rows in (("primary", primary), ("secondary", secondary), ("moderator", moderator)):
    print(f"-- {name}")
    for r in rows:
        print(f"{r['a']:>16s} - {r['b']:<16s} n={r['states']:2d} {pct(r['diff'])} pts [{pct(r['ci'][0])}, "
              f"{pct(r['ci'][1])}] p={r['p']:.4f}" + (f" holm={r['p_holm']:.4f}" if "p_holm" in r else "")
              + f"  better {r['a_better']}/{r['b_better']}")

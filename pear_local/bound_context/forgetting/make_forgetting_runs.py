"""Episode files of the forgetting runs, from branches.json (make_branch_points.py).

    python make_forgetting_runs.py <dir with branches.json>
Writes there episodes.json (every primary start state) and, for the smoke job, smoke_branches.json and
smoke_episodes.json: two start states per condition, all different, tasks taken in turn, the condition in the entry.
"""
import json
import sys

MODES = ("full", "none", "recent", "reasoning", "oldest-reasoning", "actions", "observations", "history")
PER_MODE = 2
folder = sys.argv[1]
data = json.load(open(f"{folder}/branches.json"))


def episodes(points):
    return {"env_class": "engaging.dev.env.LiberoDevEnv", "data_source": "suite",
            "env": [{k: [v] for k, v in p["env"].items()} for p in points]}


by_task = {}
for p in data["points"]:
    by_task.setdefault((p["env"]["suite"], p["env"]["task_id"]), []).append(p)
queues = [sorted(v, key=lambda p: p["env"]["trial_id"]) for _, v in sorted(by_task.items())]
turn = []
while len(turn) < len(MODES) * PER_MODE:
    turn += [q.pop(0) for q in queues if q]
smoke = [{**p, "survive": MODES[(i + i // len(MODES)) % len(MODES)]} for i, p in enumerate(turn[: len(MODES) * PER_MODE])]
json.dump(episodes(data["points"]), open(f"{folder}/episodes.json", "w"), indent=1)
json.dump({**data, "points": smoke}, open(f"{folder}/smoke_branches.json", "w"))
json.dump(episodes(smoke), open(f"{folder}/smoke_episodes.json", "w"), indent=1)
for p in smoke:
    print(p["survive"], p["env"], len(p["rounds"]), "rounds replayed")

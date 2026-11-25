"""Branch points for the forgetting ablation: the recorded rounds before the context first outgrows the cap.

    python make_branch_points.py <out dir> <dump> [<dump> ...]
Each dump is an eval_*.jsonl of a full-context development run (trial >= 1000 only). A start state's branch point is
the first recorded run of it (in argument order) whose full context passes CAP tokens; its rounds up to there are the
prefix every condition replays. Writes into <out dir>:
    branches.json   per start state: env, the replayed round texts (reasoning and answer, as generated), the recorded
                    prompt length at the cut and the run it came from, for context_loop.py (CTX_REPLAY)
    states.json     the fixed list for the repository: env, task visibility label, cut round (no texts)
The rule for the tasks is fixed here: a task enters the primary set if recorded full-context runs of it that pass the
cap succeed at least MIN_SUCCESS of the time (and there are at least MIN_POINTS of them). It reads outcomes of the
full context only, so it cannot favour a condition; it favours none because the full context is run afresh.
"""
import collections
import glob
import json
import os
import re
import sys

CAP, MIN_SUCCESS, MIN_POINTS = 32_000, 0.3, 2
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
SPLIT = re.compile(r"\nuser\n(.*?)\n\n" + re.escape(REMINDER) + r"\[agentview\]\[wrist\]\nassistant\n<think>\n", re.S)
# how a task's progress shows in the newest images, by its bddl goal (blind to the ablation, not to
# the full-context records; see experiments/window_forgetting.md):
#   hidden     the goal has an In(...) together with a Close(...): the object ends behind the door or drawer
#   occluded   otherwise, an In(...) an open container, or a Turnon(...) (a small knob is the only cue)
#   visible    otherwise (On, Open)
# A correct solution never has to remember what is behind a closed door: the episode ends as soon as the whole goal
# holds. Hidden is the nearest there is.
_OCCLUDED = {("libero_10", t) for t in (0, 1, 2, 5, 7, 8)} | {("libero_goal", t) for t in (3, 7)}
_HIDDEN = {("libero_10", 3), ("libero_10", 9)}
VISIBILITY = {(suite, t): "hidden" if (suite, t) in _HIDDEN else "occluded" if (suite, t) in _OCCLUDED else "visible"
              for suite in ("libero_10", "libero_goal") for t in range(10)}


def branch(record):
    """The recorded rounds up to the cap, or None: (env, texts, prompt length there, whether the episode succeeded,
    what the simulator reported after each of those rounds)."""
    extra = record["extra_fields"]
    stats, episode = extra["episode_stats"], extra["episode"]
    texts = [part for i, part in enumerate(SPLIT.split(record["output"])) if i % 2 == 0]
    turns = stats["turns"]
    if len(texts) != len(turns):
        raise ValueError(f"{len(texts)} rounds in the text, {len(turns)} in the record: {episode['env']}")
    for i, turn in enumerate(turns[:-1]):  # the last round has no observation after it
        context = stats["prompt_tokens"] + turn["response_tokens_after"] + turn["observation_tokens"]
        if context > CAP:
            replayed = [{k: t.get(k) for k in ("outcome", "executed_steps", "arm")} for t in turns[: i + 1]]
            return episode["env"], texts[: i + 1], context, bool(episode["success"]), replayed
    return None


def main():
    out_dir, dumps = sys.argv[1], sys.argv[2:]
    points, tasks = {}, collections.defaultdict(list)
    for path in dumps:
        run = os.path.basename(os.path.dirname(os.path.dirname(path)))
        for line in open(path):
            record = json.loads(line)
            env = record["extra_fields"]["episode"]["env"]
            if int(env["trial_id"]) < 1000:
                raise ValueError(f"not a development episode: {env}")
            found = branch(record)
            if found is None:
                continue
            env, texts, context, success, replayed = found
            key = json.dumps(env, sort_keys=True)
            tasks[env["suite"], env["task_id"]].append(success)
            if key not in points:  # the first recorded run of this state that passes the cap
                points[key] = {"env": env, "rounds": texts, "prompt_at_cut": context, "run": run, "replayed": replayed}
    primary = {t for t, s in tasks.items() if len(s) >= MIN_POINTS and sum(s) / len(s) >= MIN_SUCCESS}
    chosen = {k: p for k, p in points.items() if (p["env"]["suite"], p["env"]["task_id"]) in primary}
    states = [{"env": p["env"], "run": p["run"], "cut_round": len(p["rounds"]),
               "prompt_at_cut": p["prompt_at_cut"],
               "visibility": VISIBILITY[p["env"]["suite"], p["env"]["task_id"]]} for p in points.values()]
    json.dump({"cap": CAP, "points": list(points.values())}, open(f"{out_dir}/branches_all.json", "w"))
    json.dump({"cap": CAP, "points": list(chosen.values())}, open(f"{out_dir}/branches.json", "w"))
    json.dump({"cap": CAP, "primary_tasks": sorted(primary), "states": states}, open(f"{out_dir}/states.json", "w"),
              indent=1)
    print(f"{len(points)} branch points, {len(chosen)} in the primary set from tasks {sorted(primary)}")
    for task in sorted(tasks):
        n = len(tasks[task])
        print(f"  {task}: {n} passed the cap, recorded success {sum(tasks[task]) / n:.2f}, "
              f"branch points {sum(1 for k, p in points.items() if (p['env']['suite'], p['env']['task_id']) == task)}"
              + (" *" if task in primary else ""))


if __name__ == "__main__":
    main()

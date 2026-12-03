"""Success of the spatial oracle against the baseline on the same episodes: per task and pooled, with the exact
two-sided sign test over the pairs (the test fixed before the runs, see experiments/spatial_oracle.md).

    python3 studies/spatial_oracle/sign_test.py --oracle <run dir> [...] --baseline <run dir> [...]   (Python >= 3.8)

Reads only each episode's success from PEAR's val dumps (<run>/val_dumps/*.jsonl or <run>/eval_*.jsonl.gz), so it
works on the output of unmodified PEAR. Episodes are paired by (suite, task, trial). Every oracle episode needs exactly
one baseline episode; baseline episodes without an oracle pair are ignored.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from math import comb


def episodes(run: str) -> dict[tuple[str, int, int], bool]:
    files = sorted(glob.glob(os.path.join(run, "val_dumps", "*.jsonl"))) + sorted(glob.glob(os.path.join(run, "eval_*.jsonl.gz")))
    if not files:
        raise SystemExit(f"{run}: no val dumps")
    out = {}
    for f in files:
        for line in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            episode = json.loads(line)["extra_fields"]["episode"]
            env = episode["env"]
            key = (env["suite"], int(env["task_id"]), int(env["trial_id"]))
            if key in out:
                raise SystemExit(f"{run}: episode {key} appears twice")
            out[key] = bool(episode["success"])
    return out


def merged(runs: list[str]) -> dict[tuple[str, int, int], list[bool]]:
    out: dict[tuple[str, int, int], list[bool]] = {}
    for run in runs:
        for key, success in episodes(run).items():
            out.setdefault(key, []).append(success)
    return out


def sign_test(gained: int, lost: int) -> float:
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n) if n else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", nargs="+", required=True)
    parser.add_argument("--baseline", nargs="+", required=True)
    args = parser.parse_args()
    oracle, baseline = merged(args.oracle), merged(args.baseline)
    for key, values in oracle.items():
        if len(values) != 1:
            raise SystemExit(f"oracle episode {key} appears in {len(values)} runs")
        if len(baseline.get(key, [])) != 1:
            raise SystemExit(f"oracle episode {key} has {len(baseline.get(key, []))} baseline episodes, needs 1")
    pairs = {key: (oracle[key][0], baseline[key][0]) for key in oracle}

    def row(name: str, keys: list) -> str:
        o = sum(pairs[k][0] for k in keys)
        b = sum(pairs[k][1] for k in keys)
        gained = sum(pairs[k][0] and not pairs[k][1] for k in keys)
        lost = sum(pairs[k][1] and not pairs[k][0] for k in keys)
        return f"| {name} | {b} / {len(keys)} | {o} / {len(keys)} | {gained} / {lost} | {sign_test(gained, lost):.2g} |"

    print("| episodes | baseline | spatial oracle | gained / lost | sign test p |")
    print("|---|---|---|---|---|")
    print(row("all (primary)", sorted(pairs)))
    for suite, task in sorted({(s, t) for s, t, _ in pairs}):
        print(row(f"{suite} task {task}", sorted(k for k in pairs if k[:2] == (suite, task))))


if __name__ == "__main__":
    main()

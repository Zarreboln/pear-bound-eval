"""Splits a mixed run (episodes with their own "ctx" settings, context_loop.py) into one run directory per setting,
which analyze_run.py and score_eval.py then take as any run.

    python3 split_run.py <run dir>
Writes <run>/split/<label>/val_dumps/eval_0.jsonl (the setting's records, the "ctx" key taken out of their env args,
as a single-setting run has them) and links <run>/train.log there; label = the settings, e.g. k1_summary1. Prints the
episodes per setting.
"""
import collections
import json
import os
import sys


def label(cfg):
    return "_".join(f"{k}{int(v) if isinstance(v, bool) else v}" for k, v in sorted(cfg.items())) or "default"


def main(run):
    groups = collections.defaultdict(list)
    for line in open(os.path.join(run, "val_dumps", "eval_0.jsonl")):
        if not line.strip():
            continue
        r = json.loads(line)
        env = r["extra_fields"]["episode"]["env"]
        cfg = env.pop("ctx", None) or {}
        groups[label(cfg)].append(r)
    for name, rows in sorted(groups.items()):
        d = os.path.join(run, "split", name)
        os.makedirs(os.path.join(d, "val_dumps"), exist_ok=True)
        with open(os.path.join(d, "val_dumps", "eval_0.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        log = os.path.join(d, "train.log")
        if not os.path.lexists(log) and os.path.exists(os.path.join(run, "train.log")):
            os.symlink(os.path.abspath(os.path.join(run, "train.log")), log)
        print(f"{name}: {len(rows)} episodes -> {d}")


if __name__ == "__main__":
    main(sys.argv[1])

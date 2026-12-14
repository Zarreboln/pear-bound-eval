"""Table of scored rules, as in the README: per rule, KV kept and the paired score.

    summarize.py SCORE_DIR [--out summary.json]

SCORE_DIR holds one eval_rule.py output per rule (<rule>.json, or <rule>__<gpu>.json), including identity_bf16, the
full bf16 cache run through the same scorer on the same GPU. The score of a rule on an episode is its act_dlogp_round
minus identity_bf16's on that episode, so the scorer's own rounding against the reference pass cancels; the table gives
the mean over the episodes both have scored. KV kept is the mean of mean_frac.
"""
import argparse
import json
from pathlib import Path

ORDER = ["fp8_full", "kvwin1", "kvwin2", "kvwin3", "streamingllm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    runs = {}
    for f in sorted(Path(a.score_dir).glob("*.json")):
        for name, eps in json.load(open(f)).items():
            ok = {e: r for e, r in eps.items() if "error" not in r}
            runs.setdefault(name, {}).update(ok)
    ident = runs.pop("identity_bf16", None)
    if not ident:
        raise SystemExit("no identity_bf16 output in %s: score it too (./run.sh score does)" % a.score_dir)
    names = [n for n in ORDER if n in runs] + sorted(n for n in runs if n not in ORDER)
    out = {}
    print("| rule | episodes | KV kept | score |\n|---|---|---|---|")
    for n in names:
        eps = sorted(e for e in runs[n] if e in ident)
        if not eps:
            continue
        score = sum(runs[n][e]["act_dlogp_round"] - ident[e]["act_dlogp_round"] for e in eps) / len(eps)
        kv = sum(runs[n][e]["mean_frac"] for e in eps) / len(eps)
        out[n] = {"act_dlogp_round": round(score, 4), "mean_frac": round(kv, 4), "episodes": len(eps)}
        print(f"| {n} | {len(eps)} | {kv:.0%} | {score:+.4f} |")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

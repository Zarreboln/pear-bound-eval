"""Check a KV rule before submitting it: the static check, then the rule run on the real token structure of the search
episodes (every full-attention layer, KV head and round, exactly as the scorer calls it), and its exact KV cost.

    python3 tools/kv_check.py RULE.py [RULE.py ...] [--eps t0_r8 t6_r1 ...]
Per rule and episode: mean_frac and peak_frac (bytes kept per decoded token, averaged / at the worst round, as a fraction
of a full fp8 cache: the scorer's numbers) and the share of keys per code (drop / int2 / int4 / fp8). It cannot tell you
the action log-probability change: that needs the 27B model on a GPU, which only the scorer runs.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_rule as E                      # noqa: E402  (the scorer's own functions)
from rule_guard import check_source        # noqa: E402

EPS_DIR = HERE.parent / "data" / "episodes"


def cost_of(mod, ep):
    nR = len(ep["ends"])
    counts = torch.zeros(E.N_FULL, nR, E.KV_HEADS, 5, dtype=torch.long)
    R = getattr(mod, "TEXT_WINDOW", None)
    if R is not None:                      # as eval_rule.text_window: every kept token at fp8
        for r in range(nR):
            kept = ep["ends"][r] if r <= R else ep["prefix_end"] + ep["ends"][r] - ep["starts"][r - int(R)]
            counts[:, r, :, 3] = kept
    else:
        for r in range(nR):
            for layer in range(E.N_FULL):
                for h in range(E.KV_HEADS):
                    c = E.codes_for(mod.assign, layer, h, r, ep)
                    counts[layer, r, h] = torch.stack([(c == x).sum() for x in (0, 2, 4, 8, 16)])
    return E.kv_cost(counts, ep), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rules", nargs="+")
    ap.add_argument("--eps", nargs="*", default=None)
    a = ap.parse_args()
    eps = a.eps or sorted(p.name[:-len(".meta.pt")] for p in EPS_DIR.glob("*.meta.pt"))
    data = {}
    for e in eps:
        d = torch.load(EPS_DIR / f"{e}.meta.pt")
        data[e] = E.prepare(d, d["prefix_end"])
    for rule in a.rules:
        print(f"== {rule}")
        why = check_source(Path(rule).read_text())
        if why:
            print(f"   REJECTED by the static check: {why}"); continue
        try:
            mod = E.load_rule(rule)
        except Exception as err:
            print(f"   does not load: {type(err).__name__}: {err}"); continue
        fr, pk = [], []
        for e in eps:
            t0 = time.time()
            try:
                cost, counts = cost_of(mod, data[e])
            except Exception as err:
                print(f"   {e}: INVALID: {type(err).__name__}: {err}"); break
            share = counts.sum((0, 1, 2)).float(); share = share / share.sum()
            fr.append(cost["mean_frac"]); pk.append(cost["peak_frac"])
            print(f"   {e}: mean_frac {cost['mean_frac']:.3f} peak_frac {cost['peak_frac']:.3f} | keys drop {share[0]:.2f} "
                  f"int2 {share[1]:.2f} int4 {share[2]:.2f} fp8 {share[3]:.2f} | {time.time() - t0:.1f}s")
        else:
            print(f"   MEAN over {len(eps)} episodes: mean_frac {sum(fr) / len(fr):.3f} peak_frac {sum(pk) / len(pk):.3f}")


if __name__ == "__main__":
    main()

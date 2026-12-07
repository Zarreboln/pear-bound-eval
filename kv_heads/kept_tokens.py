"""Per rule: how many tokens the action queries can read (K not dropped), averaged over KV heads, per round of an
episode. kept_tokens.py EP.meta.pt RULE.py ..."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_rule as E
d = torch.load(sys.argv[1]); ep = E.prepare(d, d["prefix_end"]); R = len(ep["ends"])
for rule in sys.argv[2:]:
    mod = E.load_rule(rule); W = getattr(mod, "TEXT_WINDOW", None); out = []
    for r in range(R):
        e0 = ep["ends"][r]
        if W is not None:
            n = e0 if r <= W else ep["prefix_end"] + (e0 - ep["starts"][max(0, r - int(W))])
        else:
            n = sum(int((E.codes_for(mod.assign, l, h, r, ep, mod=mod)[0] > 0).sum())
                    for l in range(E.N_FULL) for h in range(E.KV_HEADS)) / (E.N_FULL * E.KV_HEADS)
        out.append((int(e0), n))
    m = sum(n for _, n in out) / R; c = sum(e for e, _ in out) / R
    print(f"{Path(rule).stem:14s} mean context {c:8.0f}  readable {m:8.0f} ({m / c:.0%})  last round {out[-1][1]:.0f} of {out[-1][0]}", flush=True)

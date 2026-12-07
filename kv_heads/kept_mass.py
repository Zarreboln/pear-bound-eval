"""share of the action tokens' attention (full context, per round) that lands on keys each rule keeps
    kept_mass.py ATTN.pt META.pt OUT.json RULE.py ...   (run in the sandbox image: needs eval_rule)"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, "/tmp")
import eval_rule as E
A = torch.load(sys.argv[1])["attn"].float()           # [16 layers, R, T]
d = torch.load(sys.argv[2]); ep = E.prepare(d, d["prefix_end"])
R = len(ep["ends"]); out = {}
for rule in sys.argv[4:]:
    mod = E.load_rule(rule); name = Path(rule).stem
    per_round = []
    for r in range(R):
        e0 = ep["ends"][r]; tot = 0.0
        for layer in range(E.N_FULL):
            a = A[layer, r, :e0]
            for h in range(E.KV_HEADS):
                kc, vc = E.codes_for(mod.assign, layer, h, r, ep, mod=mod)
                tot += float(a[kc != 0].sum()) / (E.N_FULL * E.KV_HEADS)
        per_round.append(tot / max(1e-9, float(A[:, r, :e0].sum(1).mean())))
    out[name] = per_round
    print(name, "mean kept attention %.3f" % (sum(per_round) / R), "last 5 rounds %.3f" % (sum(per_round[-5:]) / 5))
json.dump(out, open(sys.argv[3], "w"))

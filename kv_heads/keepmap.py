"""Per round, how a rule keeps each token of an episode, averaged over the 16 x 4 KV heads (for the evolution video).

    keepmap.py EP.meta.pt OUT.pt RULE.py [RULE.py ...]
OUT.pt: {"seg": [T], "round": [T], "ends": [R], "starts": [R], "prefix_end": int,
         "rules": {name: {"level": [R, T] float16}}}
level of a token at round r: mean over KV heads of 1.0 fp8 (or bf16), 0.6 int4, 0.35 int2, 0 dropped; -1 = not yet
in the context (after ends[r]). For TEXT_WINDOW rules: 1.0 for the kept rounds, 0 for the cut ones.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_rule as E  # noqa: E402

LEVEL = {0: 0.0, 2: 0.35, 4: 0.6, 8: 1.0, 16: 1.0}


def main():
    d = torch.load(sys.argv[1])
    ep = E.prepare(d, d["prefix_end"])
    T, R = len(ep["seg"]), len(ep["ends"])
    out = {"seg": ep["seg"].to(torch.int8), "round": ep["round"].to(torch.int16), "ends": ep["ends"],
           "starts": ep["starts"], "prefix_end": ep["prefix_end"], "rules": {}}
    lut = torch.zeros(17)
    for c, v in LEVEL.items():
        lut[c] = v
    for rule in sys.argv[3:]:
        name = Path(rule).stem
        mod = E.load_rule(rule)
        lev = torch.full((R, T), -1.0); levk = lev.clone(); levv = lev.clone()
        W = getattr(mod, "TEXT_WINDOW", None)
        for r in range(R):
            e0 = ep["ends"][r]
            if W is not None:
                row = torch.zeros(e0)
                row[: ep["prefix_end"]] = 1
                row[ep["starts"][max(0, r - int(W))]: e0] = 1
                if r <= W:
                    row[:] = 1
            else:
                acc = torch.zeros(e0); acck = torch.zeros(e0); accv = torch.zeros(e0)
                for layer in range(E.N_FULL):
                    for h in range(E.KV_HEADS):
                        kc, vc = E.codes_for(mod.assign, layer, h, r, ep, mod=mod)
                        acc += (lut[kc] + lut[vc]) / 2; acck += lut[kc]; accv += lut[vc]
                row = acc / (E.N_FULL * E.KV_HEADS)
                levk[r, :e0] = acck / (E.N_FULL * E.KV_HEADS); levv[r, :e0] = accv / (E.N_FULL * E.KV_HEADS)
            lev[r, :e0] = row
            if W is not None:
                levk[r, :e0] = row; levv[r, :e0] = row
        out["rules"][name] = {"level": lev.half(), "level_k": levk.half(), "level_v": levv.half()}
        print(name, "done", flush=True)
    torch.save(out, sys.argv[2])


if __name__ == "__main__":
    main()

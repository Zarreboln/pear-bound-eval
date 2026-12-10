"""Checks of the engine on a rebuilt episode (build_episode.py + assemble.py: EP_DIR/tokens.pt), before any closed loop.

    python -m kvloop.selftest hf MODEL EP_DIR [--rounds 3]
        bf16 keys, no rule: the engine's next-token log-probs at every generated position of the first rounds vs HF's
        own forward (sdpa) on the same tokens; then the decode path (one token per forward) vs the chunk path.
    python -m kvloop.selftest tf MODEL EP_DIR RULE [RULE ...] [--fp8] [--rounds N]
        teacher forcing as eval_rule.py: per rule, act_dlogp_round = mean over rounds of the summed log-prob change of
        the executed action tokens vs bf16 keys (identity), and the kept KV at the end. --fp8: MODEL is the block-FP8
        checkpoint, run with the offline scorer's FP8 linear (to compare with its numbers).
Writes one JSON line per check to stdout.
"""
import argparse
import json
import os
import time

import torch

from kvloop.engine import Engine, Session

DEV = os.environ.get("KVLOOP_DEVICE", "cuda:0")          # cpu: CPU tests on a tiny model
DT = torch.float32 if DEV == "cpu" else torch.bfloat16


def rounds_of(d):
    """per round (s0, g0, e0): its first token, its first generated token, its end"""
    seg, rnd = d["seg"].long(), d["round"].long()
    out = []
    for r in range(int(rnd.max()) + 1):
        idx = torch.nonzero(rnd == r).flatten()
        s0, e0 = int(idx[0]), int(idx[-1]) + 1
        g = torch.nonzero(((seg == 3) | (seg == 4)) & (rnd == r)).flatten()
        out.append((s0, int(g[0]) if len(g) else e0, e0))
    return out


def teacher_force(e, d, n_rounds=None, chunk=256, all_logits=False, decode_first=0):
    """feed the episode as the loop would have; returns per action token (log-prob, round), the session, and, with
    all_logits, the log-prob of every generated token (position -> value)"""
    ids = d["input_ids"].tolist()
    act = d["action"].long().tolist()
    grid, pix = d["image_grid_thw"], d["pixel_values"]
    s = Session("tf")
    img = row = 0
    lps, rds, every = [], [], {}
    R = rounds_of(d)[:n_rounds] if n_rounds else rounds_of(d)
    for r, (s0, g0, e0) in enumerate(R):
        piece = ids[s0:g0] if r == 0 else [ids[s0 - 1]] + ids[s0:g0]
        if r > 0:
            s.pending_tok = ids[s0 - 1]
        nimg = piece.count(e.V_START)
        gr = grid[img:img + nimg]
        nrow = int(gr.prod(-1).sum()) if nimg else 0
        px = pix[row:row + nrow]
        img += nimg
        row += nrow
        lg0 = e.feed_prompt(s, piece, None, pixels=(px, gr) if nimg else None)
        gen = ids[g0:e0 - 1]
        if all_logits and len(gen):
            every[g0 - 1] = float(lg0[0].log_softmax(-1)[gen[0]])
        c0 = 0
        if r == 0 and decode_first:                     # the decode path, one token per forward
            last = None
            for i in range(min(decode_first, len(gen) - 1)):
                lg = e.decode_step([s], [gen[i]])
                e.after_sample(s, gen[i + 1])
                if all_logits:
                    every[g0 + i] = float(lg[0].log_softmax(-1)[gen[i + 1]])
                c0 = i + 1
        while c0 < len(gen):
            c = gen[c0:c0 + chunk]
            base = g0 + c0
            qs = [q for q in range(base, base + len(c)) if q + 1 < len(act) and act[q + 1] == 1]
            rel = [q - base for q in qs]
            want = list(range(len(c))) if all_logits else rel
            lg = e.feed_generated(s, c, logits_rel=want, score_rel=rel)
            if lg is not None:
                lp = lg.log_softmax(-1)
                for k, q in enumerate(range(base, base + len(c)) if all_logits else qs):
                    if q + 1 >= len(ids):
                        continue
                    v = float(lp[k, ids[q + 1]])
                    if all_logits and q + 1 < e0 - 1:
                        every[q] = v
                    if act[q + 1] == 1 and q + 1 < e0 - 1:
                        lps.append(v)
                        rds.append(r)
            c0 += len(c)
    return lps, rds, s, every


def act_dlogp_round(lp, ref, rounds):
    dl = torch.tensor(lp) - torch.tensor(ref)
    rr = torch.tensor(rounds)
    per = torch.stack([dl[rr == x].sum() for x in rr.unique()])
    return float(per.mean()), per


def check_hf(a):
    e = Engine(a.model, mode="bf16", device_map=DEV, dtype=DT)
    d = torch.load(f"{a.ep}/tokens.pt")
    R = rounds_of(d)[:a.rounds]
    T = R[-1][2] - 1
    t0 = time.time()
    _, _, s, mine = teacher_force(e, d, a.rounds, all_logits=True)
    t_eng = time.time() - t0
    ids = d["input_ids"][:T]
    nimg = int((ids == e.V_START).sum())
    gr = d["image_grid_thw"][:nimg]
    px = d["pixel_values"][:int(gr.prod(-1).sum())]
    e.lm.config._attn_implementation = "sdpa"
    with torch.no_grad():
        h = e.core(input_ids=ids[None].to(e.dev0), pixel_values=px.to(e.dev0, e.dtype),
                   image_grid_thw=gr.to(e.dev0), mm_token_type_ids=(ids == e.IMG).int()[None].to(e.dev0))[0][0]
        pos = torch.tensor(sorted(mine))
        lg = e.model.lm_head(h[pos.to(h.device)]).float()          # h is after the final norm
    e.lm.config._attn_implementation = "rulekv"
    ref = lg.log_softmax(-1)[torch.arange(len(pos)), d["input_ids"][pos + 1].to(lg.device)].cpu()
    got = torch.tensor([mine[int(p)] for p in pos])
    diff = (got - ref).abs()
    print(json.dumps({"check": "engine_vs_hf", "rounds": a.rounds, "tokens": T, "positions": len(pos),
                      "max_abs_dlogp": round(float(diff.max()), 4), "mean_abs_dlogp": round(float(diff.mean()), 5),
                      "engine_sec": round(t_eng, 1)}), flush=True)
    # decode path vs chunk path, bf16 keys
    _, _, _, dec = teacher_force(e, d, 1, all_logits=True, decode_first=a.decode)
    _, _, _, chk = teacher_force(e, d, 1, all_logits=True)
    common = sorted(set(dec) & set(chk))[:a.decode]
    dd = torch.tensor([abs(dec[p] - chk[p]) for p in common])
    print(json.dumps({"check": "decode_vs_chunk", "positions": len(common),
                      "max_abs_dlogp": round(float(dd.max()), 4), "mean_abs_dlogp": round(float(dd.mean()), 5),
                      "timing": e.timing}), flush=True)


def check_tf(a):
    d = torch.load(f"{a.ep}/tokens.pt")
    e = Engine(a.model, mode="bf16", fp8_weights=a.fp8, device_map=DEV, dtype=DT)
    t0 = time.time()
    ref, rounds, _, _ = teacher_force(e, d, a.rounds)
    print(json.dumps({"check": "tf_identity", "action_tokens": len(ref), "sec": round(time.time() - t0, 1)}), flush=True)
    for rule in a.rules:
        e.mode = "fp8" if rule == "fp8" else "rule"
        e.default_code = 8
        e.rule = None
        if rule != "fp8":
            from kvloop.engine import load_rule
            e.rule = load_rule(rule)
        t0 = time.time()
        lp, rr, s, _ = teacher_force(e, d, a.rounds)
        assert rr == rounds
        score, per = act_dlogp_round(lp, ref, rounds)
        print(json.dumps({"check": "tf_rule", "rule": rule, "act_dlogp_round": round(score, 4),
                          "kv_kept_end": round(e.kept_bytes(s), 4), "sec": round(time.time() - t0, 1),
                          "per_round": [round(float(x), 3) for x in per]}), flush=True)
        e.mode, e.default_code = "bf16", 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["hf", "tf"])
    ap.add_argument("model")
    ap.add_argument("ep")
    ap.add_argument("rules", nargs="*")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--decode", type=int, default=600)
    ap.add_argument("--fp8", action="store_true")
    a = ap.parse_args()
    if a.what == "hf":
        a.rounds = a.rounds or 3
        check_hf(a)
    else:
        check_tf(a)


if __name__ == "__main__":
    main()

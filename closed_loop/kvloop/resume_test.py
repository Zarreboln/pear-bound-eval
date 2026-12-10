"""GPU test: a round cut by a time limit resumes as well as an uninterrupted run continues (partial-round checkpoints).

Two uninterrupted greedy runs of the same request are not token-identical on the GPU (floating-point order), so the
test compares a resumed run against that noise floor instead of asking for equal tokens:
  A, A2  two fresh, uninterrupted runs of one request (--max tokens; </think> and EOS masked so the round stays in
         its reasoning part, where checkpoints are taken). Noise floor: the first token where A2 leaves A, and the
         largest |log p A2 - log p A| over the tokens before it.
  C@c    for each cut c (a multiple of the refresh interval): a fresh session given A's first c tokens as the round's
         checkpoint; it replays them and decodes on. Reported: how many tokens after c it follows A, and the largest
         |log p C - log p A| over those tokens.
The request's prompt holds earlier rounds, so every session is also built by history replay.

    python -m kvloop.resume_test MODEL EP_DIR [--mode rule --rule RULE] [--rounds 2] [--cuts 256,512,1024] [--max 1100]
"""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

import torch
from PIL import Image


def follow(x, lx, y, ly, start=0):
    """tokens of y equal to x from start on, and the largest log-prob gap over them"""
    n = start
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    gap = max((abs(lx[i] - ly[i]) for i in range(start, n)), default=0.0)
    return n - start, round(gap, 5)


async def main_async(a):
    from kvloop.server_test import stub_verl
    stub_verl()
    log = tempfile.mkdtemp(prefix="rulekv_resume_")
    os.environ.update(RULEKV_MODEL=a.model, RULEKV_MODE=a.mode, RULEKV_RULE=a.rule or "", RULEKV_LOG_DIR=log)
    from kvloop import server as srv
    from kvloop.selftest import rounds_of
    server = srv.RuleKVServer(0)
    e = server.engine
    d = torch.load(f"{a.ep}/tokens.pt")
    ids = d["input_ids"].tolist()
    R = rounds_of(d)
    prompt = ids[:R[a.rounds - 1][1]]          # a.rounds - 1 earlier rounds, then the next round's prompt
    rng = torch.Generator().manual_seed(0)
    images = [Image.fromarray((torch.rand(512, 512, 3, generator=rng) * 255).byte().numpy())
              for _ in range(prompt.count(e.V_START))]
    masked = [e.THINK_END] + sorted(e.eos)
    sample0 = srv._sample

    def reasoning_only(logits, params, gen):
        logits = logits.clone()
        logits[..., masked] = float("-inf")
        return sample0(logits, params, gen)
    srv._sample = reasoning_only
    key = hashlib.sha1(json.dumps(prompt).encode()).hexdigest()[:16]
    part = os.path.join(log, "partial", key + ".json")

    async def run(tag, ckpt=None):
        server.sessions = []                   # a new job: no session survives
        if ckpt:
            json.dump({"tokens": ckpt[0], "logprobs": ckpt[1], "session": -1, "t": time.time()}, open(part, "w"))
        t0 = time.time()
        out = await server.generate(prompt_ids=prompt, sampling_params={"temperature": 0.0, "max_tokens": a.max,
                                    "logprobs": 0}, request_id=tag, image_data=images)
        print(json.dumps({"run": tag, "generated": len(out.token_ids), "sec": round(time.time() - t0, 1)}), flush=True)
        return list(out.token_ids), list(out.log_probs)

    A, LA = await run("A")
    A2, LA2 = await run("A2")
    n0, g0 = follow(A, LA, A2, LA2)
    res = {"mode": a.mode, "prompt": len(prompt), "replayed_rounds": a.rounds - 1, "A": len(A),
           "noise_A2_follows_A_for": n0, "noise_max_lp_gap": g0, "resumed": []}
    for c in a.cuts:
        C, LC = await run(f"C@{c}", (A[:c], LA[:c]))
        n, g = follow(A, LA, C, LC, start=c)
        rec = [json.loads(l) for l in open(next(os.path.join(log, f) for f in os.listdir(log) if f.endswith(".jsonl")))]
        res["resumed"].append({"cut": c, "resumed_tokens": rec[-1]["resumed_tokens"], "prefix_kept": C[:c] == A[:c],
                               "follows_A_after_cut_for": n, "max_lp_gap": g,
                               "first_lp_gap": round(abs(LC[c] - LA[c]), 5) if len(C) > c else None})
    print(json.dumps(res), flush=True)
    shutil.rmtree(log)
    ok = all(r["prefix_kept"] and r["resumed_tokens"] == r["cut"] for r in res["resumed"])
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ep")
    ap.add_argument("--mode", default="rule")
    ap.add_argument("--rule", default=None)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--cuts", type=lambda s: [int(x) for x in s.split(",")], default=[256, 512, 1024])
    ap.add_argument("--max", type=int, default=1100)
    sys.exit(asyncio.run(main_async(ap.parse_args())))

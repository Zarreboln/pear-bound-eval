"""CPU test of RuleKVServer without Ray or verl: several episodes at once, each request a whole prompt as verl's agent
loop sends it (the previous prompt + the generated answer + the next observation turn, taken from a rebuilt episode).

    python -m kvloop.server_test MODEL EP_DIR [--episodes 3] [--rounds 4] [--max-tokens 40]
"""
import argparse
import asyncio
import json
import os
import sys
import time
import types

import torch
from PIL import Image


def stub_verl():
    """verl's TokenOutput, enough for the server"""
    class TokenOutput:
        def __init__(self, **kw):
            self.__dict__.update(kw)
    for name in ("verl", "verl.workers", "verl.workers.rollout", "verl.workers.rollout.replica"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["verl.workers.rollout.replica"].TokenOutput = TokenOutput


async def episode(server, d, k, rounds, max_tokens):
    from kvloop.selftest import rounds_of
    ids = d["input_ids"].tolist()
    R = rounds_of(d)[:rounds]
    rng = torch.Generator().manual_seed(k)
    frame = lambda: Image.fromarray((torch.rand(512, 512, 3, generator=rng) * 255).byte().numpy())
    prompt = ids[:R[0][1]]
    images = [frame() for _ in range(prompt.count(server.engine.V_START))]
    log = []
    for r in range(len(R)):
        t0 = time.time()
        out = await server.generate(prompt_ids=prompt, sampling_params={"temperature": 1.0, "top_p": 0.95,
                                                                         "max_tokens": max_tokens},
                                    request_id=f"e{k}r{r}", image_data=images)
        toks = out.token_ids
        log.append({"round": r, "prompt": len(prompt), "generated": len(toks), "ended_eos": toks[-1] in server.engine.eos,
                    "sec": round(time.time() - t0, 2)})
        if r + 1 < len(R):
            s0, g0, _ = R[r + 1]
            obs = ids[s0:g0]                                  # the next observation turn
            if toks[-1] not in server.engine.eos:             # verl closes a cut answer the same way
                toks = toks + [server.engine.IM_END]
                # the server holds the last sampled token as pending; a forced close token differs from it
            prompt = prompt + toks + obs
            images += [frame() for _ in range(obs.count(server.engine.V_START))]
    return log


async def main_async(a):
    stub_verl()
    os.environ.update(RULEKV_MODEL=a.model, RULEKV_MODE=a.mode, RULEKV_RULE=a.rule or "", RULEKV_LOG_DIR=a.log)
    from kvloop import server as srv
    import kvloop.engine as eng
    real = eng.Engine.__init__

    def cpu_init(self, *args, **kw):
        kw.update(device_map="cpu", dtype=torch.float32)
        real(self, *args, **kw)
    eng.Engine.__init__ = cpu_init
    srv.torch.cuda.device_count = lambda: 1
    srv.torch.cuda.memory_allocated = lambda *x: 0
    srv.torch.cuda.empty_cache = lambda: None
    server = srv.RuleKVServer(0)
    d = torch.load(f"{a.ep}/tokens.pt")
    logs = await asyncio.gather(*[episode(server, d, k, a.rounds, a.max_tokens) for k in range(a.episodes)])
    for k, lg in enumerate(logs):
        print(json.dumps({"episode": k, "rounds": lg}))
    print(json.dumps({"timing": server.engine.timing, "sessions": len(server.sessions),
                      "session_rounds": [s.round for s in server.sessions]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ep")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--mode", default="rule")
    ap.add_argument("--rule", default=None)
    ap.add_argument("--log", default="/tmp/rulekv_log")
    asyncio.run(main_async(ap.parse_args()))

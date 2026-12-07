"""Where PEAR's full-attention heads look, on rebuilt episodes (assemble.py's tokens.pt), by teacher forcing.

One forward pass per episode over the whole recorded sequence. The 16 full-attention layers run as usual; a wrapper
around their attention function also computes, for selected query positions, each query head's attention distribution
over all earlier keys and adds it up by
  - key class: rounds back from the query's round (0 = its own round, ..., DMAX = DMAX or more) x segment of the key
    (system, state, image, reasoning, answer, template)
  - distance: floor(log2(query position - key position + 1))
  - the first NSINK positions one by one (does the hybrid model keep StreamingLLM's attention sink?)
separately for action queries (the tokens of each json action block, as predicted) and reasoning queries (a sample of
the reasoning tokens of rounds >= 2). It also saves the full-context reference at the action tokens: the top-K
log-probabilities of the next token there, for the KL of a KV rule later.

    probe.py OUT.pt EP_DIR... [--model DIR] [--attn flash_attention_2|sdpa] [--reasoning-per-round 32]
"""
import argparse
import math
import time
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForImageTextToText
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from lm_logits import logits_at
import fp8_ref  # FP8 checkpoints: plain-torch block-FP8 linear, no hub kernel

fp8_ref.install()

DMAX = 40
NSINK = 8   # the first NSINK positions, one by one: StreamingLLM's attention sink
NSEG = 6
NDIST = 19
TOPK = 256
STATE = {}  # set per episode: positions, per-token round/segment, accumulators


def probe_stats(module, query, key):
    """query [1, H, T, D] (all positions), key [1, Hkv, T, D] after RoPE; adds this layer's statistics."""
    st = STATE
    layer = st["layer_of"][module.layer_idx]
    H, Hkv = query.shape[1], key.shape[1]
    group = H // Hkv
    k = key[0].float()                                     # [Hkv, T, D]
    rk, sk = st["round"], st["seg"]                         # [T]
    pos_k = torch.arange(k.shape[1], device=k.device)
    for kind in ("action", "reasoning"):
        qpos = st["q_" + kind]
        for c in range(0, len(qpos), 64):
            qp = qpos[c:c + 64].to(k.device)
            q = query[0][:, qp].float()                     # [H, n, D]
            s = torch.einsum("hnd,htd->hnt", q, k.repeat_interleave(group, 0)) * module.scaling
            causal = pos_k[None, :] > qp[:, None]           # [n, T]
            s.masked_fill_(causal[None], float("-inf"))
            p = s.softmax(-1)                               # [H, n, T]
            d = (rk.to(k.device)[qp][:, None] - rk.to(k.device)[None, :]).clamp(0, DMAX)
            cls = (d * NSEG + sk.to(k.device)[None, :].long()).masked_fill(causal, 0)
            acc = torch.zeros(H, len(qp), (DMAX + 1) * NSEG, device=k.device)
            acc.scatter_add_(2, cls[None].expand(H, -1, -1), p)
            st["mass_" + kind][layer] += acc.sum(1).cpu()
            avail = torch.zeros(len(qp), (DMAX + 1) * NSEG, device=k.device)
            avail.scatter_add_(1, cls, (~causal).float())
            st["keys_" + kind][layer] += avail.sum(0).cpu()
            dist = torch.log2((qp[:, None] - pos_k[None, :]).clamp(min=0).float() + 1).floor().long().clamp(max=NDIST - 1)
            dacc = torch.zeros(H, len(qp), NDIST, device=k.device)
            dacc.scatter_add_(2, dist.masked_fill(causal, 0)[None].expand(H, -1, -1), p)
            st["dist_" + kind][layer] += dacc.sum(1).cpu()
            st["sink_" + kind][layer] += p[:, :, :NSINK].sum(1).cpu()  # [H, NSINK]: mass on each first position
        st["nq_" + kind][layer] += len(qpos)


INNER_NAME = ["flash_attention_2"]


def make_wrapper(inner):
    def attn(module, query, key, value, attention_mask, **kw):
        if STATE.get("on") and getattr(module, "layer_idx", None) in STATE.get("layer_of", {}):
            with torch.no_grad():
                probe_stats(module, query, key)
        # transformers looks the flash kernel up by config._attn_implementation, which is "probe" here: name the real
        # implementation for the duration of the call
        cfg = module.config
        saved, cfg._attn_implementation = cfg._attn_implementation, INNER_NAME[0]
        try:
            return inner(module, query, key, value, attention_mask, **kw)
        finally:
            cfg._attn_implementation = saved
    return attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("eps", nargs="+")
    ap.add_argument("--model", default="<bath_data>/pear_work/models/Qwen3.8-27B-PEAR-LIBERO_only")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--reasoning-per-round", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    INNER_NAME[0] = a.attn
    AttentionInterface.register("probe", make_wrapper(ALL_ATTENTION_FUNCTIONS[a.attn]))
    t0 = time.time()
    model, load_info = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=getattr(torch, a.dtype), device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation={"text_config": "probe", "vision_config": a.attn}, output_loading_info=True)
    model.eval()
    print(f"FP8 linear layers: {fp8_ref.check_loaded(model, a.model, load_info)}", flush=True)
    tc = model.config.text_config
    full = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
    H = tc.num_attention_heads
    print(f"loaded in {time.time() - t0:.0f}s; full-attention layers {full}", flush=True)
    results = {"full_layers": full, "dmax": DMAX, "ndist": NDIST, "nsink": NSINK, "episodes": {}}
    if Path(a.out).exists():  # resume: episodes already probed are kept (saved after each one)
        results = torch.load(a.out)
        print("resuming; done:", sorted(results["episodes"]), flush=True)
    for ep in a.eps:
        if Path(ep).name in results["episodes"]:
            continue
        d = torch.load(Path(ep) / "tokens.pt")
        ids, seg, rnd, act = d["input_ids"], d["seg"], d["round"].long(), d["action"].bool()
        T = len(ids)
        q_action = torch.nonzero(act).flatten() - 1          # the position that predicts each action token
        g = torch.Generator().manual_seed(0)
        q_reason = []
        reasoning = seg == d["segments"].index("reasoning")
        for r in range(2, int(rnd.max()) + 1):
            cand = torch.nonzero(reasoning & (rnd == r)).flatten()
            if len(cand):
                q_reason.append(cand[torch.randperm(len(cand), generator=g)[:a.reasoning_per_round]])
        q_reason = torch.cat(q_reason).sort().values if q_reason else torch.zeros(0, dtype=torch.long)
        z = lambda *s: torch.zeros(len(full), *s)
        STATE.clear()
        STATE.update(on=True, layer_of={l: i for i, l in enumerate(full)}, round=rnd, seg=seg,
                     q_action=q_action, q_reasoning=q_reason,
                     **{f"{m}_{k}": z(H, (DMAX + 1) * NSEG) for m in ("mass",) for k in ("action", "reasoning")},
                     **{f"keys_{k}": z((DMAX + 1) * NSEG) for k in ("action", "reasoning")},
                     **{f"dist_{k}": z(H, NDIST) for k in ("action", "reasoning")},
                     **{f"sink_{k}": z(H, NSINK) for k in ("action", "reasoning")},
                     **{f"nq_{k}": torch.zeros(len(full)) for k in ("action", "reasoning")})
        dev = model.get_input_embeddings().weight.device
        t1 = time.time()
        with torch.no_grad():
            logits = logits_at(model, q_action, input_ids=ids[None].to(dev), pixel_values=d["pixel_values"].to(dev, model.dtype),
                        image_grid_thw=d["image_grid_thw"].to(dev),
                        mm_token_type_ids=(seg == d["segments"].index("image")).long()[None].to(dev), use_cache=False)
        logp = logits.float().log_softmax(-1)
        top = logp.topk(TOPK, -1)
        STATE["on"] = False
        rec = {k: v for k, v in STATE.items() if k.startswith(("mass_", "keys_", "dist_", "sink_", "nq_"))}
        rec.update(T=T, rounds=int(rnd.max()) + 1, ref_top_ids=top.indices.int().cpu(),
                   ref_top_logp=top.values.half().cpu(), ref_target_logp=logp.gather(
                       1, ids[q_action + 1].to(logp.device)[:, None]).squeeze(1).cpu(),
                   seconds=time.time() - t1)
        results["episodes"][Path(ep).name] = rec
        print(f"{Path(ep).name}: T={T} action q={len(q_action)} reasoning q={len(q_reason)} "
              f"{time.time() - t1:.0f}s; action-token NLL {-rec['ref_target_logp'].mean():.3f}", flush=True)
        torch.save(results, a.out + ".tmp")
        Path(a.out + ".tmp").replace(a.out)  # atomic: a preemption never leaves half a file
    print("done", flush=True)


if __name__ == "__main__":
    main()

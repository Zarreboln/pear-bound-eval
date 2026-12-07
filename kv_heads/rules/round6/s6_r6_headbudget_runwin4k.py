"""Per-head budgets from the probe instead of an age window (per-head roles; not a prior of the task).

Idea: KV heads differ a lot in how much their action queries read reasoning 5+ rounds back (probe on the search set:
from 0.01 to 0.12 of their mass; e.g. layer 2 head 3 and layer 15 head 2 almost none, layer 0 and 5 heads the most).
Instead of keeping rounds 2-4 whole for every head, only the previous round is whole; for reasoning 2+ rounds back
each run keeps its first 32 / last 128 tokens and each KV head keeps a share of the rest by k_score, the share = 0.45 x
(that head's old-reasoning mass / the mean), from 0.11 to 0.99. Matched in cost to r6_age4_h2o_runwin4k (same
self-window 256 + 4096 per run, same current round and images), so the pair compares an attention-chosen, head-sized
budget with a round-age window.
Progress information kept: every action block and arm state, the plan, every round's opening and closing note, the
previous round's reasoning, and old reasoning in proportion to how much each head reads it.
Measured mean_frac: 0.314 (peak 0.270, kv_check; the amount kept does not depend on the score values, so exact).
"""
import torch

CURRENT_ROUND = True
WFULL = 1            # reasoning of rounds 1..WFULL back kept whole (int4)
HEAD = 32            # older runs: first HEAD tokens
TAIL = 128           # older runs: last TAIL tokens
MID_SHARE = 0.45     # older runs' middle: top share by k_score (per head), int4
PLAN_HEAD = 0        # 0 = round-0 plan kept whole; else its first PLAN_HEAD / last PLAN_TAIL tokens
PLAN_TAIL = 0
RUN_HEAD = 256         # 0 = off; else every reasoning run longer than RUN_HEAD + RUN_WIN keeps only its first RUN_HEAD
RUN_WIN = 4096          #   and last RUN_WIN tokens (in every round, the current one included: monotone)
CUR_FP8_PARAS = 3
CUR_IMG = 8
PREFIX_IMG = 4
OLD_K = 4            # K / V codes of kept reasoning 2+ rounds back
OLD_V = 4
OWN_SHARE = 0.0      # >0: the current run is kept whole; once it is 1+ rounds back, the part of a long run outside its
                     #   head/window keeps its top OWN_SHARE by k_score (what its own action queries read)
HEAD_TABLE = [[1.54, 1.75, 1.41, 1.68],
              [0.96, 0.73, 0.85, 2.21],
              [1.33, 1.60, 0.62, 0.25],
              [0.84, 0.42, 0.87, 0.38],
              [1.23, 0.50, 0.66, 0.67],
              [1.79, 1.68, 1.29, 1.11],
              [1.59, 1.30, 0.74, 0.62],
              [1.29, 0.93, 1.34, 1.00],
              [1.26, 1.08, 1.21, 0.72],
              [1.27, 1.14, 0.73, 1.21],
              [0.99, 1.03, 0.99, 0.58],
              [0.94, 0.78, 0.92, 0.83],
              [0.90, 0.80, 0.88, 0.79],
              [1.11, 1.19, 0.95, 1.04],
              [0.83, 1.01, 1.03, 0.57],
              [0.87, 0.41, 0.25, 0.52]]   # per KV head: its action queries' mass on reasoning 5+ rounds back / mean (probe)


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None, k_score=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    allowed = reason
    if RUN_WIN > 0:
        win = (k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN)
        allowed = reason & win
        if OWN_SHARE > 0:
            out = reason & ~win & (k_back >= 1)
            n0 = int(out.sum())
            k0 = int(n0 * OWN_SHARE)
            if k0 > 0:
                idx0 = torch.nonzero(out).flatten()
                o0 = torch.sort(k_score[idx0].float(), descending=True, stable=True).indices[:k0]
                sel0 = torch.zeros_like(out)
                sel0[idx0[o0]] = True
                allowed = allowed | sel0
            allowed = allowed | (reason & (k_back == 0))
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    if PLAN_HEAD > 0:
        plan = (absr == 0) & ((k_pos < PLAN_HEAD) | (k_pos >= k_len - PLAN_TAIL))
    else:
        plan = absr == 0
    keep = (k_back <= WFULL) | plan | ht
    c = torch.where(allowed & keep, torch.full_like(c, 4), c)
    mid = allowed & ~keep
    share = MID_SHARE
    if HEAD_TABLE is not None:
        share = MID_SHARE * HEAD_TABLE[layer][kv_head]
    n = int(mid.sum())
    kk = min(n, int(n * share))
    if kk > 0:
        idx = torch.nonzero(mid).flatten()
        order = torch.sort(k_score[idx].float(), descending=True, stable=True).indices[:kk]
        sel = torch.zeros_like(mid)
        sel[idx[order]] = True
        c = torch.where(sel, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & (k_back == 1), torch.full_like(c, 4), c)
    c = torch.where(img & k_prefix, torch.full_like(c, PREFIX_IMG), c)
    cur = k_back == 0
    c = torch.where(cur & img, torch.full_like(c, CUR_IMG), c)
    c = torch.where(cur & allowed, torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    if OLD_K == 4 and OLD_V == 4:
        return c
    old = reason & (k_back >= 2) & (c == 4)
    kc = torch.where(old, torch.full_like(c, OLD_K), c)
    vc = torch.where(old, torch.full_like(c, OLD_V), c)
    return kc, vc

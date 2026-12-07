"""r6_age4_h2o_runwin4k with a wider per-run self-window (first 256 + last 8192 tokens of every reasoning run).

Idea: the gentle version of the self-window test. Only the very long runs (over 8448 tokens, e.g. t2_r5 rounds
21/22/24, t5_r1 rounds 0/5/10/11, t1_r0 round 19) lose their middle. If this stays lossless (>= -0.05,
worse share near fp8_full's 0.113), the cheapest lossless point moves from 0.444 to here; if the 4k version also holds,
the window can shrink further.
Progress information kept: as r6_age4_h2o_runwin4k (all action blocks and arm states, the plan, every run's opening
and closing note, the last 4 rounds of reasoning up to 8k tokens each, head-selected old reasoning).
Measured mean_frac: 0.381 (peak 0.332, kv_check).
"""
import torch

CURRENT_ROUND = True
WFULL = 4            # reasoning of rounds 1..WFULL back kept whole (int4)
HEAD = 32            # older runs: first HEAD tokens
TAIL = 128           # older runs: last TAIL tokens
MID_SHARE = 0.20     # older runs' middle: top share by k_score (per head), int4
PLAN_HEAD = 0        # 0 = round-0 plan kept whole; else its first PLAN_HEAD / last PLAN_TAIL tokens
PLAN_TAIL = 0
RUN_HEAD = 256         # 0 = off; else every reasoning run longer than RUN_HEAD + RUN_WIN keeps only its first RUN_HEAD
RUN_WIN = 8192          #   and last RUN_WIN tokens (in every round, the current one included: monotone)
CUR_FP8_PARAS = 3
CUR_IMG = 8
PREFIX_IMG = 4
OLD_K = 4            # K / V codes of kept reasoning 2+ rounds back
OLD_V = 4
OWN_SHARE = 0.0      # >0: the current run is kept whole; once it is 1+ rounds back, the part of a long run outside its
                     #   head/window keeps its top OWN_SHARE by k_score (what its own action queries read)
HEAD_TABLE = None    # optional [16][4] per-head multiplier of MID_SHARE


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

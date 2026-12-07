"""r5_age4_cur_i4 + the most-attended 20% of the dropped middle of old reasoning, chosen per KV head by k_score.

Idea (not a prior of the task: attention-chosen tokens, per head): age4 drops the middle of reasoning runs 5+ rounds
back (keeping only each run's first 32 / last 128 tokens). Position-based tails are a guess at what is read; the
H2O-style k_score says what this KV head's action queries actually read. Each head keeps, from that middle, the top
20% by k_score (a fixed share, so the cost does not depend on the score values) at int4. Keys dropped once cannot
gain score, so the heavy hitters found while the run was 1-4 rounds back (kept in full) are the ones that survive.
Everything else as r5_age4_cur_i4.
Progress information kept: as r5_age4_cur_i4 (every action block and arm state, round-0 plan, last 4 rounds of
reasoning, each older run's opening and closing note) plus, per head, the old reasoning tokens it actually read.
Measured mean_frac: 0.461 (peak 0.403, kv_check; h2o rules: amount kept is score-independent, so exact).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
TAIL = 128
CUR_FP8_PARAS = 3
MID_SHARE = 0.20


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None, k_score=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    keep = (k_back <= 4) | (absr == 0) | ht
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    mid = reason & ~keep
    n = int(mid.sum())
    if n > 0:
        kk = int(n * MID_SHARE)
        if kk > 0:
            idx = torch.nonzero(mid).flatten()
            s = k_score[idx].float()
            order = torch.sort(s, descending=True, stable=True).indices[:kk]
            sel = torch.zeros_like(mid)
            sel[idx[order]] = True
            c = torch.where(sel, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    cur = k_back == 0
    c = torch.where(cur & img, torch.full_like(c, 8), c)
    c = torch.where(cur & reason, torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    return c

"""Recency measured in TOKENS, not rounds (does NOT follow the priors' round-based windows).

Idea: reasoning runs range from 60 to 13.7k tokens (t2_r5: rounds 21-24 are 4k-14k each, most others 100-700), so a
window of R rounds is sometimes 300 tokens and sometimes 30k. The probe's distance histogram is over token distance.
Here the recent memory is the last 6144 past tokens (any round): their reasoning and images at int4. Everything older:
round 0's plan (first 256 and last 512 tokens) and each run's first 32 / last 128 tokens int4, prefix images int4,
all text fp8, the rest dropped. Matched in cost to r4_age2_plan_ht_dropmid (same anchors, 2-round window):
compares token-distance recency with round recency.
Progress information kept: every action block and arm state, the plan's opening and closing, each round's opening
situation and closing progress note, and in full the most recent ~6k tokens (several short rounds, or the tail of
one long one).
Measured mean_frac: 0.442 (peak 0.369, kv_check).
"""
import torch

W = 6144
HEAD = 32
TAIL = 128
PLAN_HEAD = 256
PLAN_TAIL = 512


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    idx = torch.arange(k_seg.numel(), device=k_seg.device)
    npast = (k_back > 0).sum()
    near = (npast - idx) <= W
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    plan = (absr == 0) & ((k_pos < PLAN_HEAD) | (k_pos >= k_len - PLAN_TAIL))
    c = torch.where(reason & (near | ht | plan), torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & (near | k_prefix), torch.full_like(c, 4), c)
    return c

"""Lossless attempt: all reasoning kept at int4 or better, previous images at int4.

Idea: round 1's s1_allreason_i2_noimg (all past reasoning, int4 for the previous round and int2 for older ones, no old
images) scored -0.056 at 0.508, the best of round 1, but 20% of its rounds got worse (fp8_full: 11%). Every rule that
dropped old reasoning lost more (-0.08 to -0.27), so at KV level old reasoning is needed. This rule spends more bits
to find the cheapest lossless point: the previous round's reasoning at fp8, all older reasoning at int4, the previous
round's two images and the prefix (first observation) images at int4, all text (system, arm states, action blocks,
template) at fp8. Images 2+ rounds back are dropped (lift 0.1-0.2 in the probe).
Progress information kept: everything textual: the whole reasoning record (the round-0 plan, each round's progress
notes), every action block and arm state; the newest and first camera views.
Measured mean_frac: 0.652 (peak 0.569, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

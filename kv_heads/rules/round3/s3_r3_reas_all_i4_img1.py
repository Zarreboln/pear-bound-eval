"""All past reasoning at int4, the previous round's included: is fp8 for the previous round needed?

Idea: the lossless rule s2_s2_reas_i4_img1_lossless (-0.006 at 0.652, worse share 0.105 = fp8_full's) keeps the
previous round's reasoning at fp8 and older at int4. kv_check shows images are cheap (dropping every past image
saves only 0.015 of mean_frac): reasoning drives the cost, and the previous round is its largest single piece.
Here the previous round's reasoning is int4 too; everything else as the lossless rule (previous round's and prefix
images int4, older images dropped, all text fp8). If it stays lossless, it is the new cheapest lossless point.
Progress information kept: the full textual record: the round-0 plan, every round's reasoning (progress notes,
what was grasped/placed), every action block and arm state; the newest and first camera views.
Measured mean_frac: 0.618 (peak 0.537, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    c = torch.where(k_seg == 3, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

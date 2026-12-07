"""Tiny memory + reasoning head and tail (does NOT follow the priors: the start of a run as a sink/summary).

Idea: same budget as memo_tail128_i4, but the 128 reasoning tokens kept per round are split: the first 64 tokens
of each reasoning run (where the model describes the situation it observes: "Currently grasping the cream cheese
box ...", "Wait - in the wrist camera ...", and which act like a per-round attention sink/anchor) and the last 64
(the plan). Everything else as memo_tail128_i4: action blocks, arm states, template tokens, prefix text at fp8,
previous round's images at int2. Tests whether the start of a reasoning run is worth more than its deeper tail.
Progress information kept: action and arm-state history, each round's opening situation summary and closing plan.
Measured mean_frac: 0.349 (kv_check).
"""
import torch

HEAD = 64
TAIL = 64


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    keep = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(keep, torch.full_like(c, 8), c)
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    c = torch.where((k_seg == 3) & ht, torch.full_like(c, 4), c)
    c = torch.where((k_seg == 2) & (k_back == 1) & ~k_prefix, torch.full_like(c, 2), c)
    return c

"""Tiny memory + reasoning tails (follows the priors).

Idea: as memo_ans_state_fp8 (all action blocks, arm states, template tokens and the prefix text at fp8), plus the
last 128 tokens of every round's reasoning at int4 (the end of a reasoning run is where the model states what is
done and what comes next, e.g. "So the butter is placed. Next, do the cream cheese ... Let me move x+2, y-10"),
plus the previous round's two camera images at int2.
Progress information kept: action and arm-state history, and each round's closing progress/plan sentences.
Measured mean_frac: 0.349 (kv_check).
"""
import torch

TAIL = 128


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    keep = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(keep, torch.full_like(c, 8), c)
    c = torch.where((k_seg == 3) & (k_pos >= k_len - TAIL), torch.full_like(c, 4), c)
    c = torch.where((k_seg == 2) & (k_back == 1) & ~k_prefix, torch.full_like(c, 2), c)
    return c

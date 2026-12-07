"""Mixed precision instead of dropping reasoning (does NOT follow the priors).

Idea: the prior says old reasoning is redundant; the probe says old reasoning still takes ~13% of the action
tokens' attention and kvwin2 (dropping all old rounds) lost 0.35 nats. Keep ALL past reasoning, but at int2 for
rounds >= 2 back and int4 for the previous round; drop all old images (the least-read keys, lift 0.1-0.2) except
the previous round's at int2; action blocks, arm states, templates and the prefix text at fp8.
Progress information kept: everything textual (the whole reasoning record, at low precision), action and state
history; only old pixels are gone.
Measured mean_frac: 0.508 (peak 0.429, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    keep = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(keep, torch.full_like(c, 8), c)
    c = torch.where(k_seg == 3, torch.where(k_back == 1, torch.full_like(c, 4), torch.full_like(c, 2)), c)
    c = torch.where((k_seg == 2) & (k_back == 1) & ~k_prefix, torch.full_like(c, 2), c)
    return c

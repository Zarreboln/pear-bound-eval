"""Per-head roles and per-camera images (does NOT follow the priors: per-layer/head roles, cameras treated apart).

Idea: the attention probe (action queries, 10 search episodes) gives each of the 64 KV heads its share of attention
on reasoning 3+ rounds back (0.03 to 0.29). The 14 heads at >= 0.17 ("reasoning-memory heads", table READ_OLD)
keep ALL past reasoning at int2; the other 50 keep only the last 128 tokens of each reasoning run at int4.
Images: layers 0-7 read images almost not at all (old-image mass <= 2.4%, recent <= 1.5%) and drop every past image
including the prefix's; layers 8-15 keep the previous round's wrist image at int4 (close-range view of the
grasp/placement) and its agentview at int2. Action blocks, arm states, templates and the prefix text at fp8.
Progress information kept: action and arm-state history, each round's closing progress/plan, and in 14 heads the
whole reasoning record at low precision.
Measured mean_frac: 0.378 (peak 0.328, kv_check).
"""
import torch

# 1 = KV head whose action-query attention on reasoning >= 3 rounds back is >= 0.17 (probe, search episodes)
READ_OLD = [
    [1, 1, 1, 1],
    [0, 0, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]
TAIL = 128


def camera_index(k_seg, k_back, k_pos):
    """1 for the first image run of a round (agentview), 2 for the second (wrist); 0 elsewhere"""
    start = ((k_seg == 2) & (k_pos == 0)).long()
    cs = torch.cumsum(start, 0)
    rs = torch.ones_like(k_back, dtype=torch.bool)
    rs[1:] = k_back[1:] != k_back[:-1]
    base = torch.where(rs, cs - start, torch.zeros_like(cs))
    base = torch.cummax(base, 0).values
    return torch.where(k_seg == 2, cs - base, torch.zeros_like(cs))


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    keep = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(keep, torch.full_like(c, 8), c)
    reason = k_seg == 3
    tail = reason & (k_pos >= k_len - TAIL)
    if READ_OLD[layer][kv_head]:
        c = torch.where(reason, torch.full_like(c, 2), c)
    else:
        c = torch.where(tail, torch.full_like(c, 4), c)
    if layer >= 8:
        cam = camera_index(k_seg, k_back, k_pos)
        recent = (k_seg == 2) & (k_back == 1) & ~k_prefix
        c = torch.where(recent & (cam == 2), torch.full_like(c, 4), c)
        c = torch.where(recent & (cam == 1), torch.full_like(c, 2), c)
    return c

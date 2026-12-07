"""Per-head reasoning precision: int4 in the heads that read old reasoning, int2 in the others (NOT the priors).

Idea: the lossless rule (all old reasoning int4, -0.006 at 0.652) and s1_allreason_i2_noimg (all int2, -0.056 at
0.508) bracket the precision of old reasoning. The probe per KV head: reasoning 2+ rounds back gets 3% to 35% of the
action queries' mass. The 36 KV heads at >= 15% (table OLD_REASON) keep old reasoning (2+ rounds back) at int4; the
other 28 at int2. Previous round's reasoning fp8; previous round's and prefix images int4 (as the lossless rule);
older images dropped; text fp8. Tests whether int2 harms only where reasoning is actually read.
Progress information kept: the whole reasoning record (plan, progress notes) in every head, at int4 where it is
read most; every action block and arm state; the newest and first camera views.
Measured mean_frac: 0.609 (peak 0.531, kv_check).
"""
import torch

# 1 = KV head whose action-query attention on reasoning >= 2 rounds back is >= 0.15 (probe, 10 search episodes)
OLD_REASON = [
    [1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0],
    [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1],
    [1, 1, 1, 0], [1, 1, 0, 1], [1, 1, 0, 0], [1, 0, 0, 0],
    [0, 0, 0, 0], [1, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0],
]


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    old_code = 4 if OLD_REASON[layer][kv_head] else 2
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, old_code)), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

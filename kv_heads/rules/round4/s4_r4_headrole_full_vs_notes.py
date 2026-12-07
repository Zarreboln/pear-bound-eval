"""Per-KV-head memory roles: old-reasoning heads get the rich memory, the others only the notes (NOT the priors).

Idea: the probe (action queries, 10 search episodes): reasoning 2+ rounds back gets 3% to 35% of a KV head's mass.
In s3_r3_headmix_reas_i4_i2, int2 instead of int4 in the 28 low heads cost almost nothing (-0.0156 at 0.609 vs
-0.0149 at 0.618). So go further: the 36 heads at >= 15% (OLD_REASON) keep the memory of r4_age4_tails_dropmid
(rounds 1-4 reasoning, round 0's plan, every older run's first 32 / last 128 tokens, all int4); the 28 others keep
only the notes (every run's first 32 / last 128 tokens int4, the previous round's last 1024 int4, as
r4_cheap_prev_i4_notes). Previous round's and prefix images int4 everywhere; text fp8 everywhere.
Progress information kept: in every head, every action block and arm state and every round's opening situation and
closing progress note; in the 36 old-reasoning heads also the plan and the last 4 rounds' reasoning in full.
Measured mean_frac: 0.462 (peak 0.386, kv_check).
"""
import torch

# 1 = KV head whose action-query attention on reasoning >= 2 rounds back is >= 0.15 (probe, 10 search episodes)
OLD_REASON = [
    [1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0],
    [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1],
    [1, 1, 1, 0], [1, 1, 0, 1], [1, 1, 0, 0], [1, 0, 0, 0],
    [0, 0, 0, 0], [1, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0],
]
HEAD = 32
TAIL = 128
PREV_TAIL = 1024


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    if OLD_REASON[layer][kv_head]:
        keep = (k_back <= 4) | (absr == 0) | ht
    else:
        keep = ht | ((k_back == 1) & (k_pos >= k_len - PREV_TAIL))
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

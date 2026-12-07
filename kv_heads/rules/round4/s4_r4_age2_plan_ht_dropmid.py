"""At kvwin2's cost: two recent rounds of reasoning, a trimmed plan, every older run's head/tail, all int4.

Idea: round 0's reasoning (the plan, often 2k-22k tokens) at int4 costs 0.06 of mean_frac on its own (breakdown with
kv_check's cost on the search episodes), as much as all the old head/tail notes and the old text together. Here the
plan keeps only its first 256 tokens (task reading, scene identification) and last 512 (the plan and first step);
reasoning of the previous 2 rounds int4; every older run's first 32 / last 128 tokens int4; other reasoning dropped
(not int2: int2 old reasoning scored about like dropping it). Previous round's and prefix images int4, older dropped.
All text fp8. Target: clearly better than s3_r3_cheap_headmix_tails (-0.053 at 0.430) and kvwin2 (-0.35 at 0.43).
Progress information kept: every action block and arm state, the plan's opening and closing, the last 2 rounds of
reasoning in full, every older round's opening situation and closing progress note.
Measured mean_frac: 0.448 (peak 0.380, kv_check).
"""
import torch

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
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    plan = (absr == 0) & ((k_pos < PLAN_HEAD) | (k_pos >= k_len - PLAN_TAIL))
    keep = (k_back <= 2) | ht | plan
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

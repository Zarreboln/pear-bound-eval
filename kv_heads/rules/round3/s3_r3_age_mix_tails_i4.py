"""Age-graded reasoning precision with int4 anchors: plan, recent rounds and every run's head/tail at int4.

Idea: between the lossless rule (all old reasoning int4, 0.652) and all-int2 (0.508). Reasoning of the previous
round and 2-4 rounds back int4 (the probe: rounds 3-5 back still get 5.2% of the mass); round 0's reasoning
(the episode's setup: axis conventions, scale, plan; absolute round = max(k_back) - k_back) int4; for older rounds
the first 32 tokens (the situation) and the last 128 (the progress note and next step) int4, the middle int2.
Previous round's and prefix images int4, older images dropped; text fp8.
Progress information kept: the plan, the full recent reasoning, every round's opening situation and closing
progress note at good precision, the rest of the reasoning record at int2, every action block and arm state.
Measured mean_frac: 0.581 (peak 0.488, kv_check).
"""
import torch

HEAD = 32
TAIL = 128


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    hi = (k_back <= 4) | (absr == 0) | ht
    c = torch.where(reason, torch.where(hi, torch.full_like(c, 4), torch.full_like(c, 2)), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

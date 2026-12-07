"""All old reasoning at int2, but the previous round at full precision and its images at int4.

Idea: isolates where s1_allreason_i2_noimg (-0.056 at 0.508) lost: that rule had the previous round's reasoning at
int4 and its images at int2 / prefix images dropped. Here the previous round's reasoning is fp8 and its two camera
images int4 (the probe: round 1 back is the most-read older round: reasoning 5.1%, images 0.9%), the prefix
(first observation) images int2; reasoning 2+ rounds back stays int2. Text (system, arm states, action blocks,
template) at fp8. Images 2+ rounds back dropped.
Progress information kept: the whole reasoning record at low precision (round-0 plan, every round's progress notes),
every action block and arm state, the previous round complete.
Measured mean_frac: 0.550 (peak 0.482, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 2)), c)
    img = k_seg == 2
    c = torch.where(img & k_prefix, torch.full_like(c, 2), c)
    c = torch.where(img & (k_back == 1) & ~k_prefix, torch.full_like(c, 4), c)
    return c

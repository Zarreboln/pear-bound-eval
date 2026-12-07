"""Per-layer memory roles by depth: early layers hold the whole reasoning record, late layers only notes + images.

Idea (NOT the priors): the probe splits reading by depth: reasoning 2+ rounds back gets mostly >15% of the action
queries' mass in layers 0-7 and 3-17% in layers 8-15, while images are read in layers 8-15. Layers 0-7 keep ALL past
reasoning at int4 (as s3_r3_reas_all_i4_img1, -0.015 at 0.618, nothing dropped) and the previous round's / prefix
images int4. Layers 8-15 keep only the notes (every run's first 32 / last 128 tokens and the previous round's last
1024 tokens int4) and the previous round's and prefix images int4. Text fp8 everywhere. Unlike
s3_r3_layer_split_reason_image (int2 everywhere late, -0.040), the late layers get fewer keys at better precision.
Progress information kept: every action block and arm state in all layers; the complete reasoning record (plan,
every round's progress) in layers 0-7; every round's opening situation and closing progress note in layers 8-15.
Measured mean_frac: 0.496 (peak 0.415, kv_check).
"""
import torch

HEAD = 32
TAIL = 128
PREV_TAIL = 1024


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    if layer < 8:
        keep = torch.ones_like(reason)
    else:
        ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
        keep = ht | ((k_back == 1) & (k_pos >= k_len - PREV_TAIL))
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

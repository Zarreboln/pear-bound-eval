"""Per-layer split of the memory: early layers hold the reasoning, late layers the images (NOT the priors).

Idea: the probe splits by depth: reasoning 2+ rounds back gets 12-35% of the action queries' mass in layers 0-9
(mostly > 15%) and 3-17% in layers 10-15; old images get 0.4-3% in layers 0-7 and 2-17% in layers 8-15. So:
layers 0-7 keep old reasoning (2+ back) at int4 and no old images; layers 8-15 keep old reasoning at int2 and every
past image (both cameras, every round) at int2. All layers: previous round's reasoning fp8, previous round's
images int4, text fp8. Tests whether role-by-depth gives lossless quality below the lossless rule's cost.
Progress information kept: the whole reasoning record (int4 in the early layers that read it, int2 late), every
action block and arm state, and the visual history of the scene in the late layers.
Measured mean_frac: 0.628 (peak 0.548, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    img = k_seg == 2
    early = layer < 8
    c = torch.where(reason, torch.full_like(c, 4 if early else 2), c)
    c = torch.where(reason & (k_back == 1), torch.full_like(c, 8), c)
    if not early:
        c = torch.where(img, torch.full_like(c, 2), c)
    c = torch.where(img & (k_back == 1), torch.full_like(c, 4), c)
    return c

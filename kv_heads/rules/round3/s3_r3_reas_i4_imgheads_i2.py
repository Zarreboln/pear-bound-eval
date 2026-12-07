"""Lossless rule plus old images at int2 in the image-reading KV heads only (does NOT follow the priors).

Idea: the one round every rule loses on (t0_r8 round 5: -1.07 for the lossless rule, -2.7 to -3.3 for rules without
old images) was fixed only by s2_s2_late_layer_old_images_i2 (-0.18), which kept all past images in layers 8-15.
The probe per KV head: old images (2+ rounds back) get 0.4-3% of the action queries' mass in layers 0-7 but 4-17%
in many heads of layers 8-15. So the image memory is a per-head role: the 25 KV heads with >= 4% old-image mass
(table IMG_HEAD) keep every past image (both cameras, every round, the prefix) at int2; the others keep only the
previous round's and the prefix images at int4 (as the lossless rule). Reasoning: previous round fp8, older int4.
Text fp8. Tests whether this pushes past fp8_full (better than full context on the hard rounds).
Progress information kept: the full textual record (plan, progress notes, actions, arm states), and in the
image-reading heads the visual history of the scene (what has been moved where).
Measured mean_frac: 0.675 (peak 0.589, kv_check).
"""
import torch

# 1 = KV head whose action-query attention on images >= 2 rounds back is >= 0.04 (probe, 10 search episodes)
IMG_HEAD = [
    [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    [1, 0, 1, 0], [1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0],
    [1, 0, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1],
]


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    img = k_seg == 2
    if IMG_HEAD[layer][kv_head]:
        c = torch.where(img, torch.full_like(c, 2), c)
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

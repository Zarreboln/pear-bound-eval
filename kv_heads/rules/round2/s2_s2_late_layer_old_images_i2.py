"""Per-layer image roles: late layers keep ALL old images at int2 (does NOT follow the priors).

Idea: the priors say old images are not needed (lift 0.1-0.2 overall). But the probe per KV head shows the old-image
mass is concentrated in late layers: full-attention layers 0-7 put 1-4% of the action queries' attention on images
1+ rounds back, layers 8-15 put 2-19% (layer 14 head 1: 19%). So instead of dropping images everywhere, layers 8-15
keep every past image (both cameras, every round, the prefix too) at int2, layers 0-7 keep none. Reasoning as
s1_allreason_i2_noimg (previous round int4, older int2), all text at fp8. Compared with that rule (-0.056 at 0.508)
this tests whether the late layers' reading of old images carries signal.
Progress information kept: the whole reasoning record at low precision, every action and arm state, and in the late
layers the visual history of the scene (where objects were, what moved).
Measured mean_frac: 0.538 (peak 0.454, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back == 1, torch.full_like(c, 4), torch.full_like(c, 2)), c)
    if layer >= 8:
        c = torch.where(k_seg == 2, torch.full_like(c, 2), c)
    return c

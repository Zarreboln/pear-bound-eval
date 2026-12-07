"""Episode-start anchor + per-layer reasoning roles (does NOT follow the priors).

Idea: the first round's reasoning is long (1k-22k tokens; 1-3k typical) and is where the model sets up the episode:
camera/axis conventions, pixel-to-cm scale, object identification and the plan ("first the tomato can, then the red
box"). Later rounds are short and refer back to it. The priors treat old reasoning as redundant; here round 0's
reasoning is an anchor kept at int4 in every head, whatever its age (absolute round = max(k_back) - k_back, as the
prefix sits in round 0). Per-layer roles from the probe: layers 0-7 read old reasoning most (reasoning 3+ back up to
29% of a head's mass), layers 8-15 least (3-16%). Layers 0-7 keep all other reasoning at int2 (previous round int4);
layers 8-15 keep the previous 2 rounds' reasoning at int2 and only the last 128 tokens of older runs (the progress
note / plan) at int4, plus the previous round's images at int2 (late layers read images). All text at fp8.
Progress information kept: the episode plan (round 0), every action block and arm state, each round's closing progress
note in all layers and the whole reasoning record in early layers.
Measured mean_frac: 0.490 (peak 0.409, kv_check).
"""
import torch

TAIL = 128


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    if layer < 8:
        c = torch.where(reason, torch.where(k_back == 1, torch.full_like(c, 4), torch.full_like(c, 2)), c)
    else:
        c = torch.where(reason & (k_back <= 2), torch.full_like(c, 2), c)
        c = torch.where(reason & (k_back > 2) & (k_pos >= k_len - TAIL), torch.full_like(c, 4), c)
        c = torch.where((k_seg == 2) & (k_back == 1) & ~k_prefix, torch.full_like(c, 2), c)
    c = torch.where(reason & (absr == 0), torch.full_like(c, 4), c)
    return c

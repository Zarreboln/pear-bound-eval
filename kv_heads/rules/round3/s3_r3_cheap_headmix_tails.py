"""At kvwin2's cost (0.43): progress notes at int4, coverage at int2, image memory in the image heads.

Idea: s2_s2_cheap_anchor_tails_i2 (-0.056 at 0.399, the best below 0.43) kept, all at int2, round 0's reasoning,
the previous round's reasoning and each older run's first 32 / last 128 tokens. Its losses were concentrated in
rounds that the old-image rule fixed (t0_r8 r5) and in one round of t2_r5 (r3 -2.3). Here, at kvwin2's cost:
the previous round's reasoning and round 0's (the plan) at int2, the first 32 / last 64 tokens of every older run
at int4 (the progress notes at better precision), other old reasoning dropped; old images (every round, both cameras, prefix) at
int2 only in the 25 KV heads that read them (table IMG_HEAD, >= 4% of action mass on images 2+ back, all in layers
8-15; NOT the priors), the previous round's images int2 in every head. Text fp8.
Progress information kept: every action block and arm state, the plan, each round's opening situation and closing
progress note, the previous round in full, the scene's visual history in the image-reading heads.
Measured mean_frac: 0.430 (peak 0.365, kv_check).
"""
import torch

IMG_HEAD = [
    [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    [1, 0, 1, 0], [1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0],
    [1, 0, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1],
]
HEAD = 32
TAIL = 64


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    c = torch.where(reason & (absr == 0), torch.full_like(c, 2), c)
    c = torch.where(reason & (k_back == 1), torch.full_like(c, 2), c)
    c = torch.where(reason & ht & (absr > 0), torch.full_like(c, 4), c)
    img = k_seg == 2
    if IMG_HEAD[layer][kv_head]:
        c = torch.where(img, torch.full_like(c, 2), c)
    c = torch.where(img & (k_back == 1), torch.full_like(c, 2), c)
    return c

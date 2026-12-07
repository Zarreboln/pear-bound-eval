"""Near the floor: the previous round's conclusion and every older run's notes at int4; nothing else of the reasoning.

Idea: below 0.40, the best so far are s2_s2_cheap_anchor_tails_i2 (-0.056 at 0.399) and s1_memo_tail128_i4
(-0.110 at 0.349). Combine: every older run (round 0 included) only its first 32 and last 128 tokens at int4 (the opening situation
and the closing progress note / next step), the previous round's run only its first 32 and last 1024 tokens (its
conclusion and the plan being executed) at int4, the middles dropped. Images dropped except the previous round's at
int2 (cheap). All text fp8.
Progress information kept: every action block and arm state (the complete action log), each round's opening
situation and closing progress note, the previous round's conclusion (last 1024 tokens).
Measured mean_frac: 0.363 (peak 0.322, kv_check).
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
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    keep = ht | ((k_back == 1) & (k_pos >= k_len - PREV_TAIL))
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    c = torch.where((k_seg == 2) & (k_back == 1), torch.full_like(c, 2), c)
    return c

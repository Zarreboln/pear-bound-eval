"""Age-graded reasoning, int4 everywhere it is kept, with the int2 middle of old runs DROPPED instead of kept.

Idea: s3_r3_age_mix_tails_i4 (-0.0136 at 0.581, worse 0.122) kept the middle of reasoning runs 5+ rounds back at
int2. Two scores suggest that int2 old reasoning is worth about as much as dropping it: s2_s2_cheap_anchor_tails_i2
(middle of old runs dropped) -0.056 at 0.399, the same as s1_allreason_i2_noimg (middle at int2) -0.056 at 0.508.
Also, adding int2 keys (late-layer old images) made some rules worse, so noisy int2 keys may distract.
This rule keeps age_mix and drops that middle (it costs 0.05 of mean_frac): reasoning of rounds 1-4 back int4,
round 0's reasoning (the plan) int4, and the first 32 / last 128 tokens of every older run int4. The previous round's
and the prefix images int4, older images dropped, all text (system, arm states, action blocks, template) fp8.
Progress information kept: every action block and arm state, the round-0 plan, the last 4 rounds of reasoning in
full, and each older round's opening situation and closing progress note / next step.
Measured mean_frac: 0.531 (peak 0.448, kv_check).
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
    keep = (k_back <= 4) | (absr == 0) | ht
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c

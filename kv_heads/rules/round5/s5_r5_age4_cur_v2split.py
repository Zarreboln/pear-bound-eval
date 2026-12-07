"""r5_age4_cur_i4 with old reasoning stored K int4 / V int2 (separate K and V precisions; not a prior of the task).

Idea: int2 for both K and V of old reasoning has scored about like dropping it (s1_allreason_i2_noimg vs
s2_cheap_anchor_tails_i2, both -0.056). K drives which keys are attended (errors change the attention pattern), V errors only average out in the output,
so the int2 loss may be mostly K. Here reasoning 2+ rounds back (the int4 part of age4: rounds 2-4 back in full,
older runs' first 32 / last 128 tokens, the round-0 plan) keeps K at int4 and puts V at int2
(160 + 80 = 240 B per token instead of 304). The previous round's reasoning and the current round's earlier paragraphs
stay K4/V4. If this matches r5_age4_cur_i4, V int2 is a free 20% on old reasoning.
Everything else as r5_age4_cur_i4: text fp8, previous and prefix images int4, the current round's last 3 paragraphs
and current images fp8.
Progress information kept: as r5_age4_cur_i4 (every action block and arm state, the round-0 plan, the last 4 rounds of
reasoning, each older round's opening and closing note), with old values coarser.
Measured mean_frac: 0.413 (peak 0.357, kv_check; h2o rules: amount kept is score-independent, so exact).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
TAIL = 128
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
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
    cur = k_back == 0
    c = torch.where(cur & img, torch.full_like(c, 8), c)
    c = torch.where(cur & reason, torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    v = torch.where(reason & (k_back >= 2) & (c == 4), torch.full_like(c, 2), c)
    return c, v

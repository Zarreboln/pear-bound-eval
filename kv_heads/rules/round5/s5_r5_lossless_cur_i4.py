"""The round-2 lossless rule + the current round's earlier reasoning at int4 (CURRENT_ROUND).

Idea: s2_reas_i4_img1_lossless (-0.0059 at 0.652, worse 0.105 <= fp8_full's 0.113) is the only rule so far that meets
the lossless bar. This rule changes one thing: the current round's reasoning is int4 except its last 3 paragraphs
(k_para <= 2, fp8; the action block and the 64 tokens before it are forced fp8 anyway). If it stays lossless, the
cheapest lossless point drops by the current-round share. Paired with r5_age4_cur_i4 (same change on the cheaper base).
Past rounds as before: previous round's reasoning fp8, all older reasoning int4, previous round's and prefix images
int4, all text fp8, older images dropped.
Progress information kept: the whole textual record (plan, every round's reasoning and progress notes, every action
block and arm state), the newest and first camera views.
Measured mean_frac: 0.566 (peak 0.545, kv_check; h2o rules: amount kept is score-independent, so exact).
"""
import torch

CURRENT_ROUND = True
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    cur = k_back == 0
    c = torch.where(cur & img, torch.full_like(c, 8), c)
    c = torch.where(cur & reason, torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    return c

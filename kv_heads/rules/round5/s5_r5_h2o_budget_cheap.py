"""Pure per-head attention budget (H2O-style): no class or age structure for the bulky keys (not a prior of the task).

Idea: the probe shows every head reads old rounds and no head is local, but which old tokens each head reads differs.
Here all text (system, arm states, action blocks, template) stays fp8, the previous round is kept whole (reasoning
int4, images int4) so that fresh keys can earn score, and of all older bulky keys (reasoning and images of rounds
2+ back, prefix images included) each KV head keeps the 15% with the highest k_score at int4 (a fixed share: the cost
does not depend on the score values). The current round: earlier reasoning int4, last 3 paragraphs and the images fp8.
A cheap point to compare with kvwin1 (-0.42 at 0.369) and with the position-based notes rules.
Progress information kept: every action block and arm state, the previous round in full, and of the older
reasoning/images whatever each head's action queries actually attended to.
Measured mean_frac: 0.341 (peak 0.294, kv_check; h2o rules: amount kept is score-independent, so exact).
"""
import torch

CURRENT_ROUND = True
CUR_FP8_PARAS = 3
SHARE = 0.15


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None, k_score=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    bulky = (k_seg == 2) | (k_seg == 3)
    c = torch.where(bulky & (k_back == 1), torch.full_like(c, 4), c)
    old = bulky & (k_back >= 2)
    n = int(old.sum())
    kk = int(n * SHARE)
    if kk > 0:
        idx = torch.nonzero(old).flatten()
        order = torch.sort(k_score[idx].float(), descending=True, stable=True).indices[:kk]
        sel = torch.zeros_like(old)
        sel[idx[order]] = True
        c = torch.where(sel, torch.full_like(c, 4), c)
    cur = k_back == 0
    c = torch.where(cur & (k_seg == 2), torch.full_like(c, 8), c)
    c = torch.where(cur & (k_seg == 3), torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8),
                                                   torch.full_like(c, 4)), c)
    return c

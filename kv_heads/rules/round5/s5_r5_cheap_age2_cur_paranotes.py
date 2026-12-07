"""Cheap point: 2-round reasoning window, paragraph-defined progress notes, current round compressed (CURRENT_ROUND).

Idea: aim below kvwin1's cost (0.369, -0.42) with a near-lossless score. r4_age2_plan_ht_dropmid (-0.044 at 0.448)
+ the current round's earlier reasoning at int4 (its last 3 paragraphs fp8), and two changes that cut cost:
(1) each older run's closing note is now its last paragraph (k_para == 0, capped at 192 tokens; mean ~50 tokens on
the search episodes), a content boundary instead of a fixed 128-token tail, plus its first 32 tokens;
(2) prefix (first observation) images dropped; only the previous round's images int4.
The round-0 plan keeps its first 256 tokens and its last 2 paragraphs (capped at 512).
Progress information kept: every action block and arm state (fp8), the plan's opening and its final paragraphs, the
last 2 rounds of reasoning in full, every older round's opening sentence and closing paragraph (the progress note /
next step), the current round's latest paragraphs in fp8.
Measured mean_frac: 0.335 (peak 0.294, kv_check; h2o rules: amount kept is score-independent, so exact).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
NOTE_CAP = 192
PLAN_HEAD = 256
PLAN_CAP = 512
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    tailpos = k_pos >= k_len - NOTE_CAP
    note = (k_pos < HEAD) | ((k_para == 0) & tailpos)
    plan = (absr == 0) & ((k_pos < PLAN_HEAD) | ((k_para <= 1) & (k_pos >= k_len - PLAN_CAP)))
    keep = (k_back <= 2) | note | plan
    c = torch.where(reason & keep, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & (k_back == 1), torch.full_like(c, 4), c)
    cur = k_back == 0
    c = torch.where(cur & img, torch.full_like(c, 8), c)
    c = torch.where(cur & reason, torch.where(k_para < CUR_FP8_PARAS, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    return c

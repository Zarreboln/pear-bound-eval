"""age4_tails_dropmid + the current round's earlier reasoning at int4 (CURRENT_ROUND).

Idea: r4_age4_tails_dropmid (-0.0104 at 0.531, worse 0.129) is the best near-lossless rule. Its cost floor is the
current round kept fp8. Older reasoning at int4 has looked nearly free (s2 lossless kept rounds 2+ at int4), so here
the current round's own reasoning is also int4, except its last 3 paragraphs (k_para <= 2) which stay fp8 (plus the
forced fp8 action block and the 64 tokens before it). Current images, state and template stay fp8.
Past rounds: exactly as age4_tails_dropmid (rounds 1-4 back reasoning int4, round-0 plan int4, the first 32 / last 128
tokens of older runs int4, the previous round's and the prefix images int4, all text fp8).
Progress information kept: every action block and arm state (fp8), the round-0 plan, the last 4 rounds of reasoning in
full, each older round's opening situation and closing progress note; the current round's recent paragraphs in fp8.
Measured mean_frac: 0.444 (peak 0.392, kv_check; h2o rules: amount kept is score-independent, so exact).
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
    return c

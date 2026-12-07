"""Cheap memory: action/state log, round-0 plan, previous round's reasoning and every round's head+tail, all int2.

Idea: below 0.4 mean_frac. Round 1 showed tails at int4 (s1_memo_tail128_i4 -0.110, headtail64 -0.116 at 0.349)
beat no reasoning (-0.270 at 0.317) and that int2 for whole reasoning runs works (allreason -0.056). Here coverage
over precision: every past reasoning token that carries progress at int2: round 0's whole reasoning (the episode's
setup and plan; absolute round = max(k_back) - k_back), the previous round's whole reasoning, and for older rounds the
first 32 (situation: "Currently holding the butter ...") and last 128 tokens (progress note and next step) of each
run. Images all dropped (incl. the prefix's). All text (system, arm states, action blocks, template) at fp8.
Progress information kept: complete action and arm-state history, the round-0 plan, each round's opening situation
and closing progress/plan sentences, the previous round in full.
Measured mean_frac: 0.398 (peak 0.340, kv_check).
"""
import torch

HEAD = 32
TAIL = 128


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    absr = k_back.max() - k_back
    reason = k_seg == 3
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    keep = reason & (ht | (k_back == 1) | (absr == 0))
    c = torch.where(keep, torch.full_like(c, 2), c)
    return c

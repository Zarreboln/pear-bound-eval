"""Near-floor rule (target: mean_frac <= 0.25).

Idea: the round being generated is always fp8 and is ~0.24 of the full cache by itself (gen-weighted), so a rule
under 0.25 can keep almost nothing else. Keep the system prompt (the task text) at int4 and the action blocks of
the last 2 rounds at int4; drop everything else (old reasoning, old images, old states, the prefix observation).
Progress information kept: only the last two executed actions (no long-range progress record; a probe of how far
the action logprob falls when the memory is reduced to the task plus the most recent actions).
Measured mean_frac: 0.249 (kv_check, 10 search episodes).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    c = torch.where((k_seg == 4) & (k_back <= 2), torch.full_like(c, 4), c)
    c = torch.where(k_seg == 0, torch.full_like(c, 4), c)
    return c

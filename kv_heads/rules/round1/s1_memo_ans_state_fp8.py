"""Tiny-memory rule: every past action block and arm state, nothing else.

Idea: the attention probe shows past action blocks (lift 5-33) and arm states (lift 1.2-14) are the most-read
memory per token, while old images (lift 0.1-0.2) and old reasoning (0.2-0.4) are under-read. Keep at fp8: the
fixed prefix text (system prompt with the task, first arm state), every round's arm state and action block, and the
chat template tokens (round delimiters); drop all old reasoning and all old images (including the prefix images).
Progress information kept: the full history of executed actions and of arm states (where the arm has been, gripper
open/closed), i.e. a compact trajectory log.
Measured mean_frac: 0.317 (kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    keep = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    return torch.where(keep, torch.full_like(k_seg, 8), torch.zeros_like(k_seg))

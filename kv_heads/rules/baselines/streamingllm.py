"""Baseline. StreamingLLM-style KV cache (Xiao et al. 2024): 4 attention-sink tokens (the first 4 of the sequence) + the most
recent 16384 tokens, fp8; everything in between dropped. W = 16k, close to kvwin2's cost (16k: mean_frac 0.453 vs 0.432, slightly more KV than kvwin2 and ours). Counted in tokens up to the end of the round being scored (the
round being generated is always kept by the scorer). Positions are not renumbered (unlike StreamingLLM)."""
import torch
SINK = 4
W = 16384
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    idx = torch.arange(k_seg.numel(), device=k_seg.device)
    return torch.where((idx < SINK) | (idx >= k_seg.numel() - W), 8, 0)

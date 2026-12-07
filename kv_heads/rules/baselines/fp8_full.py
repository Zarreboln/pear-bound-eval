"""baseline: the deployed cache, every key fp8, nothing dropped"""
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    return torch.full_like(k_seg, 8)

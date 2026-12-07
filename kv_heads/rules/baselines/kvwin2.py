"""StreamingLLM-style window at the KV level: the fixed prefix (system prompt + first observation) + the last 2
rounds, fp8; nothing recomputed. Twin of textwin2 (same kept tokens)."""
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    return torch.where(k_prefix | (k_back <= 2), 8, 0)

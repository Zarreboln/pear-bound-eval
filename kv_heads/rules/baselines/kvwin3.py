"""StreamingLLM-style window at the KV level: the fixed prefix (system prompt + first observation) + the last 3
rounds, fp8; nothing recomputed. Twin of textwin3 (same kept tokens)."""
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    return torch.where(k_prefix | (k_back <= 3), 8, 0)

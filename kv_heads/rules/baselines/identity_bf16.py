"""sanity: the evaluator treats this name as 'every key bf16, nothing dropped' (must give KL ~ 0)"""
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    raise RuntimeError("identity_bf16 is handled by the evaluator")

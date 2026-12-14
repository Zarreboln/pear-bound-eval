"""A plain-torch forward for transformers' FP8Linear (block-quantized FP8 weights), so no hub kernel is downloaded.

Weights stay FP8 in GPU memory (the point: the 27B model fits one H100). Per call, the layer's weight is dequantized
block by block (128 x 128, weight_scale_inv) to bf16, and the input is quantized the way vLLM's W8A8 block-FP8 path does
it, dynamically per token over groups of 128 channels (scale = amax / 448, e4m3), then dequantized: fake quantization
in bf16 instead of an FP8 GEMM. The rounding of the products differs from an FP8 tensor-core GEMM; how much that moves
the model is checked against vLLM's log-probs (check_hf_vs_vllm.py) before anything is scored with it.

    import fp8_ref; fp8_ref.install()      # before or after from_pretrained
"""
import os

import torch
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
CHUNK = int(os.environ.get("FP8_REF_CHUNK", 8192))  # tokens per quantization chunk


def dequant_weight(w, scale_inv, block):
    bo, bi = block
    out, inp = w.shape
    s = scale_inv.float().repeat_interleave(bo, 0)[:out].repeat_interleave(bi, 1)[:, :inp]
    return w.float() * s


def quant_act(x, group=128):
    """per-token, per-group-of-128-channels dynamic e4m3 quantize-dequantize (fp32 math)"""
    shape = x.shape
    d = shape[-1]
    pad = (-d) % group
    xf = x.float().reshape(-1, d)
    if pad:
        xf = F.pad(xf, (0, pad))
    g = xf.reshape(xf.shape[0], -1, group)
    scale = (g.abs().amax(-1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
    q = (g / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale
    return q.reshape(xf.shape[0], -1)[:, :d].reshape(shape)


def fp8_linear_forward(self, x):
    if self.weight.element_size() > 1:          # already dequantized (CPU load): plain linear
        return F.linear(x, self.weight, self.bias)
    if self.activation_scheme != "dynamic":
        raise NotImplementedError(f"activation scheme {self.activation_scheme}")
    w = dequant_weight(self.weight, self.weight_scale_inv, self.block_size).to(x.dtype)
    b = None if self.bias is None else self.bias.to(x.dtype)
    flat = x.reshape(-1, x.shape[-1])
    # long episodes: 150k tokens x 17k channels in fp32 would be ~10 GB per temporary, so quantize in row chunks
    out = torch.cat([F.linear(quant_act(c, self.block_size[1]).to(x.dtype), w, b) for c in flat.split(CHUNK)])
    return out.reshape(*x.shape[:-1], w.shape[0])


def install():
    from transformers.integrations import finegrained_fp8
    from transformers.quantizers import quantizer_finegrained_fp8 as qf
    finegrained_fp8.FP8Linear.forward = fp8_linear_forward
    # transformers dequantizes FP8 checkpoints to bf16 on GPUs below compute capability 8.9 (A100: 8.0), because its
    # kernel needs FP8 tensor cores. This forward does not (FP8 is only a storage format here), so keep the weights FP8
    # on any GPU: report 9.0 to the quantizer's environment check, for that check only.
    validate = qf.FineGrainedFP8HfQuantizer.validate_environment
    if getattr(validate, "_fp8_ref", False):
        return

    def validate_any_gpu(self, *args, **kwargs):
        real = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
        try:
            return validate(self, *args, **kwargs)
        finally:
            torch.cuda.get_device_capability = real
    validate_any_gpu._fp8_ref = True
    qf.FineGrainedFP8HfQuantizer.validate_environment = validate_any_gpu
    # transformers skips a module when a modules_to_not_convert entry matches the start of its name as a regex, so the
    # official config's MoE router entries "...layers.N.mlp.gate" also skip the dense MLP's "...layers.N.mlp.gate_proj":
    # its FP8 bytes then load into a plain Linear without their scales (garbage). Match whole module names, as vLLM does.
    finegrained_fp8.should_convert_module = should_convert_exact


def should_convert_exact(full_name, patterns=None):
    if not patterns:
        return True
    return not any(full_name == p or full_name.startswith(p + ".") or full_name.endswith("." + p) for p in patterns)


def check_loaded(model, model_path, info=None):
    """number of linear layers holding FP8 weights. Raises if an FP8 checkpoint was loaded without any, or if the
    loader reported checkpoint keys it did not use or model weights it did not find (from_pretrained's loading info)"""
    n = sum(1 for m in model.modules() if hasattr(m, "weight_scale_inv") and m.weight.element_size() == 1)
    if "FP8" in str(model_path) and n == 0:
        raise RuntimeError(f"{model_path} is an FP8 checkpoint but no layer holds FP8 weights (dequantized at load?)")
    if info:
        bad = {k: sorted(v)[:6] for k in ("missing_keys", "unexpected_keys", "mismatched_keys") if (v := info.get(k))}
        if bad:
            raise RuntimeError(f"{model_path} did not load cleanly: {bad}")
    return n


if __name__ == "__main__":  # CPU self-test on a random layer
    torch.manual_seed(0)
    install()
    from transformers.integrations.finegrained_fp8 import FP8Linear
    out_f, in_f = 300, 260                      # not multiples of 128: exercises the edge blocks
    ref = torch.randn(out_f, in_f) * 0.05
    lin = FP8Linear(in_f, out_f, has_bias=False, block_size=(128, 128), activation_scheme="dynamic")
    so, si = lin.weight_scale_inv.shape
    blocks = F.pad(ref, (0, si * 128 - in_f, 0, so * 128 - out_f)).reshape(so, 128, si, 128)
    sc = blocks.abs().amax((1, 3)) / FP8_MAX
    wq = (ref / sc.repeat_interleave(128, 0)[:out_f].repeat_interleave(128, 1)[:, :in_f]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    lin.weight.data = wq
    lin.weight_scale_inv.data = sc.float()
    x = torch.randn(4, 7, in_f, dtype=torch.bfloat16)
    y = lin(x)
    y_ref = F.linear(x.float(), ref)
    rel = ((y.float() - y_ref).norm() / y_ref.norm()).item()
    print(f"shape {tuple(y.shape)} dtype {y.dtype}; relative error vs unquantized {rel:.4f} (FP8 W8A8 expected ~0.03-0.06)")
    assert y.shape == (4, 7, out_f) and rel < 0.1
    print("ok")

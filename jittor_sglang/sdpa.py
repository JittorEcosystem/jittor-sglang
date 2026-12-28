"""Opt-in short-context CUDA attention for Jittor SGLang workers."""

from functools import wraps
from math import isfinite, sqrt


def _eligible(torch, q, k, v, *, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, enable_gqa=False, **extra):
    if extra or attn_mask is not None or dropout_p != 0.0:
        return False
    if scale is not None and (type(scale) not in (int, float) or not isfinite(scale)):
        return False
    if q.device.type != "cuda" or any(
        t.device != q.device or t.dtype != torch.bfloat16 or t.ndim != 4
        or t.stride(-1) != 1 or t.requires_grad for t in (q, k, v)
    ):
        return False
    batch, heads, rows, width = q.shape
    kb, kv_heads, cols, kw = k.shape
    return (
        batch == kb == 1 and width == kw == 128 and k.shape == v.shape
        and heads > 0 and kv_heads > 0 and heads % kv_heads == 0
        and (heads == kv_heads or enable_gqa)
        and 0 < cols <= 256
        and ((is_causal and rows == cols) or (not is_causal and rows == 1))
    )


def enable_bf16_sdpa():
    """Install once per inference worker. Only affect SGLang's torch_native path."""
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("enable_bf16_sdpa requires the Jittor torch compatibility layer")
    from sglang.srt.layers.attention import torch_native_backend as backend

    original = backend.scaled_dot_product_attention
    if getattr(original, "_jittor_short_sdpa", False):
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    from ._sdpa_cuda import launch

    @wraps(original)
    def sdpa(query, key, value, *args, **kwargs):
        if args or not _eligible(torch, query, key, value, **kwargs):
            return original(query, key, value, *args, **kwargs)
        scale = kwargs.get("scale")
        if scale is None:
            scale = 1.0 / sqrt(query.shape[-1])
        return launch(query, key, value, float(scale), kwargs.get("is_causal", False))

    sdpa._jittor_short_sdpa = True
    backend.scaled_dot_product_attention = sdpa
    return True

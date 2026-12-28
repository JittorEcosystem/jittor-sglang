"""Jittor implementations of SGLang's RMS normalization operators."""

import math
import os
from contextlib import nullcontext

from ._norm_cuda import fused_add_rmsnorm as _cuda_fused_add


def rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
    """Normalize the last dimension and apply the learned weight."""
    return _rmsnorm(input, weight, eps, out, gemma=False)


def gemma_rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
    """Normalize the last dimension and apply one plus the learned weight."""
    return _rmsnorm(input, weight, eps, out, gemma=True)


def fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
    """Write the sum to residual and its weighted normalization to input."""
    _fused_add_rmsnorm(input, residual, weight, eps, gemma=False)


def gemma_fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
    """Write the sum to residual and its Gemma normalization to input."""
    _fused_add_rmsnorm(input, residual, weight, eps, gemma=True)


def _rmsnorm(input, weight, eps, out, *, gemma):
    torch, _ = _validate(input, weight, out, "out")

    with torch.no_grad():
        result = _normalize(input.float(), weight, eps, gemma=gemma).to(input.dtype)
        if out is None:
            return result
        result.sync(False)
        out.copy_(result)
        return out


def _fused_add_rmsnorm(input, residual, weight, eps, *, gemma):
    torch, hidden = _validate(input, weight, residual, "residual")
    if input.numel() == 0:
        return
    if not input.is_contiguous() or not residual.is_contiguous():
        raise ValueError("input and residual must be contiguous")
    # The scheduler already runs under inference_mode in the decode loop.
    with torch.no_grad() if torch.is_grad_enabled() else nullcontext():
        eps = float(eps)
        fused = (
            os.environ.get("JITTOR_SGLANG_FUSED_ADD_RMSNORM", "1") != "0"
            and torch.version.cuda is not None
            and hidden <= 4096
            and weight.is_contiguous()
            and math.isfinite(eps) and eps > 0.0
        )
        # A compatible frontend can check overlap without exporting pointers
        # and commit both fresh outputs after a single pending-reader sweep.
        prepare = getattr(torch, "_jittor_prepare_norm_write", None)
        writer = prepare(input, residual) if fused and prepare is not None else None
        if writer is None:
            byte_size = input.numel() * input.element_size()
            if abs(input.data_ptr() - residual.data_ptr()) < byte_size:
                raise ValueError("input and residual must not overlap")

        if fused:
            result, residual_value = _cuda_fused_add(
                input, residual, weight, eps, gemma=gemma
            )
            if writer is not None and writer(result, residual_value):
                return
        else:
            summed = input.float() + residual.float()
            residual_value = summed.to(input.dtype)
            # Gemma normalizes the rounded residual, while RMSNorm uses the FP32 sum.
            source = residual_value.float() if gemma else summed
            result = _normalize(source, weight, eps, gemma=gemma).to(input.dtype)

        # Materialize both results before mutating either source in Jittor's lazy graph.
        result.sync(False)
        residual_value.sync(False)
        residual.copy_(residual_value)
        input.copy_(result)


def _normalize(input_float, weight, eps, *, gemma):
    import jittor as jt

    weight_float = weight.float()
    if gemma:
        weight_float = 1.0 + weight_float
    # Jittor's CUDA RMSNorm reduces each row within one block. Keep its
    # input FP32 so the only BF16 rounding is after the weight multiply.
    return jt.nn.rms_norm(input_float.contiguous(), weight_float.contiguous(), float(eps))


def _validate(input, weight, tensor, name):
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("RMS normalization requires the Jittor Torch frontend")
    if not isinstance(input, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("input and weight must be tensors")
    # Resolve metadata once per call, never across different tensor objects.
    device = input.device
    if device.type != "cuda" or weight.device != device:
        raise ValueError("input and weight must be on the same CUDA device")
    shape = tuple(input.shape)
    if len(shape) != 2 or tuple(weight.shape) != (shape[1],):
        raise ValueError("expected input [batch, hidden] and weight [hidden]")
    if shape[1] == 0:
        raise ValueError("hidden size must be positive")
    dtype = input.dtype
    if weight.dtype != dtype or dtype not in (
        torch.float16, torch.bfloat16, torch.float32,
    ):
        raise TypeError("input and weight must share a supported floating-point dtype")
    if tensor is not None or name == "residual":
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.device != device or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must match the input device and shape")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must match the input dtype")
    return torch, shape[1]

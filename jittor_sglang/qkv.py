"""Optional FP32 compute for biased BF16 QKV projections in Jittor inference."""

from copy import copy
from functools import partial


def _use_fp32(torch, x, weight, bias, *, include_decode=False):
    # The regular opt-in keeps native GEMV. Stable capture also covers decode.
    return (
        bias is not None
        and x.ndim == 2
        and x.shape[0] >= (1 if include_decode else 2)
        and weight.ndim == 2
        and bias.ndim == 1
        and x.device.type == "cuda"
        and x.device == weight.device == bias.device
        and x.dtype == weight.dtype == bias.dtype == torch.bfloat16
    )


def _apply_qkv(torch, original, layer, x, bias=None, *, separate_bias=False):
    if not _use_fp32(torch, x, layer.weight, bias, include_decode=separate_bias):
        return original(layer, x, bias)
    # Read the current parameters on every call, including after a weight reload.
    if separate_bias:
        # The fused biased GEMM autotunes independently in each process.
        # Use the ordinary FP32 product and add the bias before narrowing.
        y = torch.nn.functional.linear(x.float(), layer.weight.float()) + bias.float()
    else:
        y = torch.nn.functional.linear(x.float(), layer.weight.float(), bias.float())
    return y.to(dtype=x.dtype)


def enable_qkv_fp32(model, *, separate_bias=False):
    """Opt in on one loaded model before inference. Return newly adapted layers.

    Only Jittor-backed, unquantized SGLang QKV layers are eligible. The existing
    SGLang forward keeps its sharding, gather and deferred-bias handling.
    Set separate_bias to avoid per-process selection of a fused bias kernel.
    """
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("enable_qkv_fp32 requires the Jittor torch compatibility layer")
    from sglang.srt.layers.linear import QKVParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    count = 0
    for layer in model.modules():
        if type(layer) is not QKVParallelLinear:
            continue
        method = layer.quant_method
        if (type(method) is not UnquantizedLinearMethod or layer.bias is None
                or layer.skip_bias_add or "apply" in vars(method)):
            continue
        # Methods can be shared. Keep the change local to this projection.
        local = copy(method)
        local.apply = partial(_apply_qkv, torch, method.apply, separate_bias=separate_bias)
        layer.quant_method = local
        count += 1
    return count

"""Correctness implementation for the scaled FP8 GEMM entry point."""


def fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    """Multiply FP8 operands with FP32 accumulation and per-axis output scales."""
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("fp8_scaled_mm requires the Jittor Torch frontend")
    if mat_a.ndim != 2 or mat_b.ndim != 2 or mat_a.shape[1] != mat_b.shape[0]:
        raise ValueError("expected compatible rank-two matrices")
    m, n = mat_a.shape[0], mat_b.shape[1]
    if any(x.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) for x in (mat_a, mat_b)):
        raise TypeError("expected FP8 inputs")
    if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("unsupported output dtype")
    for x in (mat_b, scales_a, scales_b, bias):
        if x is not None and x.device != mat_a.device:
            raise ValueError("all inputs must be on the same device")
    for scale, count in ((scales_a, m), (scales_b, n)):
        if scale.dtype != torch.float32 or scale.numel() not in (1, count):
            raise ValueError("expected scalar or per-axis FP32 scales")
    if bias is not None and (tuple(bias.shape) != (n,) or bias.dtype != out_dtype):
        raise ValueError("expected one output-typed bias per column")
    product = torch.matmul(mat_a.float(), mat_b.float())
    product = product * scales_a.reshape(-1, 1) * scales_b.reshape(1, -1)
    if bias is not None:
        product = product + bias.float()
    return product.to(out_dtype)


def per_tensor_quant_fp8_cpu(input, scale=None):
    """SGLang's static or dynamic per-tensor E4M3FN quantizer."""
    import torch

    if input.device.type != "cpu" or input.ndim != 2 or not input.is_contiguous():
        raise ValueError("expected a contiguous 2D CPU tensor")
    if input.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise TypeError("expected a float, half or bfloat16 tensor")
    x = input.float()
    if scale is None:
        if not input.numel():
            scale = torch.full((1,), 1.0e-12 / 448.0, dtype=torch.float32, device="cpu")
        else:
            peak = torch.where(x == x, x.abs(), torch.zeros_like(x)).max()
            scale = (peak.clamp(min=1.0e-12) / 448.0).reshape(1)
    elif scale.numel() != 1 or scale.device.type != "cpu":
        raise ValueError("expected a scalar CPU scale")
    else:
        scale = scale.float().reshape(1).clone()
    return (x * scale.reciprocal()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale

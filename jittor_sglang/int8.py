"""Jittor CUDA implementation of the SGLang W8A8 scaled matmul."""


def int8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    """Multiply two INT8 matrices and scale each output row and column."""
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("int8_scaled_mm requires the Jittor Torch frontend")

    operands = (("mat_a", mat_a), ("mat_b", mat_b),
                ("scales_a", scales_a), ("scales_b", scales_b))
    if bias is not None:
        operands += (("bias", bias),)
    for name, tensor in operands:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.device.type != "cuda" or tensor.device != mat_a.device:
            raise ValueError(f"{name} must be on the same CUDA device as mat_a")

    if mat_a.ndim != 2 or mat_b.ndim != 2:
        raise ValueError("mat_a and mat_b must be matrices")
    m, k = mat_a.shape
    inner, n = mat_b.shape
    if k != inner:
        raise ValueError("mat_a and mat_b shapes cannot be multiplied")
    if mat_a.dtype != torch.int8 or mat_b.dtype != torch.int8:
        raise TypeError("mat_a and mat_b must have dtype int8")
    if out_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("out_dtype must be float16 or bfloat16")

    for name, scale, length in (("scales_a", scales_a, m), ("scales_b", scales_b, n)):
        if scale.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype float32")
        if scale.numel() != length or not scale.is_contiguous():
            raise ValueError(f"{name} must be contiguous with {length} elements")
    if bias is not None:
        if bias.dtype != out_dtype:
            raise TypeError("bias dtype must match out_dtype")
        if bias.numel() != n or not bias.is_contiguous():
            raise ValueError(f"bias must be contiguous with {n} elements")

    output = torch.empty((m, n), dtype=out_dtype, device=mat_a.device)
    if not m or not n:
        return output

    from ._int8_cuda import launch

    launch(mat_a, mat_b, scales_a, scales_b, bias, output, m, n, k)
    return output

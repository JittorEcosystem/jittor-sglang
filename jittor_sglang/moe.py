"""Jittor CUDA implementations of SGLang expert reduction operations."""


def moe_sum_reduce(input_tensor, output_tensor, routed_scaling_factor=0):
    """Sum routed expert outputs and write the scaled result into output_tensor."""
    _sum_experts(input_tensor, output_tensor, routed_scaling_factor, round_each=False)


def moe_sum(input_tensor, output_tensor):
    """Write the unscaled expert sum using the upstream short-reduction precision."""
    _sum_experts(input_tensor, output_tensor, 1.0, round_each=True)


def _sum_experts(input_tensor, output_tensor, scale, *, round_each):
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("MoE reduction requires the Jittor Torch frontend")
    if not isinstance(input_tensor, torch.Tensor) or not isinstance(output_tensor, torch.Tensor):
        raise TypeError("input_tensor and output_tensor must be tensors")
    if input_tensor.device.type != "cuda" or input_tensor.device != output_tensor.device:
        raise ValueError("input_tensor and output_tensor must be on the same CUDA device")
    if input_tensor.ndim != 3 or output_tensor.ndim != 2:
        raise ValueError("expected input [tokens, experts, hidden] and output [tokens, hidden]")
    tokens, experts, hidden = input_tensor.shape
    if tuple(output_tensor.shape) != (tokens, hidden):
        raise ValueError("output shape must match the input token and hidden dimensions")
    if input_tensor.dtype != output_tensor.dtype or input_tensor.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ):
        raise TypeError("input and output must have the same floating-point dtype")
    if not input_tensor.is_contiguous() or not output_tensor.is_contiguous():
        raise ValueError("input_tensor and output_tensor must be contiguous")
    if not tokens or not hidden:
        return

    if input_tensor.numel():
        src, dst = input_tensor.data_ptr(), output_tensor.data_ptr()
        itemsize = input_tensor.element_size()
        if src < dst + output_tensor.numel() * itemsize and dst < src + input_tensor.numel() * itemsize:
            raise ValueError("input_tensor and output_tensor must not overlap")

    from ._moe_cuda import sum_reduce

    sum_reduce(input_tensor, output_tensor, tokens, experts, hidden, float(scale),
               use_double=input_tensor.dtype == torch.float64,
               round_each=round_each and experts in (2, 3, 4))

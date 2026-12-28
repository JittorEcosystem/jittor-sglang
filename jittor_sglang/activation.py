"""Jittor implementations of SGLang's gated activation operations."""


def fused_sigmoid_mul_cpu(x, gate):
    """Update x in place with x * sigmoid(gate), accumulating in FP32."""
    import torch

    if x.device.type != "cpu" or gate.device.type != "cpu":
        raise ValueError("expected CPU tensors")
    if x.shape != gate.shape:
        raise ValueError("gate and x must have equal shapes")
    if x.dtype != gate.dtype or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("expected matching floating dtypes")
    x.copy_((x.float() * torch.sigmoid(gate.float())).to(x.dtype))


def silu_and_mul(input, out=None):
    """Apply SiLU to the first half and multiply by the second half."""
    return _activation_and_mul(input, out, "silu")


def gelu_and_mul(input, out=None):
    """Apply erf-based GELU to the first half and multiply by the second half."""
    return _activation_and_mul(input, out, "none")


def gelu_tanh_and_mul(input, out=None):
    """Apply tanh-based GELU to the first half and multiply by the second half."""
    return _activation_and_mul(input, out, "tanh")


def _activation_and_mul(input, out, activation):
    import torch
    from torch.nn import functional as F

    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a tensor")
    if input.device.type != "cuda" or not input.is_contiguous():
        raise ValueError("input must be a contiguous CUDA tensor")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("input must have dtype float16, bfloat16, or float32")
    if not input.ndim or not input.shape[-1] or input.shape[-1] % 2:
        raise ValueError("input must have a positive, even last dimension")
    if input.shape[-1] * input.element_size() % 16:
        raise ValueError("the input row size must be a multiple of 16 bytes")

    half = input.shape[-1] // 2
    shape = (*input.shape[:-1], half)
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a tensor")
        if tuple(out.shape) != shape or not out.is_contiguous():
            raise ValueError(f"out must be contiguous with shape {shape}")
        if out.device != input.device or out.dtype != input.dtype:
            raise ValueError("out must have the same device and dtype as input")

    with torch.no_grad():
        # The upstream CUDA kernel loads both halves as float32, computes the
        # activation and product, and rounds once when storing the output.
        gate = input[..., :half].float()
        up = input[..., half:].float()
        gate = F.silu(gate) if activation == "silu" else F.gelu(gate, approximate=activation)
        result = (gate * up).to(dtype=input.dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result.contiguous()

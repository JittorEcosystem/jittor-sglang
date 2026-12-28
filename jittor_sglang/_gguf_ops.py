"""Bindings for optional native GGUF kernels registered by the active backend."""


def _call_gguf_op(name, *args):
    import torch

    try:
        operation = getattr(torch.ops.sgl_kernel, name).default
    except AttributeError as exc:
        raise NotImplementedError(
            f"GGUF operator {name} requires a GGUF backend registered with torch.ops.sgl_kernel"
        ) from exc
    return operation(*args)


def ggml_dequantize(weight, quant_type, M, N, dtype):
    if M <= 0 or N <= 0:
        raise ValueError("GGUF weight input shape must have positive dimensions")
    return _call_gguf_op("ggml_dequantize", weight, quant_type, M, N, dtype)


def ggml_mul_mat_vec_a8(weight, x, quant_type, row):
    return _call_gguf_op("ggml_mul_mat_vec_a8", weight, x, quant_type, row)


def ggml_mul_mat_a8(weight, x, quant_type, row):
    return _call_gguf_op("ggml_mul_mat_a8", weight, x, quant_type, row)


def ggml_moe_a8(input, weight, sorted_token_ids, expert_ids, num_token_post_padded,
                type, row, topk, tokens):
    return _call_gguf_op("ggml_moe_a8", input, weight, sorted_token_ids, expert_ids,
                         num_token_post_padded, type, row, topk, tokens)

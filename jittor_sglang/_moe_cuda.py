"""Triton implementation of the CUDA routed expert reduction."""

import triton
import triton.language as tl


@triton.jit
def _sum_reduce(source, output, experts, hidden, scale,
                DOUBLE_SCALE: tl.constexpr, ROUND_EACH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dtype: tl.constexpr = tl.float64 if source.dtype.element_ty == tl.float64 else tl.float32
    total = tl.zeros((BLOCK,), dtype)
    for expert in range(experts):
        offset = (token * experts + expert) * hidden + col
        values = tl.load(source + offset, col < hidden, other=0)
        total += values.to(dtype)
        if ROUND_EACH:
            total = total.to(source.dtype.element_ty).to(dtype)
    if DOUBLE_SCALE is not None:
        scale = tl.full((), DOUBLE_SCALE, dtype)
    tl.store(output + token * hidden + col, total * scale, col < hidden)


def sum_reduce(source, output, tokens, experts, hidden, scale, *, use_double, round_each):
    block = 128
    # Triton's Python float arguments are single precision. Keep the upstream
    # scale in double precision for the uncommon float64 input path.
    _sum_reduce[(tokens, triton.cdiv(hidden, block))](
        source, output, experts, hidden, 0.0 if use_double else scale,
        scale if use_double else None, round_each, block, num_warps=4,
    )

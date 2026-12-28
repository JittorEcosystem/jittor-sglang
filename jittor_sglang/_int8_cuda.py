"""Tiled CUDA implementation using Triton's integer matrix multiply."""

import triton
import triton.language as tl


@triton.jit
def _scaled_mm(a, b, scale_a, scale_b, bias, out,
               m, n, k, a_row, a_col, b_row, b_col,
               HAS_BIAS: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.int32)

    for tile in range(tl.cdiv(k, BK)):
        offset = tile * BK + inner
        left = tl.load(a + row[:, None] * a_row + offset[None, :] * a_col,
                       (row[:, None] < m) & (offset[None, :] < k), other=0)
        right = tl.load(b + offset[:, None] * b_row + col[None, :] * b_col,
                        (offset[:, None] < k) & (col[None, :] < n), other=0)
        acc = tl.dot(left, right, acc, out_dtype=tl.int32)

    sa = tl.load(scale_a + row, row < m, other=0.0)
    sb = tl.load(scale_b + col, col < n, other=0.0)
    result = (acc.to(tl.float32) * sa[:, None]) * sb[None, :]
    if HAS_BIAS:
        addend = tl.load(bias + col, col < n, other=0).to(tl.float32)
        # Match the separately rounded scale and bias operations of the API.
        result = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", (result, addend[None, :]),
            dtype=tl.float32, is_pure=True, pack=1,
        )
    tl.store(out + row[:, None] * n + col[None, :], result,
             (row[:, None] < m) & (col[None, :] < n))


def launch(mat_a, mat_b, scales_a, scales_b, bias, output, m, n, k):
    bm, bn, bk = 16 if m < 32 else 32, 64, 64
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _scaled_mm[grid](
        mat_a, mat_b, scales_a, scales_b, scales_b if bias is None else bias, output,
        m, n, k, mat_a.stride(0), mat_a.stride(1), mat_b.stride(0), mat_b.stride(1),
        bias is not None, bm, bn, bk, num_warps=4,
    )

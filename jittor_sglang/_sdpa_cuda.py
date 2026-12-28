"""Short-context BF16 attention for the pinned SGLang torch_native backend."""

import triton
import triton.language as tl


@triton.jit
def _attention(q, k, v, y, scale, nq, nk,
               qh, qm, kh, km, vh, vm,
               GROUP: tl.constexpr, CAUSAL: tl.constexpr,
               M: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    head = tl.program_id(0)
    kv_head = head // GROUP
    row = tl.program_id(1) * M + tl.arange(0, M)
    d = tl.arange(0, D)
    query = tl.load(q + head * qh + row[:, None] * qm + d[None, :],
                    row[:, None] < nq, other=0)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.zeros((M,), tl.float32)
    numerator = tl.zeros((M, D), tl.float32)
    end = nk
    if CAUSAL:
        end = tl.minimum(nk, (tl.program_id(1) + 1) * M)
    # Traverse newest keys first, updating the softmax normalizer online.
    blocks = tl.cdiv(end, N)
    for step in range(blocks):
        col = (blocks - 1 - step) * N + tl.arange(0, N)
        key = tl.load(k + kv_head * kh + col[:, None] * km + d[None, :],
                      col[:, None] < nk, other=0)
        value = tl.load(v + kv_head * vh + col[:, None] * vm + d[None, :],
                        col[:, None] < nk, other=0)
        score = tl.dot(query, tl.trans(key), out_dtype=tl.float32) * scale
        score = tl.where(col[None, :] < nk, score, -float("inf"))
        if CAUSAL:
            score = tl.where(row[:, None] >= col[None, :], score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, axis=1))
        alpha = tl.exp(maximum - new_max)
        weights = tl.exp(score - new_max[:, None])
        denom = denom * alpha + tl.sum(weights, axis=1)
        # Keep the denominator in FP32. Round just the numerator's GEMM inputs.
        numerator = tl.dot(weights.to(tl.bfloat16), value,
                           acc=numerator * alpha[:, None], out_dtype=tl.float32)
        maximum = new_max
    result = numerator / denom[:, None]
    tl.store(y + (head * nq + row[:, None]) * D + d[None, :],
             result.to(tl.bfloat16), row[:, None] < nq)


def launch(q, k, v, scale, causal):
    import torch

    _, heads, nq, width = q.shape
    _, kv_heads, nk, _ = k.shape
    y = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    # M must divide N so the newest block has a visible key in every row.
    block = min(64, max(16, triton.next_power_of_2(nk)))
    _attention[(heads, triton.cdiv(nq, 16))](
        q, k, v, y, scale, nq, nk, q.stride(1), q.stride(2), k.stride(1),
        k.stride(2), v.stride(1), v.stride(2),
        heads // kv_heads, causal, 16, block, width, num_warps=4,
    )
    return y

"""Single-request Qwen3.5 Q/K normalization, MRoPE and gate extraction."""

# The pinned Triton kernel uses four warps per head. Its pair reduction
# and the BF16 rounding before rotation are both observable in the output.
_ROPE = r"""
__global__ static void decode_qk_rope(
        const in0_type *qg, const in1_type *k, const in2_type *qw, const in3_type *kw,
        const in4_type *table, const in5_type *positions, const in6_type *axes,
        out0_type *qout, out1_type *kout, out2_type *gate, long long rows) {
    const int h = blockIdx.x, i = threadIdx.x;
    const int t = blockIdx.y;
    const int heads = Q_HEADS;
    qg += t * Q_STRIDE;
    k += t * K_STRIDE;
    qout += t * heads * 256;
    kout += t * KV_HEADS * 256;
    gate += t * heads * 256;
    VALUE_COPY
    const in0_type *x = h < heads ? qg + h * 512 : k + (h - heads) * 256;
    const in2_type *w = h < heads ? qw : kw;
    out0_type *y = h < heads ? qout + h * 256 : kout + (h - heads) * 256;
    const float a = float(x[i]), b = float(x[i + 128]);
    float sum = __fmaf_rn(a, a, __fmul_rn(b, b));
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, d));
    __shared__ float part[4];
    if ((i & 31) == 0) part[i >> 5] = sum;
    __syncthreads();
    sum = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
    float inv;
    asm("{\n\t"
        ".reg .f32 t;\n\t"
        "div.full.f32 t, %1, 0f43800000;\n\t"
        "add.f32 t, t, 0f358637BD;\n\t"
        "rsqrt.approx.ftz.f32 %0, t;\n\t"
        "}" : "=f"(inv) : "f"(sum));

    const out0_type lo = out0_type(__fmul_rn(__fmul_rn(inv, a), __fadd_rn(float(w[i]), 1.f)));
    y[i + 128] = out0_type(__fmul_rn(__fmul_rn(inv, b), __fadd_rn(float(w[i + 128]), 1.f)));
    if (i >= 64) y[i] = lo;
    if (h < heads) {
        gate[h * 256 + i] = x[256 + i];
        gate[h * 256 + i + 128] = x[384 + i];
    }
    if (i < 32) {
        const long long axis = axes[i];
        const long long row = positions[(axis >= 0 && axis < 3 ? axis : 0) * gridDim.y + t];
        const bool valid = row >= 0 && row < rows;
        const float c = valid ? table[row * 64 + i] : 0.f;
        const float s = valid ? table[row * 64 + i + 32] : 0.f;
        const float first = float(lo);
        const float second = float(out0_type(__fmul_rn(
            __fmul_rn(inv, float(x[i + 32])), __fadd_rn(float(w[i + 32]), 1.f))));
        y[i]      = out0_type(__fmaf_rn(c, first, -__fmul_rn(s, second)));
        y[i + 32] = out0_type(__fmaf_rn(s, first,  __fmul_rn(second, c)));
    }
}
decode_qk_rope<<<dim3(Q_HEADS + KV_HEADS, in0->shape[0]), 128>>>(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p,
                             out0_p, out1_p, out2_p, in4->shape[0]);
CHECK(0 == cudaGetLastError());
"""


def _specialize(src, heads, kv, packed=False):
    """One block per head, 128 lanes each. Packed rows also contain V."""
    row = (2 * heads + 2 * kv) * 256
    copy = ""
    if packed:
        copy = (f"if (h < {2*kv}) value[t * {kv*256} + h * 128 + i] = "
                f"qg[{row-kv*256} + h * 128 + i];")
    return (src.replace("Q_HEADS", str(heads)).replace("KV_HEADS", str(kv))
            .replace("Q_STRIDE", str(row if packed else heads * 512))
            .replace("K_STRIDE", str(row if packed else kv * 256))
            .replace("VALUE_COPY", copy))


def rope(jt, torch, q_gate, k, q_weight, k_weight, cos_sin_cache, positions, mrope_axis_map):
    """Handle 8/2 or 16/4 heads with width 256, 64 rotary channels and epsilon 1e-6."""
    if q_gate.ndim != 2 or k.ndim != 2:
        return None
    n = q_gate.shape[0]
    heads, kv = q_gate.shape[1] // 512, k.shape[1] // 256
    table, axes = cos_sin_cache, mrope_axis_map
    if (not 1 <= n <= 4096 or not jt.flags.no_grad or jt.flags.keep_graph or torch.version.hip
            or axes is None or tuple(axes.shape) != (32,) or axes.dtype != torch.int64
            or tuple(positions.shape) != (3, n) or positions.dtype != torch.int64
            or table.ndim != 2 or table.shape[1] != 64 or table.dtype != torch.float32
            or table.shape[0] <= 0 or table.device.type != "cuda"
            or (heads, kv) not in ((8, 2), (16, 4))
            or tuple(q_gate.shape) != (n, heads * 512) or tuple(k.shape) != (n, kv * 256)
            or tuple(q_weight.shape) != (256,) or tuple(k_weight.shape) != (256,)
            or not q_gate.dtype == k.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16):
        return None
    inputs = [q_gate.contiguous(), k.contiguous(), q_weight, k_weight, table, positions.contiguous(), axes]
    device = table.device
    from ._decode_attention import _resident
    tensor = getattr(torch, "Tensor", None)
    if any(not _resident(t, device, tensor) or not t.is_contiguous() for t in inputs):
        return None
    return tuple(jt.code([(n, heads*256), (n, kv*256), (n, heads, 256)], [q_gate.dtype] * 3,
                         inputs, cuda_src=_specialize(_ROPE, heads, kv)))

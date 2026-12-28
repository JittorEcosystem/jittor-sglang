"""Private BF16 attention gate for single-row Qwen3.5 CUDA decode."""

# Reproduce the pinned Triton sigmoid in FP32, including its division and
# subnormal handling. Only the final product is rounded to BF16.
_GATE = r"""
__global__ static void decode_sigmoid_mul(
        const in0_type *x, const in1_type *g, out0_type *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float result;
    asm("{\n\t"
        ".reg .f32 t;\n\t"
        "mul.f32 t, %1, 0f3FB8AA3B;\n\t"
        "ex2.approx.f32 t, t;\n\t"
        "add.f32 t, t, 0f3F800000;\n\t"
        "div.full.f32 t, 0f3F800000, t;\n\t"
        "mul.f32 %0, %2, t;\n\t"
        "}" : "=f"(result) : "f"(-float(g[i])), "f"(float(x[i])));
    y[i] = out0_type(result);
}
decode_sigmoid_mul<<<in0->num / 256, 256>>>(in0_p, in1_p, out0_p);
CHECK(0 == cudaGetLastError());
"""


def gate(jt, attn_output, gate):
    """Return a fresh expression for two already validated dense BF16 CUDA rows."""
    n, width = attn_output.shape
    if width not in (2048, 4096) or tuple(gate.shape) != (n, width):
        raise ValueError("expected matching attention and gate rows")
    return jt.code((n, width), attn_output.dtype, [attn_output, gate], cuda_src=_GATE)


def private_attention(original, self, positions, hidden_states, forward_batch):
    """Elide a writeback only for a fresh, private, single-request SDPA result."""
    import os
    from . import _decode_gdn, _triton_bounds
    from ._decode_norm import _observed, _owners

    owner = _owners.get()
    if (not owner or (getattr(owner, "rows", 1) == 1 and not forward_batch.forward_mode.is_decode())
            or os.environ.get("JITTOR_SGLANG_FAST_ROPE_GATE", "1") == "0"
            or os.environ.get("JITTOR_SGLANG_PRIVATE_GATE", "1") == "0"):
        return original(self, positions, hidden_states, forward_batch)
    reviewed = _decode_gdn._reviewed_model()
    if not reviewed:
        return original(self, positions, hidden_states, forward_batch)
    q = reviewed[0]
    if (type(self) is not q.Qwen3_5AttentionDecoderLayer
            or q._use_aiter or q._is_npu or not self.attn_output_gate
            or type(self.attn) is not q.RadixAttention or _observed(self.attn)
            or "forward" in vars(self.attn) or self.num_heads not in (8, 16)
            or self.q_size != self.num_heads * 256 or self.head_dim != 256
            or not _triton_bounds._intact(_triton_bounds._gate_kernel)
            or q.fused_sigmoid_mul is not _triton_bounds._gate_kernel[0].fused_sigmoid_mul
            or not _decode_gdn._scope()):
        return original(self, positions, hidden_states, forward_batch)
    import jittor as jt
    import torch

    from . import _decode_qkv
    packed = _decode_qkv.project(owner, self, hidden_states, positions, torch) if q._is_cuda else None
    if packed is None:
        packed = self._prepare_qkv_gate(
            positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
    query, key, value, g = packed
    previous = getattr(owner, "private_sdpa", None)
    owner.private_sdpa = True
    try:
        x = self.attn(query, key, value, forward_batch)
        private = owner.private_sdpa is x
    finally:
        owner.private_sdpa = previous
    if (private and x.dtype == g.dtype == torch.bfloat16
            and tuple(x.shape) == tuple(g.shape) == (getattr(owner, "rows", 1), self.q_size)
            and x.is_contiguous() and g.is_contiguous() and x.device == g.device):
        result = gate(jt, x, g)
    else:
        result = q.fused_sigmoid_mul(x, g, inplace=True)
    return self.o_proj(result)[0]

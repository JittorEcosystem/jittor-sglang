"""Pinned Qwen3.5 QKV projection and QK normalization on the worker stream."""
import os
from functools import lru_cache
from . import _decode_mlp as mlp, _decode_rope as rope, _triton_bounds as bounds

# Use the same reduction and BF16 round points for packed and unpacked Q/K.
_KERNEL = rope._ROPE.split('decode_qk_rope<<<')[0].replace(
    'out2_type *gate, long long rows', 'out2_type *gate, out3_type *value, long long rows'
)


@lru_cache(maxsize=16)
def _packed_source(hidden, heads, kv):
    kernel = rope._specialize(_KERNEL, heads, kv, packed=True)
    return kernel + mlp._MATMUL + f"""
linear(in0_p, in1_p, out4_p, in0->shape[0], {hidden}, {(heads+kv)*512});
decode_qk_rope<<<dim3({heads+kv}, in0->shape[0]), 128>>>(
    out4_p, out4_p + {heads*512}, in2_p, in3_p, in4_p, in5_p, in6_p,
    out0_p, out1_p, out2_p, out3_p, in4->shape[0]);
CHECK(0 == cudaGetLastError());
"""


def project(owner, model, hidden, positions, torch):
    if (not owner.quick_product or not owner.dense or not bounds._intact(bounds._rope_kernel)
            or bounds._rope_kernel[0].current_arch().supports_pdl
            or 'forward_prepare_cuda_fused' in vars(model) or '_prepare_qkv_gate' in vars(model)
            or os.environ.get('JITTOR_SGLANG_INLINE_ROPE', '1') == '0'
            or not (pair := mlp._ready()) or not (bundle := mlp.dense._pinned())):
        return None
    jt, bf, linear, _, _ = bundle
    n = owner.rows
    heads, kv = model.num_heads, model.num_kv_heads
    q_size, kv_size = heads * 256, kv * 256
    width = 2 * (q_size + kv_size)
    if (not isinstance(hidden, jt.Var) or not 1 <= n <= 4096
            or type(model.qkv_proj) is not linear.QKVParallelLinear
            or (heads, kv) not in ((8, 2), (16, 4)) or model.kv_size != kv_size
            or model.q_norm.variance_epsilon != 1e-6 or model.rotary_emb.rotary_dim != 64
            or hidden.dtype != bf or hidden.ndim != 2 or hidden.shape[0] != n or not 0 < hidden.shape[1] <= 16384
            or positions.dtype != torch.int64 or tuple(positions.shape) != (3, n)):
        return None
    weight = mlp._weight(model.qkv_proj, (width, hidden.shape[1]), hidden, bundle, pair[1])
    if weight is None:
        return None
    table, axes = model.rotary_emb.cos_sin_cache, model.rotary_emb.axis_map
    qw, kw = model.q_norm.weight, model.k_norm.weight
    if (tuple(qw.shape) != (256,) or tuple(kw.shape) != (256,) or qw.dtype != bf or kw.dtype != bf
            or table.dtype != torch.float32 or table.ndim != 2 or table.shape[1] != 64
            or table.shape[0] <= 0 or axes is None or axes.dtype != torch.int64
            or tuple(axes.shape) != (32,)):
        return None
    inputs = [hidden, weight, qw, kw, table, positions.contiguous(), axes]
    if any(t.placement_backend != 1 or t.device_id != owner.stream.device.index
           or not t._storage_is_contiguous() or getattr(t, '_jittor_torch_meta', False) for t in inputs):
        return None
    q, k, g, v, _ = jt.code([(n, q_size), (n, kv_size), (n, q_size), (n, kv_size), (n, width)],
                             [bf]*5, inputs, cuda_header=mlp._HEADER, cuda_src=_packed_source(hidden.shape[1], heads, kv))
    return q, k, v, g

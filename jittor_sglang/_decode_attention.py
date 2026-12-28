"""Attention boundaries for the pinned Qwen3.5 single-token CUDA worker."""

import os
from contextvars import ContextVar

from ._decode_norm import _owners

# A cache write can bypass the external ABI only within this store, on the
# scheduler's own stream. All cache indexing and routing still belong to SGLang.
_store_scope = ContextVar("sglang_single_kv_store", default=None)


def gated_norm(original, self, x, z=None):
    """Call the same Triton forward on the already flattened GDN inputs."""
    if (_owners.get() and z is not None
            and os.environ.get("JITTOR_SGLANG_FAST_GDN", "1") != "0"):
        import jittor as jt
        import torch

        if (jt.flags.no_grad and not jt.flags.keep_graph and self.bias is None
                and self.group_size is None and self.norm_before_gate
                and tuple(x.shape) == tuple(z.shape) == (16, 128)
                and x.dtype == z.dtype == self.weight.dtype == torch.bfloat16
                and x.device.type == "cuda" and x.device == z.device == self.weight.device
                and x.is_contiguous() and z.is_contiguous() and self.weight.is_contiguous()):
            from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
            from ._decode_gdn import gated_output

            out = gated_output(self, x, z)
            if out is not None:
                return out

            y, _, _ = _layer_norm_fwd(
                x, self.weight, None, self.eps, z=z, is_rms_norm=True,
                norm_before_gate=True, activation=self.activation,
            )
            return y
    return original(self, x, z)


# One BF16 K/V row. Use the same stream for the two producer dependencies, the
# side effect and the following indexed reads. The marker makes the store live
# even though both destinations are owned by the scheduler.
_STORE = r"""
__global__ static void store_decode_pair(
        const in0_type *k, const in1_type *v, in2_type *kc, in3_type *vc,
        const in4_type *index, out0_type *marker, long long limit, int width) {
    const long long slot = index[blockIdx.x];
    if (slot < 0 || slot >= limit) {
        // Match the pinned device-side failure for invalid physical slots.
        asm volatile("trap;");
        return;
    }
    if (slot != 0) {
        const long long offset = slot * width;
        for (int col = threadIdx.x; col < width; col += blockDim.x) {
            kc[offset + col] = k[blockIdx.x * width + col];
            vc[offset + col] = v[blockIdx.x * width + col];
        }
    }
    if (!threadIdx.x && !blockIdx.x) marker[0] = 1;
}
store_decode_pair<<<in0->shape[0], 256>>>(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p,
                               in2->shape[0], in2->shape[1]);
CHECK(0 == cudaGetLastError());
"""


def _resident(x, device, tensor):
    if type(x) is tensor and x.placement_backend == 1:
        return x.device_id == device.index and not getattr(x, "_jittor_torch_meta", False)
    return x.device == device


def _write_one(k, v, kc, vc, index, options):
    import jittor as jt
    import torch

    n = getattr(_owners.get(), "rows", 1)
    if k.ndim != 2 or k.shape[1] not in (512, 1024):
        return False
    width = k.shape[1]
    device = k.device
    if (not jt.flags.no_grad or jt.flags.keep_graph or device.type != "cuda"
            or set(options) - {"row_bytes", "v_row_bytes", "size_limit", "reserved_skip_index", "num_split"}
            or options.get("reserved_skip_index", 0) != 0 or options.get("num_split", 0)
            or options.get("row_bytes", 0) not in (0, 2 * width)
            or options.get("v_row_bytes", 0) not in (0, 2 * width)
            or tuple(k.shape) != (n, width) or tuple(v.shape) != (n, width)
            or kc.ndim != 2 or kc.shape[1] != width or tuple(vc.shape) != tuple(kc.shape)
            or not 0 < kc.shape[0] < 2**31
            or options.get("size_limit", 0) not in (0, kc.shape[0])
            or tuple(index.shape) != (n,) or index.dtype not in (torch.int32, torch.int64)
            or not _resident(index, device, torch.Tensor) or not index.is_contiguous()
            or any(not _resident(t, device, torch.Tensor) or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (k, v, kc, vc))
            or torch.cuda.current_stream().cuda_stream != 0
            or torch.cuda.is_current_stream_capturing()):
        return False

    marker = jt.code((1,), "int32", [k, v, kc, vc, index], cuda_src=_STORE)
    jt.sync([marker], False, False)
    return True


def store_cache(original, k, v, k_cache, v_cache, indices, **options):
    # The generic DLPack fallback expects dense sources. Never copy or replace
    # the destinations: it is essential that subsequent layers see these writes.
    k, v, indices = k.contiguous(), v.contiguous(), indices.contiguous()
    if _store_scope.get() and _owners.get() and _write_one(k, v, k_cache, v_cache, indices, options):
        return None
    return original(k, v, k_cache, v_cache, indices, **options)


def single_decode(original, self, q, k, v, layer, forward_batch, save_kv_cache=True):
    """Avoid six GPU scalar reads and the temporary output of the Python loop."""
    batch = forward_batch
    if (_owners.get() and save_kv_cache and k is not None and v is not None
            and os.environ.get("JITTOR_SGLANG_FAST_FULL", "1") != "0"
            and batch.batch_size == 1 and batch.encoder_lens is None
            and not layer.is_cross_attention and not self.use_sliding_window_kv_pool
            and (layer.sliding_window_size is None or layer.sliding_window_size < 0)
            and (layer.tp_q_head_num, layer.tp_k_head_num) in ((8, 2), (16, 4))
            and layer.v_head_dim == layer.qk_head_dim == 256
            and tuple(k.shape) == tuple(v.shape) == (1, layer.tp_k_head_num, 256)
            and q.numel() == layer.tp_q_head_num * 256 and tuple(batch.seq_lens.shape) == (1,)
            and tuple(batch.req_pool_indices.shape) == (1,)):
        import jittor as jt
        import torch

        table = self.req_to_token_pool.req_to_token
        if (jt.flags.no_grad and not jt.flags.keep_graph and (device := q.device).type == "cuda"
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and all(_resident(t, device, torch.Tensor) for t in (k, v, table))
                and torch.cuda.current_stream().cuda_stream == 0
                and not torch.cuda.is_current_stream_capturing()):
            return _single(self, q, k, v, layer, batch, table)
    return original(self, q, k, v, layer, forward_batch, save_kv_cache)


# One block reads all 256-wide cache heads at one *physical* position.
# Lay out the FP32 operands exactly as the GQA repeat_interleave and cast
# would. In particular do not pack the query heads into the matrix row
# dimension: that can change cuBLAS's accumulation order for short queries.
_GATHER_GQA = r"""
__global__ static void gather_decode_gqa(
        const in0_type *key, const in1_type *value,
        const in2_type *table, const in3_type *request,
        const in4_type *query, out0_type *k, out1_type *v, out2_type *q, long long rows, long long width,
        long long slots, int length) {
    const int t = blockIdx.x;
    long long row = request[0];
    if (row < 0) row += rows;
    if (row < 0 || row >= rows) {
        asm volatile("trap;");
        return;
    }
    long long slot = table[row * width + t];
    if (slot < 0) slot += slots;
    if (slot < 0 || slot >= slots) {
        asm volatile("trap;");
        return;
    }
    const int i = threadIdx.x;
    // Scale each of the query heads once, including at length one.
    if (t == 0) {
        #pragma unroll
        for (int j = i; j < 4 * blockDim.x; j += blockDim.x) q[j] = float(query[j]) * 0.0625f;
    }
    const int head = (i / 256) * 4;
    const float a = float(key[slot * blockDim.x + i]);
    const float b = float(value[slot * blockDim.x + i]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int offset = ((head + j) * length + t) * 256 + i % 256;
        k[offset] = a;
        v[offset] = b;
    }
}
gather_decode_gqa<<<out0->shape[2], in0->shape[1] * 256>>>(
    in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out1_p, out2_p, in2->shape[0],
    in2->shape[1], in0->shape[0], out0->shape[2]);
CHECK(0 == cudaGetLastError());
"""


def _gqa_operands(jt, torch, q, kc, vc, table, request, length):
    if (not 0 < length <= 256 or table.ndim != 2
            or length > table.shape[1] or table.shape[0] <= 0
            or tuple(request.shape) != (1,) or q.dtype != torch.bfloat16
            or not q.is_contiguous() or kc.ndim != 3
            or tuple(kc.shape[1:]) not in ((2, 256), (4, 256))
            or q.numel() != kc.shape[1] * 1024
            or tuple(vc.shape) != tuple(kc.shape) or kc.shape[0] <= 0
            or kc.dtype != torch.bfloat16 or vc.dtype != torch.bfloat16
            or table.dtype not in (torch.int32, torch.int64)
            or request.dtype not in (torch.int32, torch.int64)):
        return None
    device = q.device
    if any(not _resident(x, device, getattr(torch, "Tensor", None)) or not x.is_contiguous() for x in (kc, vc, table, request)):
        return None
    heads = kc.shape[1] * 4
    shape = (1, heads, length, 256)
    return jt.code([shape, shape, (1, heads, 1, 256)], ["float32"] * 3, [kc, vc, table, request, q],
                   cuda_src=_GATHER_GQA)


def _short_gqa(sdpa, q, kc, vc, table, request, length, scale):
    # Only entered from the authorized single-token CUDA inference scope.
    # Respect custom SDPA hooks and leave available/required FA engines alone.
    if (not hasattr(q, "device_id") or not 0 < length <= 256
            or os.environ.get("JITTOR_SGLANG_GQA_GATHER", "1") == "0"):
        return None
    import jittor as jt
    import torch
    from jittor.compat.shim.backends import flash_attention
    from jittor.compat.torch.installers.nn.attention import scaled_dot_product_attention
    from jittor.nn.functional import attention
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda

    if (sdpa is not scaled_dot_product_attention or scale != 0.0625
            or not all(hasattr(attention, name) for name in ("_product", "select_kernel", "_opmath_scope"))
            or flash_attention.required()
            or not flash_attention.known_unavailable(256, "bfloat16")
            or cudnn_attention_cuda._library() is not None):
        return None
    operands = _gqa_operands(jt, torch, q, kc, vc, table, request, length)
    if operands is None:
        return None
    return _gqa_math(attention, q, operands)


def _gqa_math(attention, q, operands):
    # Preserve the two FP32 batched GEMMs and softmax of the pinned math
    # backend. No dropout, mask construction or implicit scale adjustment.
    import jittor as jt
    key, value, scaled = operands
    with attention._opmath_scope(q):
        scores = attention._product(scaled, key, trans_b=True)
        options = dict(log=False, zero_all_neg_inf=False, dim=-1)
        kernel = attention.select_kernel("nn.softmax", scores, **options)
        weights = kernel(scores, **options) if kernel is not None else jt.nn.softmax(scores, dim=-1)
        y = attention._product(weights, value).cast("bfloat16")
    return y.reshape(1, -1)


def _single(backend, q, k, v, layer, batch, table):
    from sglang.srt.layers.attention import torch_native_backend as native

    # Keep the official layer's store, including slot translation, scales and
    # reserved-slot handling. Never repeat a write if its implementation fails.
    loc = native.KVWriteLoc(
        batch.out_cache_loc,
        window_locs=native.window_write_locs(backend.runner_ids, backend.swa_out_cache_loc),
    )
    scope = [True]
    token = _store_scope.set(scope)
    try:
        backend.kv_layers.layer(layer.layer_id).store(layer, loc, k, v)
    finally:
        scope.clear()  # A copied context must not authorize a later cache write.
        _store_scope.reset(token)
    # With one request the scheduler sum is that request's complete KV length.
    # GPU-only schedules can omit the sum. Read the live length in that case.
    length = getattr(batch, "seq_lens_sum", None)
    if type(length) is not int or not 0 < length <= table.shape[1]:
        length = int(batch.seq_lens[0].item())
    cache = backend.kv_layers.read(layer.layer_id)
    kc, vc = cache.key(), cache.value()
    result = _short_gqa(native.scaled_dot_product_attention, q, kc, vc, table,
                        batch.req_pool_indices, length, layer.scaling)
    if result is not None:
        owner = _owners.get()
        if getattr(owner, "private_sdpa", None) is True:
            owner.private_sdpa = result
        return result
    slots = table[batch.req_pool_indices[0], :length]
    key = kc[slots].movedim(0, 1)
    value = vc[slots].movedim(0, 1)
    if not q.dtype == key.dtype == value.dtype:
        key, value = key.to(q.dtype), value.to(q.dtype)
    y = native.scaled_dot_product_attention(
        q.reshape(1, -1, 1, 256), key.unsqueeze(0), value.unsqueeze(0),
        attn_mask=None, enable_gqa=True, scale=layer.scaling, is_causal=False,
    )
    return y.reshape(1, -1)


def single_extend(original, self, q, k, v, layer, forward_batch, save_kv_cache=True):
    """For a single prompt without a prefix, use the live K/V directly after storing."""
    owner = _owners.get()
    n = getattr(owner, "rows", 1)
    if (not owner or n <= 1 or not save_kv_cache or k is None or v is None
            or not forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.encoder_lens is not None or layer.is_cross_attention
            or self.use_sliding_window_kv_pool or self.swa_out_cache_loc is not None
            or getattr(layer, "k_scale", None) is not None or getattr(layer, "v_scale", None) is not None
            or (layer.sliding_window_size is not None and layer.sliding_window_size >= 0)
            or (layer.tp_q_head_num, layer.tp_k_head_num) not in ((8, 2), (16, 4))
            or layer.v_head_dim != 256 or layer.qk_head_dim != 256
            or tuple(k.shape) != (n, layer.tp_k_head_num, 256) or tuple(v.shape) != tuple(k.shape)
            or q.numel() != n * layer.tp_q_head_num * 256 or tuple(forward_batch.out_cache_loc.shape) != (n,)):
        return original(self, q, k, v, layer, forward_batch, save_kv_cache)
    import torch
    from sglang.srt.layers.attention import torch_native_backend as native
    from . import _decode_gdn
    if (layer.attn_type == native.AttentionType.ENCODER_ONLY or not _decode_gdn._scope()
            or not q.dtype == k.dtype == v.dtype == torch.bfloat16
            or not q.device == k.device == v.device or q.device.type != "cuda"
            or self.kv_layers.read(layer.layer_id).key().dtype != k.dtype
            or self.kv_layers.read(layer.layer_id).value().dtype != v.dtype):
        return original(self, q, k, v, layer, forward_batch, save_kv_cache)
    scope = [True]
    token = _store_scope.set(scope)
    try:
        self.kv_layers.layer(layer.layer_id).store(
            layer, native.KVWriteLoc(forward_batch.out_cache_loc, window_locs=None), k, v)
    finally:
        scope.clear()
        _store_scope.reset(token)
    def heads(t):
        return t.movedim(0, 1).unsqueeze(0)
    y = native.scaled_dot_product_attention(
        heads(q.view(n, layer.tp_q_head_num, 256)), heads(k), heads(v), attn_mask=None, enable_gqa=True,
        scale=layer.scaling, is_causal=True)
    result = y.squeeze(0).movedim(1, 0).contiguous().view(n, layer.tp_q_head_num * 256)
    if getattr(owner, "private_sdpa", None) is True:
        owner.private_sdpa = result
    return result

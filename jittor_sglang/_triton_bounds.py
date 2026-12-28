"""Bounds for the pinned SGLang attention kernels.

Only the exact reviewed source, launch geometry and current operand layouts
qualify. No values, addresses or decisions about a previous batch are cached.
"""

import os
from contextvars import ContextVar
from hashlib import sha256
from importlib import import_module
from pathlib import Path


def _dense(x, count):
    return x.numel() == count and x._storage_is_contiguous()


def _conv(args, grid):
    # The kernel masks feature lanes and validates the slot before reading
    # or writing conv_state. Strides of size-one batch dimensions are unused.
    a = args
    q, v, h = a["QKV_DIM"], a["V_DIM"], a["NUM_V_HEADS"]
    slots, width, length = a["NUM_STATE_SLOTS"], a["KERNEL_WIDTH"], a["STATE_LEN"]
    if not (0 < h <= v <= q < 2**28 and slots > 0 and 2 <= width <= length + 1
            and a["BLOCK_SIZE"] == 256 and grid == (1, (q + 255) // 256, 1)
            and not a["HAS_BIAS"] and a["conv_bias"] is None
            and a["stride_qkvz_dim"] == a["stride_ba_dim"] == 1):
        return False
    state, weight = a["conv_state"], a["conv_weight"]
    return (tuple(state.shape) == (slots, q, length)
            and tuple(weight.shape) == (q, width)
            and tuple(state._storage_strides()) == (a["stride_state_batch"],
                a["stride_state_dim"], a["stride_state_pos"])
            and tuple(weight._storage_strides()) == (a["stride_weight_dim"], a["stride_weight_width"])
            and _dense(a["mixed_qkvz"], q + v) and _dense(a["mixed_ba"], 2 * h)
            and _dense(a["mixed_qkv"], q) and _dense(a["z"], v)
            and _dense(a["a"], h) and _dense(a["b"], h)
            and _dense(a["conv_state_indices"], 1))


def _recurrent(a, grid):
    # The state is already passed in place under the bridge's overlap rule.
    # This does not remove a guard for a separate indexed input or output.
    h, hv, k, v, bv = a["H"], a["HV"], a["K"], a["V"], a["BV"]
    state = a["h0"]
    if not (0 < h <= hv and hv % h == 0 and 0 < k <= a["BK"]
            and v > 0 and bv > 0 and hv * v * k < 2**30
            and grid == ((v + bv - 1) // bv, hv, 1)
            and 2*h*k + hv*v < 2**30
            and state is a["ht"] and state.numel() > 0
            and len(state.shape) == 4 and tuple(state.shape)[1:] == (hv, v, k)
            and str(a["ssm_state_indices"].dtype).split(".")[-1] in ("int32", "int64")):
        return False
    strides = tuple(state._storage_strides())
    if not (strides[1:] == (v*k, k, 1) and strides[0] >= hv*v*k
            and a["stride_init_state_token"] == a["stride_final_state_token"] == strides[0]):
        return False
    return (_dense(a["mixed_qkv"], 2*h*k + hv*v) and _dense(a["o"], hv*v)
            and _dense(a["a"], hv) and _dense(a["b"], hv)
            and _dense(a["A_log"], hv) and _dense(a["dt_bias"], hv)
            and _dense(a["ssm_state_indices"], 1))


def _gated_norm(a, grid):
    if a.get("Z_IS_3D") and _prefill.get():
        m, h = a["M"], a["Z_HEADS"]
        return (h in (16, 32) and 0 < m <= 65536 and m % h == 0
                and a["ROWS_PER_BLOCK"] == 4 and grid == (m//4, 1, 1)
                and a["BLOCK_N"] == a["N"] == a["stride_x_row"] == a["stride_y_row"] == 128
                and a["stride_z_token"] == 4096 + h * 256 and a["stride_z_head"] == 128
                and a["IS_RMS_NORM"] and not a["QUANT"] and not a["HAS_BIAS"]
                and a["HAS_Z"] and tuple(a["Z"].shape) == (m//h, h, 128)
                and tuple(a["Z"]._storage_strides()) == (4096 + h * 256, 128, 1)
                and _dense(a["X"], m*128) and _dense(a["Y"], m*128)
                and _dense(a["W"], 128) and _dense(a["Rstd"], m))
    # Restrict this rule to one group, contiguous rows, no quantized outputs.
    m, n, block = a["M"], a["N"], a["ROWS_PER_BLOCK"]
    if not (m > 0 and 0 < n <= a["BLOCK_N"] and block > 0 and m*n < 2**30
            and grid == ((m + block - 1) // block, 1, 1)
            and a["IS_RMS_NORM"] and not a["QUANT"] and not a["HAS_BIAS"]
            and a["HAS_Z"] and not a["Z_IS_3D"]
            and a["stride_x_row"] == a["stride_y_row"] == a["stride_z_row"] == n):
        return False
    return (_dense(a["X"], m*n) and _dense(a["Y"], m*n) and _dense(a["W"], n)
            and _dense(a["Z"], m*n) and _dense(a["Rstd"], m))


_compact_inputs = ContextVar("sglang_compact_rope_inputs", default=None)


def _rope_gate(a, grid):
    # Shapes alone cannot establish the bounds of the two indexed loads.
    # Only admit the fresh table, row indices and axes produced together
    # below, during this call to the pinned one-token launcher.
    inputs = _compact_inputs.get()
    if (not inputs or inputs[0] is not a["cos_sin_cache_ptr"]
            or inputs[1] is not a["positions_ptr"]
            or inputs[2] is not a["mrope_axis_map_ptr"]):
        return False
    h, k, d, r = a["NUM_Q_HEADS"], a["NUM_KV_HEADS"], a["HEAD_DIM"], a["ROTARY_DIM"]
    # Token stride terms vanish since the grid has a single token.
    return (0 < h <= 1024 and 0 < k <= 1024 and grid == (1, h+k, 1)
            and 0 < r <= d <= 256 and r % 2 == 0
            and a["HALF_ROTARY"] == r // 2 and a["HEAD_BLOCK"] == d
            and a["ROT_HALF_BLOCK"] == r // 2 and a["HAS_PASS"] == (r < d)
            and a["MROPE"] and a["HAS_GATE"] and not a["ENABLE_PDL"]
            and a["stride_pos_axis"] == 1 and a["stride_cos_t"] == r
            and _dense(inputs[0], 3*r) and _dense(inputs[1], 3) and _dense(inputs[2], r//2)
            and _dense(a["q_gate_ptr"], 2*h*d) and _dense(a["k_ptr"], k*d)
            and _dense(a["q_out_ptr"], h*d) and _dense(a["k_out_ptr"], k*d)
            and _dense(a["gate_out_ptr"], h*d)
            and _dense(a["q_weight_ptr"], d) and _dense(a["k_weight_ptr"], d))


def _sigmoid_gate(a, grid):
    # A single flat row with masked tail lanes. The attention result already
    # aliases its output. The only extra read is the dense gate.
    n = a["hidden_dim"]
    return (os.environ.get("JITTOR_SGLANG_FAST_ROPE_GATE", "1") != "0"
            and 0 < n <= 2**24 and a["BLOCK_H"] == 1024
            and grid == (1, (n + 1023) // 1024, 1)
            and a["HEAD_DIM"] == a["gate_stride_head"] == n
            and not a["QUANT"] and a["s_ptr"] is None and a["q_ptr"] is None
            and a["attn_output_ptr"] is a["output_ptr"]
            and _dense(a["attn_output_ptr"], n) and _dense(a["gate_ptr"], n))


def _l2_prefill(a, grid):
    # Each block masks both the row and feature axes, including a short tail.
    n = a["T"]
    return (type(n) is int and 0 < n < 2**23 and grid == ((n + 15) // 16, 1, 1)
            and a["BT"] == 16 and a["D"] == a["BD"] == 128
            and _dense(a["x"], n*128) and _dense(a["y"], n*128))


def _gate_prefill(a, grid):
    # Only the two explicitly strided projection views may be non-dense.
    rows = grid[0]
    if not (0 < rows <= 65536 and grid == (rows, 1, 2) and a["seq_len"] == 1
            and a["NUM_HEADS"] == 16 and a["BLK_HEADS"] == 8
            and _dense(a["A_log"], 16) and _dense(a["dt_bias"], 16)
            and _dense(a["g"], rows*16) and _dense(a["beta_output"], rows*16)):
        return False
    for key in ("a", "b"):
        x, stride = a[key], a["stride_" + key]
        if not (type(stride) is int and 16 <= stride <= 8192
                and tuple(x.shape) == (rows, 16) and tuple(x._storage_strides()) == (stride, 1)):
            return False
    return True


def _split_prefill(a, grid):
    # Explicitly exclude the indirect token-index path. The plain split
    # reads contiguous 6K rows and masks the 8192-wide tail on all stores.
    rows = grid[0]
    return (0 < rows <= 65536 and grid == (rows, 1, 1)
            and a["FUSE_GATING"] is False and a["NORMALIZE_QK"] is False
            and all(a[name] is None for name in ("g", "beta_output", "A_log", "a", "b",
                                                  "dt_bias", "token_indices"))
            and a["BLOCK_SIZE"] == 8192
            and a["NUM_Q_HEADS"] == a["NUM_K_HEADS"] == a["NUM_V_HEADS"] == 16
            and a["HEAD_Q"] == a["HEAD_K"] == a["HEAD_V"] == 128
            and a["MIXED_QKV_STRIDE_T"] == 6144 and a["MIXED_QKV_STRIDE_D"] == 1
            and _dense(a["mixed_qkv"], rows*6144)
            and all(_dense(a[k], rows*2048) for k in ("q", "k", "v")))


_RULES = (
    ("attention.triton_gdn_fused_proj", "_fused_qkvzba_causal_conv1d_update_contiguous_kernel",
     "1b32ec0f688160aa60b0411ddb71f3b4ae43eeb2d221f647b7ad33f5134ffebd", _conv),
    ("attention.fla.fused_recurrent", "fused_recurrent_gated_delta_rule_packed_decode_kernel",
     "d6e3f4532ac0eae82eb865d52a79867b1640d9a82eece09e0d83e9af95349898", _recurrent),
    ("attention.fla.layernorm_gated", "_layer_norm_fwd_1pass_kernel",
     "b72bf015d48b4c6ce9da2c688220f9e6973ff682a2d215c0d9b2fdc4e7ec233c", _gated_norm),
    ("attention.fused_qk_rmsnorm_rope_gate", "_fused_qk_rmsnorm_rope_gate_kernel",
     "43c2718c3c649b8155e42b74d60b801996a241d9814fc5d06048d27f24e18274", _rope_gate),
    ("elementwise.elementwise", "_fused_sigmoid_mul_kernel",
     "fcf4875cbb12facd215afae9cedb637a399e8e902f1b50fe92f98da1274bfd0c", _sigmoid_gate),
    ("attention.fla.l2norm", "l2norm_fwd_kernel",
     "78472bdbf5889853eb629fdd1eff14a850405cecbcfd65c8781e0cb6724b9f88", _l2_prefill),
    ("attention.linear.fused_gdn_gating", "fused_gdn_gating_kernel",
     "854f24da888e0f01cf89c49459184211c732f92b0af1583081d072cdc8ef7275", _gate_prefill),
    ("attention.triton_gdn_fused_proj", "fused_qkv_split_gdn_prefill_kernel",
     "1b32ec0f688160aa60b0411ddb71f3b4ae43eeb2d221f647b7ad33f5134ffebd", _split_prefill),
)


def _matches_source(kernel, mod, name, path):
    fn = getattr(kernel, "fn", None)
    code = getattr(fn, "__code__", None)
    return (code is not None and fn.__module__ == mod.__name__
            and fn.__name__ == name and code.co_name == name
            and Path(code.co_filename).resolve() == path.resolve())


_rope_kernel = _gate_kernel = None


def install():
    from jittor.compat.triton import backend
    global _rope_kernel, _gate_kernel
    register = getattr(backend, "register_bounded_kernel", None)
    if register is None:
        return
    for module, name, digest, check in _RULES:
        mod = import_module("sglang.kernels.ops." + module)
        path = Path(mod.__file__)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            continue
        kernel = getattr(mod, name, None)
        if _matches_source(kernel, mod, name, path):
            register(kernel, check)
            if check is _rope_gate:
                _rope_kernel = (mod, name, kernel, kernel.fn.__code__)
            elif check is _sigmoid_gate:
                _gate_kernel = (mod, name, kernel, kernel.fn.__code__)


def _intact(registered):
    if not registered:
        return False
    mod, name, kernel, code = registered
    return getattr(mod, name, None) is kernel and getattr(kernel.fn, "__code__", None) is code


def eager_decode(original, *args, **kwargs):
    # SGLang's eager runner changes the ForwardBatch every step. Native auto
    # capture cannot replay external Triton writes, yet it walks the changing
    # batch before and after each call. Limit the flag to this invocation.
    import jittor as jt

    with jt.flag_scope(auto_graph_replay=0):
        return original(*args, **kwargs)


# SGLang's unrounded BF16 JIT SiLU path uses the two approximate PTX
# instructions below. Round only the product, not the intermediate SiLU.
# Use the current Jittor stream, avoiding two synchronous DLPack exports.
# Inputs are [gate..., up...] within each row. The compiler eliminates
# row indexing for single-row decode, which retains its original kernel.
_SILU_TEMPLATE = r"""
__global__ static void gate_mul(const in0_type *x, out0_type *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int width = ROW_WIDTH;
    const int j = INPUT_INDEX;
    const float a = float(x[j]), up = float(x[width + j]);
    float e, reciprocal;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * a));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(1.0f + e));
    y[i] = out0_type((a * reciprocal) * up);
}
gate_mul<<<(out0->num + 255) / 256, 256>>>(in0_p, out0_p, out0->num);
CHECK(0 == cudaGetLastError());
"""


_prefill = ContextVar("sglang_single_prefill", default=False)


def eager_extend(original, self, forward_batch, pp_proxy_tensors=None):
    """Skip automatic host-state traversal for plain eager Qwen3.5 prefill."""
    import sys
    q = sys.modules.get("sglang.srt.models.qwen3_5")
    eager = sys.modules.get("sglang.srt.model_executor.runner.eager_runner")
    runner = self.model_runner
    b = forward_batch
    if (q is None or eager is None or type(runner.model) is not q.Qwen3_5ForConditionalGeneration
            or b.forward_mode is not eager.ForwardMode.EXTEND or b.batch_size != 1
            or b.spec_info is not None or pp_proxy_tensors is not None
            or b.input_embeds is not None or any(item is not None for item in (b.mm_inputs or ()))
            or getattr(runner, "enable_lora", False) or q.get_parallel().tp_size != 1
            or eager.is_cp_active(b) or os.environ.get("JITTOR_SGLANG_FAST_PREFILL") == "0"):
        return original(self, b, pp_proxy_tensors)
    token = _prefill.set(True)
    try:
        from . import _decode_norm
        return _decode_norm.eager_decode(original, self, b, pp_proxy_tensors)
    finally:
        _prefill.reset(token)


_SILU = _SILU_TEMPLATE.replace("ROW_WIDTH", "n").replace("INPUT_INDEX", "i")
_SILU_ROWS = _SILU_TEMPLATE.replace("ROW_WIDTH", "6144").replace(
    "INPUT_INDEX", "i + (i / width) * width"
)


def silu_decode(original, self, x):
    import jittor as jt
    import torch
    if (jt.flags.no_grad and x.ndim == 2 and x.shape[0] == 1
            and 0 < x.shape[1] <= 2**24 and x.shape[1] % 32 == 0
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.device.type == "cuda" and not torch.version.hip):
        return jt.code((1, x.shape[1] // 2), x.dtype, [x], cuda_src=_SILU)
    if (_prefill.get() and jt.flags.no_grad and not jt.flags.keep_graph and x.ndim == 2
            and 1 < x.shape[0] <= 4096 and x.shape[1] == 12288
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.device.type == "cuda" and not torch.version.hip):
        return jt.code((x.shape[0], 6144), x.dtype, [x], cuda_src=_SILU_ROWS)
    return original(self, x)


_GATHER = r"""
__global__ static void compact_rope(
        const in0_type *table, const in1_type *pos, out0_type *rows,
        out1_type *index, long long count, int width) {
    const int axis = blockIdx.x;
    const long long row = pos[axis];
    const int col = threadIdx.x;
    if (col == 0) index[axis] = axis;
    if (col < width) {
        // Padding lanes read zero, just like the zero-initialized guard.
        rows[axis * width + col] = (row >= 0 && row < count)
            ? table[row * width + col] : out0_type(0);
    }
}
compact_rope<<<in1->num, 256>>>(in0_p, in1_p, out0_p, out1_p,
                                 in0->shape[0], in0->shape[1]);
CHECK(0 == cudaGetLastError());
"""


_GATHER_AXES = r"""
__global__ static void compact_mrope(
        const in0_type *table, const in1_type *pos, const in2_type *axes,
        out0_type *rows, out1_type *index, out2_type *mapped,
        long long count, int width) {
    const int axis = blockIdx.x;
    const int col = threadIdx.x;
    if (col == 0) index[axis] = axis;
    if (col < width) {
        const long long row = pos[axis];
        rows[axis * width + col] = (row >= 0 && row < count)
            ? table[row * width + col] : out0_type(0);
    }
    if (axis == 0 && col < width / 2) {
        // The padded positions buffer returns index zero outside [0, 3).
        const long long src = axes[col];
        mapped[col] = (src >= 0 && src < 3) ? src : 0;
    }
}
compact_mrope<<<3, 256>>>(in0_p, in1_p, in2_p, out0_p, out1_p, out2_p,
                           in0->shape[0], in0->shape[1]);
CHECK(0 == cudaGetLastError());
"""


def compact_rope(original, q_gate, k, q_weight, k_weight, cos_sin_cache,
                 positions, eps, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                 has_gate=True, mrope_axis_map=None):
    """Keep only active RoPE rows on device for a one-token CUDA decode."""
    import torch
    import jittor as jt

    t = cos_sin_cache
    if (_prefill.get() and q_gate.ndim == 2 and q_gate.shape[0] > 1
            and has_gate and (num_q_heads, num_kv_heads, head_dim, rotary_dim, eps)
            in ((8, 2, 256, 64, 1e-6), (16, 4, 256, 64, 1e-6)) and _intact(_rope_kernel)
            and not _rope_kernel[0].current_arch().supports_pdl
            and os.environ.get("JITTOR_SGLANG_INLINE_ROPE", "1") != "0"):
        from . import _decode_gdn, _decode_rope
        scope = _decode_gdn._scope()
        if scope and scope.rows == q_gate.shape[0]:
            result = _decode_rope.rope(jt, torch, q_gate, k, q_weight, k_weight, t,
                                       positions, mrope_axis_map)
            if result is not None:
                return result
    if (q_gate.shape[0] == 1 and tuple(positions.shape) in ((1,), (3, 1))
            and t.ndim == 2 and t.shape[0] >= 4096 and t.shape[1] == rotary_dim
            and 0 < rotary_dim <= 256 and t.dtype == torch.float32
            and positions.dtype in (torch.int32, torch.int64)
            and t.is_contiguous()
            and (positions.ndim == 1 or positions.stride(1) == 1)
            and t.device.type == "cuda" and positions.device == t.device
            and jt.flags.no_grad):
        # Preserve MRoPE axis selection, including repeated and non-monotonic
        # positions. Do not cache rows across steps or copy indices to the CPU.
        if (os.environ.get("JITTOR_SGLANG_FAST_ROPE_GATE", "1") != "0"
                and positions.ndim == 2 and has_gate and rotary_dim % 2 == 0
                and mrope_axis_map is not None and mrope_axis_map.device == t.device
                and tuple(mrope_axis_map.shape) == (rotary_dim // 2,)
                and mrope_axis_map.dtype in (torch.int32, torch.int64)
                and mrope_axis_map.is_contiguous()):
            from . import _decode_gdn, _decode_rope
            if ((num_q_heads, num_kv_heads, head_dim, rotary_dim, eps) in ((8, 2, 256, 64, 1e-6), (16, 4, 256, 64, 1e-6))
                    and os.environ.get("JITTOR_SGLANG_INLINE_ROPE", "1") != "0"
                    and _intact(_rope_kernel) and _decode_gdn._scope()
                    and not _rope_kernel[0].current_arch().supports_pdl):
                result = _decode_rope.rope(jt, torch, q_gate, k, q_weight, k_weight, t, positions,
                                           mrope_axis_map)
                if result is not None:
                    return result
            inputs = list(jt.code(
                [(3, rotary_dim), (3, 1), (rotary_dim // 2,)],
                [t.dtype, positions.dtype, mrope_axis_map.dtype],
                [t, positions.contiguous(), mrope_axis_map], cuda_src=_GATHER_AXES,
            ))
            token = _compact_inputs.set(inputs)
            try:
                return original(q_gate, k, q_weight, k_weight, inputs[0], inputs[1],
                                eps, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                                has_gate=has_gate, mrope_axis_map=inputs[2])
            finally:
                inputs.clear()
                _compact_inputs.reset(token)
        t, positions = jt.code(
            [(positions.numel(), rotary_dim), tuple(positions.shape)],
            [t.dtype, positions.dtype], [t, positions.contiguous()], cuda_src=_GATHER,
        )
    return original(q_gate, k, q_weight, k_weight, t, positions, eps, num_q_heads,
                    num_kv_heads, head_dim, rotary_dim, has_gate=has_gate,
                    mrope_axis_map=mrope_axis_map)

"""Single-row Gated DeltaNet input preparation for the pinned CUDA backend.

The three launchers are the original Triton kernels. Scratch stays within
one step. Only the private grouped path can also reuse Z and recurrent output.
"""
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import threading

from . import _triton_bounds, _decode_views
from ._decode_norm import _DecodeOwners, _owners

_BACKENDS = (
    ("gdn_backend", "663e7d1223f573a081f259b70b3132b7487862eec9955de3afb9f2045e62ec2d"),
    ("kernels.gdn_triton", "388bfb37af20462c7f535889fd9bcf0c5a54533903c93acda51f28caa7178479"),
)


@lru_cache(maxsize=1)
def _reviewed():
    modules = []
    for name, digest in _BACKENDS:
        mod = import_module("sglang.srt.layers.attention.linear." + name)
        path = Path(mod.__file__)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            return None
        modules.append(mod)
    for name, symbol, digest, _ in _triton_bounds._RULES[:3]:
        mod = import_module("sglang.kernels.ops." + name)
        path = Path(mod.__file__)
        kernel = getattr(mod, symbol, None)
        if (not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest
                or not _triton_bounds._matches_source(kernel, mod, symbol, path)):
            return None
        modules.append(kernel)
    # Source hashes do not detect class-level dispatch plugins. Keep the
    # reviewed identities so a later replacement restores normal dispatch.
    gdn, triton = modules[:2]
    for mod, cls in ((gdn, gdn.GDNKernelDispatcher), (triton, triton.TritonGDNKernel)):
        fn = cls.packed_decode
        code = getattr(fn, "__code__", None)
        if (code is None or code.co_name != "packed_decode"
                or Path(code.co_filename).resolve() != Path(mod.__file__).resolve()):
            return None
        modules.append(fn)
    return tuple(modules)


def _scope():
    owner = _owners.get()
    if (not owner or not isinstance(owner, _DecodeOwners) or owner.busy
            or owner.worker is not threading.current_thread()
            or os.environ.get("JITTOR_SGLANG_GDN_PREP", "1") == "0"):
        return None
    import jittor as jt
    import torch
    from jittor._runtime import graph_replay, step_capture

    stream = torch.cuda.current_stream()
    if (not jt.flags.use_cuda or not jt.flags.no_grad or jt.flags.keep_graph
            or jt.core.graph_capture_active() or step_capture.active()
            or getattr(graph_replay._capture_state, "stack", ())
            or torch.version.hip or stream.cuda_stream != 0
            or stream.device.index != torch.cuda.current_device()
            or (owner.stream is not None and owner.stream is not stream)
            or torch.cuda.is_current_stream_capturing()):
        return None
    # The SGLang worker enters its own logical stream. Pin scratch to that
    # object, even when two logical streams share Jittor's physical stream.
    owner.stream = stream
    return owner


def _heads(layer):
    return layer.conv_weights.shape[0] // 128 - 32


def _standard(layer, batch, backend, metadata, modules):
    gdn, triton = modules[:2]
    disp = backend.kernel_dispatcher
    # Preserve diagnostic/reference execution, optional ReplaySSM and custom
    # dispatchers. Let the official first invocation perform its own logging.
    return (type(backend) is gdn.GDNAttnBackend and type(disp) is gdn.GDNKernelDispatcher
            and disp.supports_packed_decode and type(disp.decode_kernel) is triton.TritonGDNKernel
            and type(disp).packed_decode is modules[5]
            and type(disp.decode_kernel).packed_decode is modules[6]
            and "packed_decode" not in vars(disp) and "packed_decode" not in vars(disp.decode_kernel)
            and gdn._fused_decode_proj_conv_logged and not gdn._fused_decode_log_layer_hits
            and not gdn._fused_decode_verify_real_tensors and not backend.enable_mis
            and batch.batch_size == 1 and batch.forward_mode.is_decode()
            and metadata.replayssm_write_pos is None and metadata.replayssm_force_flush is None
            and layer.bias is None and layer.activation in ("silu", "swish")
            and layer.q_dim == layer.k_dim == 2048 and layer.v_dim == 128 * layer.num_v_heads
            and layer.num_v_heads in (16, 32) and layer.head_k_dim == layer.head_v_dim == 128)


def _layout(x, device, dtype, shape, tensor):
    if x.dtype is not dtype or tuple(x.shape) != shape or not x._storage_is_contiguous():
        return False
    # The canonical CUDA Tensor's device property creates a Python device
    # object from these two fields. Preserve the public query for subclasses
    # and operands without explicit placement.
    if type(x) is tensor and x.placement_backend == 1:
        return x.device_id == device.index and not getattr(x, "_jittor_torch_meta", False)
    return x.device == device


def _eligible(layer, qz, ba, state, indices, device, torch):
    if (device.type != "cuda" or device.index != torch.cuda.current_device()
            or state.replayssm_d is not None or state.replayssm_k is not None
            or state.replayssm_g is not None):
        return False
    bf, fp, tensor = torch.bfloat16, torch.float32, torch.Tensor
    h = layer.num_v_heads
    qkv = 4096 + 128 * h
    temporal = state.temporal
    shape = tuple(temporal.shape)
    return (_layout(qz, device, bf, (1, qkv + h*128), tensor)
            and _layout(ba, device, bf, (1, 2*h), tensor)
            and _layout(layer.conv_weights, device, bf, (qkv, 4), tensor)
            and _layout(layer.A_log, device, fp, (h,), tensor)
            and _layout(layer.dt_bias, device, bf, (h,), tensor)
            and _layout(indices, device, torch.int32, (1,), tensor)
            and len(shape) == 4 and 0 < shape[0] < 8192 and shape[0] * h * 128 * 128 < 2**31
            and _layout(temporal, device, fp, (shape[0], h, 128, 128), tensor)
            and _layout(state.conv[0], device, bf, (shape[0], qkv, 3), tensor))


@lru_cache(maxsize=1)
def _bridge():
    """Identify the original Jittor bridge and Triton grid launcher."""
    import jittor as jt
    import triton
    from jittor.compat.triton import activate_bridge, backend

    cls = triton.runtime.jit.JITFunction
    run, grid = cls.run, cls.__getitem__
    # functools.wraps preserves the bridge name. Require its real code too.
    code = getattr(run, "__code__", None)
    if (code is None or code.co_name != "_bridge_run"
            or not any(item is code for item in activate_bridge.__code__.co_consts)
            or not hasattr(run, "_jittor_orig")
            or getattr(grid, "__module__", None) != "triton.runtime.jit"
            or getattr(grid, "__code__", None) is None
            or grid.__code__.co_filename != triton.runtime.jit.__file__):
        return None
    return cls, run, grid, jt.Var, backend


def _launch(kernel, grid, first, arguments):
    # The three reviewed kernels receive Vars and already have a complete
    # keyword mapping. Avoid a grid lambda, kwargs unpack/repack and Var scan.
    # backend.run still selects/restores the device, records the graph barrier,
    # checks all current inputs and submits their producers before launch.
    bridge = _bridge()
    if bridge:
        cls, run, getitem, var, backend = bridge
        if (type(kernel) is cls and cls.run is run and cls.__getitem__ is getitem
                and "run" not in vars(kernel) and isinstance(first, var)):
            return backend.run(kernel, (), arguments, grid)
    return kernel[grid](**arguments)


# One entry per worker. A dense group owns only an ABI and launch
# metadata. Its parameter cells are erased after each submission. No
# activations, addresses, scratch or per-request decisions live here.
_last_recipe = threading.local()


def _compatible(owner, modules, gate, device, state, torch, heads=16):
    if (not owner.reuse_recipe or device.type != "cuda"
            or device.index != torch.cuda.current_device()
            or state.replayssm_d is not None or state.replayssm_k is not None
            or state.replayssm_g is not None):
        return None
    entry = getattr(_last_recipe, "entry", None)
    if (entry is not None and entry[0] is modules and entry[1] == device.index
            and entry[2] == gate.eps and entry[3] == gate.activation
            and (entry[5] if len(entry) > 5 else 16) == heads):
        return entry[4]
    return None


def forward_decode(original, self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
    owner = _scope() if type(mixed_qkv) is tuple and len(mixed_qkv) == 2 else None
    if owner is not None:
        import torch

        modules = _reviewed()
        metadata = self.forward_metadata
        if modules and _standard(layer, forward_batch, self, metadata, modules):
            qz, ba = mixed_qkv
            states = _decode_views.layer_state(self, layer.layer_id, owner, torch)
            indices = metadata.mamba_cache_indices
            device = qz.device
            slot = getattr(owner, "chain", None)
            private = slot is not None and slot[0] is layer and slot[2] is None
            recipe = (_compatible(owner, modules, slot[1], device, states, torch, layer.num_v_heads)
                      if private else None)
            if (recipe is not None and _heads(layer) == layer.num_v_heads) or _eligible(layer, qz, ba, states, indices, device, torch):
                owner.busy = True
                try:
                    y = None
                    if private:
                        y = _group(owner, modules, layer, qz, ba, states, indices,
                                   slot[1], device, recipe)
                        if recipe is not None and y is None:
                            # Declined before enqueue. Repeat the full eligibility
                            # check before considering any other launch path.
                            _last_recipe.entry = None
                            if not _eligible(layer, qz, ba, states, indices, device, torch):
                                return original(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)
                    if y is None:
                        out, z = _pair(owner, modules, layer, qz, ba, states, indices)
                    else:
                        slot[2] = y
                        # Preserve the private backend return contract.
                        _, _, _, z, out, _ = owner.scratch[("chain", device.index, layer.num_v_heads)]
                    # No fallbacks after the first state write.
                    self._track_mamba_state_decode(
                        forward_batch, states.conv[0], states.temporal, indices, layer.layer_id
                    )
                    return out, z
                finally:
                    owner.busy = False
    return original(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)


def _pair(owner, modules, layer, qz, ba, states, indices):
    import torch
    from jittor.compat.triton import backend

    device = qz.device
    conv, recurrent = modules[2:4]
    state, memory = states.conv[0], states.temporal
    h = _heads(layer)
    key = ("conv", device.index, h)
    if key not in owner.scratch:
        owner.scratch[key] = tuple(torch.empty((1, n), device=device, dtype=qz.dtype)
                                   for n in (4096 + h*128, h, h))
    qkv, b, a = owner.scratch[key]
    # Both values escape the attention module. A hook may retain them.
    z = torch.empty((1, h, 128), device=device, dtype=qz.dtype)
    out = torch.empty((1, 1, h, 128), device=device, dtype=qz.dtype)
    weight, decay, bias = layer.conv_weights, layer.A_log, layer.dt_bias
    prepare = (getattr(backend, "prepared_operands", None)
               if os.environ.get("JITTOR_TRITON_FAST_DECODE_INPUTS") == "1" else None)
    # Submit both sets of producers together, on the same scheduler stream.
    # The recurrence consumes the live output of the first Triton launch.
    with prepare([qkv, z, b, a, qz, ba, state, weight, indices, decay, bias, out, memory]) if prepare else nullcontext():
        first, second = _pair_args(layer, qz, ba, state, memory, indices, qkv, z, b, a, out)
        _launch(conv, (1, qkv.shape[1] // 256), qkv, first)
        _launch(recurrent, (4, h), qkv, second)
    return out.transpose(0, 1), z


def gated_output(layer, x, z):
    """Specialization of the pinned 16 x 128, unquantized RMSNorm launcher."""
    owner = _scope()
    if owner is None:
        return None
    import torch
    from sglang.kernels.ops.attention.fla import layernorm_gated as norm

    modules = _reviewed()
    device = x.device
    if (not modules or device.index != torch.cuda.current_device()
            or tuple(layer.weight.shape) != (128,) or layer.weight.stride(0) != 1
            or layer.activation != "swish" or norm.is_arch_support_pdl()
            or norm.calc_rows_per_block(16, device) != 1):
        return None
    owner.busy = True
    try:
        key = ("rstd", device.index)
        if key not in owner.scratch:
            owner.scratch[key] = torch.empty((16,), dtype=torch.float32, device=device)
        y = torch.empty_like(x)
        _launch(modules[4], (16, 1), x, _gate_args(layer, x, y, z, owner.scratch[key]))
        return y
    finally:
        owner.busy = False


def _gate_args(layer, x, y, z, rstd):
    return dict(
        X=x, Y=y, W=layer.weight, B=None, Z=z, Mean=None, Rstd=rstd,
        stride_x_row=128, stride_y_row=128, stride_z_row=128, stride_z_token=0,
        stride_z_head=0, M=rstd.shape[0], N=128, eps=layer.eps, BLOCK_N=128, ROWS_PER_BLOCK=1,
        HAS_BIAS=False, HAS_Z=True, Z_IS_3D=False, Z_HEADS=1, NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True, num_warps=1, ACTIVATION=layer.activation,
    )


def _pair_args(layer, qz, ba, state, memory, indices, qkv, z, b, a, out):
    weight, decay, bias = layer.conv_weights, layer.A_log, layer.dt_bias
    h = _heads(layer)
    q_stride, q_dim = qz._storage_strides()
    ba_stride, ba_dim = ba._storage_strides()
    slot, channel, pos = state._storage_strides()
    w_dim, w_width = weight._storage_strides()
    index_stride = indices.stride(0)
    first = dict(
        mixed_qkv=qkv, z=z, b=b, a=a, mixed_qkvz=qz, mixed_ba=ba, conv_state=state,
        conv_weight=weight, conv_bias=None, conv_state_indices=indices,
        stride_qkvz_batch=q_stride, stride_qkvz_dim=q_dim,
        stride_ba_batch=ba_stride, stride_ba_dim=ba_dim,
        stride_state_batch=slot, stride_state_dim=channel, stride_state_pos=pos,
        stride_weight_dim=w_dim, stride_weight_width=w_width, stride_state_indices=index_stride,
        QKV_DIM=4096 + 128*h, V_DIM=128*h, NUM_V_HEADS=h, NUM_STATE_SLOTS=state.shape[0],
        STATE_LEN=3, KERNEL_WIDTH=4, HAS_BIAS=False, SILU_ACTIVATION=True,
        PAD_SLOT_ID=-1, BLOCK_SIZE=256, num_warps=8, num_stages=2,
    )
    pitch = memory.stride(0)
    second = dict(
        mixed_qkv=qkv, a=a, b=b, A_log=decay, dt_bias=bias, o=out, h0=memory, ht=memory,
        ssm_state_indices=indices, scale=128 ** -0.5, stride_mixed_qkv_tok=4096 + 128*h,
        stride_a_tok=h, stride_b_tok=h, stride_init_state_token=pitch,
        stride_final_state_token=pitch, stride_indices_seq=index_stride,
        H=16, HV=h, K=128, V=128, BK=128, BV=32, SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=True, num_warps=1, num_stages=3,
    )
    return first, second


def _output_buffer(torch, device, dtype, width=2048):
    # Eager private row. Honor an explicit CUDA placement and use Jittor's
    # native EmptyOp. The leaf must be fresh and remain externally writable.
    import jittor as jt
    core = jt.core
    place = core._current_tensor_placement()
    if (place is not None and place[0] == 1 and place[1] == device.index
            and core._get_autograd_policy() == 3 and jt.flags.no_grad
            and not jt.flags.keep_graph and not core.graph_capture_active()
            and device.index == core.current_device() and dtype is torch.bfloat16
            and os.environ.get("JITTOR_COMPAT_INFERENCE_EMPTY") != "0"
            and os.environ.get("JITTOR_COMPAT_FAST_DECODE_EMPTY") != "0"):
        token = core._set_tensor_frontend_type(torch.Tensor)
        try:
            y = core.ops.empty((1, width), dtype._jittor_compute_name)
            y._jittor_torch_ext_mutable = True
            return y
        finally:
            core._reset_tensor_frontend_type(token)
    return torch.empty((1, width), device=device, dtype=dtype)


def _group(owner, modules, layer, qz, ba, states, indices, gate, device=None, recipe=None):
    """Launch conv, recurrence and gate on the same stream, with fresh output."""
    import torch
    from jittor.compat.triton import backend

    if device is None:
        device = qz.device
    h = _heads(layer)
    key = ("chain", device.index, h)
    if key not in owner.scratch:
        # No intermediate can escape the single-row attention call. The
        # projected output is a new allocation, including on a cache hit.
        owner.scratch[key] = tuple(
            torch.empty(shape, device=device, dtype=qz.dtype)
            for shape in ((1, 4096 + h*128), (1, h), (1, h), (1, h, 128), (1, 1, h, 128))
        ) + (torch.empty((h,), device=device, dtype=torch.float32),)
    qkv, b, a, z, out, rstd = owner.scratch[key]
    y = _output_buffer(torch, device, qz.dtype, h * 128)
    state, memory = states.conv[0], states.temporal
    tensors = (qkv, z, b, a, qz, ba, state, layer.conv_weights, indices,
               layer.A_log, layer.dt_bias, out, memory, y, gate.weight, rstd)
    if recipe is not None:
        # bind() verifies exact class, device, dtype, dense shape and
        # every stride before launch, including singleton strides. Preserve
        # meta rejection separately. All grids and other scalars are static.
        if (recipe.layout is None or any(getattr(t, "_jittor_torch_meta", False)
                                         for t in tensors)):
            return None
        if owner.rows == 1 and owner.busy and owner.stream is not None:
            from ._decode_packet import submit
            result = submit(recipe, backend, device.index, tensors)
            if result is not None:
                return result
        return y if backend.try_group(recipe, device.index, tensors) else None
    # Within this single-token step only buffer identities vary between
    # layers. Include all non-constant launch parameters in the recipe key.
    key = ("group", h, device.index, tuple(map(id, modules[2:5])), gate.eps, gate.activation,
           state.shape[0], tuple(state._storage_strides()), tuple(layer.conv_weights._storage_strides()),
           tuple(qz._storage_strides()), tuple(ba._storage_strides()),
           indices.stride(0), memory.stride(0))
    group = owner.scratch.get(key)
    if group is None:
        first, second = _pair_args(layer, qz, ba, state, memory, indices, qkv, z, b, a, out)
        calls = ((modules[2], (1, qkv.shape[1] // 256), first), (modules[3], (4, h), second),
                 (modules[4], (h, 1), _gate_args(gate, out, y, z, rstd)))
        bind_dense = getattr(backend, "bind_dense_group", None)
        if bind_dense is not None:
            # Each predicate reads only shape, strides, dtype, repeated slots
            # and the scalar launch recipe. Never opt in indexed RoPE checks.
            group = bind_dense(calls, tensors, device.index, (
                _triton_bounds._conv, _triton_bounds._recurrent, _triton_bounds._gated_norm))
        else:
            group = backend.bind_group(calls, tensors, device.index)
        if group is None:
            return None
        owner.scratch[key] = group
    if backend.try_group(group, device.index, tensors):
        if (getattr(owner, "reuse_recipe", False) and getattr(group, "layout", None)
                and type(gate.eps) is float and type(gate.activation) is str):
            _last_recipe.entry = (modules, device.index, gate.eps, gate.activation, group, h)
        return y
    return None


@lru_cache(maxsize=1)
def _reviewed_model():
    q = import_module("sglang.srt.models.qwen3_5")
    path = Path(q.__file__)
    if (path.is_file() and sha256(path.read_bytes()).hexdigest()
            == "aad0f8801099d8a95855026524fec0bd5248ce774dbdb40e23c73c59fcee2e9d"):
        return (q, q.RadixLinearAttention.forward, q.RMSNormGated.forward,
                q.RMSNormGated.forward_triton, q.RMSNormGated.forward_cuda)
    return None


def _private_gate(model, batch, hidden, modules):
    from ._decode_norm import _observed
    reviewed = _reviewed_model()
    bridge = _bridge()
    if not bridge or not reviewed:
        return False
    q, attention, norm_dispatch, triton_forward, cuda_forward = reviewed
    rows = getattr(_owners.get(), 'rows', 1)
    if rows > 1:
        if (not _triton_bounds._prefill.get() or rows % 64 or rows > 2048
                or not batch.logical_forward_mode.is_extend_without_speculative()
                or not batch.forward_mode.is_extend_without_speculative()
                or os.environ.get("JITTOR_SGLANG_PROMPT_BLOCK") == "0"):
            return False
    elif not batch.forward_mode.is_decode() or not batch.logical_forward_mode.is_decode():
        return False
    if (type(model) is not q.Qwen3_5GatedDeltaNet
            or not q._gdn_decode_fused_proj_conv or q._use_aiter
            or batch.batch_size != 1 or not isinstance(hidden, bridge[3])
            or hidden.ndim != 2 or hidden.shape[0] != rows
            or type(model.attn) is not q.RadixLinearAttention
            or type(model.norm) is not q.RMSNormGated
            or type(model.attn).forward is not attention
            or type(model.norm).forward is not norm_dispatch
            or type(model.norm).forward_triton is not triton_forward
            or type(model.norm).forward_cuda is not cuda_forward
            or model.attn_tp_size != 1 or model.num_v_heads not in (16, 32)
            or _observed(model.attn) or _observed(model.norm)
            or _observed(model.in_proj_qkvz) or _observed(model.in_proj_ba)
            or "forward" in vars(model.attn) or "forward" in vars(model.norm)
            or "forward_cuda" in vars(model.norm) or "forward_triton" in vars(model.norm)
            or os.environ.get("JITTOR_SGLANG_FAST_GDN", "1") == "0"):
        return False
    cls, run, grid, _, backend = bridge
    if (not hasattr(backend, "bind_group") or cls.run is not run or cls.__getitem__ is not grid
            or any(type(k) is not cls or "run" in vars(k) for k in modules[2:5])):
        return False
    import torch
    from sglang.kernels.ops.attention.fla import layernorm_gated as norm

    from sglang.kernels import fused_op
    gate = model.norm
    method = getattr(gate, "_forward_method", None)
    if (fused_op._trace_enabled or fused_op.get_fused_op_backend() is not None
            or getattr(method, "__self__", None) is not gate
            or getattr(method, "__func__", None) is not type(gate).forward_cuda):
        return False
    device = hidden.device
    return (gate.bias is None and gate.group_size is None and gate.norm_before_gate
            and gate.activation == "swish" and not norm.is_arch_support_pdl()
            and hidden.dtype == torch.bfloat16 and device.type == "cuda"
            and _layout(gate.weight, device, torch.bfloat16, (128,), torch.Tensor)
            and norm.calc_rows_per_block(rows * model.num_v_heads, device) == (4 if rows > 1 else 1))


def grouped_forward(original, self, hidden_states, forward_batch):
    """Keep the real projections and SGLang routing, fuse only private handoffs."""
    owner = _owners.get()
    # Only record the private handoff here. forward_decode checks the
    # current stream and capture state after the actual projections, before
    # any scratch use. If that check fails, use the ordinary norm below.
    if (not owner or not isinstance(owner, _DecodeOwners) or owner.busy
            or owner.worker is not threading.current_thread()
            or owner.group_enabled is False
            or (owner.group_enabled is None and (
                os.environ.get("JITTOR_SGLANG_GROUP_GDN", "1") == "0"
                or os.environ.get("JITTOR_SGLANG_GDN_PREP", "1") == "0"))):
        return original(self, hidden_states, forward_batch)
    modules = _reviewed()
    if not modules or not _private_gate(self, forward_batch, hidden_states, modules):
        return original(self, hidden_states, forward_batch)
    from ._decode_block import block
    result = block(owner, self, forward_batch, hidden_states, modules)
    if result is not None:
        return result
    if owner.rows > 1:
        return original(self, hidden_states, forward_batch)
    qz, ba = self._forward_input_proj(hidden_states)
    # The backend may decline this optimization. Never retry the projection
    # or state write. On a cold plan use the exact pinned eager path instead.
    slot = [self.attn, self.norm, None]
    previous = getattr(owner, "chain", None)
    owner.chain = slot
    try:
        values = self.attn(forward_batch, mixed_qkv=(qz, ba), a=ba, b=ba)
    finally:
        owner.chain = previous
    y = slot[2]
    if y is None:
        out, z = values
        output_shape = (*z.shape[:-2], z.shape[-2] * z.shape[-1])
        out = out.reshape(-1, out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        if out.shape != z.shape:
            padded = z.new_zeros(z.shape)
            padded[:out.shape[0], :] = out
            out = padded
        y = self.norm(out, z).reshape(*output_shape)
    return self.out_proj(y)[0]

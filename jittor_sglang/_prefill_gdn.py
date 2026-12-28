"""Single-request, whole-chunk Qwen3.5 GDN prefill on Jittor's CUDA stream.

Reuse only the original kernels populated by a real SGLang warmup. Do not
capture graphs or retain any input, output or state pointer across calls.
"""
import ctypes
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from . import _decode_gdn as gd
from ._decode_norm import _owners
from ._triton_bounds import _prefill


@lru_cache(maxsize=1)
def _sources():
    sources = []
    bridge = gd._bridge()
    if not bridge:
        return None
    for name, symbol, digest in _KERNELS:
        module = import_module("sglang.kernels.ops." + name)
        file = Path(module.__file__)
        if sha256(file.read_bytes()).hexdigest() != digest:
            return None
        obj = getattr(module, symbol, None)
        chain = [(module, symbol, obj)]
        for _ in range(4):
            if type(obj) is bridge[0]:
                break
            ref = getattr(obj, 'fn', None)
            chain.append((obj, 'fn', ref))
            obj = ref
        if (type(obj) is not bridge[0] or obj.fn.__name__ != symbol
                or Path(obj.fn.__code__.co_filename).resolve() != file.resolve()):
            return None
        chain.extend(((obj, "fn", obj.fn), (obj.fn, "__code__", obj.fn.__code__)))
        sources.append((obj, chain))
    return sources


def _policy(backend, jt, torch, device):
    return (backend._can_prepare(jt, torch.cuda) and not backend._prepared.get()
            and not backend._stats_on() and backend._fast_sync_enabled()
            and not backend._sync_before_launch_enabled(True)
            and not backend._sync_after_launch_enabled(True)
            and not backend._falsey_env("JITTOR_TRITON_FAST_LAUNCH")
            and not backend._truthy_env("JITTOR_TRITON_GUARD_ENABLE")
            and backend._launch_env("JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK") is None
            and not backend._launch_env("JT_TRITON_PTRTRACE")
            and not backend._launch_env("JT_TRITON_DEBUG")
            and jt.core.current_device() == device
            and backend._current_device(backend._ambient_runtime()) == device)


def _bind(backend, drv, tensors, n, slots, hv=16, gate=None):
    sources = _sources()
    if not sources or len(sources) != 10:
        return None
    names = tuple(tensors)
    cells = (ctypes.c_uint64 * len(names))()
    addresses = {k: ctypes.addressof(cells) + 8 * i for i, k in enumerate(names)}
    calls, fixed, checks = [], [], []
    schedule = _schedule(n, slots, hv)
    if gate is not None:
        fn = gd._reviewed()[4]
        module = import_module(fn.fn.__module__)
        chain = [(module, fn.fn.__name__, fn), (fn, 'fn', fn.fn),
                 (fn.fn, '__code__', fn.fn.__code__)]
        sources = [*sources, (fn, chain)]
        schedule += (((n*hv//4, 1, 1), "output y norm z rstd", {'num_warps': 1},
                      dict(B=None, Mean=None, stride_x_row=128, stride_y_row=128, stride_z_row=0,
                           stride_z_token=4096 + 256*hv, stride_z_head=128, M=n*hv, N=128,
                           eps=gate.eps, BLOCK_N=128, ROWS_PER_BLOCK=4, HAS_BIAS=False, HAS_Z=True,
                           Z_IS_3D=True, Z_HEADS=hv, NORM_BEFORE_GATE=True, IS_RMS_NORM=True,
                           ACTIVATION='swish', USE_GDC=False, Q=None, S=None, QUANT=False)),)
    for (fn, chain), (grid, fields, options, args) in zip(sources, schedule):
        pointers = iter(fields.split())
        signature, constants, params = {}, {}, []
        for p in fn.params:
            key = p.name
            if key not in args:
                field = next(pointers, None)
                if field is None or p.is_constexpr:
                    return None
                signature[key] = backend._ptr_sig(tensors[field])
                params.append(addresses[field])
            elif p.is_constexpr or args[key] is None:
                signature[key] = 'constexpr'
                constants[key] = args[key]
            else:
                signature[key] = tag = backend._scalar_sig(args[key])
                fixed.append(backend._pack_scalar(tag, args[key]))
                params.append(ctypes.addressof(fixed[-1]))
        if next(pointers, None) is not None or args.keys() - signature.keys():
            return None
        key = backend._compile_key(fn, signature, constants, options, drv.arch)
        info = backend._COMPILE_CACHE.get(key)
        if not info or info['scratch'] or info['profile_scratch']:
            return None
        for has in (info['has_scratch'], info['has_profile_scratch']):
            if has:
                fixed.append(ctypes.c_uint64(0))
                params.append(ctypes.addressof(fixed[-1]))
        if len(params) != info['n_ptx_params']:
            return None
        handle = drv.get_function(info["cubin"], info["name"])
        drv.ensure_dynamic_shared(handle, info["shared"])
        calls.append((handle, grid, (info['num_warps']*32, 1, 1), info['shared'],
                      (ctypes.c_void_p * len(params))(*params)))
        checks.append((key, info, chain))
    return cells, calls, fixed, checks


def _workspace(torch, n, device, hv=16):
    nt = n // 64
    def new(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=device)
    # Q and K retain 16 heads. V, recurrent state and WY results use value heads.
    tmp = {k: new(1, n, 16, 128) for k in ('q', 'k', 'qn', 'kn')}
    tmp.update({k: new(1, n, hv, 128) for k in ('v', 'w', 'u', 'value')})
    tmp.update({k: new(1, n, hv, dtype=torch.float32) for k in ('g', 'beta', 'sums')})
    # The row and chunk maps are private, derived from the validated length.
    def ints(values):
        return torch.tensor(values, device=device, dtype=torch.int32)
    # The upstream KKT kernel writes only lower triangular blocks.
    # The WY kernel also reads the untouched upper triangle. Keep those
    # entries zero for every layer sharing this request's workspace.
    A = torch.zeros((1, n, hv, 64), device=device, dtype=torch.bfloat16)
    tmp.update(mixed=new(4096 + hv*128, n), A=A, h=new(1, nt, hv, 128, 128),
               initial=torch.tensor([False], device=device, dtype=torch.bool),
               chunks=ints([[0, i] for i in range(nt)]), offsets=ints([0, nt]),
               start=ints([0, n]))
    return tmp


def _valid(t, device, dtype, shape, stride=None):
    return (t.dtype == dtype and tuple(t.shape) == shape and t.placement_backend == 1
            and t.device_id == device and not getattr(t, '_jittor_torch_meta', False)
            and (t._storage_is_contiguous() if stride is None else tuple(t._storage_strides()) == stride))


def _launch(owner, model, layer, meta, state, x, a, b, torch):
    import jittor as jt
    from jittor.compat.triton import backend
    n, dev, bf = owner.rows, owner.stream.device, torch.bfloat16
    d = dev.index
    if not _policy(backend, jt, torch, d):
        return None
    index = meta.mamba_cache_indices
    conv, memory = state.conv[0], state.temporal
    slots = conv.shape[0]
    hv = layer.num_v_heads
    width = 4096 + hv*128
    if (not 0 < slots < 4096 or not _valid(conv, d, bf, (slots, width, 3))
            or not _valid(memory, d, torch.float32, (slots, hv, 128, 128))
            or not _valid(layer.conv_weights, d, bf, (width, 4))
            or not _valid(layer.A_log, d, torch.float32, (hv,))
            or not _valid(layer.dt_bias, d, bf, (hv,))
            or not _valid(index, d, torch.int32, (1,))
            or not _valid(x, d, bf, (n, width), (width + hv*128, 1))
            or not _valid(a, d, bf, (n, hv), (2*hv, 1))
            or not _valid(b, d, bf, (n, hv), (2*hv, 1))):
        return None
    # Check this request's actual slot before the first write. No other
    # sequence can modify the scheduler-owned metadata within this step.
    if owner.scratch.get('checked_slot') != (id(meta), index.var_ptr, slots):
        if (meta.query_start_loc.tolist() != [0, n] or not 0 <= index.item() < slots):
            return None
        owner.scratch['checked_slot'] = id(meta), index.var_ptr, slots
    workspace = ('workspace', n, d, hv)
    if workspace not in owner.scratch:
        owner.scratch[workspace] = _workspace(torch, n, dev, hv)
    tmp = owner.scratch[workspace]
    out = torch.empty((1, n, hv, 128), dtype=bf, device=dev)
    all_vars = dict(tmp, x=x, weight=layer.conv_weights, conv=conv, index=index,
                    decay=layer.A_log, a=a, b=b, bias=layer.dt_bias, memory=memory, output=out)
    drv = backend._Driver.get(d)
    tag = ('launch', slots, d, n, hv)
    if tag not in owner.scratch:
        owner.scratch[tag] = _bind(backend, drv, all_vars, n, slots, hv)
    plan = owner.scratch[tag]
    if not plan:
        return None
    cells, calls, fixed, checks = plan
    for key, info, chain in checks:
        if (backend._COMPILE_CACHE.get(key) is not info
                or any(getattr(obj, attr, None) is not ref for obj, attr, ref in chain)):
            return None
    from jittor._runtime.graph_replay import graph_replay_barrier
    graph_replay_barrier("GDN prefill writes state on the CUDA stream")
    values = list(all_vars.values())
    jt.sync(values, False, False)
    drv.ensure_ctx()
    try:
        cells[:] = backend._submitted_addresses(values)
        if not all(cells):
            return None
        for call in calls:
            drv.launch(*call)
    finally:
        ctypes.memset(ctypes.addressof(cells), 0, ctypes.sizeof(cells))
    return out


def forward_extend(original, self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
    owner = _owners.get()
    if (owner and _prefill.get() and owner.rows % 64 == 0 and 64 <= owner.rows <= 2048
            and kwargs.get("linear_attn_output") is None
            and self.prefill_graph_metadata is None and self.mis_metadata is None
            and not self.forward_metadata.has_mamba_track_mask
            and self.forward_metadata.conv_block_table is None
            and layer.bias is None and layer.activation in ("silu", "swish")
            and layer.q_dim == layer.k_dim == 2048 and layer.v_dim == 128 * layer.num_v_heads
            and layer.num_v_heads in (16, 32) and layer.head_k_dim == layer.head_v_dim == 128
            and gd._scope() and gd._reviewed()
            and type(self) is gd._reviewed()[0].GDNAttnBackend
            and type(self.kernel_dispatcher.extend_kernel) is gd._reviewed()[1].TritonGDNKernel):
        import torch
        state = self.state_layer_cache(layer.layer_id)
        if state.replayssm_d is None and state.replayssm_k is None and state.replayssm_g is None:
            owner.busy = True
            try:
                out = _launch(owner, self, layer, self.forward_metadata, state, mixed_qkv, a, b, torch)
            finally:
                owner.busy = False
            if out is not None:
                return out
    return original(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)


# Reviewed source files and exact non-pointer arguments for the packed
# 16-key-head prefill route. Variants not present in the live compiler cache
# stay on the original path (including cold starts and different tuning).
_KERNELS = (
    ("mamba.causal_conv1d_triton", "_causal_conv1d_fwd_kernel",
     "5589b2ebb2fdbd6cfed73f56537b20b53d5a6222a7e8e2dcee2cb4bc3d161aa2"),
    ("attention.triton_gdn_fused_proj", "fused_qkv_split_gdn_prefill_kernel",
     "1b32ec0f688160aa60b0411ddb71f3b4ae43eeb2d221f647b7ad33f5134ffebd"),
    ("attention.linear.fused_gdn_gating", "fused_gdn_gating_kernel",
     "854f24da888e0f01cf89c49459184211c732f92b0af1583081d072cdc8ef7275"),
    ("attention.fla.l2norm", "l2norm_fwd_kernel",
     "78472bdbf5889853eb629fdd1eff14a850405cecbcfd65c8781e0cb6724b9f88"),
    ("attention.fla.l2norm", "l2norm_fwd_kernel",
     "78472bdbf5889853eb629fdd1eff14a850405cecbcfd65c8781e0cb6724b9f88"),
    ("attention.fla.cumsum", "chunk_local_cumsum_scalar_kernel",
     "0c24d7fc5c44dc877fb5087a729f94bbc57386eb36f65c41ec7249e9d37563db"),
    ("attention.fla.chunk_fwd", "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
     "2cbb787b5f88e480a5cbd0ec87f0c6f2ad8ff0072ead5a78f6a227ee6beb78af"),
    ("attention.fla.wy_fast", "recompute_w_u_fwd_kernel",
     "5b8c5d57b8f1afa4df8c5db87f325f05aa270d697bffbfa0842c0c40c26bd373"),
    ("attention.fla.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
     "5aebb5db01a3b9c254a39e0c48198d50416bd9d2e82534c05cff2e5ae4b7a12d"),
    ("attention.fla.chunk_o", "chunk_fwd_kernel_o",
     "101436ff689e80607f0888749218925925b99a6f069835041f7ac786a20fd1e0"),
)


def _schedule(n, slots, hv=16):
    if hv not in (16, 32):
        raise ValueError("unsupported GDN value head count")
    nt = n // 64
    width = 4096 + hv*128
    return (
        ((1, n // 8, width // 256), "x weight conv index initial start mixed", {'num_stages': 2},
         dict(bias_ptr=None, block_table_ptr=None, dim=width, total_tokens=n, num_cache_lines=slots,
              stride_x_seq=0, stride_x_dim=1, stride_x_token=width + hv*128, stride_w_dim=4,
              stride_w_width=1, stride_istate_seq=width * 3, stride_istate_dim=3,
              stride_istate_token=1, stride_o_seq=0, stride_o_dim=n, stride_o_token=1,
              pad_slot_id=-1, HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True,
              HAS_INITIAL_STATES=True, HAS_CACHE=True, IS_CONTINUOUS_BATCHING=True,
              USE_PAD_SLOT=True, NP2_STATELEN=4, BLOCK_M=8, BLOCK_N=256,
              USE_BLOCK_TABLE=False, OUTPUT_SPLIT_SIZE=0)),
        ((n, 1, 1), "q k v mixed", {'num_warps': 8, 'num_stages': 3},
         dict(g=None, beta_output=None, A_log=None, a=None, b=None, dt_bias=None, token_indices=None,
              STRIDE_A_T=0, STRIDE_A_H=0, STRIDE_B_T=0, STRIDE_B_H=0, STRIDE_A_LOG=0,
              STRIDE_DT_BIAS=0, MIXED_QKV_STRIDE_T=1, MIXED_QKV_STRIDE_D=n,
              NUM_Q_HEADS=16, NUM_K_HEADS=16, NUM_V_HEADS=hv, HEAD_Q=128, HEAD_K=128,
              HEAD_V=128, BLOCK_SIZE=8192, NORMALIZE_QK=False, BLOCK_Q_HEADS=16,
              BLOCK_K_HEADS=16, BLOCK_HEAD_Q=128, BLOCK_HEAD_K=128, BLOCK_V=hv*128,
              FUSE_GATING=False, BLOCK_GATE_HEADS=hv)),
        ((n, 1, hv // 8), "g beta decay a b bias", {'num_warps': 1},
         dict(seq_len=1, stride_a=2*hv, stride_b=2*hv, NUM_HEADS=hv, beta=1.0, threshold=20.0, BLK_HEADS=8)),
        ((n, 1, 1), "q qn", {'num_warps': 8, 'num_stages': 3},
         dict(eps=1e-06, T=16 * n, D=128, BT=16, BD=128)),
        ((n, 1, 1), "k kn", {'num_warps': 8, 'num_stages': 3},
         dict(eps=1e-06, T=16 * n, D=128, BT=16, BD=128)),
        ((nt, hv, 1), "g sums start chunks", {'num_warps': 8, 'num_stages': 3},
         dict(scale=None, T=n, B=1, H=hv, BT=64, REVERSE=False, HAS_SCALE=False, IS_VARLEN=True,
              HEAD_FIRST=False)),
        ((nt, hv, 1), "kn sums beta A start chunks", {'num_warps': 2 if hv == 32 else 1, 'num_stages': 3},
         dict(T=n, H=hv, Hg=16, K=128, BT=64, BC=16, BK=64 if hv == 32 else 32, USE_G=True, IS_VARLEN=True,
              HEAD_MAJOR=False)),
        ((nt, hv, 1), "kn v beta w u A sums start chunks", {'num_warps': 4, 'num_stages': 3},
         dict(T=n, H=hv, Hg=16, K=128, V=128, BT=64, BK=64, BV=64, IS_VARLEN=True, HEAD_MAJOR=False)),
        ((4, hv, 1), "kn u w value sums h memory index start offsets", {'num_warps': 4, 'num_stages': 2},
         dict(gk=None, stride_init_state=hv * 128 * 128, track_state=None, track_chunk_idx=None,
              stride_track_state=0, T=n, H=hv, Hg=16, K=128, V=128, BT=64, BV=32,
              USE_G=True, USE_GK=False, USE_INITIAL_STATE=True, INPLACE_UPDATE=True,
              SAVE_NEW_VALUE=True, IS_VARLEN=True, NT_BUCKET=0, USE_EXP2=False,
              TRACK_STATE=False)),
        ((2, nt, hv), "qn kn value h sums output start chunks", {'num_warps': 4, 'num_stages': 2},
         dict(scale=0.08838834764831845, T=n, H=hv, Hg=16, K=128, V=128, BT=64, BK=128, BV=64,
              USE_G=True, IS_VARLEN=True, output_indices=None, HAS_OUTPUT_INDICES=False)),
    )


def _compile_prompt(plan, names, rows, width, hv):
    """Translate the validated, warmed kernel ABI to per-invocation input slots."""
    from ._decode_mlp import _MATMUL
    cells, calls, fixed, _ = plan
    stride = 4096 + hv*256
    args = {name: f'in{i}_p' for i, name in enumerate(names)}
    src = [_MATMUL,
           f"linear({args['hidden']}, {args['wq']}, {args['x']}, {rows}, {width}, {stride});",
           f"linear({args['hidden']}, {args['wa']}, {args['b']}, {rows}, {width}, {hv*2});",
           'static auto launch = reinterpret_cast<decltype(&cuLaunchKernel)>(dlsym('
           'dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL), "cuLaunchKernel"));',
           'CHECK(launch != nullptr);']
    # A and Z are views of the two packed projections. Pass no saved storage
    # address to the generated code. Pointer arithmetic is in BF16 elements.
    args["a"] = f"{args['b']} + {hv}"
    args["z"] = f"{args['x']} + {4096+hv*128}"
    slots = {}
    for i, ptr in enumerate(args.values()):
        src.append(f"void *p{i} = {ptr};")
        slots[ctypes.addressof(cells)+8*i] = f"&p{i}"
    for i, val in enumerate(fixed):
        bits = int.from_bytes(bytes(val), 'little')
        src.append(f"uint64_t arg{i} = {bits}ULL;")
        slots[ctypes.addressof(val)] = f"&arg{i}"
    data = {}
    for i, (func, grid, block, shared, params) in enumerate(calls):
        handle = getattr(func, 'value', func)
        if not isinstance(handle, int) or not 0 < handle < 2**53:
            return None
        data[f"k{i}"] = handle
        packed = ','.join(slots[p] for p in params)
        src.append(f"void *params{i}[] = {{{packed}}};")
        dims = ','.join(map(str, (*grid, *block, shared)))
        src.append(f'CHECK(launch(reinterpret_cast<CUfunction>(uintptr_t(data["k{i}"])), '
                   f'{dims}, CU_STREAM_PER_THREAD, params{i}, nullptr) == CUDA_SUCCESS);')
    src.append(f"linear({args['y']}, {args['wo']}, out0_p, {rows}, {hv*128}, {width});")
    return '\n'.join(src), data


def prompt_block(owner, model, engine, hidden, wq, wa, wo, modules, backend, jt, torch):
    """Single unpadded prompt only. Do not bypass state tracking or custom kernels."""
    from . import _decode_views as views, _decode_mlp as mlp
    from jittor._runtime.graph_replay import graph_replay_barrier
    layer, gate = model.attn, model.norm
    hv, n, width = layer.num_v_heads, owner.rows, hidden.shape[1]
    meta = engine.forward_metadata
    dev = owner.stream.device
    d, bf = dev.index, torch.bfloat16
    if (hv not in (16, 32) or layer.q_dim != 2048 or layer.k_dim != 2048
            or layer.v_dim != hv*128 or layer.head_k_dim != 128 or layer.head_v_dim != 128
            or model.num_v_heads != hv or model.num_k_heads != 16
            or layer.bias is not None or layer.activation not in ('silu', 'swish')
            or engine.prefill_graph_metadata is not None or engine.mis_metadata is not None
            or engine.enable_mis or meta.has_mamba_track_mask or meta.conv_block_table is not None
            or type(engine.kernel_dispatcher) is not modules[0].GDNKernelDispatcher
            or type(engine.kernel_dispatcher.extend_kernel) is not modules[1].TritonGDNKernel
            or 'forward_extend' in vars(engine) or type(gate.eps) is not float):
        return None
    state = views.layer_state(engine, layer.layer_id, owner, torch)
    index, conv, mem = meta.mamba_cache_indices, state.conv[0], state.temporal
    slots = conv.shape[0]
    qkv = 4096 + hv*128
    if (not 0 < slots < 4096 or state.replayssm_d is not None or state.replayssm_k is not None
            or state.replayssm_g is not None or not _valid(index, d, torch.int32, (1,))
            or not _valid(conv, d, bf, (slots, qkv, 3))
            or not _valid(mem, d, torch.float32, (slots, hv, 128, 128))
            or not _valid(layer.conv_weights, d, bf, (qkv, 4))
            or not _valid(layer.A_log, d, torch.float32, (hv,))
            or not _valid(layer.dt_bias, d, bf, (hv,))):
        return None
    if owner.scratch.get('checked_slot') != (id(meta), index.var_ptr, slots):
        if meta.query_start_loc.tolist() != [0, n] or not 0 <= index.item() < slots:
            return None
        owner.scratch['checked_slot'] = id(meta), index.var_ptr, slots
    key = ('prompt', n, hv, width, gate.eps, d, slots)
    now = dict(weight=layer.conv_weights, conv=conv, index=index, decay=layer.A_log,
               bias=layer.dt_bias, memory=mem, norm=gate.weight, hidden=hidden, wq=wq, wa=wa, wo=wo)
    if key not in owner.scratch:
        drv = backend._Driver.get(d)
        drv.ensure_ctx()
        tmp = _workspace(torch, n, dev, hv)
        def new(cols):
            return torch.empty((n, cols), device=dev, dtype=bf)
        tmp.update(x=new(qkv+hv*128), b=new(hv*2), output=new(hv*128), y=new(hv*128),
                   rstd=torch.empty((n*hv,), device=dev, dtype=torch.float32))
        fields = dict(tmp, **now)
        plan = _bind(backend, drv, dict(fields, a=tmp['b'], z=tmp['x']), n, slots, hv, gate)
        abi = _compile_prompt(plan, tuple(fields), n, width, hv) if plan else None
        owner.scratch[key] = (tmp, abi, plan[3]) if abi else None
    item = owner.scratch[key]
    if not item:
        return None
    tmp, (src, data), checks = item
    for signature, info, chain in checks:
        if (backend._COMPILE_CACHE.get(signature) is not info
                or any(getattr(obj, attr, None) is not ref for obj, attr, ref in chain)):
            return None
    owner.busy = True
    try:
        graph_replay_barrier("GDN prompt updates scheduler state")
        result = jt.code((n, width), bf, [*tmp.values(), *now.values()],
                         cuda_header=mlp._HEADER + '#include <cuda.h>\n#include <dlfcn.h>\n',
                         cuda_src=src, data=data)
        jt.sync([result], False, False)
        owner.private_gdn = result
        return result
    finally:
        owner.busy = False


"""Submit the three ordinary BF16 linears with a warmed, private GDN recipe."""
import threading
from . import _decode_gdn as gd, _decode_views as views, _decode_mlp as mlp
from ._decode_packet import _packet
from ._prefill_gdn import _policy

_last = threading.local()


def _prepare(recipe, driver, width, h):
    packet = _packet(recipe, driver, external_output=True)
    if not packet:
        return None
    source, data = packet
    src = mlp._MATMUL + f"""
linear(in16_p, in17_p, in4_p, 1, {width}, {4096+h*256});
linear(in16_p, in18_p, in5_p, 1, {width}, {2*h});
""" + source
    src += f"\nlinear(in13_p, in19_p, out0_p, 1, {h*128}, {width});\n"
    return src, data


def block(owner, model, batch, hidden, modules):
    if (model._fused_in_proj_weight is not None or not owner.quick_product or not owner.dense
            or not owner.reuse_recipe or not views._reviewed()
            or not (pair := mlp._ready()) or not (bundle := mlp.dense._pinned())
            or (owner.rows == 1 and not getattr(gd._last_recipe, 'entry', None)) or not gd._scope()):
        return None
    import torch
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from jittor.compat.triton import backend
    from jittor._runtime.graph_replay import graph_replay_barrier
    jt, bf, linear, _, _ = bundle
    hybrid = get_attn_backend()
    layer = model.attn
    if (type(hybrid) is not HybridLinearAttnBackend or hybrid._is_full_attn(layer, None)
            or type(model.in_proj_qkvz) is not linear.MergedColumnParallelLinear
            or type(model.in_proj_ba) is not linear.MergedColumnParallelLinear
            or type(model.out_proj) is not linear.RowParallelLinear
            or hidden.dtype != bf or getattr(hidden, '_jittor_torch_meta', False)
            or hidden.placement_backend != 1 or not hidden._storage_is_contiguous()
            or hidden.ndim != 2 or hidden.shape[0] != owner.rows or not 0 < hidden.shape[1] <= 16384 or linear.get_parallel().tp_group.world_size != 1
            or 'forward' in vars(hybrid) or 'forward_decode' in vars(hybrid)
            or 'forward_decode' in vars(hybrid.linear_attn_backend)
            or '_forward_input_proj' in vars(model)):
        return None
    engine = hybrid.linear_attn_backend
    dev = owner.stream.device
    d = dev.index
    if (type(engine) is not modules[0].GDNAttnBackend or hidden.device_id != d
            or (owner.rows == 1 and not gd._standard(layer, batch, engine, engine.forward_metadata, modules))
            or not _policy(backend, jt, torch, d)):
        return None
    width, h = hidden.shape[1], layer.num_v_heads
    q = mlp._weight(model.in_proj_qkvz, (4096 + h*256, width), hidden, bundle, pair[1])
    a = mlp._weight(model.in_proj_ba, (2*h, width), hidden, bundle, pair[1])
    o = mlp._weight(model.out_proj, (width, h*128), hidden, bundle, pair[1])
    if q is None or a is None or o is None:
        return None
    if owner.rows > 1:
        from ._prefill_gdn import prompt_block
        return prompt_block(owner, model, engine, hidden, q, a, o, modules, backend, jt, torch)
    state = views.layer_state(engine, layer.layer_id, owner, torch)
    recipe = gd._compatible(owner, modules, model.norm, dev, state, torch, h)
    if recipe is None or recipe.layout is None or len(recipe.recipes) != 3:
        return None
    idx = engine.forward_metadata.mamba_cache_indices
    key = ('block', h, width)
    if key not in owner.scratch:
        owner.scratch[key] = tuple(
            torch.empty(shape, device=dev, dtype=bf)
            for shape in ((1, 4096 + h*128), (1, h, 128), (1, h), (1, h),
                          (1, 4096 + h*256), (1, 2*h), (1, 1, h, 128), (1, h*128))
        ) + (torch.empty((h,), device=dev, dtype=torch.float32),)
    qkv, z, b, alpha, qz, ba, out, y, rstd = owner.scratch[key]
    tensors = (qkv, z, b, alpha, qz, ba, state.conv[0], layer.conv_weights, idx,
               layer.A_log, layer.dt_bias, out, state.temporal, y, model.norm.weight, rstd)
    if (any(getattr(v, '_jittor_torch_meta', False) for v in tensors)
            or not recipe.bind(jt, tensors, d)):
        return None
    driver = backend._Driver.get(d)
    saved = getattr(_last, 'item', None)
    if not saved or saved[0] is not recipe or saved[1] is not driver or saved[3:] != (width, h):
        driver.ensure_ctx()
        abi = _prepare(recipe, driver, width, h)
        if abi is None:
            return None
        saved = _last.item = recipe, driver, abi, width, h
    src, data = saved[2]
    owner.busy = True
    try:
        graph_replay_barrier("GDN decode updates live state")
        result = jt.code((1, width), bf, [*tensors, hidden, q, a, o],
                         cuda_header=mlp._HEADER + '#include <cuda.h>\n#include <dlfcn.h>\n',
                         cuda_src=src, data=data)
        jt.sync([result], False, False)
        engine._track_mamba_state_decode(batch, state.conv[0], state.temporal, idx, layer.layer_id)
        owner.private_gdn = result
        return result
    finally:
        owner.busy = False

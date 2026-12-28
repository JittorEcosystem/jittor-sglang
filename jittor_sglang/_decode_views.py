"""Reuse private layer slices only while the current pool still owns them."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import threading
import weakref

_local = threading.local()


@lru_cache(maxsize=1)
def _reviewed():
    from sglang.srt.mem_cache import memory_pool as pool
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
    for mod, digest in ((pool, 'df29fadd83aa0b284f77b5a90880e6033a72833ec0d3f0fe8e906ea67cc89c73'),
                        (hybrid, 'e5019ea62d8e6092a3de658b3e82ad251c3e467696f0d39d01decca9cb44e70c')):
        if sha256(Path(mod.__file__).read_bytes()).hexdigest() != digest:
            return None
    base = hybrid.MambaAttnBackendBase
    cls = pool.MambaPool
    methods = (base.state_layer_cache, cls.mamba2_layer_cache, cls.State.at_layer_idx)
    if any(getattr(fn, '__code__', None) is None or fn.__code__.co_name != name
           or Path(fn.__code__.co_filename).resolve() != Path(mod.__file__).resolve()
           for fn, mod, name in zip(methods, (hybrid, pool, pool),
                                    ('state_layer_cache', 'mamba2_layer_cache', 'at_layer_idx'))):
        return None
    return (cls, *methods)


def layer_state(backend, layer_id, owner, torch):
    """Keep the live router read, including all transfer and wait semantics."""
    review = _reviewed() if owner.reuse_views else None
    if (not review or type(backend).state_layer_cache is not review[1]
            or 'state_layer_cache' in vars(backend)):
        return backend.state_layer_cache(layer_id)
    route = backend.state_layer(layer_id)
    pool, idx = route.view, route.view_layer_id
    cls, _, fetch, select = review
    if (type(pool) is not cls or cls.mamba2_layer_cache is not fetch
            or 'mamba2_layer_cache' in vars(pool) or type(idx) is not int
            or not 0 <= idx < 128 or type(pool.mamba_cache) is not cls.State
            or cls.State.at_layer_idx is not select):
        return pool.mamba2_layer_cache(idx)
    state = pool.mamba_cache
    if (len(state.conv) != 1 or state.replayssm_d is not None
            or state.replayssm_k is not None or state.replayssm_g is not None
            or state.replayssm_rawv is not None or state.replayssm_rawk is not None
            or state.replayssm_beta is not None or 'at_layer_idx' in vars(state)):
        return pool.mamba2_layer_cache(idx)
    c, m = state.conv[0], state.temporal
    if (type(c) is not torch.Tensor or type(m) is not torch.Tensor
            or c.placement_backend != 1 or m.placement_backend != 1
            or c.device_id != owner.stream.device.index or c.device_id != m.device_id
            or not c.is_finished or not m.is_finished
            or not c._storage_is_contiguous() or not m._storage_is_contiguous()
            or c.dtype is not torch.bfloat16 or m.dtype is not torch.float32
            or len(m.shape) != 5 or m.shape[2] not in (16, 32) or tuple(m.shape[3:]) != (128, 128)
            or tuple(c.shape[2:]) != (4096 + m.shape[2]*128, 3)
            or tuple(c.shape[:2]) != tuple(m.shape[:2]) or idx >= c.shape[0]
            or not c._mem_ptr_now or not m._mem_ptr_now):
        return pool.mamba2_layer_cache(idx)
    return _slice(state, idx, c, m)


def _slice(state, idx, conv, memory):
    stored = getattr(_local, 'pool', None)
    if stored is None or stored[0]() is not state:
        entries = {}
        stored = _local.pool = (weakref.ref(state, lambda _: entries.clear()), entries)
    layers = stored[1]
    record = layers.get(idx)
    if record is not None:
        result, cid, mid = record
        c, m = result.conv[0], result.temporal
        # Compare live allocations, not addresses remembered at slice creation.
        # In particular, a lazily copied slice cannot be reused as a view.
        if (cid == conv.var_ptr and mid == memory.var_ptr and c.is_finished and m.is_finished
                and c._mem_ptr_now == conv._mem_ptr_now + idx * conv.shape[1] * conv.shape[2] * 3 * 2
                and m._mem_ptr_now == memory._mem_ptr_now + idx * memory.shape[1] * memory.shape[2] * 128 * 128 * 4):
            return result
    result = state.at_layer_idx(idx)
    layers[idx] = result, conv.var_ptr, memory.var_ptr
    return result

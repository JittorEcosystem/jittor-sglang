"""KV-cache transfer interfaces backed by Jittor and optional native ops."""

import ctypes
import os


_NATIVE_TRANSFERS = {
    "transfer_kv_per_layer": (7, False),
    "transfer_kv_per_layer_pf_lf": (9, False),
    "transfer_kv_per_layer_ph_lf": (11, False),
    "transfer_kv_all_layer": (8, False),
    "transfer_kv_all_layer_lf_ph": (11, False),
    "transfer_kv_per_layer_mla": (5, True),
    "transfer_kv_per_layer_mla_pf_lf": (7, True),
    "transfer_kv_all_layer_mla": (6, False),
}


def __getattr__(name):
    if name not in _NATIVE_TRANSFERS:
        raise AttributeError(name)

    def transfer(*args, **kwargs):
        import torch

        try:
            operation = getattr(torch.ops.sgl_kernel, name).default
        except AttributeError as exc:
            raise NotImplementedError(f"KV-cache transfer requires the registered {name} operator") from exc
        required, use_mla_quota = _NATIVE_TRANSFERS[name]
        hip = getattr(torch.version, "hip", None) is not None
        if len(args) <= required:
            kwargs.setdefault("block_quota", _mla_quota(hip) if use_mla_quota else 2)
        if len(args) <= required + 1:
            kwargs.setdefault("num_warps_per_block", 16 if hip else 32)
        if use_mla_quota:
            if len(args) > required and args[required] is None:
                args = (*args[:required], _mla_quota(hip), *args[required + 1:])
            elif "block_quota" in kwargs and kwargs["block_quota"] is None:
                kwargs["block_quota"] = _mla_quota(hip)
        return operation(*args, **kwargs)

    return transfer


def get_device_accessible_ptr(tensor, device_index):
    """Resolve an address on the target CUDA device using its memory mapping."""
    if device_index < 0:
        raise ValueError("target device index must be non-negative")
    from ._kvcache_cuda import device_pointer

    return device_pointer(tensor, device_index)


def copy_all_layer_kv_cache_cpu(data_ptrs, strides, tgt_loc, src_loc):
    """Copy rows in live CPU cache buffers, preserving overlapping sources."""
    import torch

    tensors = (data_ptrs, strides, tgt_loc, src_loc)
    if any(tensor.device.type != "cpu" or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("KV cache copy requires contiguous CPU tensors")
    if data_ptrs.dtype != torch.uint64 or strides.dtype != torch.int64:
        raise TypeError("expected uint64 buffer addresses and int64 byte strides")
    if src_loc.dtype not in (torch.int32, torch.int64) or tgt_loc.dtype != src_loc.dtype:
        raise TypeError("source and target locations must use the same signed index dtype")
    if data_ptrs.numel() != strides.numel() or src_loc.numel() != tgt_loc.numel():
        raise ValueError("buffer metadata and location vectors must have matching lengths")
    if data_ptrs.numel() == 0 or src_loc.numel() == 0:
        return

    buffers = list(zip(data_ptrs.reshape(-1).tolist(), strides.reshape(-1).tolist()))
    sources = src_loc.reshape(-1).tolist()
    targets = tgt_loc.reshape(-1).tolist()
    if min(sources) < 0 or min(targets) < 0:
        raise ValueError("KV cache row locations must be non-negative")
    if any(stride < 0 or (stride and not address) for address, stride in buffers):
        raise ValueError("invalid KV cache buffer address or byte stride")

    # Flush Jittor's pending CPU operations before accessing physical storage.
    torch.cpu.synchronize()
    for address, stride in buffers:
        if stride == 0:
            continue
        staged = [ctypes.string_at(address + row * stride, stride) for row in sources]
        for row, data in zip(targets, staged):
            ctypes.memmove(address + row * stride, data, stride)


def _write_page_first(layers, dst, src_indices, dst_indices, item_size, stride, num_layers):
    import torch

    if item_size <= 0 or item_size % 8 or stride % 8 or stride < item_size * num_layers:
        raise ValueError("invalid page-first byte layout")
    device = src_indices.device
    if device.type != "cuda" or dst_indices.device != device or layers.device != device:
        raise ValueError("indices and layer pointers must be on the same CUDA device")
    if any(index.dtype != torch.int64 or index.ndim != 1 or not index.is_contiguous()
           for index in (src_indices, dst_indices)) or src_indices.numel() != dst_indices.numel():
        raise ValueError("expected equally sized contiguous int64 index vectors")
    if layers.ndim != 1 or layers.numel() != num_layers or not layers.is_contiguous() or layers.dtype not in (
        torch.uint64, torch.int64,
    ):
        raise ValueError("expected a contiguous address table with one entry per layer")
    if not dst.is_contiguous():
        raise ValueError("expected contiguous page-first output storage")
    if src_indices.numel() and num_layers:
        from ._kvcache_cuda import write_page_first

        write_page_first(layers, dst, src_indices, dst_indices, item_size, stride)


def transfer_kv_all_layer_mla_lf_pf(src_layers, dst, src_indices, dst_indices, item_size,
                                   dst_layout_dim, num_layers, block_quota=2, num_warps_per_block=32):
    """Gather the per-layer buffers into a page-first MLA buffer."""
    _write_page_first(src_layers, dst, src_indices, dst_indices, item_size, dst_layout_dim, num_layers)


def transfer_kv_all_layer_lf_pf(src_k_layers, dst_k, src_v_layers, dst_v, src_indices, dst_indices,
                               item_size, dst_layout_dim, num_layers, block_quota=2, num_warps_per_block=32):
    """Gather the K and V buffers into their page-first destinations."""
    _write_page_first(src_k_layers, dst_k, src_indices, dst_indices, item_size, dst_layout_dim, num_layers)
    _write_page_first(src_v_layers, dst_v, src_indices, dst_indices, item_size, dst_layout_dim, num_layers)


def _mla_quota(hip):
    default = 16 if hip else 2
    try:
        return int(os.environ.get("SGLANG_HICACHE_BLOCK_QUOTA", default))
    except ValueError:
        return default


def _paired_rows(src_indices, dst_indices, page_size):
    import torch

    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if any(t.ndim != 1 or t.dtype != torch.int64 for t in (src_indices, dst_indices)):
        raise TypeError("row indices must be one-dimensional int64 tensors")
    if src_indices.numel() != dst_indices.numel() or src_indices.numel() % page_size:
        raise ValueError("row indices must have the same length and contain complete pages")
    return list(zip(src_indices.cpu().tolist(), dst_indices.cpu().tolist()))


def _copy_range(src, dst, src_start, dst_start, length):
    dst[dst_start:dst_start + length].copy_(src[src_start:src_start + length], non_blocking=True)


def _validate_range(src, dst, src_start, dst_start, length):
    if length < 0 or not 0 <= src_start <= src.shape[0] - length:
        raise ValueError("source range is out of bounds")
    if not 0 <= dst_start <= dst.shape[0] - length:
        raise ValueError("destination range is out of bounds")
    if tuple(src.shape[1:]) != tuple(dst.shape[1:]):
        raise ValueError("source and destination row shapes must match")


def _contiguous_runs(rows):
    first = 0
    for i in range(1, len(rows)):
        src, dst = rows[i - 1]
        if rows[i] != (src + 1, dst + 1):
            yield (*rows[first], i - first)
            first = i
    if rows:
        yield (*rows[first], len(rows) - first)


def transfer_kv_direct(src_layers, dst_layers, src_indices, dst_indices, page_size):
    """Copy indexed rows, coalescing consecutive rows within each pair of layers."""
    if len(src_layers) != len(dst_layers):
        raise ValueError("source and destination layer counts must match")
    ranges = tuple(_contiguous_runs(_paired_rows(src_indices, dst_indices, page_size)))
    for src_start, dst_start, length in ranges:
        for src, dst in zip(src_layers, dst_layers):
            _validate_range(src, dst, src_start, dst_start, length)
    for src_start, dst_start, length in ranges:
        for src, dst in zip(src_layers, dst_layers):
            _copy_range(src, dst, src_start, dst_start, length)


def transfer_embedding_ranges_direct(src, dst, src_starts, dst_starts, lengths):
    """Copy contiguous embedding row ranges between host and CUDA memory."""
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != dst.shape[1] or src.dtype != dst.dtype:
        raise ValueError("embedding tensors must be two-dimensional with matching widths and dtype")
    if not src.is_contiguous() or not dst.is_contiguous() or {src.device.type, dst.device.type} != {"cpu", "cuda"}:
        raise ValueError("expected one contiguous CPU embedding tensor and one contiguous CUDA tensor")
    if len(src_starts) != len(dst_starts) or len(src_starts) != len(lengths):
        raise ValueError("range lists must have equal lengths")
    ranges = [(i, j, n) for i, j, n in zip(src_starts, dst_starts, lengths) if n]
    for start, dest, length in ranges:
        _validate_range(src, dst, start, dest, length)
    for start, dest, length in ranges:
        _copy_range(src, dst, start, dest, length)


def transfer_kv_per_layer_direct_pf_lf(src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size):
    """Read page-first host storage into one layer of the device cache."""
    if len(src_ptrs) not in (1, 2) or len(src_ptrs) != len(dst_ptrs):
        raise ValueError("expected matching latent buffers or K and V buffers")
    pages = _paired_rows(src_indices, dst_indices, page_size)[::page_size]
    for src_row, dst_row in pages:
        for src, dst in zip(src_ptrs, dst_ptrs):
            if not 0 <= src_row < src.shape[0] * page_size or not 0 <= layer_id < src.shape[1]:
                raise ValueError("source page or layer is out of bounds")
            page_layer = src[src_row // page_size, layer_id]
            _validate_range(page_layer, dst, 0, dst_row, page_size)
            _copy_range(page_layer, dst, 0, dst_row, page_size)


def transfer_kv_all_layer_direct_lf_pf(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size):
    """Write all device layers into page-first host storage."""
    if len(dst_ptrs) not in (1, 2) or len(src_ptrs) % len(dst_ptrs):
        raise ValueError("expected matching latent buffers or K and V buffers")
    layer_count = len(src_ptrs) // len(dst_ptrs)
    pages = _paired_rows(src_indices, dst_indices, page_size)[::page_size]
    for src_row, dst_row in pages:
        for i, dst in enumerate(dst_ptrs):
            if not 0 <= dst_row < dst.shape[0] * page_size or layer_count > dst.shape[1]:
                raise ValueError("destination page or layer is out of bounds")
            for layer in range(layer_count):
                src = src_ptrs[i * layer_count + layer]
                page_layer = dst[dst_row // page_size, layer]
                _validate_range(src, page_layer, src_row, 0, page_size)
                _copy_range(src, page_layer, src_row, 0, page_size)

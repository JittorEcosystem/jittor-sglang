"""CPU request-to-token pool operations for the pinned SGLang runtime."""


def assign_req_to_token_pool_cpu(req_pool_indices, req_to_token, start_offset, end_offset,
                                 out_cache_loc, pool_len):
    """Scatter consecutive slices of allocated KV slots into request rows in place."""
    import torch

    tensors = (req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc)
    if any(tensor.device.type != "cpu" or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("request pool assignment requires contiguous CPU tensors")
    if req_to_token.ndim != 2 or req_to_token.shape[1] != pool_len:
        raise ValueError("req_to_token must be a two-dimensional table of width pool_len")
    if req_to_token.dtype != torch.int32 or out_cache_loc.dtype != torch.int64:
        raise TypeError("expected an int32 request table and int64 cache locations")
    index_dtypes = (torch.int32, torch.int64)
    if req_pool_indices.dtype not in index_dtypes or start_offset.dtype not in index_dtypes:
        raise TypeError("request indices and offsets must be int32 or int64")
    if end_offset.dtype != start_offset.dtype:
        raise TypeError("start and end offsets must have the same dtype")

    if req_pool_indices.ndim != 1:
        raise ValueError("request indices must be a one-dimensional vector")
    batch_size = req_pool_indices.shape[0]
    if batch_size != start_offset.numel() or batch_size != end_offset.numel():
        raise ValueError("the request vector and offsets must have matching lengths")
    if batch_size == 0:
        return

    rows = req_pool_indices.tolist()
    starts = start_offset.reshape(-1).tolist()
    ends = end_offset.reshape(-1).tolist()
    ranges = list(zip(rows, starts, ends))
    if any(not 0 <= row < req_to_token.shape[0] or not 0 <= start <= end <= pool_len
           for row, start, end in ranges):
        raise ValueError("request row or token range is out of bounds")
    total = sum(end - start for _, start, end in ranges)
    if total > out_cache_loc.numel():
        raise ValueError("the cache location tensor does not cover the requested ranges")
    if total == 0:
        return

    cache_locs = out_cache_loc.reshape(-1)[:total].to(dtype=req_to_token.dtype)
    cursor = 0
    for row, start, end in ranges:
        length = end - start
        if length:
            req_to_token[row, start:end] = cache_locs[cursor:cursor + length]
            cursor += length

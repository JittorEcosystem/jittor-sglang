"""Triton page-first cache transfer through CUDA-mapped host memory."""

import ctypes
from functools import lru_cache

import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _host_pointer_query():
    driver = ctypes.CDLL("libcuda.so.1")
    query = driver.cuMemHostGetDevicePointer_v2
    query.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
    query.restype = ctypes.c_int
    return query


def device_pointer(tensor, device_index):
    import torch

    address = tensor.data_ptr()
    if tensor.device.type == "cuda":
        if tensor.device.index != device_index:
            raise ValueError("tensor is not on the target CUDA device")
        return address
    if tensor.device.type != "cpu":
        raise ValueError("expected a CUDA tensor or mapped CPU storage")
    pointer = ctypes.c_uint64()
    with torch.cuda.device(device_index):
        status = _host_pointer_query()(ctypes.byref(pointer), address, 0)
    if status:
        raise RuntimeError(f"CUDA cannot map the host buffer on device {device_index} (error {status})")
    return pointer.value


@triton.jit
def _write_page_first(table, dst_addr, src_rows, dst_rows, dst_capacity,
                      ITEM_WORDS: tl.constexpr, PF_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0)
    layer = tl.program_id(1)
    src_row = tl.load(src_rows + index).to(tl.int64)
    dst_row = tl.load(dst_rows + index).to(tl.int64)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    src_base = tl.load(table + layer).to(tl.pointer_type(tl.uint64))
    dst_base = dst_addr.to(tl.pointer_type(tl.uint64))
    dst_offset = dst_row * PF_STRIDE + layer * ITEM_WORDS + col
    valid = (src_row >= 0) & (dst_row >= 0) & (dst_offset < dst_capacity) & (col < ITEM_WORDS)
    values = tl.load(src_base + src_row * ITEM_WORDS + col, valid, other=0)
    tl.store(dst_base + dst_offset, values, valid)


def write_page_first(table, dst, src_indices, dst_indices, item_size, stride):
    block = 64
    words = item_size // 8
    grid = (src_indices.numel(), table.numel(), triton.cdiv(words, block))
    _write_page_first[grid](
        table, device_pointer(dst, src_indices.device.index), src_indices, dst_indices,
        dst.numel() * dst.element_size() // 8, words, stride // 8, block, num_warps=2,
    )

"""Scoped device-address reads for the pinned EagerRunner's batch copy."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path

from ._decode_norm import _owners

# This function validates byte ranges and launches Triton synchronously on the
# calling thread. It never keeps the tensor objects after returning.
_COPY_SOURCE = "6ab3af870dd0d85b670cdb82a2ecd23d86a3ace7a12129cd2b4c03346ea85b4c"


@lru_cache(maxsize=1)
def _reviewed(original):
    from sglang.kernels.ops.memory import small_copy

    code = getattr(original, "__code__", None)
    if code is None or code.co_name != "try_small_copy" or original.__module__ != small_copy.__name__:
        return False
    path = Path(small_copy.__file__)
    return (path.is_file() and Path(code.co_filename).resolve() == path.resolve()
            and sha256(path.read_bytes()).hexdigest() == _COPY_SOURCE)


class _Operand:
    """A short-lived Triton pointer argument, restricted to one copy call."""
    __slots__ = ("_tensor", "_address")

    def __init__(self, tensor):
        self._tensor = tensor
        self._address = int(tensor.device_ptr_ready)

    def data_ptr(self):
        return self._address

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def try_small_copy(original, dsts, srcs):
    """Submit all producers together before checking the live copy ranges."""
    if (not getattr(_owners.get(), "loading", False) or len(dsts) != 6 or len(srcs) != 6
            or os.environ.get("JITTOR_SGLANG_FAST_BATCH_COPY", "1") == "0"):
        return original(dsts, srcs)

    import jittor as jt
    import torch
    from jittor._runtime import graph_replay, step_capture

    device = dsts[0].device
    fields = [*dsts, *srcs]
    if (device.type != "cuda" or not jt.flags.use_cuda or jt.flags.keep_graph
            or torch.version.hip or device.index != torch.cuda.current_device()
            or torch.cuda.current_stream().cuda_stream != 0
            or torch.cuda.is_current_stream_capturing() or step_capture.active()
            or getattr(graph_replay._capture_state, "stack", ())
            or not _reviewed(original)
            or any(type(t) is not torch.Tensor or t.dtype != torch.int64
                   or t.device != device or t.requires_grad
                   or tuple(t.shape) not in ((1,), (3, 1)) for t in fields)):
        return original(dsts, srcs)

    # All 12 actual tensors remain alive until the copy kernel is enqueued.
    # Never memoize a data pointer across launches or change Tensor.data_ptr.
    jt.sync(fields, False, False)
    if not all(t.is_finished and t._mem_ptr_now and t.location() == "device" for t in fields):
        return original(dsts, srcs)
    operands = [_Operand(t) for t in fields]
    if (not jt.core.graph_capture_active() and jt.core.current_device() == device.index
            and os.environ.get("JITTOR_SGLANG_NATIVE_BATCH_COPY", "1") != "0"
            and _copy_rows(jt, fields, operands)):
        return True
    return original(operands[:6], operands[6:])


# The pinned scheduler passes five scalar fields and three position axes.
# The last pair may have different physical row pitches. Inputs 5 and 11
# describe the complete storage span, including holes which we never touch.
_COPY_ROWS = r"""
__global__ static void copy_eager_fields(
        in0_type *d0, in1_type *d1, in2_type *d2, in3_type *d3,
        in4_type *d4, in5_type *d5, const in6_type *s0, const in7_type *s1,
        const in8_type *s2, const in9_type *s3, const in10_type *s4,
        const in11_type *s5, int ds, int ss, out0_type *marker) {
    const int i = threadIdx.x;
    if (i == 0) { *d0 = *s0; *marker = 1; }
    if (i == 1) *d1 = *s1;
    if (i == 2) *d2 = *s2;
    if (i == 3) *d3 = *s3;
    if (i == 4) *d4 = *s4;
    if (i < 3) d5[i * ds] = s5[i * ss];
}
copy_eager_fields<<<1,32>>>(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p,
                             in6_p, in7_p, in8_p, in9_p, in10_p, in11_p,
                             (in5->num - 1) / 2, (in11->num - 1) / 2, out0_p);
CHECK(0 == cudaGetLastError());
"""


def _spans(fields, operands):
    """Accept only disjoint, aligned int64 writes, including view offsets."""
    ranges = []
    spans = []
    for i, (x, operand) in enumerate(zip(fields, operands)):
        if x.is_neg():
            return None
        stride = tuple(x._storage_strides())
        if i == 5 or i == 11:
            if (tuple(x.shape) != (3, 1) or len(stride) != 2 or stride[1] != 1
                    or not 1 <= stride[0] <= 65536):
                return None
            span = 2 * stride[0] + 1
        else:
            if tuple(x.shape) != (1,) or stride != (1,):
                return None
            span = 1
        start = operand.data_ptr()
        if not start or start % 8:
            return None
        end = start + 8 * span
        if any(start < hi and lo < end for lo, hi in ranges):
            return None
        if i < 6:
            ranges.append((start, end))
        spans.append(span)
    return spans


def _copy_rows(jt, fields, operands):
    spans = _spans(fields, operands)
    if spans is None:
        return False
    inputs = fields.copy()
    # CodeOp automatically packs noncontiguous inputs. Construct a dense
    # storage view and prove that it still denotes the very same address.
    views = []
    for index in (5, 11):
        if spans[index] > 3:
            x = fields[index]
            inputs[index] = x.as_strided((spans[index],), (1,))
            views.append(inputs[index])
    if views:
        jt.sync(views, False, False)
    for i in (5, 11):
        x = inputs[i]
        if (not x._storage_is_contiguous() or x.numel() != spans[i]
                or x._mem_ptr_now != operands[i]._address):
            return False
    marker = jt.code((1,), "int32", inputs, cuda_src=_COPY_ROWS)
    jt.sync([marker], False, False)
    return True

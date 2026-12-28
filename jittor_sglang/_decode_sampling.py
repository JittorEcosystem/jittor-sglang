"""Single-request CUDA kernels for the pinned position and greedy sampling APIs."""

import os


def _eligible(x):
    if (os.environ.get("JITTOR_SGLANG_FAST_SAMPLING", "1") == "0"
            or x.device.type != "cuda" or not x.is_contiguous()):
        return False
    import jittor as jt
    import torch

    from jittor._runtime import graph_replay, step_capture

    # Sampling and position calculation happen outside the model's no_grad
    # scope. They have integral outputs and no differentiable inputs here.
    return (jt.flags.use_cuda and not jt.flags.keep_graph
            and not step_capture.active() and not getattr(graph_replay._capture_state, "stack", ())
            and not torch.version.hip and not x.requires_grad
            and x.device.index in (None, torch.cuda.current_device())
            and torch.cuda.current_stream().cuda_stream == 0
            and not torch.cuda.is_current_stream_capturing())


_POSITION = r"""
__global__ static void decode_position(const in0_type *length, out0_type *position) {
    // Subtract in the original width, including the two's-complement minimum.
    const out0_type p = out0_type((unsigned long long)length[0] - 1ULL);
    position[0] = p < 0 ? 0 : p;
}
decode_position<<<1, 1>>>(in0_p, out0_p);
CHECK(0 == cudaGetLastError());
"""


def clamp_position(original, seq_lens):
    """Keep the input dtype here. ClampPositionOp performs the int64 cast."""
    if tuple(seq_lens.shape) == (1,) and _eligible(seq_lens):
        import jittor as jt
        import torch

        if seq_lens.dtype in (torch.int32, torch.int64) and seq_lens.stride(0) == 1:
            position = jt.code((1,), seq_lens.dtype, [seq_lens], cuda_src=_POSITION)
            # The scheduler can reuse the input buffer after the call returns.
            jt.sync([position], False, False)
            return position
    return original(seq_lens)


# argmax.cuh scans from -inf, index 0, with strict greater-than. A NaN or
# -inf therefore never replaces the seed. Encode an increasing value key
# followed by a decreasing token id so equal values take the lowest index.
# Zero is the sentinel for an empty warp. Scratch belongs to this invocation.
_ARGMAX = r"""
__global__ static void decode_warp_max(const in0_type *x, unsigned long long *scratch,
                                      unsigned n) {
    const unsigned lane = threadIdx.x + blockDim.x * blockIdx.x;
    unsigned long long best = 0;
    for (unsigned i = lane; i < n; i += blockDim.x * gridDim.x) {
        unsigned u = __float_as_uint(float(x[i]));
        const unsigned magnitude = u & 0x7fffffffu;
        if (magnitude > 0x7f800000u || u == 0xff800000u) continue;
        if (magnitude == 0) u = 0;  // +0 and -0 tie, even across warps
        const unsigned ordered = (u >> 31) ? ~u : (u ^ 0x80000000u);
        const unsigned long long key = ((unsigned long long)ordered << 32) | (~i);
        if (key > best) best = key;
    }
    for (int delta = 16; delta; delta >>= 1) {
        const auto other = __shfl_down_sync(0xffffffffu, best, delta);
        if (other > best) best = other;
    }
    if (!(lane & 31)) scratch[lane >> 5] = best;
}
__global__ static void decode_finalize(const unsigned long long *scratch,
                                       out0_type *out, int n) {
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < n; i += 32) {
        if (scratch[i] > best) best = scratch[i];
    }
    for (int delta = 16; delta; delta >>= 1) {
        const auto other = __shfl_down_sync(0xffffffffu, best, delta);
        if (other > best) best = other;
    }
    if (!threadIdx.x) out[0] = best ? ~unsigned(best) : 0u;
}
auto *scratch = reinterpret_cast<unsigned long long *>(out1_p);
decode_warp_max<<<out1->num / 8, 256>>>(in0_p, scratch, in0->num);
CHECK(0 == cudaGetLastError());
decode_finalize<<<1, 32>>>(scratch, out0_p, out1->num);
CHECK(0 == cudaGetLastError());
"""


def argmax(original, logits):
    """Specialize the sampler alias only when the official CUDA JIT would run."""
    if (logits.ndim != 2 or logits.shape[0] != 1 or not 4096 <= logits.shape[1] <= 2**24
            or not _eligible(logits)):
        return original(logits)

    import jittor as jt
    import torch
    from sglang.kernels.ops.sampling import argmax_jit

    if (logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or not argmax_jit._is_cuda_platform()):
        return original(logits)
    alignment = argmax_jit.current_arch().cuda.max_vec_bytes
    width = alignment // logits.element_size()
    if logits.shape[1] % width or logits.stride(1) != 1 or logits.stride(0) % width:
        return original(logits)
    # Preserve can_argmax's alignment check: torch's unaligned fallback has
    # different NaN semantics. The address is inspected only, never exported.
    jt.sync([logits], False, False)
    ptr = getattr(logits, "_mem_ptr_now", 0)
    if not ptr or ptr % alignment:
        return original(logits)
    result, _ = jt.code([(1,), (1024,)], ["int64", "int64"], [logits], cuda_src=_ARGMAX)
    jt.sync([result], False, False)
    return result

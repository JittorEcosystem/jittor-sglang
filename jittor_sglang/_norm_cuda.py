"""Single-pass residual addition and RMSNorm for the SGLang CUDA adapter."""

from functools import lru_cache


@lru_cache(maxsize=128)
def _source(hidden, eps, gemma):
    # Match the reduction order of jt.nn.rms_norm on FP32 inputs. At most
    # four elements per thread stay live across the reduction (hidden <= 4096).
    threads = min(1024, max(32, 1 << (hidden - 1).bit_length()))
    return r"""
    __device__ __forceinline__ float warp_sum(float v) {
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        return v;
    }

    __global__ static void sglang_add_rmsnorm(
            const in0_type* x, const in1_type* residual, const in2_type* weight,
            out0_type* y, out1_type* residual_out) {
        constexpr int hidden = %(hidden)d;
        constexpr int threads = %(threads)d;
        constexpr int warps = threads / 32;
        constexpr int items = (hidden + threads - 1) / threads;
        constexpr bool gemma = %(gemma)d;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const size_t base = static_cast<size_t>(blockIdx.x) * hidden;
        __shared__ float partial[warps];
        __shared__ float inverse_rms;

        float values[items];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int col = tid + i * threads;
            if (col < hidden) {
                const float added = float(x[base + col]) + float(residual[base + col]);
                const out1_type carried = out1_type(added);
                residual_out[base + col] = carried;
                // Only Gemma normalizes the rounded residual.
                values[i] = gemma ? float(carried) : added;
                sum += values[i] * values[i];
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = warp_sum(lane < warps ? partial[lane] : 0.0f);
            if (lane == 0) inverse_rms = rsqrtf(total / float(hidden) + %(eps).9ef);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int col = tid + i * threads;
            if (col < hidden) {
                float scale = float(weight[col]);
                if (gemma) scale += 1.0f;
                // Keep the normalized value in FP32 until after weighting.
                y[base + col] = out0_type((values[i] * inverse_rms) * scale);
            }
        }
    }

    sglang_add_rmsnorm<<<in0->num / %(hidden)d, %(threads)d>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p);
    CHECK(0 == cudaGetLastError());
    """ % dict(hidden=hidden, threads=threads, eps=eps, gemma=gemma)


def fused_add_rmsnorm(input, residual, weight, eps, *, gemma):
    """Return fresh outputs so deferred consumers can still read the old inputs."""
    import jittor as jt

    shape = tuple(input.shape)
    return jt.code(
        [shape, shape], [input.dtype, input.dtype], [input, residual, weight],
        cuda_src=_source(shape[1], eps, gemma),
    )

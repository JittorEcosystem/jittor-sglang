"""Group two cuBLAS projections and the existing SGLang SiLU in a Jittor op."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import os

from . import _decode_dense as dense, _decode_norm as norm, _triton_bounds as bounds

_HEADER = '''
#include <cublas_v2.h>
namespace jittor { cublasHandle_t cublas_bind_stream(); }
'''
_MATMUL = """
auto handle = cublas_bind_stream();
const float one = 1.0f, zero = 0.0f;
auto linear = [&](const void* x, const void* weight, void* y, int m, int k, int n) {
    CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n,m,k,
                       &one, weight, CUDA_R_16BF, k, x, CUDA_R_16BF, k,
                       &zero, y, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
};
"""
# The output of each projection and the activation are still rounded to
# BF16. The launch uses the Jittor-owned cuBLAS context and current stream.
@lru_cache(maxsize=32)
def _mlp_source(hidden, inner):
    gate = bounds._SILU_TEMPLATE.split("gate_mul<<<")[0].replace(
        "ROW_WIDTH", str(inner)).replace("INPUT_INDEX", "i + (i / width) * width")
    return gate + _MATMUL + f"""
linear(in0_p, in1_p, out1_p, in0->shape[0], {hidden}, {2*inner});
gate_mul<<<(out2->num + 255) / 256, 256>>>(out1_p, out2_p, out2->num);
CHECK(0 == cudaGetLastError());
linear(out2_p, in2_p, out0_p, in0->shape[0], {inner}, {hidden});
"""


@lru_cache(maxsize=1)
def _ready():
    import ctypes
    from sglang.srt.models import qwen2_moe
    from jittor.nn.functional import matrix
    process = ctypes.CDLL(None)
    if (not hasattr(process, '_ZN6jittor18cublas_bind_streamEv')
            or not hasattr(process, 'cublasGemmEx')
            or sha256(Path(qwen2_moe.__file__).read_bytes()).hexdigest() !=
            'b99549fdc4e09fee75641dd33a2cfdbb28a542089b7c2261d50d276fd5bc6a55'):
        return None
    return qwen2_moe, matrix._cublas_matmul


def _weight(proj, shape, x, bundle, kernel):
    jt, bf, linear, unquant, apply = bundle
    w = getattr(proj, 'weight', None)
    if w is None:
        return None
    if (not norm._observed(proj) and 'forward' not in vars(proj)
            and dense._allowed(proj, linear, unquant, apply)
            and w.dtype == bf and not w.requires_grad and w.placement_backend == 1
            and w.device_id == x.device_id and tuple(w.shape) == shape
            and w._storage_is_contiguous() and not getattr(w, '_jittor_torch_meta', False)
            and dense._selector()("matmul", x, w, 0, 1) is kernel):
        return w


def forward(original, self, x):
    owner = norm._owners.get()
    if (not owner or not owner.dense or not owner.quick_product
            or os.environ.get('JITTOR_SGLANG_MLP_PACKET', '1') == '0'
            or getattr(self, '_enable_silu_fp4_quant_fusion', True)
            or not (pair := _ready()) or not (bundle := dense._pinned())):
        return original(self, x)
    q, kernel = pair
    jt, bf, linear, _, _ = bundle
    act = self.act_fn
    if (type(self) is not q.Qwen2MoeMLP or type(act) is not q.SiluAndMul
            or norm._observed(act) or 'forward' in vars(act)
            or getattr(act._forward_method, '__func__', None) is not type(act).forward_cuda
            or type(self.gate_up_proj) is not linear.MergedColumnParallelLinear
            or type(self.down_proj) is not linear.RowParallelLinear
            or linear.get_parallel().tp_group.world_size != 1
            or not isinstance(x, jt.Var) or x.dtype != bf or not jt.flags.no_grad
            or getattr(x, '_jittor_torch_meta', False)
            or jt.flags.keep_graph or x.placement_backend != 1
            or x.ndim != 2 or x.shape[0] != owner.rows or not x._storage_is_contiguous()):
        return original(self, x)
    hidden = x.shape[1]
    weight = getattr(self.down_proj, 'weight', None)
    if weight is None or weight.ndim != 2:
        return original(self, x)
    inner = weight.shape[1]
    if not (0 < hidden <= 16384 and 0 < inner <= 65536 and inner % 128 == 0):
        return original(self, x)
    up = _weight(self.gate_up_proj, (2*inner, hidden), x, bundle, kernel)
    down = _weight(self.down_proj, (hidden, inner), x, bundle, kernel)
    if up is None or down is None:
        return original(self, x)
    n = owner.rows
    y, _, _ = jt.code([(n, hidden), (n, 2*inner), (n, inner)], [x.dtype]*3, [x, up, down],
                      cuda_header=_HEADER, cuda_src=_mlp_source(hidden, inner))
    owner.private_ffn = y
    return y

"""Dense projection dispatch for the pinned TP=1 eager CUDA worker."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ._decode_norm import _owners


@lru_cache(maxsize=1)
def _pinned():
    import jittor as jt
    import torch
    from sglang.srt.layers import linear
    from sglang.srt.layers.quantization import unquant
    if (torch.version.hip or unquant._use_aiter or unquant._is_cpu
            or sha256(Path(linear.__file__).read_bytes()).hexdigest()
            != "e925de23ce3d647988a4c4e2daade186b1c3e855d4ac45cfba94c627a4e8dab0"
            or sha256(Path(unquant.__file__).read_bytes()).hexdigest()
            != "9414d88fe12ed306fe6e84e60086468d7a3281b00fa4c7fe90769787f1997de7"):
        return None
    return jt, torch.bfloat16, linear, unquant, unquant.UnquantizedLinearMethod.apply


def _small_m(layer):
    # Jittor Module forwards a missing attribute back to object.__getattribute__.
    # Avoid the repeated exceptions on a standard module with no tiled weights.
    cls = type(layer)
    attrs = vars(layer)
    if ("small_m_tiled_weight" not in attrs
            and getattr(cls, "small_m_tiled_weight", None) is None
            and cls.__getattribute__ is object.__getattribute__
            and "__getattr__" not in vars(cls) and hasattr(cls, "__getattr__")
            and cls.__getattr__ is _plain_getattr()):
        return getattr(layer, "small_m_rowmajor", False)
    return (getattr(layer, "small_m_rowmajor", False)
            or getattr(layer, "small_m_tiled_weight", None) is not None)


@lru_cache(maxsize=1)
def _plain_getattr():
    import jittor as jt
    return jt.nn.Module.__getattr__


def _allowed(layer, linear, unquant, apply):
    if (layer.bias is not None or layer.skip_bias_add
            or type(layer.quant_method) is not unquant.UnquantizedLinearMethod
            or type(layer.quant_method).apply is not apply or "apply" in vars(layer.quant_method)
            or _small_m(layer)
            or linear.get_group_rank_size(layer.tp_group) != (0, 1)
            or unquant.get_bf16_gemm_backend() is not unquant.Bf16GemmBackend.AUTO):
        return False
    if type(layer) is linear.RowParallelLinear:
        return (layer.input_is_parallel and not layer.use_dp_attention_reduce
                and not layer.use_decode_attn_tp)
    return type(layer) in (linear.MergedColumnParallelLinear, linear.QKVParallelLinear) and not layer.gather_output


@lru_cache(maxsize=1)
def _selector():
    from jittor._runtime.dispatch import select_kernel
    return select_kernel


def _linear(jt, x, w):
    # Both operands are already two-dimensional BF16. Keep the live
    # dispatch choice and use the standard entry for all shape errors.
    if x.shape[1] == w.shape[1] and x.shape[1] > 0 and w.shape[0] > 0:
        kernel = _selector()("matmul", x, w, 0, 1)
        if kernel is not None:
            return kernel(x, w, 0, 1)
    return jt.nn.matmul_transpose(x, w, _op="linear", _names=("input", "weight"))


def project(original, self, input_, *args, **kwargs):
    # Module hooks still wrap this forward. Never intercept optional output
    # buffers, quantized weights, custom collectives, training or TP sharding.
    owners = _owners.get()
    if owners and getattr(owners, "dense", False) and not args and not kwargs:
        bundle = _pinned()
        if bundle:
            jt, bf, linear, unquant, apply = bundle
            if (isinstance(input_, jt.Var) and jt.flags.no_grad and not jt.flags.keep_graph
                    and input_.ndim == 2 and input_.shape[0] == getattr(owners, "rows", 1) and input_.dtype == bf
                    and input_.placement_backend == 1 and _allowed(self, linear, unquant, apply)):
                w = self.weight
                if (w.ndim == 2 and w.dtype == bf and w.placement_backend == 1
                        and w.device_id == input_.device_id and not w.requires_grad):
                    quick = getattr(owners, "quick_product", False)
                    if type(self) is linear.RowParallelLinear:
                        # Preserve the allocator context even when TP=1. The
                        # rank-size check above only excludes collectives.
                        with linear.use_symmetric_memory(
                                linear.get_parallel().tp_group,
                                disabled=self.tp_group is None or not linear.is_allocation_symmetric()):
                            if quick:
                                return _linear(jt, input_, w), None
                            return jt.nn.matmul_transpose(
                                input_, w, _op="linear", _names=("input", "weight")
                            ), None
                    if quick:
                        return _linear(jt, input_, w), None
                    return jt.nn.matmul_transpose(input_, w, _op="linear", _names=("input", "weight")), None
    return original(self, input_, *args, **kwargs)

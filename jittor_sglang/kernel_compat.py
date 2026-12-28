"""Opt-in publication of Jittor-backed SGLang kernel interfaces."""

import importlib.machinery
import importlib.util
import sys
import threading
import types


_MODULE_NAME = "sgl_kernel"
_QUANTIZATION_NAME = "sgl_kernel.quantization"
_KVCACHEIO_NAME = "sgl_kernel.kvcacheio"
_UTILS_NAME = "sgl_kernel.utils"
_registration_lock = threading.Lock()
_compat_module = types.ModuleType(_MODULE_NAME, __doc__)
_compat_module.__spec__ = importlib.machinery.ModuleSpec(
    _MODULE_NAME, loader=None, origin=__name__, is_package=True,
)
_compat_module.__path__ = _compat_module.__spec__.submodule_search_locations


def enable_sgl_kernel_compat() -> types.ModuleType:
    """Register the Jittor kernel implementation before importing SGLang."""
    with _registration_lock:
        return _register()


def _register():
    if sys.modules.get(_MODULE_NAME) is _compat_module:
        return _compat_module

    collision = "sgl_kernel is already installed or loaded. Refusing to replace it."
    if (any(name in sys.modules for name in (_MODULE_NAME, _QUANTIZATION_NAME, _KVCACHEIO_NAME, _UTILS_NAME))
            or importlib.util.find_spec(_MODULE_NAME) is not None):
        raise RuntimeError(collision)

    from . import _gguf_ops, _speculative_ops, kvcacheio
    from .activation import gelu_and_mul, gelu_tanh_and_mul, silu_and_mul
    from .attention import merge_state_v2
    from .fp8 import fp8_scaled_mm
    from .int8 import int8_scaled_mm
    from .moe import moe_sum, moe_sum_reduce
    from .norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm, gemma_rmsnorm, rmsnorm
    from .request_pool import assign_req_to_token_pool_cpu

    quantization = types.ModuleType(_QUANTIZATION_NAME, _gguf_ops.__doc__)
    quantization.__spec__ = importlib.machinery.ModuleSpec(_QUANTIZATION_NAME, loader=None)
    quantization.ggml_dequantize = _gguf_ops.ggml_dequantize
    quantization.ggml_mul_mat_vec_a8 = _gguf_ops.ggml_mul_mat_vec_a8
    quantization.ggml_mul_mat_a8 = _gguf_ops.ggml_mul_mat_a8
    quantization.ggml_moe_a8 = _gguf_ops.ggml_moe_a8

    utils = types.ModuleType(_UTILS_NAME, "Device capabilities for SGLang kernels.")
    utils.__spec__ = importlib.machinery.ModuleSpec(_UTILS_NAME, loader=None)
    utils.is_arch_support_pdl = is_arch_support_pdl

    operations = (
        merge_state_v2,
        _speculative_ops.assign_draft_cache_locs_contiguous_cpu,
        _speculative_ops.assign_extend_cache_locs_cpu,
        assign_req_to_token_pool_cpu,
        _speculative_ops.build_tree_kernel_efficient_cpu,
        kvcacheio.copy_all_layer_kv_cache_cpu,
        _speculative_ops.fill_accept_out_cache_loc_cpu,
        _speculative_ops.fill_bonus_tokens_cpu,
        fp8_scaled_mm, fused_add_rmsnorm, gelu_and_mul, gelu_tanh_and_mul,
        gemma_fused_add_rmsnorm, gemma_rmsnorm, int8_scaled_mm, moe_sum, moe_sum_reduce,
        rmsnorm, silu_and_mul, _speculative_ops.verify_tree_greedy_cpu,
    )
    for operation in operations:
        setattr(_compat_module, operation.__name__, operation)
    _compat_module.__all__ = [operation.__name__ for operation in operations]
    _compat_module.quantization = quantization
    _compat_module.kvcacheio = kvcacheio
    _compat_module.utils = utils
    if sys.modules.setdefault(_MODULE_NAME, _compat_module) is not _compat_module:
        raise RuntimeError(collision)
    sys.modules[_QUANTIZATION_NAME] = quantization
    sys.modules[_KVCACHEIO_NAME] = kvcacheio
    sys.modules[_UTILS_NAME] = utils
    return _compat_module


def is_arch_support_pdl() -> bool:
    """Whether the current device supports CUDA programmatic dependent launch."""
    import torch

    if getattr(torch.version, "hip", None) or getattr(torch.version, "musa", None):
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9

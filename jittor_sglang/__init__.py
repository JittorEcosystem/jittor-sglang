"""Pinned SGLang integration and opt-in Jittor kernel compatibility."""

from . import pins
from .sdpa import enable_bf16_sdpa
from .qkv import enable_qkv_fp32
from .inkling import enable_inkling_audio_functional, enable_inkling_libtorch
from .kernel_compat import enable_sgl_kernel_compat

__version__ = pins.VERSION

__all__ = [
    "compatibility",
    "describe_versions",
    "enable_inkling_audio_functional",
    "enable_inkling_libtorch",
    "enable_bf16_sdpa",
    "enable_qkv_fp32",
    "enable_sgl_kernel_compat",
    "pins",
    "verify_runtime",
]

compatibility = pins.compatibility
describe_versions = pins.describe_versions
verify_runtime = pins.verify_runtime

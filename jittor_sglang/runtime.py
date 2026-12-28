"""Opt-in runtime integration for the pinned SGLang server."""

from functools import lru_cache

from .kernel_compat import enable_sgl_kernel_compat
from .pins import UPSTREAM_VERSION


@lru_cache(maxsize=1)
def _register_cpu_kernels():
    """Keep the fragment alive with the runtime that owns its registration."""
    import torch
    from .activation import fused_sigmoid_mul_cpu

    from .fp8 import per_tensor_quant_fp8_cpu

    library = torch.library.Library("sgl_kernel", "FRAGMENT")
    if not hasattr(torch.ops.sgl_kernel, "fused_sigmoid_mul_cpu"):
        library.define("fused_sigmoid_mul_cpu(Tensor(a!) x, Tensor gate) -> ()")
        library.impl("fused_sigmoid_mul_cpu", fused_sigmoid_mul_cpu, "CPU")
    if not hasattr(torch.ops.sgl_kernel, "sgl_per_tensor_quant_fp8_cpu"):
        library.define("sgl_per_tensor_quant_fp8_cpu(Tensor input, Tensor? scale) -> (Tensor, Tensor)")
        library.impl("sgl_per_tensor_quant_fp8_cpu", per_tensor_quant_fp8_cpu, "CPU")
    return library


def _load_scalar_types(sglang, kernel):
    """Load just the pinned Python scalar descriptors, without the CUDA extension."""
    import importlib.util
    import sys
    from pathlib import Path

    name = "sgl_kernel.scalar_type"
    path = Path(sglang.__file__).resolve().parent / "kernels/aot/python/sgl_kernel/scalar_type.py"
    if not path.is_file():
        return
    if name in sys.modules:
        if getattr(kernel, "scalar_type", None) is not sys.modules[name]:
            raise RuntimeError("Conflicting sgl_kernel.scalar_type module")
        return
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    kernel.scalar_type = module


def _is_npu(original):
    # Torch compatibility publishes torch.npu on every build. Only an ACL
    # build should run SGLang's visibility check (including its error path).
    import jittor as jt

    if getattr(jt.compiler, "has_acl", False):
        return original()
    return False


def _rotary_inputs(module, args):
    # Qwen2 calls rotary_emb(positions, q, k) on slices of a fused projection.
    if len(args) >= 3 and args[1] is not None and args[2] is not None and args[1].device.type == "cuda":
        return args[0], args[1].contiguous(), args[2].contiguous(), *args[3:]


def _attention_inputs(module, args):
    if len(args) >= 3 and args[2] is not None and args[2].device.type == "cuda":
        return args[0], args[1], args[2].contiguous(), *args[3:]


def _prepare_qwen2(result, layer, *args, **kwargs):
    # Keep text and token-only servers on the same projection, including
    # when one of them asks for hidden states and the other does not.
    if getattr(layer, "qkv_proj", None) is not None:
        from .qkv import enable_qkv_fp32

        enable_qkv_fp32(layer.qkv_proj, separate_bias=True)

    # get_rope() shares a rotary embedding between layers. Keep a single
    # handle on each instance, leaving the upstream forward methods intact.
    for module, hook in ((layer.rotary_emb, _rotary_inputs), (layer.attn, _attention_inputs)):
        if "_jittor_qkv_hook" not in vars(module):
            module._jittor_qkv_hook = module.register_forward_pre_hook(hook)


def _argmax(original, logits, out=None, workspace=None, *args, **kwargs):
    if workspace is None and logits.device.type == "cuda":
        import torch

        workspace = torch.zeros(logits.size(0), dtype=torch.int64, device=logits.device)
    return original(logits, out, workspace, *args, **kwargs)


def _apply(registry, targets):
    for name, hook, kind in targets:
        if name in registry._patched:
            raise RuntimeError(f"SGLang hook target already active: {name}")
        registry.register(name, hook, kind)
    # This version logs registration failures instead of raising them.
    registry.apply_hooks()
    for name, _, _ in targets:
        if name not in registry._patched:
            raise RuntimeError(f"Could not activate SGLang hook: {name}")


@lru_cache(maxsize=1)
def enable_runtime():
    """Enable the server integration once per process, before server_args."""
    import torch

    if not hasattr(torch, "compat_report_torch_api_version"):
        raise RuntimeError("The Jittor torch frontend must be active before server startup")
    import sglang

    if sglang.__version__.lstrip("v") != UPSTREAM_VERSION.lstrip("v"):
        raise RuntimeError(f"Expected SGLang {UPSTREAM_VERSION}, got {sglang.__version__}")
    kernel = enable_sgl_kernel_compat()
    if torch.cuda.is_available():
        _load_scalar_types(sglang, kernel)
    if not torch.cuda.is_available():
        _register_cpu_kernels()
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # parallel_state checks is_npu at import time. Loading the model hooks
    # first would trigger that import before the device adapter is active.
    _apply(HookRegistry, [
        ("sglang.srt.utils.device.is_npu", _is_npu, HookType.AROUND),
    ])
    if torch.cuda.is_available() and torch.version.cuda is not None:
        # Import explicitly so dependency errors retain their real traceback
        # instead of being hidden by pkgutil.resolve_name in HookRegistry.
        from importlib import import_module

        import_module("sglang.launch_server")
        import_module("sglang.srt.models.qwen2")
        from . import _decode_mlp, _prefill_gdn, _decode_attention, _decode_copy, _decode_dense, _decode_gate, _decode_gdn, _decode_norm, _decode_sampling, _triton_bounds
        import os

        if os.environ.get("JITTOR_SGLANG_FAST_DECODE", "1") != "0":
            _triton_bounds.install()
            _apply(HookRegistry, [
                ("sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_decode",
                 _decode_norm.eager_decode, HookType.AROUND),
                ("sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend",
                 _triton_bounds.eager_extend, HookType.AROUND),
                ("sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
                 _decode_norm.batch_loaded, HookType.AFTER),
                ("sglang.kernels.ops.memory.small_copy.try_small_copy",
                 _decode_copy.try_small_copy, HookType.AROUND),
                ("sglang.kernels.ops.attention.clamp_position.clamp_position_cuda",
                 _decode_sampling.clamp_position, HookType.AROUND),
                ("sglang.srt.layers.sampler.sampler_argmax",
                 _decode_sampling.argmax, HookType.AROUND),
                ("sglang.srt.models.qwen2_moe.Qwen2MoeMLP.forward",
                 _decode_mlp.forward, HookType.AROUND),
                ("sglang.srt.layers.linear.ColumnParallelLinear.forward",
                 _decode_dense.project, HookType.AROUND),
                ("sglang.srt.layers.linear.RowParallelLinear.forward",
                 _decode_dense.project, HookType.AROUND),
                ("sglang.srt.layers.layernorm.GemmaRMSNorm._forward_impl",
                 _decode_norm.gemma_pair, HookType.AROUND),
                ("sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
                 _decode_gdn.grouped_forward, HookType.AROUND),
                ("sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
                 _decode_gate.private_attention, HookType.AROUND),
                ("sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend.forward_extend",
                 _prefill_gdn.forward_extend, HookType.AROUND),
                ("sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend.forward_decode",
                 _decode_gdn.forward_decode, HookType.AROUND),
                ("sglang.kernels.ops.attention.fla.layernorm_gated.RMSNorm.forward_cuda",
                 _decode_attention.gated_norm, HookType.AROUND),
                ("sglang.srt.layers.attention.torch_native_backend.TorchNativeAttnBackend.forward_extend",
                 _decode_attention.single_extend, HookType.AROUND),
                ("sglang.srt.layers.attention.torch_native_backend.TorchNativeAttnBackend.forward_decode",
                 _decode_attention.single_decode, HookType.AROUND),
                ("sglang.srt.models.qwen3_5.fused_qk_gemma_rmsnorm_rope_gate",
                 _triton_bounds.compact_rope, HookType.AROUND),
                ("sglang.srt.layers.activation.SiluAndMul.forward_cuda",
                 _triton_bounds.silu_decode, HookType.AROUND),
            ])
        _apply(HookRegistry, [
            ("sglang.srt.mem_cache.memory_pool.store_cache", _decode_attention.store_cache, HookType.AROUND),
            ("sglang.kernels.ops.sampling.argmax_jit.argmax", _argmax, HookType.AROUND),
            ("sglang.srt.models.qwen2.Qwen2Attention.__init__", _prepare_qwen2, HookType.AFTER),
        ])


def _generate_contract(original, body):
    """Validate the pinned engine's 'last' mode without changing the request."""
    if isinstance(body, dict):
        mode = body.get("return_hidden_states")
        # The generated BoolOrList schema predates this engine mode. Project
        # only the supported literal for schema validation. TokenizerManager
        # still receives the actual mode and enforces the server capture limit.
        if mode == "last":
            body = {**body, "return_hidden_states": True}
        elif isinstance(mode, list) and "last" in mode:
            body = {**body, "return_hidden_states": [
                True if value == "last" else value for value in mode
            ]}
    return original(body)


@lru_cache(maxsize=1)
def _enable_http_contract():
    """Install only in the Jittor HTTP launcher, never in offline workers."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    _apply(HookRegistry, [
        ("sglang.srt.entrypoints.http_server.generate_contract_error",
         _generate_contract, HookType.AROUND),
    ])

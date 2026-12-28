"""Functional residual pairs for the pinned, single-token Qwen3.5 decoder."""

import math
import os
import sys
import threading
from contextvars import ContextVar

from . import _triton_bounds, norm

# Only the specific modules of this invocation may consume private pairs.
_owners = ContextVar("sglang_decode_norm_owners", default=None)


class _DecodeOwners(set):
    """Keep batch-copy permission separate from the private norm module IDs."""
    loading = True

    def __init__(self):
        super().__init__()
        self.worker = threading.current_thread()
        self.rows = 1
        self.stream = None
        self.scratch = {}
        self.busy = False
        self.defer_norm = False
        self.dense = False
        self.quick_product = False
        self.reuse_recipe = False
        self.reuse_views = False
        self.group_enabled = None
        self.private_ffn = None
        self.private_gdn = None
        self.carried = None
        self.carried_var = None

    def clear(self):
        self.rows = 1
        self.loading = False
        self.stream = None
        self.defer_norm = False
        self.dense = False
        self.quick_product = False
        self.reuse_recipe = False
        self.reuse_views = False
        self.group_enabled = None
        self.private_ffn = None
        self.private_gdn = None
        self.carried = None
        self.carried_var = None
        self.scratch.clear()
        super().clear()


def _observed(module):
    if module is None:
        return False
    state = vars(module)
    return state.get("_forward_hooks") or state.get("_forward_pre_hooks")


def _observed_layer(layer):
    # Projection hooks can expose either side of an otherwise private pair.
    attn = getattr(layer, "linear_attn", None)
    return (_observed(layer) or _observed(attn) or _observed(getattr(attn, "out_proj", None))
            or _observed(getattr(layer, "o_proj", None)) or _observed(layer.mlp)
            or _observed(getattr(layer.mlp, "down_proj", None)))


def _prompt_rows(batch):
    if not _triton_bounds._prefill.get() or batch.input_ids is None:
        return 0
    n = batch.input_ids.numel()
    if (batch.batch_size != 1 or not batch.forward_mode.is_extend_without_speculative()
            or not 1 < n <= 4096 or getattr(batch, "extend_num_tokens", None) != n
            or getattr(batch, "seq_lens_sum", None) != n
            or getattr(batch, "extend_prefix_lens_cpu", None) != [0]):
        return 0
    return n


def _private_norms(runner, batch, proxy):
    """Exclude externally provided or retained storage and nonstandard handoffs."""
    q = sys.modules.get("sglang.srt.models.qwen3_5")
    model = runner.model_runner.model
    rows = _prompt_rows(batch)
    if (q is None or type(model) is not q.Qwen3_5ForConditionalGeneration
            or type(model.model) is not q.Qwen3_5ForCausalLM
            or proxy is not None or (not rows and not batch.forward_mode.is_decode())
            or batch.batch_size != 1 or batch.input_embeds is not None
            or batch.input_ids is None or tuple(batch.input_ids.shape) != (rows or 1,)
            or getattr(batch, "return_hidden_states", False)
            or getattr(batch, "spec_info", None) is not None
            or getattr(model, "capture_aux_hidden_states", False)
            or os.environ.get("JITTOR_SGLANG_FUNCTIONAL_NORM", "1") == "0"
            or os.environ.get("JITTOR_SGLANG_FUSED_ADD_RMSNORM", "1") == "0"
            or os.environ.get("JITTOR_COMPAT_FAST_NORM_WRITE", "1") == "0"):
        return frozenset()

    import jittor as jt
    import torch
    from jittor._runtime import graph_replay, step_capture

    core = model.model
    if (core.pp_group.world_size != 1 or q.get_parallel().tp_size != 1
            or core.layers_to_capture or core.flashinfer_mnnvl_cutedsl_fusion is not None
            or jt.flags.keep_graph or step_capture.active()
            or getattr(graph_replay._capture_state, "stack", ())
            or getattr(runner.model_runner, "enable_lora", False)
            or _observed(model)
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream != 0
            or _observed(core) or _observed(core.embed_tokens)):
        return frozenset()
    modules = [core.norm]
    for layer in core.layers:
        if _observed_layer(layer) or getattr(layer, "_is_layer_to_capture", False):
            return frozenset()
        modules.extend((layer.input_layernorm, layer.post_attention_layernorm))
    if any(type(m) is not q.GemmaRMSNorm or _observed(m) for m in modules):
        return frozenset()
    return map(id, modules)


def eager_decode(original, self, forward_batch, pp_proxy_tensors=None):
    owners = _DecodeOwners()
    token = _owners.set(owners)
    try:
        return _triton_bounds.eager_decode(original, self, forward_batch, pp_proxy_tensors)
    finally:
        owners.clear()  # Invalidate copied contexts too.
        _owners.reset(token)


def batch_loaded(result, self, forward_batch, pp_proxy_tensors=None, **kwargs):
    # Check the batch the model actually receives after eager staging. In
    # decode prepare_mm_inputs creates a fresh embedding unless input_embeds
    # supplies a destination. Both pinned readouts consume both return values.
    owners = _owners.get()
    if owners is not None:
        owners.clear()
        owners.update(_private_norms(self, result, pp_proxy_tensors))
        owners.rows = _prompt_rows(result) or 1
        owners.dense = os.environ.get("JITTOR_SGLANG_SINGLE_DENSE", "1") != "0"
        owners.group_enabled = all(os.environ.get(name, "1") != "0" for name in
                                   ("JITTOR_SGLANG_GDN_PREP", "JITTOR_SGLANG_GROUP_GDN",
                                    "JITTOR_SGLANG_FAST_GDN"))
        owners.reuse_views = os.environ.get("JITTOR_SGLANG_POOL_VIEWS", "1") != "0"
        owners.reuse_recipe = os.environ.get("JITTOR_SGLANG_REUSE_GDN", "1") != "0"
        owners.quick_product = os.environ.get("JITTOR_SGLANG_ROW_PRODUCT", "1") != "0"
        owners.defer_norm = os.environ.get("JITTOR_SGLANG_DEFER_NORM", "1") != "0"


def _fresh_projection(owners, x, residual):
    """Prove disjointness without submitting the pending projection.

    Both native matrix products allocate their own output. The other input
    must already have storage or be the exact, still-unrebound second output
    of our preceding private pair. Unknown producers and views still take
    the address-checked path below.
    """
    return (isinstance(owners, _DecodeOwners) and owners.defer_norm
            and owners.worker is threading.current_thread()
            and not x._mem_ptr_now and not x._is_view()
            and (x._producer_name() in ("mapped_matmul", "cublas_matmul")
                 or (x is owners.private_ffn and x._producer_name() == "code"))
            and x.var_ptr != residual.var_ptr
            and ((residual.is_finished and residual._mem_ptr_now != 0)
                 or (residual is owners.carried and residual.var_ptr == owners.carried_var)))


def gemma_pair(original, self, x, residual=None, post_residual_addition=None):
    # The pinned model enters no_grad inside its forward, after load_batch.
    owners = _owners.get()
    if (owners and id(self) in owners and residual is not None
            and post_residual_addition is None and x is not residual):
        import jittor as jt
        import torch

        # In inference the kernel only reads the current parameter. Do not
        # allocate a detached .data holder for each layer and decode step.
        weight = self.weight
        w = weight if type(weight) in (jt.Var, torch.Tensor, torch.nn.Parameter) else weight.data
        eps = float(self.variance_epsilon)
        shape = tuple(x.shape)
        if (jt.flags.no_grad and not jt.flags.keep_graph
                and len(shape) == 2 and shape[0] == getattr(owners, "rows", 1) and 0 < shape[1] <= 4096
                and tuple(residual.shape) == shape and tuple(w.shape) == shape[1:]
                and x.dtype == residual.dtype == w.dtype == torch.bfloat16
                and _same_cuda(x, residual, w)
                and x._storage_is_contiguous() and residual._storage_is_contiguous()
                and w._storage_is_contiguous()
                and math.isfinite(eps) and eps > 0):
            outputs = norm._cuda_fused_add(x, residual, w, eps, gemma=True)
            # A submitted GDN output already has storage. Check both live
            # addresses before deferring the consumer, including any aliases.
            if (_fresh_projection(owners, x, residual)
                    or (isinstance(owners, _DecodeOwners) and owners.defer_norm
                        and x is owners.private_gdn
                        and owners.worker is threading.current_thread()
                        and x.is_finished and residual.is_finished
                        and x._mem_ptr_now and residual._mem_ptr_now
                        and abs(x._mem_ptr_now - residual._mem_ptr_now) >= x.nbytes)):
                # Both output holders remain live. Their first consumer
                # submits the same CUDA kernel together with its own graph.
                owners.carried = outputs[1]
                owners.carried_var = outputs[1].var_ptr
                return outputs[0], outputs[1]
            # Submit dependencies and both fresh outputs together. No global
            # reader sweep, host wait, pointer export or mutation of aliases.
            jt.sync(outputs, False, False)
            # Different tensor objects may still alias. At this point the
            # input allocations exist, so this needs no extra submission.
            a, b = x._mem_ptr_now, residual._mem_ptr_now
            if a and b and abs(a - b) >= x.nbytes:
                return outputs[0], outputs[1]
    return original(self, x, residual, post_residual_addition)


def _same_cuda(x, residual, weight):
    # Explicit CUDA placement has a native integer device index. Legacy
    # tensors still need the frontend's residency and device-context rules.
    if (x.placement_backend == residual.placement_backend == weight.placement_backend == 1
            and not getattr(x, "_jittor_torch_meta", False)
            and not getattr(residual, "_jittor_torch_meta", False)
            and not getattr(weight, "_jittor_torch_meta", False)):
        return x.device_id == residual.device_id == weight.device_id
    device = x.device
    return device.type == "cuda" and device == residual.device == weight.device

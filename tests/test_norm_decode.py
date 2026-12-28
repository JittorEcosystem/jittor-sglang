"""Contracts for the private decoder optimization and the public fallback."""
import os
import sys
from contextvars import copy_context
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_norm as reg


class DecodeScopeTests(TestCase):
    def setUp(self):
        class Model:
            pass

        class Core:
            pass

        self.layer = Obj(input_layernorm=Obj(), post_attention_layernorm=Obj(),
                         mlp=Obj(down_proj=Obj()), linear_attn=Obj(out_proj=Obj()))
        self.core = core = Core()
        core.layers = [self.layer]
        core.norm = Obj()
        core.embed_tokens = Obj()
        core.pp_group = Obj(world_size=1)
        core.layers_to_capture = []
        core.flashinfer_mnnvl_cutedsl_fusion = None
        model = Model()
        model.model = core
        self.runner = Obj(model_runner=Obj(model=model))
        self.batch = Obj(forward_mode=Obj(is_decode=lambda: True), batch_size=1,
                         input_embeds=None, input_ids=Obj(shape=(1,)))
        self.modules = {
            "sglang.srt.models.qwen3_5": Obj(Qwen3_5ForConditionalGeneration=Model,
                Qwen3_5ForCausalLM=Core, GemmaRMSNorm=Obj, get_parallel=lambda: Obj(tp_size=1)),
            "jittor": Obj(flags=Obj(no_grad=True, keep_graph=False)),
            "jittor._runtime": Obj(graph_replay=Obj(_capture_state=Obj()),
                                   step_capture=Obj(active=lambda: False)),
            "torch": Obj(cuda=Obj(is_current_stream_capturing=lambda: False,
                                  current_stream=lambda: Obj(cuda_stream=0))),
        }

    def test_plain_decode_only(self):
        def selected():
            return set(reg._private_norms(self.runner, self.batch, None))

        with patch.dict(sys.modules, self.modules), patch.dict(os.environ, {
                "JITTOR_SGLANG_FUNCTIONAL_NORM": "1", "JITTOR_SGLANG_FUSED_ADD_RMSNORM": "1",
                "JITTOR_COMPAT_FAST_NORM_WRITE": "1"}):
            self.assertEqual(len(selected()), 3)
            self.assertFalse(reg._private_norms(self.runner, self.batch, object()))
            for obj, name, value in [
                (self.batch, "batch_size", 2), (self.batch, "input_embeds", object()),
                (self.batch, "forward_mode", Obj(is_decode=lambda: False)),
                (self.core, "layers_to_capture", [1]), (self.core.pp_group, "world_size", 2),
                (self.core.norm, "_forward_hooks", {1: object()}),
                (self.layer.mlp, "_forward_hooks", {1: object()}),
                (self.layer.linear_attn.out_proj, "_forward_pre_hooks", {1: object()}),
                (self.modules["jittor"].flags, "keep_graph", True),
                (self.modules["jittor._runtime"].step_capture, "active", lambda: True),
                (self.modules["jittor._runtime"].graph_replay._capture_state, "stack", (1,)),
                (self.modules["torch"].cuda, "is_current_stream_capturing", lambda: True),
            ]:
                with self.subTest(name=name), patch.object(obj, name, value, create=True):
                    self.assertFalse(selected())
            with patch.dict(os.environ, {"JITTOR_SGLANG_FUNCTIONAL_NORM": "0"}):
                self.assertFalse(selected())

    def test_restore_on_exception_and_foreign_module_fallback(self):
        norm = self.core.norm
        old = Mock(return_value="original")
        inherited = []
        def run(*args):
            reg.batch_loaded(self.batch, self.runner, object())
            inherited.append(copy_context())
            self.assertIn(id(norm), reg._owners.get())
            self.assertEqual(reg.gemma_pair(old, Obj(), 1, 2), "original")
            self.assertEqual(reg.gemma_pair(old, norm, 1, 2, 3), "original")
            self.assertEqual(reg.gemma_pair(old, norm, 1), "original")
            raise ValueError("abort")
        with patch.object(reg, "_private_norms", return_value={id(norm)}), \
                patch.object(reg._triton_bounds, "eager_decode", run), self.assertRaises(ValueError):
            reg.eager_decode(None, self.runner, self.batch)
        self.assertFalse(reg._owners.get())
        self.assertFalse(inherited[0].run(reg._owners.get))
        self.assertEqual(reg.gemma_pair(old, norm, 1, 2), "original")

    def test_defer_requires_private_storage_and_unrebound_output(self):
        scope = reg._DecodeOwners()
        x = Obj(_mem_ptr_now=0, _is_view=lambda: False, var_ptr=7,
                _producer_name=lambda: "mapped_matmul")
        r = Obj(is_finished=True, _mem_ptr_now=1024, var_ptr=8)
        self.assertFalse(reg._fresh_projection(scope, x, r))
        scope.defer_norm = True
        self.assertTrue(reg._fresh_projection(scope, x, r))
        for key, value in (("_mem_ptr_now", 1024), ("var_ptr", 8),
                           ("_producer_name", lambda: "reshape"), ("_is_view", lambda: True)):
            with patch.object(x, key, value):
                self.assertFalse(reg._fresh_projection(scope, x, r))
        r.is_finished = False
        self.assertFalse(reg._fresh_projection(scope, x, r))
        scope.carried, scope.carried_var = r, r.var_ptr
        self.assertTrue(reg._fresh_projection(scope, x, r))
        r.var_ptr = 11
        self.assertFalse(reg._fresh_projection(scope, x, r))
        scope.clear()
        self.assertIsNone(scope.carried)
        self.assertFalse(scope.defer_norm)

    def test_explicit_device_does_not_hide_meta_or_other_devices(self):
        a, r, w = [Obj(placement_backend=1, device_id=0, device=Obj(type="cuda", index=0))
                   for _ in range(3)]
        self.assertTrue(reg._same_cuda(a, r, w))
        w.device_id = 1
        self.assertFalse(reg._same_cuda(a, r, w))
        w.device_id = 0
        w._jittor_torch_meta = True
        w.device = Obj(type="meta")
        self.assertFalse(reg._same_cuda(a, r, w))


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor Torch frontend")
class DecodeCudaTests(TestCase):
    def test_projection_pairs_match_eager_across_consumers(self):
        import jittor as jt
        import torch
        import numpy as np

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        rng = np.random.default_rng(37)

        def tensor(shape):
            return torch.from_numpy(rng.normal(size=shape).astype("float32")).to(
                device="cuda", dtype=torch.bfloat16)

        def host(x):
            return x.float().cpu().numpy().copy()

        def run(defer):
            owners = reg._DecodeOwners()
            owners.add(id(module))
            owners.defer_norm = defer
            token = reg._owners.set(owners)
            outputs = []
            try:
                y, r = start, residual
                for proj in projections:
                    x = jt.nn.linear(y, proj)
                    y, r = reg.gemma_pair(Mock(side_effect=AssertionError("fallback")),
                                         module, x, r)
                    outputs.extend((y, r))
                # A real consumer must materialize both live results.
                consumer = host(y.float() + r.float())
                return [consumer] + [host(value) for value in outputs]
            finally:
                owners.clear()
                reg._owners.reset(token)

        with torch.no_grad():
            start, residual = tensor((1, 128)), tensor((1, 128))
            module = Obj(weight=torch.nn.Parameter(tensor((128,)), requires_grad=False),
                         variance_epsilon=1e-6)
            projections = [tensor((128, 128)) for _ in range(3)]
            jt.sync([start, residual, module.weight] + projections, False, False)
            before = [host(t) for t in (start, residual, module.weight)]
            eager, deferred = run(False), run(True)
            for expected, actual in zip(eager, deferred):
                np.testing.assert_array_equal(expected, actual)
            for expected, t in zip(before, (start, residual, module.weight)):
                np.testing.assert_array_equal(expected, host(t))

    def test_matches_original_without_mutating_pending_inputs(self):
        import jittor as jt
        import torch
        import numpy as np

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")

        def host(x):
            return x.float().cpu().numpy().copy()

        rng = np.random.default_rng(91)
        def tensor(shape):
            return torch.from_numpy(rng.normal(size=shape).astype("float32")).to(
                device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            w = tensor(2048)
            m = Obj(weight=Obj(data=w), variance_epsilon=1e-6)
            x, r = tensor((1, 2048)), tensor((1, 2048))
            before = [host(t) for t in (x, r, w)]
            ref, carried = x.clone(), r.clone()
            reg.norm.gemma_fused_add_rmsnorm(ref, carried, w)
            lazy_input = x + torch.zeros_like(x)
            pending = r.float() + 1.0
            token = reg._owners.set({id(m)})
            try:
                with patch.object(jt, "sync_all", side_effect=AssertionError("global sweep")):
                    y, new_r = reg.gemma_pair(Mock(side_effect=AssertionError("fallback")),
                                              m, lazy_input, r)
                self.assertTrue(y.is_finished and new_r.is_finished)
                self.assertIsNot(new_r, r)
                self.assertIsNot(y, lazy_input)
                for v, expected in zip((lazy_input, r, w), before):
                    np.testing.assert_array_equal(host(v), expected)
                np.testing.assert_array_equal(host(pending), before[1] + 1.0)
                np.testing.assert_array_equal(host(y), host(ref))
                np.testing.assert_array_equal(host(new_r), host(carried))
                old = Mock(return_value="fallback")
                self.assertEqual(reg.gemma_pair(old, m, x.float(), r), "fallback")
                self.assertEqual(reg.gemma_pair(old, m, x, x), "fallback")
                self.assertEqual(reg.gemma_pair(old, m, x, x.detach()), "fallback")
                with torch.enable_grad():
                    self.assertEqual(reg.gemma_pair(old, m, x, r), "fallback")
            finally:
                reg._owners.reset(token)

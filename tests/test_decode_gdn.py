"""Private GDN buffers must preserve all of the upstream visible results."""
from contextvars import copy_context
import os
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_gdn as gdn
from jittor_sglang import _decode_norm as norm


class DecodeGuards(TestCase):
    def test_launch_preserves_replaced_dispatch_and_live_arguments(self):
        class Operand:
            pass

        class Kernel:
            def run(self, grid, **kwargs):
                return "original", grid, kwargs

            def __getitem__(self, grid):
                return lambda **kwargs: self.run(grid, **kwargs)

        kernel = Kernel()
        dispatch = Mock(return_value="jittor")
        bridge = Kernel, Kernel.run, Kernel.__getitem__, Operand, NS(run=dispatch)
        grid = (4, 16)
        with patch.object(gdn, "_bridge", return_value=bridge):
            for index in (2, 0):
                x = Operand()
                args = dict(mixed_qkv=x, index=index)
                self.assertEqual(gdn._launch(kernel, grid, x, args), "jittor")
                dispatch.assert_called_with(kernel, (), args, grid)
            other = object()
            self.assertEqual(gdn._launch(kernel, grid, other, dict(x=other)),
                             ("original", grid, dict(x=other)))
            with patch.object(Kernel, "run", return_value="class"):
                self.assertEqual(gdn._launch(kernel, grid, x, args), "class")
            with patch.object(kernel, "run", return_value="instance"):
                self.assertEqual(gdn._launch(kernel, grid, x, args), "instance")
            with patch.object(Kernel, "__getitem__", return_value=lambda **kw: "custom"):
                self.assertEqual(gdn._launch(kernel, grid, x, args), "custom")
            self.assertEqual(dispatch.call_count, 2)

    def test_decode_layout_honors_current_placement_and_meta(self):
        class Tensor:
            dtype = object()
            shape = (8,)
            placement_backend = 1
            device_id = 0

            def _storage_is_contiguous(self):
                return True

        device = NS(index=0, type="cuda")
        x = Tensor()

        def eligible(value):
            return gdn._layout(value, device, x.dtype, x.shape, Tensor)

        self.assertTrue(eligible(x))
        x.device_id = 1
        self.assertFalse(eligible(x))
        x.device_id = 0
        x._jittor_torch_meta = True
        self.assertFalse(eligible(x))
        x._jittor_torch_meta = False
        x.placement_backend = -1
        x.device = device
        self.assertTrue(eligible(x))

        class Custom(Tensor):
            device = NS(index=1, type="cuda")
        self.assertFalse(eligible(Custom()))

    def test_eager_scope_invalidated_on_error(self):
        retained = []

        def execute(*args):
            owner = norm._owners.get()
            owner.add(100)
            owner.scratch[1] = object()
            retained.append(copy_context())
            with patch.dict(os.environ, JITTOR_SGLANG_GDN_PREP="0"):
                self.assertIsNone(gdn._scope())
            owner.busy = True
            self.assertIsNone(gdn._scope())
            owner.busy = False
            with patch.object(gdn.threading, "current_thread", return_value=object()):
                self.assertIsNone(gdn._scope())
            raise ValueError("interrupted")

        with patch.object(norm._triton_bounds, "eager_decode", execute):
            with self.assertRaisesRegex(ValueError, "interrupted"):
                norm.eager_decode(None, None, None)
        self.assertFalse(retained[0].run(norm._owners.get).scratch)
        self.assertIsNone(retained[0].run(gdn._scope))

    def test_unpacked_and_out_of_scope_always_delegate(self):
        ref = Mock(return_value="official")
        for v in (1, (1,), (1, 2)):
            self.assertEqual(gdn.forward_decode(ref, None, 3, 4, v, 5, 6, extra=7), "official")
            ref.assert_called_with(None, 3, 4, v, 5, 6, extra=7)

    def test_diagnostic_custom_and_replay_paths_keep_original(self):
        class Dispatcher:
            supports_packed_decode = True
            packed_decode = object()

        class Decode:
            packed_decode = object()

        class Backend:
            enable_mis = False

        mod = NS(GDNAttnBackend=Backend, GDNKernelDispatcher=Dispatcher,
                 _fused_decode_proj_conv_logged=True, _fused_decode_log_layer_hits=False,
                 _fused_decode_verify_real_tensors=False)
        impl = NS(TritonGDNKernel=Decode)
        layer = NS(bias=None, activation="silu", q_dim=2048, k_dim=2048, v_dim=2048,
                   num_v_heads=16, head_k_dim=128, head_v_dim=128)
        meta = NS(replayssm_write_pos=None, replayssm_force_flush=None)
        batch = NS(batch_size=1, forward_mode=NS(is_decode=lambda: True))
        worker = Backend()
        worker.kernel_dispatcher = disp = Dispatcher()
        disp.decode_kernel = Decode()
        reviewed = (mod, impl, None, None, None, Dispatcher.packed_decode, Decode.packed_decode)
        def check():
            return gdn._standard(layer, batch, worker, meta, reviewed)
        self.assertTrue(check())
        for target, key, value in (
                (batch, "batch_size", 2), (worker, "enable_mis", True),
                (disp, "decode_kernel", object()), (disp, "supports_packed_decode", False),
                (meta, "replayssm_write_pos", 1), (meta, "replayssm_force_flush", True),
                (layer, "num_v_heads", 12), (layer, "bias", object()),
                (mod, "_fused_decode_verify_real_tensors", True),
                (mod, "_fused_decode_log_layer_hits", True),
                (disp.decode_kernel, "packed_decode", Mock()),
                (Dispatcher, "packed_decode", Mock()), (Decode, "packed_decode", Mock())):
            with patch.object(target, key, value, create=True):
                self.assertFalse(check(), key)


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "Jittor CUDA required")
class NativeDecode(TestCase):
    def setUp(self):
        import jittor
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        self.owner = norm._DecodeOwners()
        self.owner.add(1)
        token = norm._owners.set(self.owner)
        self.addCleanup(norm._owners.reset, token)
        self.addCleanup(self.owner.clear)

    def test_multistep_state_and_saved_outputs_match_official(self):
        import jittor as jt
        import numpy as np
        import torch
        from sglang.kernels.ops.attention import triton_gdn_fused_proj as projection
        from sglang.kernels.ops.attention.fla import layernorm_gated as norm_op
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

        rng = np.random.default_rng(313)
        def data(*dims, dtype=torch.bfloat16):
            x = (rng.normal(size=dims) * 0.1).astype(np.float32)
            return torch.tensor(x, device="cuda", dtype=dtype)

        def check(x, y):
            self.assertEqual(x.dtype, y.dtype)
            self.assertEqual(tuple(x.shape), tuple(y.shape))
            self.assertEqual(x.stride(), y.stride())
            np.testing.assert_array_equal(x.float().cpu().numpy(), y.float().cpu().numpy())

        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
            self.assertIs(gdn._scope(), self.owner)
            with torch.cuda.stream(torch.cuda.Stream()):
                self.assertIsNone(gdn._scope())
            self.assertIs(gdn._scope(), self.owner)
            modules = gdn._reviewed()
            self.assertIsNotNone(modules)
            layer = NS(num_v_heads=16, conv_weights=data(6144, 4), A_log=data(16, dtype=torch.float32),
                       dt_bias=data(16), activation="silu")
            gate = NS(weight=data(128), activation="swish", eps=1e-6)
            state = NS(conv=(data(3, 6144, 3),), temporal=data(3, 16, 128, 128, dtype=torch.float32),
                       replayssm_d=None, replayssm_k=None, replayssm_g=None)
            ref_conv = state.conv[0].clone()
            ref_mem = state.temporal.clone()
            jt.sync([ref_conv, ref_mem], False, False)
            group_state = NS(conv=(ref_conv.clone(),), temporal=ref_mem.clone())
            group_owner = norm._DecodeOwners()
            jt.sync([group_state.conv[0], group_state.temporal], False, False)
            saved = []
            for slot in (2, 0, -1, 2):
                idx = torch.tensor([slot], dtype=torch.int32, device="cuda")
                x, ba = data(1, 8192), data(1, 32)
                self.assertTrue(gdn._eligible(layer, x, ba, state, idx, x.device, torch))
                self.assertFalse(gdn._eligible(layer, x, ba, state, idx.long(), x.device, torch))
                qkv, z, b, a = projection.fused_qkvzba_causal_conv1d_update_contiguous(
                    x, ba, ref_conv, layer.conv_weights, None, idx, qkv_dim=6144, v_dim=2048,
                    num_v_heads=16, head_v_dim=128, activation="silu")
                ref = TritonGDNKernel.packed_decode(
                    None, qkv, a, b, A_log=layer.A_log, dt_bias=layer.dt_bias, scale=128 ** -0.5,
                    ssm_states=ref_mem, cache_indices=idx, num_v_heads=16, head_v_dim=128)
                ref_y, _, _ = norm_op._layer_norm_fwd(
                    ref.reshape(16, 128), gate.weight, None, gate.eps, z=z.reshape(16, 128),
                    is_rms_norm=True, norm_before_gate=True, activation="swish")
                out, out_z = gdn._pair(self.owner, modules, layer, x, ba, state, idx)
                y = gdn.gated_output(gate, out.reshape(16, 128), out_z.reshape(16, 128))
                self.assertIsNotNone(y)
                grouped = gdn._group(group_owner, modules, layer, x, ba, group_state, idx, gate)
                self.assertIsNotNone(grouped)
                saved.append((ref_y, grouped.reshape(16, 128)))
                saved.extend(((ref, out), (z, out_z), (ref_y, y)))
            jt.sync_all(True)
            self.assertEqual(len(self.owner.scratch), 2)
            self.assertEqual(len({t.data_ptr() for _, t in saved}), len(saved))
            for expected, actual in saved:
                check(expected, actual)
            check(ref_conv, state.conv[0])
            check(ref_mem, state.temporal)
            check(ref_conv, group_state.conv[0])
            check(ref_mem, group_state.temporal)
            groups = [v for k, v in group_owner.scratch.items() if k[0] == "group"]
            self.assertTrue(groups and all(g.layout is not None for g in groups))

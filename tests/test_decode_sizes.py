"""Dimension and cache isolation contracts for the dense Qwen3.5 CUDA worker."""
from types import SimpleNamespace as NS
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from jittor_sglang import _decode_gdn as gd
from jittor_sglang import _decode_qkv as qkv
from jittor_sglang import _decode_mlp as mlp
from jittor_sglang import _prefill_gdn as pf
from jittor_sglang import _triton_bounds as bounds


class TestDenseLayouts(TestCase):
    def test_qkv_offsets_and_feed_forward(self):
        for width, inner, q, k in ((1024, 3584, 8, 2), (2048, 6144, 8, 2),
                                    (2560, 9216, 16, 4), (4096, 12288, 16, 4)):
            packed = (q+k)*512
            src = qkv._packed_source(width, q, k)
            self.assertIn(f'out4_p + {q*512}', src)
            self.assertIn(f'qg += t * {packed};', src)
            self.assertIn(f'k += t * {packed};', src)
            self.assertIn(f'qg[{packed-k*256} + h * 128 + i]', src)
            self.assertIn(f'dim3({q+k},', src)
            self.assertNotIn('VALUE_COPY', src)
            feed = mlp._mlp_source(width, inner)
            self.assertIn(f'const int width = {inner};', feed)
            self.assertIn(f'{width}, {2*inner});', feed)
            self.assertIn(f'{inner}, {width});', feed)

    def test_prefill_value_heads_do_not_resize_keys(self):
        api = Mock()
        api.empty.side_effect = lambda dims, **kwargs: dims
        api.zeros.side_effect = lambda dims, **kwargs: dims
        for h in (16, 32):
            t = pf._workspace(api, 128, 'cuda:0', h)
            self.assertEqual(t['A'], (1, 128, h, 64))
            self.assertEqual(t['kn'], (1, 128, 16, 128))
            self.assertEqual(t['w'], (1, 128, h, 128))
            self.assertEqual(t['mixed'], (4096+h*128, 128))
            schedule = pf._schedule(128, 45, h)
            self.assertEqual(schedule[0][0][2] * 256, t['mixed'][0])
            self.assertEqual(schedule[0][3]['stride_x_token'], 4096+256*h)
            self.assertEqual(schedule[1][3]['NUM_V_HEADS'], h)
            self.assertEqual(schedule[3][3]['T'], 16*128)
            self.assertEqual(schedule[6][3]['BK'], 64 if h == 32 else 32)
            self.assertEqual(schedule[8][3]['stride_init_state'], 128*128*h)
            self.assertEqual(schedule[9][0], (2, 2, h))
            self.assertEqual(schedule[9][3]['Hg'], 16)
        with self.assertRaises(ValueError):
            pf._schedule(128, 45, 24)

    def test_mixed_head_recipes_are_not_interchangeable(self):
        owner = NS(reuse_recipe=True)
        state = NS(replayssm_d=None, replayssm_k=None, replayssm_g=None)
        layer = NS(eps=1e-6, activation='swish')
        dev = NS(type='cuda', index=0)
        torch = NS(cuda=NS(current_device=lambda: 0))
        modules, plan = object(), object()
        old = getattr(gd._last_recipe, 'entry', None)
        try:
            gd._last_recipe.entry = modules, 0, layer.eps, layer.activation, plan, 32
            args = owner, modules, layer, dev, state, torch
            self.assertIsNone(gd._compatible(*args, 16))
            self.assertIs(gd._compatible(*args, 32), plan)
        finally:
            gd._last_recipe.entry = old

    def test_gate_requires_correct_projection_pitch(self):
        def var(size):
            return NS(numel=lambda: size, _storage_is_contiguous=lambda: True)
        token = bounds._prefill.set(True)
        try:
            for h in (16, 32):
                rows, pitch = 128*h, 4096+h*256
                args = dict(M=rows, Z_HEADS=h, ROWS_PER_BLOCK=4, BLOCK_N=128,
                            N=128, stride_x_row=128, stride_y_row=128, stride_z_token=pitch,
                            stride_z_head=128, IS_RMS_NORM=True, QUANT=False, HAS_BIAS=False,
                            HAS_Z=True, Z_IS_3D=True, X=var(rows*128), Y=var(rows*128),
                            W=var(128), Rstd=var(rows),
                            Z=NS(shape=(128, h, 128), _storage_strides=lambda: (pitch, 128, 1)))
                grid = rows//4, 1, 1
                self.assertTrue(bounds._gated_norm(args, grid))
                args['stride_z_token'] -= 1
                self.assertFalse(bounds._gated_norm(args, grid))
        finally:
            bounds._prefill.reset(token)


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "Jittor CUDA only")
class TestWideKernels(TestCase):
    def test_wide_rope_and_gate(self):
        import jittor as jt
        import torch
        import numpy as np
        from jittor_sglang.runtime import enable_runtime
        from jittor_sglang import _decode_rope, _decode_gate
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        enable_runtime()
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
            fused_qk_gemma_rmsnorm_rope_gate as ref)
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        rng = np.random.default_rng(3932)
        def new(shape, dtype=torch.bfloat16):
            return torch.tensor(rng.standard_normal(shape).astype('float32'), device='cuda', dtype=dtype)
        def words(x):
            return x.float().cpu().numpy().copy().view(np.uint32)
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
            axes = torch.tensor(rng.integers(0, 3, 32, dtype=np.int64), device='cuda',
                                dtype=torch.int64)
            table = new((4096, 64), torch.float32)
            qw, kw = new((256,)), new((256,))
            for n in (1, 63, 128, 192):
                pos = torch.tensor(rng.integers(0, 4096, (3, n), dtype=np.int64),
                                   device='cuda', dtype=torch.int64)
                q, k, _ = new((n, 10240)).split([8192, 1024, 1024], dim=-1)
                args = q, k, qw, kw, table, pos
                expected = ref(*args, 1e-6, 16, 4, 256, 64, True, axes)
                actual = _decode_rope.rope(jt, torch, *args, axes)
                self.assertIsNotNone(actual)
                for left, right in zip(expected, actual):
                    np.testing.assert_array_equal(words(left), words(right))
                x, g = new((n, 4096)), new((n, 4096))
                np.testing.assert_array_equal(words(_decode_gate.gate(jt, x, g)),
                                              words(fused_sigmoid_mul(x, g, inplace=False)))

    def test_wide_group_state_and_saved_outputs_match_official(self):
        import jittor as jt
        from jittor_sglang import _decode_gdn as gdn, _decode_norm as norm
        from jittor_sglang.runtime import enable_runtime
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        enable_runtime()
        self.owner = norm._DecodeOwners()
        self.owner.add(1)
        token = norm._owners.set(self.owner)
        self.addCleanup(norm._owners.reset, token)
        self.addCleanup(self.owner.clear)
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
            layer = NS(num_v_heads=32, conv_weights=data(8192, 4), A_log=data(32, dtype=torch.float32),
                       dt_bias=data(32), activation="silu")
            gate = NS(weight=data(128), activation="swish", eps=1e-6)
            state = NS(conv=(data(3, 8192, 3),), temporal=data(3, 32, 128, 128, dtype=torch.float32),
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
                x, ba = data(1, 12288), data(1, 64)
                self.assertTrue(gdn._eligible(layer, x, ba, state, idx, x.device, torch))
                self.assertFalse(gdn._eligible(layer, x, ba, state, idx.long(), x.device, torch))
                qkv, z, b, a = projection.fused_qkvzba_causal_conv1d_update_contiguous(
                    x, ba, ref_conv, layer.conv_weights, None, idx, qkv_dim=8192, v_dim=4096,
                    num_v_heads=32, head_v_dim=128, activation="silu")
                ref = TritonGDNKernel.packed_decode(
                    None, qkv, a, b, A_log=layer.A_log, dt_bias=layer.dt_bias, scale=128 ** -0.5,
                    ssm_states=ref_mem, cache_indices=idx, num_v_heads=32, head_v_dim=128)
                ref_y, _, _ = norm_op._layer_norm_fwd(
                    ref.reshape(32, 128), gate.weight, None, gate.eps, z=z.reshape(32, 128),
                    is_rms_norm=True, norm_before_gate=True, activation="swish")
                out, out_z = gdn._pair(self.owner, modules, layer, x, ba, state, idx)
                saved.extend(((ref, out), (z, out_z)))
                grouped = gdn._group(group_owner, modules, layer, x, ba, group_state, idx, gate)
                self.assertIsNotNone(grouped)
                saved.append((ref_y, grouped.reshape(32, 128)))
            jt.sync_all(True)
            self.assertEqual(len({t.data_ptr() for _, t in saved}), len(saved))
            for expected, actual in saved:
                check(expected, actual)
            check(ref_conv, state.conv[0])
            check(ref_mem, state.temporal)
            check(ref_conv, group_state.conv[0])
            check(ref_mem, group_state.temporal)
            groups = [v for k, v in group_owner.scratch.items() if k[0] == "group"]
            self.assertTrue(groups and all(g.layout is not None for g in groups))

"""Scope, handoff, shape and numerical tests for Qwen3.5 eager CUDA."""
import os
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_norm as norm
from jittor_sglang import _prefill_gdn as gdn
from jittor_sglang import _triton_bounds as bounds


class PromptTests(TestCase):
    def test_plain_prompt_only(self):
        mode = NS(is_extend_without_speculative=lambda: True)
        batch = NS(input_ids=NS(numel=lambda: 128), batch_size=1, forward_mode=mode,
                   seq_lens_sum=128, extend_num_tokens=128, extend_prefix_lens_cpu=[0])
        self.assertEqual(norm._prompt_rows(batch), 0)
        token = bounds._prefill.set(True)
        try:
            self.assertEqual(norm._prompt_rows(batch), 128)
            for field, changed in [('seq_lens_sum', 129), ('extend_num_tokens', 127),
                                   ('extend_prefix_lens_cpu', [1]), ('batch_size', 2),
                                   ('input_ids', None)]:
                with patch.object(batch, field, changed):
                    self.assertEqual(norm._prompt_rows(batch), 0)
        finally:
            bounds._prefill.reset(token)

    def test_gdn_delegates_without_valid_handoff(self):
        args = object(), object(), object(), object(), object(), object()
        fallback = Mock(return_value=7)
        self.assertEqual(gdn.forward_extend(fallback, *args), 7)
        fallback.assert_called_once_with(*args)
        owner = norm._DecodeOwners()
        owner.add(1)
        owner.rows = 127
        scope = norm._owners.set(owner)
        token = bounds._prefill.set(True)
        try:
            self.assertEqual(gdn.forward_extend(fallback, *args), 7)
            self.assertEqual(fallback.call_count, 2)
        finally:
            bounds._prefill.reset(token)
            norm._owners.reset(scope)

    def test_reject_bad_pitch_device_or_meta(self):
        t = NS(dtype=1, device_id=0, placement_backend=1, shape=(64, 16),
               _storage_strides=lambda: (32, 1), _storage_is_contiguous=lambda: False)
        check = gdn._valid
        self.assertTrue(check(t, 0, 1, (64, 16), (32, 1)))
        self.assertFalse(check(t, 0, 1, (64, 16)))
        self.assertFalse(check(t, 1, 1, (64, 16), (32, 1)))
        self.assertFalse(check(t, 0, 1, (64, 16), (16, 1)))
        t._jittor_torch_meta = True
        self.assertFalse(check(t, 0, 1, (64, 16), (32, 1)))

    def test_kkt_workspace_zeros_unwritten_tiles(self):
        # KKT only stores the lower tiles of the matrix consumed by WY.
        # Uninitialized allocations must never be used for this operand.
        api = Mock()
        api.empty.side_effect = lambda *args, **kwargs: object()
        api.zeros.side_effect = lambda *args, **kwargs: object()
        first = gdn._workspace(api, 128, 'cuda:0')
        api.zeros.assert_called_once_with((1, 128, 16, 64), device='cuda:0', dtype=api.bfloat16)
        self.assertIsNot(first['A'], first['mixed'])
        second = gdn._workspace(api, 128, 'cuda:0')
        self.assertIsNot(second['A'], first['A'])
        self.assertEqual(api.zeros.call_count, 2)

    def test_launch_cache_is_required(self):
        with patch.object(gdn, '_sources', return_value=None):
            self.assertIsNone(gdn._bind(None, None, {}, 128, 9))

    def test_chunk_offsets_and_grid(self):
        for n in (64, 128, 256, 512, 2048):
            calls = gdn._schedule(n, 23)
            self.assertEqual(calls[0][0], (1, n//8, 24))
            self.assertEqual(calls[0][3]['num_cache_lines'], 23)
            self.assertEqual(calls[0][3]['stride_o_dim'], n)
            self.assertEqual(calls[1][3]['MIXED_QKV_STRIDE_D'], n)
            self.assertEqual(calls[3][3]['T'], n*16)
            self.assertEqual(calls[5][0][0], n//64)
            self.assertEqual(calls[9][0], (2, n//64, 16))


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "Jittor CUDA only")
class PromptKernelTests(TestCase):
    def test_multirow_rope_and_gate(self):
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
            for n in (3, 64, 128, 192):
                pos = torch.tensor(rng.integers(0, 4096, (3, n), dtype=np.int64),
                                   device='cuda', dtype=torch.int64)
                q, k, _ = new((n, 5120)).split([4096, 512, 512], dim=-1)
                args = q, k, qw, kw, table, pos
                expected = ref(*args, 1e-6, 8, 2, 256, 64, True, axes)
                actual = _decode_rope.rope(jt, torch, *args, axes)
                self.assertIsNotNone(actual)
                for left, right in zip(expected, actual):
                    np.testing.assert_array_equal(words(left), words(right))
                x, g = new((n, 2048)), new((n, 2048))
                np.testing.assert_array_equal(words(_decode_gate.gate(jt, x, g)),
                                              words(fused_sigmoid_mul(x, g, inplace=False)))

"""Tests for the pinned single-request attention shortcuts."""
import os
import sys
from contextvars import copy_context
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_attention as attn


class AttentionBoundary(TestCase):
    def test_gqa_requires_dense_valid_layout(self):
        jt = NS(code=Mock(return_value=("keys", "values")))
        torch = NS(bfloat16="bf16", int64="long", int32="int")

        def tensor(shape, dtype):
            return NS(shape=shape, ndim=len(shape), device=0, dtype=dtype,
                      is_contiguous=lambda: True)

        q = tensor((1, 2048), "bf16")
        q.numel = lambda: 2048
        k = tensor((64, 2, 256), "bf16")
        v = tensor(k.shape, "bf16")
        table = tensor((2, 512), "int")
        request = tensor((1,), "long")
        args = jt, torch, q, k, v, table, request
        for length in (0, -1, 257):
            self.assertIsNone(attn._gqa_operands(*args, length))
        for obj, attr, value in ((q, "is_contiguous", lambda: False), (v, "shape", (65, 2, 256)), (k, "device", 1),
                                 (table, "dtype", "bf16"), (table, "shape", (2, 8)),
                                 (request, "shape", (2,)), (v, "dtype", "fp32"),
                                 (k, "is_contiguous", lambda: False)):
            with patch.object(obj, attr, value):
                self.assertIsNone(attn._gqa_operands(*args, 17))
        jt.code.assert_not_called()
        self.assertEqual(attn._gqa_operands(*args, 17), ("keys", "values"))
        jt.code.assert_called_once_with([(1, 8, 17, 256)] * 2 + [(1, 8, 1, 256)], ["float32"] * 3,
                                        [k, v, table, request, q], cuda_src=attn._GATHER_GQA)

    def test_disable_gather_before_dispatch(self):
        with patch.dict(os.environ, JITTOR_SGLANG_GQA_GATHER="0"):
            self.assertIsNone(attn._short_gqa(None, NS(device_id=0), None, None, None,
                                               None, 42, 0.0625))

    def test_no_authorization(self):
        original = Mock(return_value="standard")
        args = (object(), object(), object(), object(), object(), object())
        self.assertEqual(attn.single_decode(original, *args), "standard")
        original.assert_called_once_with(*args, True)
        self.assertEqual(attn.gated_norm(original, args[0], args[1]), "standard")

    def test_excluded_batches_and_masks(self):
        token = attn._owners.set({1})
        self.addCleanup(attn._owners.reset, token)
        orig = Mock(return_value="normal")
        backend = NS(use_sliding_window_kv_pool=False)
        batch = NS(batch_size=1, encoder_lens=None)
        layer = NS(is_cross_attention=False, sliding_window_size=None)
        for obj, name, value in ((batch, "batch_size", 2), (batch, "encoder_lens", [10]),
                                 (layer, "is_cross_attention", True), (layer, "sliding_window_size", 16),
                                 (backend, "use_sliding_window_kv_pool", True)):
            with patch.object(obj, name, value):
                self.assertEqual(attn.single_decode(orig, backend, 1, 2, 3, layer, batch), "normal")
        self.assertEqual(attn.single_decode(orig, backend, 1, 2, 3, layer, batch, False), "normal")

    def test_no_retry_after_kv_failure(self):
        copies = []
        def fail(*args):
            self.assertTrue(attn._store_scope.get())
            copies.append(copy_context())
            raise RuntimeError("KV write failed")
        kv = NS(store=Mock(side_effect=fail))
        backend = NS(runner_ids=None, swa_out_cache_loc=None, kv_layers=NS(layer=lambda _: kv))
        native = NS(KVWriteLoc=Mock(), window_write_locs=Mock())
        with patch.dict(sys.modules, {"sglang.srt.layers.attention": NS(torch_native_backend=native)}):
            with self.assertRaisesRegex(RuntimeError, "KV write failed"):
                attn._single(backend, None, None, None, NS(layer_id=7), NS(out_cache_loc=None), None)
        self.assertFalse(attn._store_scope.get())
        self.assertFalse(copies[0].run(attn._store_scope.get))
        kv.store.assert_called_once()

    def test_single_physical_order_and_length(self):
        import numpy as np

        class Array(np.ndarray):
            def movedim(self, src, dst):
                return np.moveaxis(self, src, dst)

            def unsqueeze(self, dim):
                return np.expand_dims(self, dim)

        q = np.arange(2048).view(Array)
        k = np.arange(6 * 512).reshape(6, 2, 256).view(Array)
        v = -k
        table = np.array([[0, 0, 0, 0], [5, 2, 4, 3]])
        kv = NS(store=Mock(), key=lambda: k, value=lambda: v)
        layer = NS(layer_id=2, scaling=0.0625)
        backend = NS(runner_ids=None, swa_out_cache_loc=None,
                     kv_layers=NS(layer=lambda _: kv, read=lambda _: kv))
        sdpa = Mock(return_value=q + 1)
        native = NS(KVWriteLoc=Mock(), window_write_locs=Mock(), scaled_dot_product_attention=sdpa)
        for length in (3, None):
            # Never access a GPU scalar if the scheduler provided a valid sum.
            batch = NS(out_cache_loc=4, req_pool_indices=[1], seq_lens_sum=length,
                       seq_lens=np.array([3]) if length is None else None)
            with patch.dict(sys.modules, {"sglang.srt.layers.attention": NS(torch_native_backend=native)}):
                out = attn._single(backend, q, k, v, layer, batch, table)
            query, key, value = sdpa.call_args.args
            np.testing.assert_array_equal(query, q.reshape(1, 8, 1, 256))
            np.testing.assert_array_equal(key, k[[5, 2, 4]].transpose(1, 0, 2)[None])
            np.testing.assert_array_equal(value, -key)
            np.testing.assert_array_equal(out, (q + 1).reshape(1, 2048))
            self.assertEqual(sdpa.call_args.kwargs, dict(attn_mask=None, enable_gqa=True,
                                                        scale=layer.scaling, is_causal=False))
        self.assertEqual(kv.store.call_count, 2)

    def test_fallback_preserves_destination_identity(self):
        original = Mock()
        k, v, slot = Mock(), Mock(), Mock()
        kc, vc = object(), object()
        attn.store_cache(original, k, v, kc, vc, slot, size_limit=7)
        original.assert_called_once_with(k.contiguous(), v.contiguous(), kc, vc, slot.contiguous(), size_limit=7)


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class DeviceAttention(TestCase):
    def setUp(self):
        import jittor
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()

    def test_kv_writes_and_padding(self):
        import numpy as np
        import torch
        with torch.no_grad():
            k = torch.full((1, 512), 3, device="cuda", dtype=torch.bfloat16)
            v = torch.full_like(k, 5)
            opts = dict(row_bytes=1024, v_row_bytes=1024, size_limit=4)
            for dtype in (torch.int32, torch.int64):
                kc = torch.zeros((4, 2, 256), device="cuda", dtype=k.dtype)
                vc = torch.zeros_like(kc)
                for i in (3, 0, 1):
                    idx = torch.tensor([i], device="cuda", dtype=dtype)
                    self.assertTrue(attn._write_one(k, v, kc.view(4, 512), vc.view(4, 512), idx, opts))
                for cache, value in ((kc, 3), (vc, 5)):
                    expected = np.zeros((4, 2, 256))
                    expected[[1, 3]] = value
                    np.testing.assert_array_equal(cache.float().cpu().numpy(), expected)
                for change in (dict(num_split=2), dict(row_bytes=128), dict(size_limit=5), dict(extra=True)):
                    self.assertFalse(attn._write_one(k, v, kc.view(4, 512), vc.view(4, 512), idx,
                                                     {**opts, **change}))

    def test_gqa_gather_and_decode_exact(self):
        import jittor as jt
        import numpy as np
        import torch
        from jittor.nn.functional import attention
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda
        from jittor.compat.shim.backends import flash_attention
        from sglang.srt.layers.attention.torch_native_backend import scaled_dot_product_attention
        rng = np.random.default_rng(378)
        with torch.no_grad():
            tensors = [torch.tensor(rng.normal(size=shape).astype("float32"), device="cuda",
                                    dtype=torch.bfloat16)
                       for shape in ((1, 8, 1, 256), (2, 31, 2, 256))]
            q, storage = tensors
            kc, vc = storage[0], storage[1]
            # Non-monotonic, repeated physical slots, padding, two request rows.
            ids = rng.integers(0, 31, (2, 256), dtype=np.int32)
            ids[1, :5] = [28, 0, 14, 29, 14]
            table = torch.tensor(ids, device="cuda", dtype=torch.int32)
            for row, length, dtype in ((0, 1, torch.int32), (1, 137, torch.int64), (0, 256, torch.int32)):
                request = torch.tensor([row], dtype=dtype, device="cuda")
                got = attn._gqa_operands(jt, torch, q, kc, vc, table, request, length)
                np.testing.assert_array_equal(got[2].cpu().numpy(), q.float().cpu().numpy() / 16)
                slots = table[request[0], :length]
                key, value = (x[slots].movedim(0, 1).unsqueeze(0) for x in (kc, vc))
                for output, reference in zip(got, (key, value)):
                    np.testing.assert_array_equal(output.cpu().numpy(),
                                                  reference.float().cpu().numpy().repeat(4, 1))
                ref = scaled_dot_product_attention(q, key, value, enable_gqa=True, scale=0.0625)
                out = attn._short_gqa(scaled_dot_product_attention, q, kc, vc, table,
                                      request, length, 0.0625)
                if (flash_attention.known_unavailable(256, "bfloat16")
                        and not flash_attention.required()
                        and cudnn_attention_cuda._library() is None
                        and os.environ.get("JITTOR_SGLANG_GQA_GATHER", "1") != "0"):
                    self.assertIsNotNone(out)
                else:
                    # An available FA engine retains its own rounding policy.
                    self.assertIsNone(out)
                    out = attn._gqa_math(attention, q, got)
                    ref = attention._composite(q, key.repeat_interleave(4, dim=1),
                                               value.repeat_interleave(4, dim=1), None, 0.0,
                                               False, 0.0625, "bfloat16")
                np.testing.assert_array_equal(out.float().cpu().numpy(),
                                              ref.float().cpu().numpy().reshape(1, 2048))

    def test_gated_norm_exact(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
        rng = np.random.default_rng(27)
        with torch.no_grad():
            mod = RMSNorm(128, device="cuda", dtype=torch.bfloat16, eps=1e-6)
            x, z = [torch.tensor(rng.normal(size=(16, 128)).astype("float32"), device="cuda",
                                 dtype=torch.bfloat16) for _ in range(2)]
            ref = mod.forward_triton(x, z).float().cpu().numpy().copy()
            token = attn._owners.set({1})
            try:
                out = attn.gated_norm(Mock(side_effect=AssertionError), mod, x, z)
                np.testing.assert_array_equal(out.float().cpu().numpy(), ref)
            finally:
                attn._owners.reset(token)

    def test_shared_allocation_views_keep_offsets(self):
        import numpy as np
        import torch
        with torch.no_grad():
            storage = torch.zeros((2, 6, 2, 256), device="cuda", dtype=torch.bfloat16)
            kc, vc = storage[0, :4], storage[1, :4]
            row = (np.arange(512) % 89).reshape(1, 512).astype("float32")
            k, v = [torch.tensor(a, device="cuda", dtype=torch.bfloat16) for a in (row, -row)]
            idx = torch.tensor([2], device="cuda", dtype=torch.int64)
            self.assertTrue(attn._write_one(k, v, kc.view(4, 512), vc.view(4, 512), idx, {}))
            expected = np.zeros((2, 6, 512))
            expected[0, 2], expected[1, 2] = row[0], -row[0]
            np.testing.assert_array_equal(storage.float().cpu().numpy().reshape(2, 6, 512), expected)

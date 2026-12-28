"""Small copies must retain the pinned layout, alias and write semantics."""
import os
from contextvars import copy_context
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_copy as copy
from jittor_sglang import _decode_norm as norm


class CopyScope(TestCase):
    def test_outside_eager_never_touches_tensors(self):
        a, b = [object()] * 6, [object()] * 6
        original = Mock(return_value=False)
        self.assertFalse(copy.try_small_copy(original, a, b))
        original.assert_called_once_with(a, b)

    def test_scope_requires_matching_batch_and_flag(self):
        token = copy._owners.set(norm._DecodeOwners())
        self.addCleanup(copy._owners.reset, token)
        original = Mock(return_value=False)
        for n, m in ((6, 5), (7, 7), (1, 6)):
            self.assertFalse(copy.try_small_copy(original, [None]*n, [None]*m))
        with patch.dict(os.environ, JITTOR_SGLANG_FAST_BATCH_COPY="0"):
            self.assertFalse(copy.try_small_copy(original, [None]*6, [None]*6))
        self.assertEqual(original.call_count, 4)

    def test_copied_context_expires_on_batch_loaded_or_error(self):
        saved = []
        fields = [object()] * 6
        original = Mock(return_value=False)

        def load(*args):
            self.assertTrue(copy._owners.get().loading)
            saved.append(copy_context())
            if len(saved) == 1:
                norm.batch_loaded(None, None, None)
                self.assertTrue(copy._owners.get())
                self.assertFalse(copy.try_small_copy(original, fields, fields))
            raise ValueError("failed load")

        with patch.object(norm._triton_bounds, "eager_decode", load), patch.object(
                norm, "_private_norms", return_value=(101,)):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "failed load"):
                    norm.eager_decode(None, None, None)
                self.assertFalse(saved[-1].run(copy.try_small_copy, original, fields, fields))
        self.assertEqual(original.call_count, 3)

    def test_pointer_is_per_launch(self):
        x = SimpleNamespace(device_ptr_ready=123, dtype="int64")
        first = copy._Operand(x)
        self.assertEqual(first.dtype, x.dtype)
        self.assertEqual(first.data_ptr(), 123)
        x.device_ptr_ready = 456
        self.assertEqual(copy._Operand(x).data_ptr(), 456)


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class CopyCuda(TestCase):
    def setUp(self):
        import jittor
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime

        enable_runtime()
        token = copy._owners.set(norm._DecodeOwners())
        self.addCleanup(copy._owners.reset, token)
        env = patch.dict(os.environ, JITTOR_SGLANG_FAST_BATCH_COPY="1")
        env.start()
        self.addCleanup(env.stop)

    def test_pending_producers_offsets_padding_and_new_addresses(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.memory.small_copy import try_small_copy

        # Force a view offset for every field and a strided 3x1 destination.
        calls = []
        old = copy._Operand.data_ptr

        def count(self):
            calls.append(old(self))
            return calls[-1]

        with torch.no_grad(), patch.object(copy._Operand, "data_ptr", count):
            for step in (10, 25):
                storage = torch.full((8, 8), -1, device="cuda", dtype=torch.int64)
                dst = [storage[i, 2:3] for i in range(5)] + [storage[5:, 1:2]]
                src = [torch.tensor([step], device="cuda", dtype=torch.int64) + i for i in range(5)]
                src += [torch.tensor([[step], [step+1], [step+2]], device="cuda", dtype=torch.int64)]
                calls.clear()
                self.assertTrue(try_small_copy(dst, src))
                self.assertGreaterEqual(len(calls), 12)
                expected = np.full((8, 8), -1)
                expected[:5, 2] = np.arange(step, step+5)
                expected[5:, 1] = np.arange(step, step+3)
                np.testing.assert_array_equal(storage.cpu().numpy(), expected)

    def test_overlapping_writes_are_rejected(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.memory.small_copy import try_small_copy

        with torch.no_grad():
            dst = [torch.zeros((1,), device="cuda", dtype=torch.int64) for _ in range(6)]
            src = [torch.ones_like(x) for x in dst]
            self.assertFalse(try_small_copy(dst[:5] + [dst[0]], src))
            self.assertFalse(try_small_copy(dst, src[:5] + [dst[0]]))
            for x in dst:
                np.testing.assert_array_equal(x.cpu().numpy(), [0])

    def test_native_and_pinned_copy_match_on_disjoint_pitched_rows(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.memory.small_copy import try_small_copy

        with torch.no_grad():
            src = [torch.tensor([i - 3], device="cuda", dtype=torch.int64) for i in range(5)]
            rows = torch.arange(24, device="cuda", dtype=torch.int64).reshape(3, 8)
            src.append(rows[:, 1:2])
            values = []
            fast = copy._copy_rows
            calls = []

            def observe(*args):
                calls.append(fast(*args))
                return calls[-1]

            for mode in ("0", "1"):
                storage = torch.full((3, 12), -3, dtype=torch.int64, device="cuda")
                dst = [torch.zeros((1,), device="cuda", dtype=torch.int64) for _ in range(5)]
                dst.append(storage[:, 2:3])
                with patch.dict(os.environ, JITTOR_SGLANG_NATIVE_BATCH_COPY=mode), \
                        patch.object(copy, "_copy_rows", observe):
                    self.assertTrue(try_small_copy(dst, src))
                values.append([v.cpu().numpy().copy() for v in [*dst[:5], storage]])
            self.assertEqual(calls, [True])
            for actual, ref in zip(values[1], values[0]):
                np.testing.assert_array_equal(actual, ref)


class LiveRanges(TestCase):
    def test_ranges_include_padding_and_cross_field_overlap(self):
        def field(addr, size):
            return SimpleNamespace(
                shape=(3, 1) if size != 1 else (1,), is_neg=lambda: False,
                _storage_strides=lambda: (size, 1) if size != 1 else (1,),
                device_ptr_ready=addr)

        fields = [field((i+1)*1024, 8 if i in (5, 11) else 1) for i in range(12)]

        def plan(xs):
            return copy._spans(xs, [copy._Operand(t) for t in xs])

        self.assertEqual(plan(fields), ([1]*5+[17])*2)
        for pos, replacement in [(2, field(1024, 1)), (5, field(6144, 0)),
                                 (6, field(6144+64, 1)), (11, field(1024-64, 8)),
                                 (3, field(4097, 1)), (5, field(6144, 65537))]:
            changed = fields.copy()
            changed[pos] = replacement
            self.assertIsNone(plan(changed))

    def test_wrong_address_cannot_write_or_materialize_kernel(self):
        x = SimpleNamespace(
            as_strided=lambda *a: SimpleNamespace(
                _storage_is_contiguous=lambda: True, numel=lambda: 17, _mem_ptr_now=456))
        operands = [SimpleNamespace(_address=123)] * 12
        jt = Mock()
        with patch.object(copy, "_spans", return_value=([1]*5+[17])*2):
            self.assertFalse(copy._copy_rows(jt, [x]*12, operands))
        jt.code.assert_not_called()

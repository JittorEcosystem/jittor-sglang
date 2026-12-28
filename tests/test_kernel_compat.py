"""Host-only checks for the opt-in kernel namespace."""

import ctypes
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jittor_sglang as pkg


class TestKernelCompatibility(unittest.TestCase):
    def test_registers_the_implementation_and_is_idempotent(self):
        implementation = ModuleType("jittor_sglang.int8")

        def int8_scaled_mm():
            pass

        implementation.int8_scaled_mm = int8_scaled_mm
        with patch.dict(sys.modules, {implementation.__name__: implementation}):
            sys.modules.pop("sgl_kernel", None)
            with patch("jittor_sglang.kernel_compat.importlib.util.find_spec", return_value=None):
                registered = pkg.enable_sgl_kernel_compat()
                self.assertIs(pkg.enable_sgl_kernel_compat(), registered)
            from sgl_kernel import assign_req_to_token_pool_cpu, copy_all_layer_kv_cache_cpu
            from sgl_kernel import int8_scaled_mm as exported, merge_state_v2, moe_sum_reduce
            from sgl_kernel.kvcacheio import transfer_kv_direct
            from sgl_kernel.quantization import ggml_dequantize
            from jittor_sglang._gguf_ops import ggml_dequantize as gguf_binding
            from jittor_sglang.attention import merge_state_v2 as merge_attention
            from jittor_sglang.kvcacheio import copy_all_layer_kv_cache_cpu as copy_cache
            from jittor_sglang.kvcacheio import transfer_kv_direct as transfer
            from jittor_sglang.moe import moe_sum_reduce as reduction
            from jittor_sglang.request_pool import assign_req_to_token_pool_cpu as assign_request

            from jittor_sglang.fp8 import fp8_scaled_mm
            self.assertIs(registered.fp8_scaled_mm, fp8_scaled_mm)
            self.assertIs(exported, int8_scaled_mm)
            self.assertIs(moe_sum_reduce, reduction)
            self.assertIs(merge_state_v2, merge_attention)
            self.assertIs(ggml_dequantize, gguf_binding)
            self.assertIs(transfer_kv_direct, transfer)
            self.assertIs(assign_req_to_token_pool_cpu, assign_request)
            self.assertIs(copy_all_layer_kv_cache_cpu, copy_cache)
            self.assertCountEqual(registered.__all__, [
                "assign_draft_cache_locs_contiguous_cpu", "assign_extend_cache_locs_cpu",
                "assign_req_to_token_pool_cpu", "build_tree_kernel_efficient_cpu",
                "copy_all_layer_kv_cache_cpu", "fill_accept_out_cache_loc_cpu", "fill_bonus_tokens_cpu",
                "fused_add_rmsnorm", "gelu_and_mul", "gelu_tanh_and_mul", "gemma_fused_add_rmsnorm",
                "gemma_rmsnorm", "fp8_scaled_mm", "int8_scaled_mm", "merge_state_v2", "moe_sum", "moe_sum_reduce", "rmsnorm",
                "silu_and_mul", "verify_tree_greedy_cpu",
            ])

    def test_cpu_cache_copy_preserves_overlapping_source_rows(self):
        from jittor_sglang.kvcacheio import copy_all_layer_kv_cache_cpu

        synchronize = Mock()
        torch = SimpleNamespace(int32="int32", int64="int64", uint64="uint64",
                                cpu=SimpleNamespace(synchronize=synchronize))

        def vector(values, dtype):
            return SimpleNamespace(
                device=SimpleNamespace(type="cpu"), dtype=dtype, is_contiguous=lambda: True,
                numel=lambda: len(values), reshape=lambda _size: SimpleNamespace(tolist=lambda: values),
            )

        keys = bytearray(b"abcdABCD0123")
        values = bytearray(b"abcABC012")
        addresses = [ctypes.addressof(ctypes.c_char.from_buffer(buffer)) for buffer in (keys, values)]
        with patch.dict(sys.modules, {"torch": torch}):
            copy_all_layer_kv_cache_cpu(
                vector(addresses, torch.uint64), vector([4, 3], torch.int64),
                vector([1, 0], torch.int32), vector([0, 1], torch.int32),
            )

        self.assertEqual(keys, b"ABCDabcd0123")
        self.assertEqual(values, b"ABCabc012")
        synchronize.assert_called_once_with()

    def test_preserves_an_already_imported_module(self):
        native = ModuleType("sgl_kernel")
        with patch.dict(sys.modules, {native.__name__: native}):
            with self.assertRaisesRegex(RuntimeError, "Refusing to replace"):
                pkg.enable_sgl_kernel_compat()
            self.assertIs(sys.modules[native.__name__], native)

    def test_does_not_shadow_a_discoverable_native_package(self):
        with patch.dict(sys.modules):
            sys.modules.pop("sgl_kernel", None)
            with patch("jittor_sglang.kernel_compat.importlib.util.find_spec",
                       return_value=ModuleSpec("sgl_kernel", loader=None)):
                with self.assertRaisesRegex(RuntimeError, "Refusing to replace"):
                    pkg.enable_sgl_kernel_compat()
            self.assertNotIn("sgl_kernel", sys.modules)

    def test_gguf_binding_requires_and_calls_a_registered_backend(self):
        from jittor_sglang._gguf_ops import ggml_mul_mat_a8

        backend = SimpleNamespace()
        torch = SimpleNamespace(ops=SimpleNamespace(sgl_kernel=backend))
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(NotImplementedError, "ggml_mul_mat_a8"):
                ggml_mul_mat_a8("weight", "input", 8, 64)

            operation = Mock(return_value=object())
            backend.ggml_mul_mat_a8 = SimpleNamespace(default=operation)
            self.assertIs(ggml_mul_mat_a8("weight", "input", 8, 64), operation.return_value)
            operation.assert_called_once_with("weight", "input", 8, 64)

    def test_speculative_binding_requires_and_calls_a_registered_backend(self):
        from jittor_sglang._speculative_ops import fill_bonus_tokens_cpu

        backend = SimpleNamespace()
        torch = SimpleNamespace(ops=SimpleNamespace(sgl_kernel=backend))
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(NotImplementedError, "fill_bonus_tokens_cpu"):
                fill_bonus_tokens_cpu("tokens", "lengths", "out", 16)

            operation = Mock(return_value=None)
            backend.fill_bonus_tokens_cpu = SimpleNamespace(default=operation)
            self.assertIsNone(fill_bonus_tokens_cpu("tokens", "lengths", "out", 16))
            operation.assert_called_once_with("tokens", "lengths", "out", 16)

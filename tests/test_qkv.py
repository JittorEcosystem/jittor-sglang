"""The optional QKV path must leave unrelated modules and parameters intact."""

import sys
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, patch

from jittor_sglang.qkv import _apply_qkv, enable_qkv_fp32


class Plain:
    def apply(self, layer, x, bias=None):
        return "original"


class Projection:
    skip_bias_add = False


class QKVTests(TestCase):
    def setUp(self):
        self.device = Obj(type="cuda", index=0)
        self.torch = Obj(
            compat_report_torch_api_version=True,
            bfloat16="bf16",
            nn=Obj(functional=Obj(linear=Mock())),
        )
        self.modules = {
            "torch": self.torch,
            "sglang.srt.layers.linear": Obj(QKVParallelLinear=Projection),
            "sglang.srt.layers.quantization.unquant": Obj(UnquantizedLinearMethod=Plain),
        }
        self.x = self.tensor(12, 8)
        self.layer = Projection()
        self.layer.weight = self.tensor(16, 8)
        self.layer.bias = self.tensor(16)
        self.layer.quant_method = Plain()
        self.model = Obj(modules=lambda: [self.layer, Obj()])

    def tensor(self, *shape):
        return Obj(shape=shape, ndim=len(shape), device=self.device, dtype="bf16",
                   float=Mock(return_value=object()))

    def test_local_idempotent_and_reads_new_weights(self):
        shared = self.layer.quant_method
        with patch.dict(sys.modules, self.modules):
            self.assertEqual(enable_qkv_fp32(self.model), 1)
            self.assertEqual(enable_qkv_fp32(self.model), 0)
        self.assertNotIn("apply", vars(shared))
        self.layer.weight = self.tensor(16, 8)
        linear = self.torch.nn.functional.linear
        result = self.layer.quant_method.apply(self.layer, self.x, self.layer.bias)
        linear.assert_called_once_with(self.x.float.return_value,
                                       self.layer.weight.float.return_value,
                                       self.layer.bias.float.return_value)
        linear.return_value.to.assert_called_once_with(dtype="bf16")
        self.assertIs(result, linear.return_value.to.return_value)

    def test_single_row_cpu_mixed_types_and_no_bias_pass_through(self):
        for x in [self.tensor(1, 8), self.tensor(0, 8), self.tensor(2, 1, 8),
                  self.tensor(3, 8), self.tensor(4, 8), self.tensor(5, 8)]:
            if x.shape[0] == 3:
                x.device = Obj(type="cpu")
            if x.shape[0] == 4:
                x.dtype = "float32"
            bias = None if x.shape[0] == 5 else self.layer.bias
            original = Mock()
            result = _apply_qkv(self.torch, original, self.layer, x, bias)
            original.assert_called_once_with(self.layer, x, bias)
            self.assertIs(result, original.return_value)
        self.torch.nn.functional.linear.assert_not_called()

    def test_unsupported_layers(self):
        with patch.dict(sys.modules, self.modules):
            self.layer.skip_bias_add = True
            self.assertEqual(enable_qkv_fp32(self.model), 0)
            self.layer.skip_bias_add = False
            self.layer.quant_method = Obj(apply=Mock())
            self.assertEqual(enable_qkv_fp32(self.model), 0)
            self.layer.quant_method = Plain()
            self.layer.bias = None
            self.assertEqual(enable_qkv_fp32(self.model), 0)

    def test_rejects_native_torch(self):
        with patch.dict(sys.modules, {"torch": Obj()}):
            with self.assertRaisesRegex(RuntimeError, "Jittor"):
                enable_qkv_fp32(self.model)

    def test_separate_bias_keeps_the_sum_in_fp32(self):
        from unittest.mock import MagicMock
        linear = self.torch.nn.functional.linear
        linear.return_value = MagicMock()
        with patch.dict(sys.modules, self.modules):
            self.assertEqual(enable_qkv_fp32(self.model, separate_bias=True), 1)
            result = self.layer.quant_method.apply(self.layer, self.x, self.layer.bias)
        linear.assert_called_once_with(self.x.float.return_value,
                                       self.layer.weight.float.return_value)
        add = linear.return_value.__add__
        add.assert_called_once_with(self.layer.bias.float.return_value)
        add.return_value.to.assert_called_once_with(dtype="bf16")
        self.assertIs(result, add.return_value.to.return_value)

    def test_separate_bias_includes_decode_but_skips_empty_batches(self):
        from unittest.mock import MagicMock
        linear = self.torch.nn.functional.linear
        linear.return_value = MagicMock()
        original = Mock()
        x = self.tensor(1, 8)
        _apply_qkv(self.torch, original, self.layer, x, self.layer.bias, separate_bias=True)
        linear.assert_called_once_with(x.float.return_value, self.layer.weight.float.return_value)
        original.assert_not_called()
        empty = self.tensor(0, 8)
        _apply_qkv(self.torch, original, self.layer, empty, self.layer.bias, separate_bias=True)
        original.assert_called_once_with(self.layer, empty, self.layer.bias)

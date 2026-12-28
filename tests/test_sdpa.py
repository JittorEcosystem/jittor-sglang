"""Host tests for the optional SGLang SDPA dispatch boundary."""
import sys
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import ANY, Mock, patch

from jittor_sglang.sdpa import _eligible, enable_bf16_sdpa


class TestAttention(TestCase):
    def setUp(self):
        self.device = Obj(type="cuda", index=0)
        self.torch = Obj(
            bfloat16="bf16",
            compat_report_torch_api_version=True,
            cuda=Obj(is_available=lambda: True, get_device_capability=lambda: (8, 9)),
        )
        self.q = self.tensor(12, 65)
        self.k = self.tensor(2, 65)
        self.v = self.tensor(2, 65)
        self.kw = dict(is_causal=True, enable_gqa=True)
        self.original = Mock()
        self.original._jittor_short_sdpa = False
        self.backend = Obj(scaled_dot_product_attention=self.original)
        self.launch = Mock()
        self.modules = {
            "torch": self.torch,
            "jittor_sglang._sdpa_cuda": Obj(launch=self.launch),
            "sglang.srt.layers.attention": Obj(torch_native_backend=self.backend),
        }

    def tensor(self, h, n):
        return Obj(shape=(1, h, n, 128), device=self.device, dtype="bf16",
                   ndim=4, requires_grad=False, stride=lambda dim: 1)

    def test_opt_in_and_repeated_install(self):
        with patch.dict(sys.modules, self.modules):
            self.assertTrue(enable_bf16_sdpa())
            self.assertFalse(enable_bf16_sdpa())
            fn = self.backend.scaled_dot_product_attention
            result = fn(self.q, self.k, self.v, **self.kw)
            self.assertIs(result, self.launch.return_value)
            self.launch.assert_called_once_with(self.q, self.k, self.v, ANY, True)
            self.assertAlmostEqual(self.launch.call_args.args[3], 128 ** -0.5, places=15)
            decode = self.tensor(12, 1)
            fn(decode, self.k, self.v, enable_gqa=True, scale=0.25)
            self.launch.assert_called_with(decode, self.k, self.v, 0.25, False)
            self.original.assert_not_called()

    def test_preserve_original_call(self):
        with patch.dict(sys.modules, self.modules):
            enable_bf16_sdpa()
            fn = self.backend.scaled_dot_product_attention
            for opts in [dict(attn_mask=object()), dict(dropout_p=0.1),
                         dict(unknown_option=True), dict(scale=float('nan'))]:
                kwargs = dict(self.kw, **opts)
                self.assertIs(fn(self.q, self.k, self.v, **kwargs), self.original.return_value)
                self.original.assert_called_with(self.q, self.k, self.v, **kwargs)
            fn(self.q, self.k, self.v, None, **self.kw)
            self.original.assert_called_with(self.q, self.k, self.v, None, **self.kw)
            self.launch.assert_not_called()

    def test_shape_and_dtype_guards(self):
        for h, n, m in [(12, 0, 0), (12, 257, 257), (11, 65, 65), (12, 64, 65)]:
            self.assertFalse(_eligible(self.torch, self.tensor(h, n), self.tensor(2, m),
                                       self.tensor(2, m), **self.kw))
        self.assertFalse(_eligible(self.torch, self.q, self.k, self.v, is_causal=True))
        for attr, value in [('requires_grad', True), ('device', Obj(type='cpu')),
                            ('dtype', 'fp32'), ('stride', lambda dim: 2),
                            ('shape', (1, 2, 65, 64))]:
            with patch.object(self.v, attr, value):
                self.assertFalse(_eligible(self.torch, self.q, self.k, self.v, **self.kw))

    def test_device_and_native_torch_guards(self):
        with patch.dict(sys.modules, self.modules):
            self.torch.cuda.get_device_capability = lambda: (7, 5)
            self.assertFalse(enable_bf16_sdpa())
            self.assertIs(self.backend.scaled_dot_product_attention, self.original)
            del self.torch.compat_report_torch_api_version
            with self.assertRaisesRegex(RuntimeError, "Jittor"):
                enable_bf16_sdpa()

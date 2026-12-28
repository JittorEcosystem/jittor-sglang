"""Host checks for the dispatch path before issuing a CUDA operation."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from jittor_sglang import norm


class _Tensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda", index=0)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def is_contiguous(self):
        return True


class NormMetadataTests(TestCase):
    def setUp(self):
        self.x = _Tensor((1, 128))
        self.r = _Tensor(self.x.shape)
        self.w = _Tensor((128,))
        self.frontend = SimpleNamespace(
            Tensor=_Tensor, float16="fp16", bfloat16="bf16", float32="fp32",
            compat_report_torch_api_version=True, version=SimpleNamespace(cuda="13"),
            no_grad=Mock(side_effect=nullcontext), is_grad_enabled=Mock(return_value=False),
            _jittor_prepare_norm_write=Mock(return_value=Mock(return_value=True)),
        )

    def test_skip_only_the_redundant_grad_scope(self):
        with patch.dict(sys.modules, {"torch": self.frontend}), \
                patch.dict("os.environ", {"JITTOR_SGLANG_FUSED_ADD_RMSNORM": "1"}), \
                patch.object(norm, "_cuda_fused_add", return_value=(object(), object())) as launch:
            norm.fused_add_rmsnorm(self.x, self.r, self.w)
            self.frontend.no_grad.assert_not_called()
            self.frontend.is_grad_enabled.return_value = True
            norm.fused_add_rmsnorm(self.x, self.r, self.w)
            self.frontend.no_grad.assert_called_once_with()
            self.assertEqual(launch.call_count, 2)

    def test_revalidate_each_call_and_reject_missing_residual(self):
        with patch.dict(sys.modules, {"torch": self.frontend}):
            with self.assertRaisesRegex(TypeError, "residual"):
                norm.fused_add_rmsnorm(self.x, None, self.w)
            self.r.device.index = 1
            with self.assertRaisesRegex(ValueError, "device"):
                norm.fused_add_rmsnorm(self.x, self.r, self.w)
            self.r.device.index = 0
            self.r.dtype = "fp32"
            with self.assertRaisesRegex(TypeError, "dtype"):
                norm.fused_add_rmsnorm(self.x, self.r, self.w)
            with self.assertRaisesRegex(ValueError, "shape"):
                norm.rmsnorm(self.x, self.w, out=_Tensor((128,)))
            self.frontend._jittor_prepare_norm_write.assert_not_called()

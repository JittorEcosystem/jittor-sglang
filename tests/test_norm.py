"""Host checks for the precision boundary of the CUDA RMSNorm adapter."""

import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from jittor_sglang.norm import _normalize


class NormTests(TestCase):
    def test_native_norm_gets_dense_fp32_operands_and_epsilon(self):
        x, weight, native = Mock(), Mock(), Mock()
        jt = SimpleNamespace(nn=SimpleNamespace(rms_norm=native))
        with patch.dict(sys.modules, {"jittor": jt}):
            out = _normalize(x, weight, 1e-5, gemma=False)
        native.assert_called_once_with(
            x.contiguous.return_value,
            weight.float.return_value.contiguous.return_value,
            1e-5,
        )
        self.assertIs(out, native.return_value)

    def test_gemma_weight_is_offset_in_fp32(self):
        x, weight, native = Mock(), MagicMock(), Mock()
        jt = SimpleNamespace(nn=SimpleNamespace(rms_norm=native))
        with patch.dict(sys.modules, {"jittor": jt}):
            _normalize(x, weight, 1e-6, gemma=True)
        shifted = weight.float.return_value.__radd__
        shifted.assert_called_once_with(1.0)
        self.assertIs(native.call_args.args[1], shifted.return_value.contiguous.return_value)

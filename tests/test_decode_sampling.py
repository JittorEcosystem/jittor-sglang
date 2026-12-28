"""Contract and pinned-CUDA parity checks for greedy decode and positions."""

import os
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from jittor_sglang import _decode_sampling as decode


class SamplingGuards(TestCase):
    def test_preserves_original_call(self):
        for function, shapes in (
            (decode.clamp_position, ((1,), (0,), (2,), (1, 1))),
            (decode.argmax, ((1, 8192), (0, 8192), (2, 8192), (1, 0), (1,))),
        ):
            for shape in shapes:
                x = NS(device=NS(type="cpu"), ndim=len(shape), shape=shape)
                original = Mock()
                self.assertIs(function(original, x), original.return_value)
                original.assert_called_once_with(x)

    @patch.dict(os.environ, JITTOR_SGLANG_FAST_SAMPLING="0")
    def test_disable_both(self):
        for function, shape in ((decode.clamp_position, (1,)), (decode.argmax, (1, 8192))):
            x = NS(device=NS(type="cuda"), ndim=len(shape), shape=shape)
            original = Mock()
            self.assertIs(function(original, x), original.return_value)
            original.assert_called_once_with(x)


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class SamplingCuda(TestCase):
    def setUp(self):
        import jittor
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        env = patch.dict(os.environ, JITTOR_SGLANG_FAST_SAMPLING="1")
        env.start()
        self.addCleanup(env.stop)
        self.no_fallback = Mock(side_effect=AssertionError("unexpected fallback"))

    def test_position_matches_official_dtype_and_edges(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.attention.clamp_position import _jit_clamp_position_module

        with torch.no_grad():
            for dtype, numpy_dtype in ((torch.int32, np.int32), (torch.int64, np.int64)):
                bound = np.iinfo(numpy_dtype)
                for length in (bound.min, -3, 0, 1, 2, 123456, bound.max):
                    x = torch.tensor(np.array([length], dtype=numpy_dtype), device="cuda", dtype=dtype)
                    ref = torch.empty_like(x)
                    _jit_clamp_position_module(dtype).clamp_position(ref, x)
                    got = decode.clamp_position(self.no_fallback, x)
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertEqual(tuple(got.shape), (1,))
                    np.testing.assert_array_equal(got.cpu().numpy(), ref.cpu().numpy())

    def test_greedy_matches_official_jit(self):
        import numpy as np
        import torch
        from sglang.kernels.ops.sampling import argmax_jit

        rng = np.random.default_rng(72)
        with torch.no_grad():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for n in (4096, 248320):
                    random = rng.normal(size=(1, n)).astype(np.float32)
                    for case in ("random", "tie", "zeros", "inf", "negative_inf", "nan", "mixed"):
                        data = np.full((1, n), -np.inf, dtype=np.float32)
                        if case == "random":
                            data[:] = random
                        elif case in ("tie", "zeros", "inf"):
                            data[0, 0] = np.nan
                            data[0, [127, n - 2]] = {
                                "tie": (3., 3.), "zeros": (-0., 0.), "inf": (np.inf, np.inf),
                            }[case]
                        elif case == "nan":
                            data.fill(np.nan)
                        elif case == "mixed":
                            data[0, 0] = np.nan
                            data[0, -1] = -2.
                        x = torch.tensor(data, dtype=dtype, device="cuda")
                        self.assertTrue(argmax_jit.can_argmax(x))
                        ref = argmax_jit.argmax(x, index_dtype=torch.int64)
                        got = decode.argmax(self.no_fallback, x)
                        self.assertEqual(got.dtype, torch.int64)
                        self.assertEqual(tuple(got.shape), (1,))
                        np.testing.assert_array_equal(got.cpu().numpy(), ref.cpu().numpy(),
                                                      err_msg=f"{dtype}, {n}, {case}")

    def test_invalid_vector_layout_and_capture_fall_back(self):
        import torch
        with torch.no_grad():
            x = torch.zeros((1, 4097), device="cuda")
            original = Mock()
            decode.argmax(original, x)
            original.assert_called_once_with(x)
            with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                self.assertFalse(decode._eligible(torch.zeros(1, dtype=torch.int32, device="cuda")))
            with patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=19)):
                self.assertFalse(decode._eligible(x))

"""Device tests. Run with JITTOR_TORCH_SHIM=1 on a CUDA worker."""

import os
import unittest
from unittest.mock import patch

from jittor_sglang import norm


def _round_bf16(x):
    """Independent BF16 round-to-nearest-even for finite FP32 test inputs."""
    import numpy as np

    bits = x.astype(np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


@unittest.skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor Torch frontend")
class CudaNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jittor  # Activate the frontend before importing torch.
        import torch

        if not hasattr(torch, "compat_report_torch_api_version"):
            raise RuntimeError("The test must run on the Jittor frontend")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA")
        cls.torch = torch

    def _host(self, tensor):
        self.assertEqual(tensor.device.type, "cuda")
        return tensor.float().cpu().numpy().copy()

    def _check(self, shape, dtype, gemma, eps, *, enabled=True, boundary=False):
        import numpy as np

        torch = self.torch
        rng = np.random.default_rng(512)
        if boundary:
            # These entries distinguish rounding the residual, normalised
            # activation or (1 + weight) at the wrong precision boundary.
            x = np.tile([1, -1, 2, 3, -4, .5, -2, -3.25], (1, 256))
            r = np.tile([6, 5, -12, 20, -24, 3, 18, -10], (1, 256)) / 1024
            w = np.tile([.25, -.375, .625, -.5, 1.25, -.875, .1, .921875], 256)
        else:
            x, r = rng.normal(size=(2, *shape))
            w = rng.uniform(-.5, 1.5, size=shape[1])

        def device(a):
            return torch.from_numpy(a.astype(np.float32)).to(device="cuda", dtype=dtype)

        x, r, w = map(device, (x, r, w))
        a, b, gamma = map(self._host, (x, r, w))
        summed = a + b
        carried = summed
        if dtype == torch.bfloat16:
            carried = _round_bf16(summed)
        elif dtype == torch.float16:
            carried = summed.astype(np.float16).astype(np.float32)
        src = (carried if gemma else summed).astype(np.float64)
        expected = src / np.sqrt((src * src).mean(axis=-1, keepdims=True) + eps)
        expected *= gamma.astype(np.float64) + int(gemma)

        x_alias, r_alias = x.detach(), r.detach()
        pointers = x.data_ptr(), r.data_ptr()
        # Keep both reads pending until after the in-place operation.
        old_x, old_r = x.clone(), r.clone()
        op = norm.gemma_fused_add_rmsnorm if gemma else norm.fused_add_rmsnorm
        with patch.dict(os.environ, {"JITTOR_SGLANG_FUSED_ADD_RMSNORM": "1" if enabled else "0"}):
            with patch.object(norm, "_cuda_fused_add", wraps=norm._cuda_fused_add) as launch:
                self.assertIsNone(op(x, r, w, eps=eps))
                self.assertEqual(launch.call_count, int(enabled and shape[1] <= 4096))
        torch.cuda.synchronize()
        self.assertEqual((x.data_ptr(), r.data_ptr()), pointers)
        self.assertEqual((x.dtype, r.dtype), (dtype, dtype))
        np.testing.assert_array_equal(self._host(old_x), a)
        np.testing.assert_array_equal(self._host(old_r), b)
        np.testing.assert_array_equal(self._host(w), gamma)
        np.testing.assert_array_equal(self._host(r), carried)
        np.testing.assert_array_equal(self._host(r_alias), carried)
        actual = self._host(x)
        np.testing.assert_array_equal(self._host(x_alias), actual)
        if boundary:
            np.testing.assert_array_equal(actual, _round_bf16(expected))
        else:
            tol = {torch.bfloat16: .004, torch.float16: .0005, torch.float32: 2e-6}
            np.testing.assert_allclose(actual, expected, rtol=tol[dtype], atol=1e-7)

    def test_bf16_decode_rounding(self):
        for gemma in (True, False):
            with self.subTest(gemma=gemma):
                self._check((1, 2048), self.torch.bfloat16, gemma, 0.0625, boundary=True)

    def test_bf16_multiple_tokens(self):
        self._check((7, 2048), self.torch.bfloat16, True, 1e-6)

    def test_fp16_odd_width(self):
        self._check((3, 1537), self.torch.float16, False, 1e-5)

    def test_fp32_custom_epsilon(self):
        self._check((2, 257), self.torch.float32, True, 0.25)

    def test_disabled_fallback(self):
        self._check((1, 2048), self.torch.bfloat16, True, 0.0625, enabled=False, boundary=True)

    def test_wide_fallback(self):
        self._check((2, 4097), self.torch.float32, False, 1e-6)

    def test_paired_write_matches_legacy_with_pending_readers(self):
        prepare = getattr(self.torch, "_jittor_prepare_norm_write", None)
        if prepare is None:
            self.skipTest("frontend does not provide paired writes")
        commits = []

        def observed(x, r):
            write = prepare(x, r)
            if write is None:
                return None

            def commit(y, carried):
                ok = write(y, carried)
                commits.append(ok)
                return ok

            return commit

        with patch.object(self.torch, "_jittor_prepare_norm_write", observed):
            for flag in ("0", "1"):
                with patch.dict(os.environ, {"JITTOR_COMPAT_FAST_NORM_WRITE": flag}):
                    self._check((1, 2048), self.torch.bfloat16, True, 0.0625, boundary=True)
                self.assertEqual(commits, [] if flag == "0" else [True])

    def test_fused_with_older_frontend(self):
        with patch.object(self.torch, "_jittor_prepare_norm_write", None, create=True):
            self._check((1, 2048), self.torch.bfloat16, True, 0.0625, boundary=True)

    def test_overlap_rejected_before_writing(self):
        import numpy as np

        torch = self.torch
        base = torch.arange(48, device="cuda", dtype=torch.float32).reshape(3, 16)
        weight = torch.ones(16, device="cuda")
        original = self._host(base)
        with self.assertRaisesRegex(ValueError, "overlap"):
            norm.gemma_fused_add_rmsnorm(base.narrow(0, 0, 2), base.narrow(0, 1, 2), weight)
        np.testing.assert_array_equal(self._host(base), original)

"""Bitwise comparison with the original single-token Triton launcher."""

import os
from unittest import TestCase, skipUnless

from jittor_sglang._decode_rope import rope


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class DeviceRope(TestCase):
    def test_norm_rotation_gate_and_padding(self):
        import jittor as jt
        import numpy as np
        import torch
        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest("NVIDIA CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
            fused_qk_gemma_rmsnorm_rope_gate as fused,
        )

        rng = np.random.default_rng(934)

        def device(x, dtype=torch.bfloat16):
            return torch.tensor(x, device="cuda", dtype=dtype)

        def words(t):
            # Preserve the sign of zeros when checking padded rotations.
            return t.float().cpu().numpy().copy().view(np.uint32)

        with torch.no_grad():
            raw = rng.standard_normal((4096, 64)).astype(np.float32)
            raw[4094, :] = 0
            table = device(raw, torch.float32)
            cases = ([0, 0, 0], [4095, 1, 4095], [127, 63, 0],
                     [-1, 23, 4096], [4095, -1, 7])
            for n in range(15):
                pos = np.array(cases[n % len(cases)], dtype=np.int64).reshape(3, 1)
                axes = rng.integers(0, 3, size=32, dtype=np.int64)
                if n % len(cases) >= 3:
                    axes[:4] = [-1, 3, 64, -37]
                scale = (1.e-4, 1., 100.)[n // len(cases)]
                qkv = device((scale * rng.standard_normal((1, 5120))).astype(np.float32))
                q, k, _ = qkv.split([4096, 512, 512], dim=-1)
                qw, kw = [device(rng.standard_normal(256).astype(np.float32)) for _ in range(2)]
                result = rope(jt, torch, q, k, qw, kw, table, device(pos, torch.int64),
                              device(axes, torch.int64))
                self.assertIsNotNone(result)
                self.assertEqual(len(result), 3)
                # Never pass out-of-range inputs to the upstream kernel.
                valid_pos = np.where((pos >= 0) & (pos < 4096), pos, 4094)
                valid_axes = np.where((axes >= 0) & (axes < 3), axes, 0)
                ref = fused(q, k, qw, kw, table, device(valid_pos, torch.int64),
                            1e-6, 8, 2, 256, 64, True, device(valid_axes, torch.int64))
                for expected, actual in zip(ref, result):
                    self.assertEqual(expected.dtype, actual.dtype)
                    np.testing.assert_array_equal(words(actual), words(expected))

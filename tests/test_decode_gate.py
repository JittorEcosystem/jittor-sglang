"""Exact parity with the pinned Triton attention output gate."""

import os
from unittest import TestCase, skipUnless

from jittor_sglang._decode_gate import gate


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class DeviceGate(TestCase):
    def setUp(self):
        import jittor
        import torch
        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest("NVIDIA CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()

    def test_sigmoid_all_finite_gate_bits_and_random_rows(self):
        import jittor as jt
        import numpy as np
        import torch
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        def tensor(a):
            return torch.tensor(a.reshape(1, 2048), dtype=torch.bfloat16, device="cuda")

        def bits(x):
            # Widen integer bit patterns directly to preserve signed zeros
            # and tiny values even if the runtime flushes FP32 subnormals.
            return jt.code((1, 2048), "int32", [x], cuda_src=r"""
                __global__ static void decode_gate_bits(const in0_type *x, out0_type *bits) {
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    bits[i] = __bfloat16_as_ushort(x[i]);
                }
                decode_gate_bits<<<8, 256>>>(in0_p, out0_p);
                CHECK(0 == cudaGetLastError());
            """).cpu().numpy().copy().reshape(-1)

        rng = np.random.default_rng(7035)
        words = np.arange(65536, dtype=np.uint32)
        words[(words & 0x7f80) == 0x7f80] = 0  # Pad only nonfinite positions.
        rows = (words << 16).view(np.float32).reshape(32, 2048)
        random_rows = rng.standard_normal((4, 2048)).astype(np.float32)
        with torch.no_grad():
            for i, row in enumerate(np.concatenate((rows, random_rows))):
                x = tensor(rng.standard_normal(2048).astype(np.float32))
                g = tensor(row)
                if i < len(rows):
                    np.testing.assert_array_equal(bits(g), words.reshape(32, 2048)[i])
                ref = fused_sigmoid_mul(x, g, inplace=False)
                actual = gate(jt, x, g)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertEqual(tuple(actual.shape), (1, 2048))
                np.testing.assert_array_equal(bits(actual), bits(ref))
                self.assertNotIn(actual.data_ptr(), (x.data_ptr(), g.data_ptr()))

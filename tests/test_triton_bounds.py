"""Decode contracts and CUDA row selection on the Jittor frontend."""
import os
from pathlib import Path
from unittest import TestCase, skipUnless
from types import SimpleNamespace
from unittest.mock import patch

from jittor_sglang import _triton_bounds as rules


def tensor(n, dense=True):
    return SimpleNamespace(numel=lambda: n, _storage_is_contiguous=lambda: dense)


class BoundedLaunchTests(TestCase):
    def test_prefill_empty_multimodal_slots_and_exceptions(self):
        import sys
        forward = object()
        q = SimpleNamespace(Qwen3_5ForConditionalGeneration=SimpleNamespace,
                            get_parallel=lambda: SimpleNamespace(tp_size=1))
        eager = SimpleNamespace(ForwardMode=SimpleNamespace(EXTEND=forward), is_cp_active=lambda b: False)
        mods = {"sglang.srt.models.qwen3_5": q, "sglang.srt.model_executor.runner.eager_runner": eager}
        runner = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace()))
        batch = SimpleNamespace(forward_mode=forward, input_embeds=None, spec_info=None, batch_size=1,
                                mm_inputs=[None])

        def callback(*args):
            return rules._prefill.get()

        with patch.dict(sys.modules, mods), patch.dict(os.environ, JITTOR_SGLANG_FAST_PREFILL="1"):
            with patch.object(rules, "eager_decode", callback):
                self.assertTrue(rules.eager_extend(callback, runner, batch))
                self.assertFalse(rules._prefill.get())
                batch.mm_inputs = [object()]
                self.assertFalse(rules.eager_extend(callback, runner, batch))
            batch.mm_inputs = None
            with patch.object(rules, "eager_decode", side_effect=ValueError("raise")):
                with self.assertRaisesRegex(ValueError, "raise"):
                    rules.eager_extend(callback, runner, batch)
            self.assertFalse(rules._prefill.get())

    def test_prefill_masks_and_rejected_alias_layouts(self):
        args = dict(x=tensor(17*128), y=tensor(17*128), T=17, BT=16, D=128, BD=128)
        self.assertTrue(rules._l2_prefill(args, (2, 1, 1)))
        self.assertFalse(rules._l2_prefill(args, (1, 1, 1)))
        self.assertFalse(rules._l2_prefill(dict(args, y=tensor(17*128-1)), (2, 1, 1)))
        x = SimpleNamespace(shape=(17, 16), _storage_strides=lambda: (32, 1))
        args = dict(A_log=tensor(16), dt_bias=tensor(16), a=x, b=x, stride_a=32, stride_b=32,
                    g=tensor(17*16), beta_output=tensor(17*16), NUM_HEADS=16, BLK_HEADS=8, seq_len=1)
        self.assertTrue(rules._gate_prefill(args, (17, 1, 2)))
        self.assertFalse(rules._gate_prefill(dict(args, stride_b=16), (17, 1, 2)))
        self.assertFalse(rules._gate_prefill(dict(args, seq_len=2), (17, 1, 2)))
        x = tensor(2048*17)
        args = dict(q=x, k=x, v=x, mixed_qkv=tensor(6144*17), token_indices=None,
                    NUM_Q_HEADS=16, NUM_K_HEADS=16, NUM_V_HEADS=16, HEAD_Q=128, HEAD_K=128,
                    HEAD_V=128, MIXED_QKV_STRIDE_T=6144, MIXED_QKV_STRIDE_D=1, BLOCK_SIZE=8192,
                    FUSE_GATING=False, NORMALIZE_QK=False, g=None, beta_output=None,
                    A_log=None, a=None, b=None, dt_bias=None)
        self.assertTrue(rules._split_prefill(args, (17, 1, 1)))
        for changes in [dict(FUSE_GATING=True), dict(token_indices=x),
                        dict(MIXED_QKV_STRIDE_T=8192), dict(v=tensor(2048*17, False))]:
            self.assertFalse(rules._split_prefill(dict(args, **changes), (17, 1, 1)))


    def test_rope_requires_the_current_gather_and_matching_layout(self):
        inputs = [tensor(192), tensor(3), tensor(32)]
        a = dict(NUM_Q_HEADS=8, NUM_KV_HEADS=2, HEAD_DIM=256, ROTARY_DIM=64,
                 HALF_ROTARY=32, HEAD_BLOCK=256, ROT_HALF_BLOCK=32, HAS_PASS=True,
                 MROPE=True, HAS_GATE=True, ENABLE_PDL=False, stride_pos_axis=1,
                 stride_cos_t=64, cos_sin_cache_ptr=inputs[0], positions_ptr=inputs[1],
                 mrope_axis_map_ptr=inputs[2], q_gate_ptr=tensor(4096),
                 k_ptr=tensor(512), q_out_ptr=tensor(2048), k_out_ptr=tensor(512),
                 gate_out_ptr=tensor(2048), q_weight_ptr=tensor(256), k_weight_ptr=tensor(256))
        grid = (1, 10, 1)
        self.assertFalse(rules._rope_gate(a, grid))
        token = rules._compact_inputs.set(inputs)
        try:
            self.assertTrue(rules._rope_gate(a, grid))
            self.assertFalse(rules._rope_gate(a, (2, 10, 1)))
            for change in (dict(positions_ptr=tensor(3)), dict(mrope_axis_map_ptr=tensor(32)),
                           dict(cos_sin_cache_ptr=tensor(192)), dict(HEAD_DIM=128),
                           dict(MROPE=False), dict(stride_pos_axis=6144), dict(stride_cos_t=65),
                           dict(q_gate_ptr=tensor(4095)), dict(k_ptr=tensor(512, False)),
                           dict(gate_out_ptr=tensor(2047)), dict(ROT_HALF_BLOCK=64)):
                self.assertFalse(rules._rope_gate({**a, **change}, grid), change)
        finally:
            rules._compact_inputs.reset(token)

    def test_flat_inplace_gate_only(self):
        x = tensor(2048)
        a = dict(hidden_dim=2048, BLOCK_H=1024, HEAD_DIM=2048, gate_stride_head=2048,
                 QUANT=False, q_ptr=None, s_ptr=None, attn_output_ptr=x, output_ptr=x,
                 gate_ptr=tensor(2048))
        grid = (1, 2, 1)
        with patch.dict(os.environ, JITTOR_SGLANG_FAST_ROPE_GATE="1"):
            self.assertTrue(rules._sigmoid_gate(a, grid))
            self.assertFalse(rules._sigmoid_gate(a, (2, 2, 1)))
            for change in (dict(QUANT=True), dict(output_ptr=tensor(2048)), dict(HEAD_DIM=256),
                           dict(gate_ptr=tensor(2047)), dict(gate_ptr=tensor(2048, False))):
                self.assertFalse(rules._sigmoid_gate({**a, **change}, grid), change)
        with patch.dict(os.environ, JITTOR_SGLANG_FAST_ROPE_GATE="0"):
            self.assertFalse(rules._sigmoid_gate(a, grid))

    def test_substituted_kernel_is_not_registered(self):
        def reviewed():
            pass
        src = Path(__file__)
        mod = SimpleNamespace(__name__=__name__)
        k = SimpleNamespace(fn=reviewed)
        self.assertTrue(rules._matches_source(k, mod, "reviewed", src))
        self.assertFalse(rules._matches_source(k, mod, "reviewed", src.with_suffix(".other")))
        self.assertFalse(rules._matches_source(k, mod, "other", src))
        self.assertFalse(rules._matches_source(None, mod, "reviewed", src))

    def test_gated_layout(self):
        args = dict(M=16, N=128, ROWS_PER_BLOCK=4, BLOCK_N=128, IS_RMS_NORM=True,
                    QUANT=False, HAS_BIAS=False, HAS_Z=True, Z_IS_3D=False,
                    stride_x_row=128, stride_y_row=128, stride_z_row=128,
                    X=tensor(2048), Y=tensor(2048), Z=tensor(2048),
                    W=tensor(128), Rstd=tensor(16))
        self.assertTrue(rules._gated_norm(args, (4, 1, 1)))
        self.assertFalse(rules._gated_norm(args, (4, 2, 1)))
        for change in (dict(QUANT=True), dict(Z_IS_3D=True), dict(Rstd=tensor(15)),
                       dict(W=tensor(128, False)), dict(stride_x_row=129)):
            self.assertFalse(rules._gated_norm({**args, **change}, (4, 1, 1)))

    def test_decode_state_must_already_alias(self):
        state = tensor(8192)
        state.shape = (1,4,64,32)
        state._storage_strides = lambda: (8192,2048,32,1)
        args = dict(H=2, HV=4, K=32, V=64, BV=32, BK=32, h0=state, ht=state,
                    stride_init_state_token=8192, stride_final_state_token=8192,
                    mixed_qkv=tensor(384), o=tensor(256), a=tensor(4), b=tensor(4),
                    A_log=tensor(4), dt_bias=tensor(4), ssm_state_indices=tensor(1))
        args["ssm_state_indices"].dtype = 'int32'
        self.assertFalse(rules._recurrent({**args, "stride_init_state_token": 0}, (2,4,1)))
        self.assertTrue(rules._recurrent(args, (2, 4, 1)))
        self.assertFalse(rules._recurrent(args, (2, 8, 1)))
        args["ht"] = tensor(8192)
        self.assertFalse(rules._recurrent(args, (2, 4, 1)))

    def test_invalid_state_or_projection_requires_guards(self):
        def layout(shape, stride):
            return SimpleNamespace(shape=shape, _storage_strides=lambda: stride)
        args = dict(QKV_DIM=256, V_DIM=128, NUM_V_HEADS=4, NUM_STATE_SLOTS=2,
                    KERNEL_WIDTH=4, STATE_LEN=3, BLOCK_SIZE=256, HAS_BIAS=False,
                    stride_qkvz_dim=1, stride_ba_dim=1, stride_state_batch=768,
                    stride_state_dim=3, stride_state_pos=1, stride_weight_dim=4,
                    stride_weight_width=1, conv_bias=None, mixed_qkvz=tensor(384),
                    mixed_ba=tensor(8), mixed_qkv=tensor(256), z=tensor(128),
                    a=tensor(4), b=tensor(4), conv_state_indices=tensor(1),
                    conv_state=layout((2,256,3),(768,3,1)),
                    conv_weight=layout((256,4),(4,1)))
        self.assertTrue(rules._conv(args, (1,1,1)))
        for change in [dict(stride_state_pos=2), dict(KERNEL_WIDTH=5),
                       dict(NUM_STATE_SLOTS=3), dict(mixed_ba=tensor(4))]:
            self.assertFalse(rules._conv({**args, **change}, (1,1,1)))


@skipUnless(os.environ.get("JITTOR_TORCH_SHIM") == "1", "requires Jittor CUDA")
class RowSelectionTests(TestCase):
    def test_rope_and_sigmoid_match_guarded_launch(self):
        import jittor
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
            fused_qk_gemma_rmsnorm_rope_gate as fused,
        )
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from jittor.compat.triton import backend

        rng = np.random.default_rng(173)
        def device(array, dtype=torch.bfloat16):
            return torch.tensor(array, dtype=dtype, device="cuda")

        def host(x):
            return x.float().cpu().numpy().copy()

        with torch.no_grad():
            qkv = device(rng.standard_normal((1, 5120)).astype("float32"))
            q, k, _ = qkv.split([4096, 512, 512], dim=-1)
            w = device(rng.standard_normal(256).astype("float32"))
            table = device(rng.standard_normal((4096, 64)).astype("float32"), torch.float32)
            positions = device([[4095], [1], [4095]], torch.int64)
            axes = device([2, 0, 1, 2] * 8, torch.int64)
            args = (q, k, w, w.clone(), table, positions, 1e-6, 8, 2, 256, 64, True, axes)
            check = backend._can_pass_direct
            direct = []
            def counted(jitfn, fn, args, grid):
                ok = check(jitfn, fn, args, grid)
                if ok:
                    direct.append(fn.__name__)
                return ok

            def run(setting):
                with patch.dict(os.environ, JITTOR_SGLANG_FAST_ROPE_GATE=setting):
                    out, key, gate = rules.compact_rope(fused, *args)
                    values = [host(t) for t in (out, key, gate)]
                    updated = fused_sigmoid_mul(out, gate.view(1, 2048), inplace=True)
                    self.assertIs(updated, out)
                    return values + [host(updated)]

            with patch.object(backend, "_can_pass_direct", counted):
                guarded = run("0")
                self.assertFalse(direct)
                actual = run("1")
            self.assertEqual(direct, ["_fused_qk_rmsnorm_rope_gate_kernel",
                                      "_fused_sigmoid_mul_kernel"])
            for expected, observed in zip(guarded, actual):
                np.testing.assert_array_equal(expected, observed)
            self.assertIsNone(rules._compact_inputs.get())

    def test_mrope_padding_and_cleanup(self):
        import jittor
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        table = torch.ones((4096, 64), device="cuda", dtype=torch.float32)
        positions = torch.tensor([[-1], [0], [4096]], device="cuda", dtype=torch.int64)
        axes = torch.tensor([-1, 2, 1, 3] * 8, device="cuda", dtype=torch.int64)
        def check(*args, **kw):
            np.testing.assert_array_equal(args[4].cpu().numpy()[:, 0], [0., 1., 0.])
            np.testing.assert_array_equal(args[5].cpu().numpy().ravel(), [0, 1, 2])
            np.testing.assert_array_equal(kw["mrope_axis_map"].cpu().numpy(), [0, 2, 1, 0] * 8)
            raise RuntimeError("test cleanup")
        with torch.no_grad(), patch.dict(os.environ, JITTOR_SGLANG_FAST_ROPE_GATE="1"):
            with self.assertRaisesRegex(RuntimeError, "test cleanup"):
                rules.compact_rope(check, table[:1], None, None, None, table, positions,
                                   1e-6, 1, 1, 64, 64, mrope_axis_map=axes)
        self.assertIsNone(rules._compact_inputs.get())

    def test_bf16_silu_matches_pinned_kernel(self):
        import jittor  # Activate the frontend before importing torch.
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        from sglang.kernels.ops.activation.activation import silu_and_mul
        def unexpected(*args):
            self.fail("expected the native Jittor path")
        rng = np.random.default_rng(132)
        with torch.no_grad():
            for width in (32, 12288, 65536):
                values = rng.normal(0, 4, (1, width)).astype("float32")
                values[0,:8] = [-100, -20, -1, -0.0, 0.0, 1, 20, 100]
                x = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
                expected = silu_and_mul(x)
                observed = rules.silu_decode(unexpected, None, x)
                self.assertEqual(observed.dtype, expected.dtype)
                np.testing.assert_array_equal(observed.float().cpu().numpy(),
                                              expected.float().cpu().numpy())
            for x in [x.float(), x[:, :26], x.reshape(2, -1)]:
                self.assertIs(rules.silu_decode(lambda _, y: y, None, x), x)

    def test_silu_prefill_has_independent_rows(self):
        import jittor
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        from sglang.kernels.ops.activation.activation import silu_and_mul
        rng = np.random.default_rng(933)
        token = rules._prefill.set(True)
        try:
            with torch.no_grad():
                for rows in (3, 128):
                    x = torch.tensor(rng.normal(0, 4, (rows, 12288)).astype("float32"),
                                     dtype=torch.bfloat16, device="cuda")
                    y = rules.silu_decode(lambda *_: self.fail("unexpected fallback"), None, x)
                    ref = silu_and_mul(x)
                    np.testing.assert_array_equal(y.float().cpu().numpy(), ref.float().cpu().numpy())
        finally:
            rules._prefill.reset(token)

    def test_gather_is_exact_and_eager_flags_restored(self):
        import jittor as jt
        import torch
        import numpy as np
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        old = jt.flags.auto_graph_replay
        def propagate():
            self.assertFalse(jt.flags.auto_graph_replay)
            raise ValueError("probe")
        with self.assertRaisesRegex(ValueError, "probe"):
            rules.eager_decode(propagate)
        self.assertEqual(old, jt.flags.auto_graph_replay)
        data = np.arange(4096*64, dtype=np.float32).reshape((4096,64))
        table = torch.tensor(data, device="cuda")
        with torch.no_grad():
            for pos in ([4095], [[4095],[0],[4095]], [[2],[32],[15]]):
                positions = torch.tensor(pos, dtype=torch.int64, device="cuda")
                q = torch.ones((1,64), device="cuda")
                def read(*args, **kw):
                    return args[4:6]
                rows, indices = rules.compact_rope(
                    read, q, None, None, None, table, positions, 1e-6, 1, 1, 64, 64)
                self.assertEqual(rows.device, table.device)
                self.assertEqual(tuple(rows.shape), (len(pos), 64))
                np.testing.assert_array_equal(rows.cpu().numpy(), data[np.array(pos).ravel()])
                np.testing.assert_array_equal(indices.cpu().numpy().reshape(-1), np.arange(len(pos)))
            # Decode uses a single column of a preallocated [3, max_tokens] buffer.
            slots = torch.zeros((3, 6144), dtype=torch.int64, device="cuda")
            slots[:, 17:18] = positions
            column = slots[:, 17:18]
            self.assertEqual(tuple(column.stride()), (6144, 1))
            rows, indices = rules.compact_rope(
                read, q, None, None, None, table, column, 1e-6, 1, 1, 64, 64)
            self.assertEqual(tuple(rows.shape), (3, 64))
            np.testing.assert_array_equal(rows.cpu().numpy(), data[[2,32,15]])

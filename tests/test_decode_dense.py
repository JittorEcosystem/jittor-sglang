"""No projection shortcuts for alternate row/column semantics."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from jittor_sglang import _decode_dense as dense


class DenseBoundary(TestCase):
    def test_dispatch_contract(self):
        class Row:
            input_is_parallel = True
            use_dp_attention_reduce = use_decode_attn_tp = False

        class Column:
            gather_output = False

        class Method:
            def apply(self):
                pass

        backend = object()
        linear = NS(RowParallelLinear=Row, MergedColumnParallelLinear=Column,
                    QKVParallelLinear=object, get_group_rank_size=lambda g: (0, g),
                    is_allocation_symmetric=lambda: False)
        unquant = NS(UnquantizedLinearMethod=Method, Bf16GemmBackend=NS(AUTO=backend),
                     get_bf16_gemm_backend=lambda: backend)
        for layer in [Row(), Column()]:
            layer.bias = None
            layer.skip_bias_add = False
            layer.quant_method = Method()
            layer.tp_group = 1
            def allowed():
                return dense._allowed(layer, linear, unquant, Method.apply)
            self.assertTrue(allowed())
            for attr, v in (("bias", 1), ("quant_method", object()), ("tp_group", 2),
                            ("small_m_rowmajor", True), ("small_m_tiled_weight", object()),
                            ("use_decode_attn_tp" if type(layer) is Row else "gather_output", True)):
                with patch.object(layer, attr, v, create=True):
                    self.assertFalse(allowed())
            with patch.object(layer.quant_method, "apply"):
                self.assertFalse(allowed())

    def test_row_parallel_keeps_allocator_scope(self):
        class Row:
            tp_group = object()
            weight = NS(ndim=2, dtype=1, placement_backend=1, device_id=0, requires_grad=False)

        x = NS(ndim=2, shape=(1, 8), dtype=1, placement_backend=1, device_id=0)
        layer = Row()
        jt = NS(Var=NS, flags=NS(no_grad=True, keep_graph=False), nn=Mock())
        context = Mock()
        linear = NS(RowParallelLinear=Row, get_parallel=lambda: NS(tp_group=layer.tp_group),
                    is_allocation_symmetric=lambda: True, use_symmetric_memory=context)
        from contextlib import contextmanager
        entered = []

        @contextmanager
        def alloc(*args, **kwargs):
            entered.append(1)
            try:
                yield
            finally:
                entered.pop()

        context.side_effect = alloc
        jt.nn.matmul_transpose.side_effect = lambda *a, **kw: bool(entered)
        token = dense._owners.set(NS(dense=True))
        try:
            with patch.object(dense, "_pinned", return_value=(jt, 1, linear, None, None)), \
                    patch.object(dense, "_allowed", return_value=True):
                self.assertEqual(dense.project(None, layer, x), (True, None))
                context.assert_called_once_with(layer.tp_group, disabled=False)
                self.assertEqual(entered, [])
        finally:
            dense._owners.reset(token)

    def test_output_buffers_and_unscoped_calls(self):
        cb = Mock(return_value="standard")
        x, layer = object(), object()
        self.assertEqual(dense.project(cb, layer, x), "standard")
        token = dense._owners.set(NS(dense=True))
        try:
            self.assertEqual(dense.project(cb, layer, x, output_tensor=x), "standard")
            cb.assert_called_with(layer, x, output_tensor=x)
        finally:
            dense._owners.reset(token)

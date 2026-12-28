"""Host contracts for the opt-in SGLang runtime hooks."""

import sys
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, patch

from jittor_sglang import runtime


class RuntimeTests(TestCase):
    def test_non_acl_skips_npu_check(self):
        original = Mock()
        with patch.dict(sys.modules, {"jittor": Obj(compiler=Obj(has_acl=False))}):
            self.assertIs(runtime._is_npu(original), False)
        original.assert_not_called()

    def test_acl_preserves_visibility_check_and_errors(self):
        original = Mock(side_effect=[True, RuntimeError("no visible NPU")])
        with patch.dict(sys.modules, {"jittor": Obj(compiler=Obj(has_acl=True))}):
            self.assertIs(runtime._is_npu(original), True)
            with self.assertRaisesRegex(RuntimeError, "no visible NPU"):
                runtime._is_npu(original)

    def test_argmax_allocates_one_zero_per_cuda_row(self):
        device = Obj(type="cuda", index=2)
        logits = Obj(device=device, size=Mock(return_value=7))
        torch = Obj(zeros=Mock(), int64=object())
        original, out = Mock(), object()
        with patch.dict(sys.modules, {"torch": torch}):
            result = runtime._argmax(original, logits, out=out, index_dtype=torch.int64)
        logits.size.assert_called_once_with(0)
        torch.zeros.assert_called_once_with(7, dtype=torch.int64, device=device)
        original.assert_called_once_with(logits, out, torch.zeros.return_value,
                                         index_dtype=torch.int64)
        self.assertIs(result, original.return_value)

    def test_argmax_preserves_explicit_workspace_and_cpu(self):
        for device, workspace in [("cuda", object()), ("cpu", None)]:
            logits = Obj(device=Obj(type=device))
            original, out, dtype = Mock(), object(), object()
            with patch.dict(sys.modules, {"torch": Obj()}):
                runtime._argmax(original, logits, out, workspace, dtype)
            original.assert_called_once_with(logits, out, workspace, dtype)

    def test_cuda_hooks_only_materialize_qk_then_v(self):
        q, k, v = [Obj(device=Obj(type="cuda"), contiguous=Mock()) for _ in range(3)]
        positions, batch, offset = object(), object(), object()
        rotary = runtime._rotary_inputs(None, (positions, q, k, offset))
        self.assertEqual(rotary, (positions, q.contiguous.return_value,
                                  k.contiguous.return_value, offset))
        attention = runtime._attention_inputs(None, (q, k, v, batch))
        self.assertEqual(attention, (q, k, v.contiguous.return_value, batch))
        for tensor in (q, k, v):
            tensor.contiguous.assert_called_once_with()

    def test_cpu_and_absent_value_passthrough(self):
        x = Obj(device=Obj(type="cpu"))
        self.assertIsNone(runtime._rotary_inputs(None, (object(), x, x)))
        self.assertIsNone(runtime._rotary_inputs(None, (object(), None, None)))
        self.assertIsNone(runtime._rotary_inputs(None, (object(), Obj(device=Obj(type="cuda")), None)))
        self.assertIsNone(runtime._attention_inputs(None, (x, x, x, object())))
        self.assertIsNone(runtime._attention_inputs(None, (x, x, None, object())))

    def test_shared_rotary_embedding_has_only_one_hook(self):
        rotary = Obj(register_forward_pre_hook=Mock())
        for _ in range(2):
            attention = Obj(register_forward_pre_hook=Mock())
            layer = Obj(rotary_emb=rotary, attn=attention)
            runtime._prepare_qwen2(None, layer)
            runtime._prepare_qwen2(None, layer)
            attention.register_forward_pre_hook.assert_called_once_with(runtime._attention_inputs)
        rotary.register_forward_pre_hook.assert_called_once_with(runtime._rotary_inputs)

    def test_failed_or_conflicting_hook_is_reported(self):
        registry = Obj(_patched=set(), register=Mock(), apply_hooks=Mock())
        targets = [("example.fn", Mock(), "around")]
        with self.assertRaisesRegex(RuntimeError, "example.fn"):
            runtime._apply(registry, targets)
        registry._patched.add("example.fn")
        with self.assertRaisesRegex(RuntimeError, "example.fn"):
            runtime._apply(registry, targets)
        registry.register.assert_called_once()

    def test_last_projects_only_the_contract_input(self):
        request = {"text": "hello", "return_hidden_states": "last"}
        validate = Mock(return_value=None)
        self.assertIsNone(runtime._generate_contract(validate, request))
        validate.assert_called_once_with({"text": "hello", "return_hidden_states": True})
        self.assertEqual(request["return_hidden_states"], "last")

    def test_last_list_keeps_false_and_invalid_values_for_validation(self):
        modes = ["last", False, True, "unknown"]
        request = {"return_hidden_states": modes, "return_logprob": "bad"}
        validate = Mock(return_value="invalid argument")
        self.assertEqual(runtime._generate_contract(validate, request), "invalid argument")
        validate.assert_called_once_with({
            "return_hidden_states": [True, False, True, "unknown"],
            "return_logprob": "bad",
        })
        self.assertEqual(modes, ["last", False, True, "unknown"])

    def test_non_last_requests_reach_validator_unchanged(self):
        for body in (None, [], {}, {"return_hidden_states": "full"},
                     {"return_hidden_states": True}, {"return_hidden_states": [False]}):
            with self.subTest(body=body):
                validate = Mock()
                self.assertIs(runtime._generate_contract(validate, body), validate.return_value)
                self.assertIs(validate.call_args[0][0], body)

    def test_qwen2_uses_the_same_projection_regardless_of_capture(self):
        layer = Obj(qkv_proj=object(), rotary_emb=Mock(), attn=Mock())
        with patch("jittor_sglang.qkv.enable_qkv_fp32") as enable:
            runtime._prepare_qwen2(None, layer)
        enable.assert_called_once_with(layer.qkv_proj, separate_bias=True)

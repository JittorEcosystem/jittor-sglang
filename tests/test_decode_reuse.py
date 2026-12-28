from types import SimpleNamespace as NS
from unittest import TestCase
import threading

from jittor_sglang import _decode_views as views
from jittor_sglang import _decode_gdn as gdn


class TestReuse(TestCase):
    def tearDown(self):
        for store, name in [(views._local, "pool"), (gdn._last_recipe, "entry")]:
            if hasattr(store, name):
                delattr(store, name)

    def test_state_slice_checks_rebinding_and_alias(self):
        conv = NS(var_ptr=7, _mem_ptr_now=32, shape=(18, 9, 6144, 3))
        mem = NS(var_ptr=8, _mem_ptr_now=64, shape=(18, 9, 16, 128, 128))
        class Pool:
            def at_layer_idx(self, idx):
                return NS(conv=[NS(is_finished=True, _mem_ptr_now=32+idx*9*6144*3*2)],
                          temporal=NS(is_finished=True, _mem_ptr_now=64+idx*9*16*128*128*4))
        pool = Pool()
        def get():
            return views._slice(pool, 5, conv, mem)
        first = get()
        self.assertIs(first, get())
        conv.var_ptr += 1
        second = get()
        self.assertIsNot(first, second)
        second.temporal._mem_ptr_now += 4
        third = get()
        self.assertIsNot(second, third)
        third.conv[0].is_finished = False
        fourth = get()
        self.assertIsNot(third, fourth)
        mem._mem_ptr_now += 16
        self.assertIsNot(fourth, get())

    def test_thread_and_recipe_guards(self):
        gate = NS(eps=1e-6, activation="swish")
        owner = NS(reuse_recipe=True)
        state = NS(replayssm_d=None, replayssm_k=None, replayssm_g=None)
        device = NS(type="cuda", index=0)
        torch = NS(cuda=NS(current_device=lambda: 0))
        modules, recipe = object(), object()
        gdn._last_recipe.entry = modules, 0, gate.eps, gate.activation, recipe
        def get():
            return gdn._compatible(owner, modules, gate, device, state, torch)
        self.assertIs(get(), recipe)
        other = []
        worker = threading.Thread(target=lambda: other.append(get()))
        worker.start()
        worker.join()
        self.assertEqual(other, [None])
        for obj, attr, value in ((gate, "eps", 1e-5), (gate, "activation", "silu"),
                                 (owner, "reuse_recipe", False), (device, "index", 1),
                                 (state, "replayssm_d", object())):
            old = getattr(obj, attr)
            setattr(obj, attr, value)
            self.assertIsNone(get())
            setattr(obj, attr, old)

    def test_reject_stale_layout_before_launch(self):
        import os
        if os.environ.get("JITTOR_TORCH_SHIM") != "1":
            self.skipTest("CUDA bridge required")
        import jittor as jt
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from jittor_sglang.runtime import enable_runtime
        enable_runtime()
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
            owner = gdn._DecodeOwners()
            owner.add(1)
            owner.reuse_recipe = True
            self.addCleanup(owner.clear)
            self.addCleanup(gdn._owners.reset, gdn._owners.set(owner))
            def zeros(*shape, dtype=torch.bfloat16):
                return torch.zeros(shape, dtype=dtype, device="cuda")
            modules = gdn._reviewed()
            layer = NS(conv_weights=zeros(6144, 4), A_log=zeros(16, dtype=torch.float32),
                       dt_bias=zeros(16), activation="silu")
            gate = NS(weight=zeros(128), activation="swish", eps=1e-6)
            state = NS(conv=(zeros(3, 6144, 3),), temporal=zeros(3, 16, 128, 128, dtype=torch.float32),
                       replayssm_d=None, replayssm_k=None, replayssm_g=None)
            idx = zeros(1, dtype=torch.int32)
            x, ba = zeros(1, 8192), zeros(1, 32)
            out, z = gdn._pair(owner, modules, layer, x, ba, state, idx)
            self.assertIsNotNone(gdn.gated_output(gate, out.reshape(16, 128), z.reshape(16, 128)))
            y = gdn._group(owner, modules, layer, x, ba, state, idx, gate)
            self.assertIsNotNone(y)
            plan = gdn._compatible(owner, modules, gate, x.device, state, torch)
            self.assertIsNotNone(plan)
            owner.scratch.clear()
            def launch(qkv, index):
                return gdn._group(owner, modules, layer, qkv, ba, state, index, gate, x.device, plan)
            self.assertIsNone(launch(x, idx.long()))
            self.assertIsNone(launch(zeros(1, 64), idx))
            fresh = launch(x, idx)
            self.assertIsNotNone(fresh)
            self.assertNotEqual(fresh.data_ptr(), y.data_ptr())
            self.assertTrue((y == fresh).all().item())

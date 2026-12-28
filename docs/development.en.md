# Development

- No upstream code is modified or copied here: examples are registered as path plus entry
  point and run inside the upstream checkout.
- Change the pin in `compatibility.json`, `jittor_sglang/pins.py` and `upstream/lock.json`
  together, or the host contract fails.
- Adding a task means registering the upstream path in `upstream/lock.json` under
  `examples`, adding its title to `support/tasks.json` and a case with the same id to
  `support/scope.json`.
- After a real run, update the case's device status and record the evidence in
  `support/results.json`.
- Run `tools/run_host_tests.py` and `tools/check_package.py` before publishing.

## CUDA kernel compatibility

Install the `cuda` extra in an environment with the Jittor Torch frontend and
CUDA enabled. Activate the kernel integration before importing SGLang.

```python
from jittor_sglang import enable_sgl_kernel_compat

enable_sgl_kernel_compat()
from sgl_kernel import int8_scaled_mm
```

This entry point exposes `int8_scaled_mm`, MoE reductions, RMSNorm, and gated
activations and preserves an existing `sgl_kernel` installation. INT8 matrix multiplication uses INT32
accumulation, per-row and per-column FP32 scaling, optional bias, and FP16 or
BF16 output. The MoE reductions sum each token's expert outputs into the
destination tensor provided by the caller. RMSNorm uses Jittor tensor operations
and accepts `enable_pdl` for API compatibility.

SGLang imports the GGUF wrappers during initialization. Calling these wrappers
requires a GGUF backend registered with `torch.ops.sgl_kernel`.

KV-cache compatibility provides direct transfers, embedding row-range copies,
and CUDA page-first write-back. Page-first write-back requires a CUDA
destination or host memory mapped on that device. The remaining KV transfer
interfaces dispatch to the corresponding backends in `torch.ops.sgl_kernel`.

## Inkling text rendering and parsing

On Linux, `tml-renderers==0.4.1` requires the native CPU LibTorch stable ABI.
After enabling the Jittor frontend and before importing the Inkling renderer,
explicitly load `torch/lib/libtorch_cpu.so` from the PyTorch 2.14.1 CPU release.
Keep the companion shared libraries from that release in the same directory.

```python
import os

from jittor_sglang import enable_inkling_libtorch

enable_inkling_libtorch(os.environ["INKLING_LIBTORCH_CPU"])
```

`INKLING_LIBTORCH_CPU` points to the actual `libtorch_cpu.so` file.
Jittor continues to provide SGLang's Python tensors. This entry point covers
rendering and parsing. The Rust cache tree's PyTorch tensor interface requires
its own integration.

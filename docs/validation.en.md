# Validation

[中文](validation.md) · [English](validation.en.md)

Rendered from the same scope and evidence as the support table; every task has a fixed section.

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## Unit tests

Recorded host: 10 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Unverified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Verified |

**Official suites / Ascend**

- `smoke`: 6 collected, 6 passed, 0 failed, 0 skipped; hardware Ascend 910B3 (probe); commit `160adb6db98d`

<a id="chat-template"></a>

## Chat template

Upstream example: [`examples/chat_template`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/chat_template)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="checkpoint-engine"></a>

## Checkpoint engine

Upstream example: [`examples/checkpoint_engine`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/checkpoint_engine)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="frontend-language"></a>

## Frontend language

Upstream example: [`examples/frontend_language`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/frontend_language)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="monitoring"></a>

## Monitoring

Upstream example: [`examples/monitoring`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/monitoring)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="profiler"></a>

## Profiler

Upstream example: [`examples/profiler`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/profiler)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="runtime"></a>

## Runtime

Upstream example: [`examples/runtime`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Launching the Qwen2.5-0.5B engine on one RTX 4090 with the pinned Jittor commit stopped at SGLang's NPU presence check. With a diagnostic availability check and an environment without optional TorchAO for this unquantized model, startup reached the missing sgl_kernel dependency. The engine did not reach token generation. With the official sglang-kernel 0.4.11 wheel installed in isolation, loading the CUDA extension fails on missing libtorch.so. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="sagemaker"></a>

## SageMaker

Upstream example: [`examples/sagemaker`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/sagemaker)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="usage"></a>

## Quantisation and usage

Upstream example: [`examples/usage`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/usage)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

<a id="watermark"></a>

## Watermark

Upstream example: [`examples/watermark`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/watermark)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |
| NVIDIA / CUDA | Blocked | Measured on an RTX 4090: after installing sglang 0.5.23, `import sglang.srt` first misses orjson; the distribution's 139 dependencies include CUDA kernel packages (flash-attn-4, flashinfer_python[cu13], nvshmem4py-cu13, humming-kernels, nvidia-cutlass), and the server runs on that kernel and torch-distributed stack, which jittor-compat cannot provide. The examples additionally need a running sglang server and model weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | The official utils suite passes on Ascend; the example tasks still need a local checkpoint and the full runtime engine |

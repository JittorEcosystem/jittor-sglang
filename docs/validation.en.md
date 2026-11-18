# Validation

[中文](validation.md) · [English](validation.en.md)

Rendered from the same scope and evidence as the support table; every task has a fixed section.

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## Unit tests

Recorded host: 10 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Verified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Unverified |

<a id="chat-template"></a>

## Chat template

Upstream example: [`examples/chat_template`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/chat_template)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="checkpoint-engine"></a>

## Checkpoint engine

Upstream example: [`examples/checkpoint_engine`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/checkpoint_engine)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="frontend-language"></a>

## Frontend language

Upstream example: [`examples/frontend_language`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/frontend_language)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="monitoring"></a>

## Monitoring

Upstream example: [`examples/monitoring`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/monitoring)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="profiler"></a>

## Profiler

Upstream example: [`examples/profiler`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/profiler)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="runtime"></a>

## Runtime

Upstream example: [`examples/runtime`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="sagemaker"></a>

## SageMaker

Upstream example: [`examples/sagemaker`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/sagemaker)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="usage"></a>

## Quantisation and usage

Upstream example: [`examples/usage`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/usage)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="watermark"></a>

## Watermark

Upstream example: [`examples/watermark`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/watermark)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Blocked | The sglang runtime is not installed in this checkout: import sglang raises ModuleNotFoundError. sglang depends on compiled sgl-kernel artifacts and runs as its own server process; the examples additionally require a running sglang server and model weights, which this environment does not have. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

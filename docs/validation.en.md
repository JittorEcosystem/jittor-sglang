# Validation

[中文](validation.md) · [English](validation.en.md)

Rendered from the same scope and evidence as the support table; every task has a fixed section.

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## Unit tests

Recorded host: 7 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream example inventory and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Verified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Unverified |

<a id="lora"></a>

## LoRA inference

Upstream example: [`examples/runtime/lora.py`](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/lora.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Unverified | All configurations unverified |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

<a id="multimodal-embedding"></a>

## Multimodal embeddings

Upstream example: [`examples/runtime/multimodal_embedding.py`](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/multimodal_embedding.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Unverified | All configurations unverified |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |

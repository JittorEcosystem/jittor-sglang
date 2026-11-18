# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

已记录 host：7 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游示例清单与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 已验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 未验证 |

<a id="lora"></a>

## LoRA 推理

上游示例: [`examples/runtime/lora.py`](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/lora.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 未验证 | 全部配置未验证 |
| NVIDIA / CUDA | 未验证 | 全部配置未验证 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 未验证 | 全部配置未验证 |

<a id="multimodal-embedding"></a>

## 多模态嵌入

上游示例: [`examples/runtime/multimodal_embedding.py`](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/multimodal_embedding.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 未验证 | 全部配置未验证 |
| NVIDIA / CUDA | 未验证 | 全部配置未验证 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 未验证 | 全部配置未验证 |

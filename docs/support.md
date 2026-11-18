# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

单测优先；其余按常用核心任务排序。状态是声明的支持边界，只有在绑定当前 pin 的真实执行记录之后才会变成已验证。

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [单测](testing.md) | 已验证 | 未验证 | 未验证 | 未验证 |
| [LoRA 推理](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/lora.py) | 未验证 | 未验证 | 不适用 | 未验证 |
| [多模态嵌入](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/multimodal_embedding.py) | 未验证 | 未验证 | 不适用 | 未验证 |

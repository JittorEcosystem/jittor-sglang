# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

已记录 host：10 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 未验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 未验证 |

<a id="chat-template"></a>

## 对话模板

上游示例: [`examples/chat_template`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/chat_template)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="checkpoint-engine"></a>

## 检查点引擎

上游示例: [`examples/checkpoint_engine`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/checkpoint_engine)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="frontend-language"></a>

## 前端 DSL

上游示例: [`examples/frontend_language`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/frontend_language)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="monitoring"></a>

## 监控

上游示例: [`examples/monitoring`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/monitoring)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="profiler"></a>

## 性能分析

上游示例: [`examples/profiler`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/profiler)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="runtime"></a>

## 运行时

上游示例: [`examples/runtime`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="sagemaker"></a>

## SageMaker

上游示例: [`examples/sagemaker`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/sagemaker)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="usage"></a>

## 量化与用量

上游示例: [`examples/usage`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/usage)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

<a id="watermark"></a>

## 水印

上游示例: [`examples/watermark`](https://github.com/sgl-project/sglang/tree/160adb6db98d1820256d8df8964f040704f0d21b/examples/watermark)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| NVIDIA / CUDA | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | sglang v0.5.23 的运行时依赖（首个缺失为 orjson）未安装，引擎还需要本地 checkpoint 才能启动；本环境无法提供 |

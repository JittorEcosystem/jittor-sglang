# 安装与使用

1. 按 Jittor 的方式安装 `2.0.2`（`f0e8625527aa39b62280ba936ada1c791ac2158d`）并启用 `jittor.compat`（`JITTOR_TORCH_SHIM=1`）；
2. 在 `https://github.com/sgl-project/sglang` 按固定提交 `160adb6db98d1820256d8df8964f040704f0d21b` 取上游 checkout；
3. 先用 `python examples/minimal.py` 确认接入；再在上游 checkout 内按示例自身文档
   运行官方示例（任务与入口见[功能与芯片支持](support.md)）；
4. 跑一次[上游测试](upstream-guide.md)并把环境、卡数与结果补到[验证记录](validation.md)。

原因：vLLM 之外的另一条推理服务线；paged attention 与 KV cache 会压力测试 compat 的调度与内存路径。

本 checkout 尚未做过设备验证，命令以上游文档为准。

## 可选的 QKV 投影精度设置

在每个 Jittor 推理进程中，模型加载后、首次推理或图捕获前，对实际持有权重的 SGLang 模型调用一次。默认关闭。

```python
from jittor_sglang import enable_qkv_fp32

installed = enable_qkv_fp32(model)
```

返回值是本次安装的投影层数。对同一模型再次调用返回 0。重新加载模型实例时，省略调用即可恢复默认设置。

该选项仅对未量化、带偏置且直接加偏置的 `QKVParallelLinear` 生效。对于同一 CUDA 设备上的 BF16 权重、偏置和多行二维输入，投影使用 FP32 输入和参数计算，再把输出转回 BF16。单行输入沿用原路径。批量解码也可能包含多行。该选项不缓存转换后的权重，可能增加显存占用与延迟。若要禁用 TF32，可在启动进程前设置 `NVIDIA_TF32_OVERRIDE=0`。

## 可选的短上下文注意力实现

在启用了 Jittor 兼容层的 CUDA 推理进程里，选用 SGLang 的 `torch_native` 注意力后端，并安装 CUDA 可选依赖。在首次推理或图捕获前调用以下函数。

```python
from jittor_sglang import enable_bf16_sdpa

installed = enable_bf16_sdpa()
```

该选项默认关闭。启用后只替换当前进程中 SGLang 的上述后端调用，作用于进程内所有使用该后端的模型。首次安装成功时返回 True。若需关闭，重新启动进程并省略本调用。可独立于 QKV 选项使用。

此实现面向计算能力 8.0 及以上的 NVIDIA GPU，处理批大小为 1、头维度为 128、键序列长度不超过 256 的 BF16 输入。支持等长因果注意力和单行非因果解码。显式掩码、非零 dropout、需要梯度或其他未覆盖的情况沿用原实现。归一化分母与累加使用 FP32，乘 V 前的权重使用 BF16，因此输出可能与原实现有差异。

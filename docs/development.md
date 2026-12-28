# 开发与维护

- 本仓不修改上游，也不复制上游示例：示例以路径 + 入口的形式登记，运行在上游 checkout 里。
- 改 pin 时同时改 `compatibility.json`、`jittor_sglang/pins.py` 与 `upstream/lock.json`，
  否则主机契约失败。
- 新增任务 = 在 `upstream/lock.json` 的 `examples` 里登记上游路径，在
  `support/tasks.json` 写标题，并在 `support/scope.json` 加同 id 的 case。
- 有真实运行后，更新对应 case 的设备状态，并在 `support/results.json` 记录证据。
- 发布前跑 `tools/run_host_tests.py` 与 `tools/check_package.py`。

## CUDA 算子适配

在启用了 Jittor Torch 兼容层的 CUDA 环境中，安装 `cuda` extra 以使用真实 Triton。
在导入 SGLang 之前启用算子适配。

```python
from jittor_sglang import enable_sgl_kernel_compat

enable_sgl_kernel_compat()
from sgl_kernel import int8_scaled_mm
```

该入口公开 `int8_scaled_mm`、MoE 归约、RMSNorm 和门控激活算子，已有的
`sgl_kernel` 安装会保留。
INT8 矩阵乘法以 INT32 累加，使用逐行和逐列的 FP32 缩放，支持可选偏置和 FP16、BF16
输出。MoE 归约将每个 token 的 expert 输出累加到调用者提供的张量。RMSNorm 使用
Jittor 张量运算，`enable_pdl` 参数只用于兼容调用签名。

SGLang 会预先导入 GGUF 算子包装。实际调用这些包装时，环境需要在
`torch.ops.sgl_kernel` 注册对应的 GGUF 后端实现。

KV 缓存适配提供直传、嵌入行范围拷贝和 CUDA page-first 写回。CUDA page-first
写回需要目标位于 CUDA 或映射到该设备的主机内存。其余 KV 传输入口调用登记在
`torch.ops.sgl_kernel` 的对应后端实现。

## Inkling 文本渲染与解析

Linux 上的 `tml-renderers==0.4.1` 需要真实的 CPU LibTorch 稳定 ABI。
在启用 Jittor 前端后、导入 Inkling 渲染器前，可以显式加载
PyTorch 2.14.1 CPU 发行包中的 `torch/lib/libtorch_cpu.so`。
将该文件与发行包内配套的动态库放在同一目录。

```python
import os

from jittor_sglang import enable_inkling_libtorch

enable_inkling_libtorch(os.environ["INKLING_LIBTORCH_CPU"])
```

`INKLING_LIBTORCH_CPU` 指向实际的 `libtorch_cpu.so` 文件。
SGLang 的 Python 张量仍由 Jittor 提供。此入口用于渲染与解析，
Rust 缓存树使用的 PyTorch 张量交互需要独立的适配。

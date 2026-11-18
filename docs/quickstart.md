# 安装与使用

1. 按 Jittor 的方式安装 `2.0.2`（`8fc18f076ab0066c0e9bf980a43b5c397eb1d413`）并启用 `jittor.compat`（`JITTOR_TORCH_SHIM=1`）；
2. 在 `https://github.com/sgl-project/sglang` 按固定提交 `160adb6db98d1820256d8df8964f040704f0d21b` 取上游 checkout；
3. 先用 `python examples/minimal.py` 确认接入；再在上游 checkout 内按示例自身文档
   运行官方示例（任务与入口见[功能与芯片支持](support.md)）；
4. 跑一次[上游测试](upstream-guide.md)并把环境、卡数与结果补到[验证记录](validation.md)。

原因：vLLM 之外的另一条推理服务线；paged attention 与 KV cache 会压力测试 compat 的调度与内存路径。

本 checkout 尚未做过设备验证，命令以上游文档为准。

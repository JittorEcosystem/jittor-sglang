"""本仓最小接入示例：用官方 Engine API 起一次生成。

任务与验收范围见 support/tasks.json；本文件只是接入冒烟，未在设备上验证。
MODEL_DIR 指向本地 checkpoint，不下载权重。
"""
import os
from sglang import Engine

engine = Engine(model_path=os.environ["MODEL_DIR"], tp_size=1)
try:
    print(engine.generate("Hello", max_new_tokens=8))
finally:
    engine.shutdown()

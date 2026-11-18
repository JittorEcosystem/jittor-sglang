"""Start the official SGLang engine on a local checkpoint and send one request.

Set MODEL_DIR to a local checkpoint directory; nothing is downloaded. This is the
in-process Engine API, not the HTTP server launcher.
"""
import os
from sglang import Engine

engine = Engine(model_path=os.environ["MODEL_DIR"], tp_size=1)
try:
    print(engine.generate("Hello", max_new_tokens=8))
finally:
    engine.shutdown()

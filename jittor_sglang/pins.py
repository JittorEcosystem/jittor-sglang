"""What this integration is pinned against."""

import json
import pathlib

PACKAGE = "jittor-sglang"
MODULE = "jittor_sglang"
VERSION = "2.0.0.dev1"

FRAMEWORK_REPOSITORY = "https://github.com/Jittor/jittor"
FRAMEWORK_COMMIT = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
FRAMEWORK_VERSION = "2.0.2"
REQUIRED_FRAMEWORK_CAPABILITY = "backend_compute_stream_acquire"

UPSTREAM_PACKAGE = "sglang"
UPSTREAM_REPOSITORY = "https://github.com/sgl-project/sglang"
UPSTREAM_VERSION = "v0.5.23"
UPSTREAM_COMMIT = "160adb6db98d1820256d8df8964f040704f0d21b"


def compatibility():
    path = pathlib.Path(__file__).resolve().parents[1] / "compatibility.json"
    return json.loads(path.read_text(encoding="utf-8"))


def describe_versions():
    return {
        "framework": FRAMEWORK_VERSION,
        "framework_commit": FRAMEWORK_COMMIT,
        "upstream": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
    }

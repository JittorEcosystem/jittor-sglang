import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jittor_sglang import enable_inkling_libtorch


class TestInklingLibTorch(unittest.TestCase):
    def test_unsupported_platform_does_not_load_any_library(self):
        with patch.object(sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux only"):
                enable_inkling_libtorch("/unused/libtorch_cpu.so")

    def test_only_a_libtorch_cpu_file_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "unrelated.so").touch()
            with patch.object(sys, "platform", "linux"):
                with self.assertRaises(FileNotFoundError):
                    enable_inkling_libtorch(path / "libtorch_cpu.so")
                with self.assertRaisesRegex(ValueError, "Expected.*libtorch_cpu.so"):
                    enable_inkling_libtorch(path / "unrelated.so")

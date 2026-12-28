"""Opt-in CPU dependencies for the Inkling renderer on Linux."""

import ctypes
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES, ModuleSpec
from importlib.util import module_from_spec
import os
from pathlib import Path
import sys
from threading import Lock


_load_lock = Lock()
_audio_lock = Lock()
_libtorch = None
_audio_package = None


def enable_inkling_libtorch(library):
    """Load the renderer's real `libtorch_cpu.so` before importing it."""
    if sys.platform != "linux":
        raise RuntimeError("The Inkling LibTorch loader supports Linux only")
    path = Path(library).expanduser().resolve(strict=True)
    if path.name != "libtorch_cpu.so" or not path.is_file():
        raise ValueError(f"Expected an existing libtorch_cpu.so, got {path}")

    global _libtorch
    with _load_lock:
        if _libtorch is not None:
            if Path(_libtorch._name) != path:
                raise RuntimeError("A different Inkling LibTorch library is already active")
            return
        try:
            resident = ctypes.CDLL("libtorch_cpu.so", mode=os.RTLD_NOLOAD)
        except OSError:
            resident = None
        if resident is not None:
            try:
                requested = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
            except OSError as exc:
                raise RuntimeError("A different libtorch_cpu.so is already loaded") from exc
            if resident._handle != requested._handle:
                raise RuntimeError("A different libtorch_cpu.so is already loaded")
        _libtorch = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def enable_inkling_audio_functional(package_directory):
    """Expose official TorchAudio functional code in a fresh process.

    Pass the `torchaudio` directory from a Python-only installation of the
    released dependency and call this before importing Inkling. This enables
    `torchaudio.functional` without the full TorchAudio package initializer.
    The Inkling CPU path uses it for resampling Jittor tensors.
    """
    path = Path(package_directory).expanduser().resolve(strict=True)
    if path.name != "torchaudio" or not (path / "functional" / "__init__.py").is_file():
        raise ValueError(f"Expected an extracted TorchAudio package directory, got {path}")
    if any((path / "lib" / f"_torchaudio{suffix}").exists() for suffix in EXTENSION_SUFFIXES):
        raise ValueError("Expected a Python-only TorchAudio package directory")

    global _audio_package
    name = "torchaudio"
    with _audio_lock:
        previous = sys.modules.get(name)
        if previous is not None:
            if previous is _audio_package and previous.__path__ == [str(path)]:
                return previous.functional
            raise RuntimeError("TorchAudio is already initialized in this process")

        previous_modules = set(sys.modules)
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        package = module_from_spec(spec)
        sys.modules[name] = package
        try:
            functional = import_module("torchaudio.functional")
        except BaseException:
            for module in set(sys.modules) - previous_modules:
                if module == name or module.startswith(name + "."):
                    sys.modules.pop(module, None)
            raise
        _audio_package = package
        return functional

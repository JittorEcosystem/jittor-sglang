# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Unit tests first, then the common core tasks. A state is the declared support boundary; it becomes verified only after a real run bound to the current pin.

| Task | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [Unit tests](testing.md) | Verified | Unverified | Unverified | Unverified |
| [LoRA inference](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/lora.py) | Unverified | Unverified | Not applicable | Unverified |
| [Multimodal embeddings](https://github.com/sgl-project/sglang/blob/160adb6db98d1820256d8df8964f040704f0d21b/examples/runtime/multimodal_embedding.py) | Unverified | Unverified | Not applicable | Unverified |

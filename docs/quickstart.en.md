# Quickstart

1. Install Jittor `2.0.2` (`0a23c2410cf3571e15200466b4caf4019f90d8cf`) and enable `jittor.compat` (`JITTOR_TORCH_SHIM=1`);
2. Install upstream `sglang` at `https://github.com/sgl-project/sglang` @ `160adb6db98d1820256d8df8964f040704f0d21b`;
3. Keep using the official API; start from the minimal examples under `examples/`;
4. Run the [upstream tests](upstream-guide.en.md) once and record the environment,
   device count and result on the [validation page](validation.en.md).

Why this repository exists: A second serving runtime beside vLLM; paged attention and the KV cache stress the compat layer's scheduling and memory paths.

This checkout has not been validated on a device; commands follow the upstream
documentation.

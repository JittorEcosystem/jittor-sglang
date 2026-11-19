# Quickstart

1. Install Jittor `2.0.2` (`f0e8625527aa39b62280ba936ada1c791ac2158d`) and enable `jittor.compat` (`JITTOR_TORCH_SHIM=1`);
2. Check out upstream `https://github.com/sgl-project/sglang` at the pinned commit `160adb6db98d1820256d8df8964f040704f0d21b`;
3. Confirm the integration with `python examples/minimal.py`, then run the official
   examples inside that checkout as their own documentation says (task list and entry
   points on the [support page](support.en.md));
4. Run the [upstream tests](upstream-guide.en.md) once and record the environment,
   device count and result on the [validation page](validation.en.md).

Why this repository exists: A second serving runtime beside vLLM; paged attention and the KV cache stress the compat layer's scheduling and memory paths.

This checkout has not been validated on a device; commands follow the upstream
documentation.

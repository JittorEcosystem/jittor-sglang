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

## Optional QKV projection precision

In each Jittor inference worker, call this on the SGLang model that owns the weights after loading and before the first forward pass or graph capture. The option is disabled by default.

```python
from jittor_sglang import enable_qkv_fp32

installed = enable_qkv_fp32(model)
```

The return value counts newly adapted projections. A second call on the same model returns zero. To restore the default behavior, load a new model instance and omit the call.

This option applies only to unquantized `QKVParallelLinear` layers with a bias added inside the projection. For a 2D input with multiple rows and BF16 input, weight and bias on the same CUDA device, it computes the projection with FP32 operands and returns BF16. Single rows keep the original path. Batched decoding may use multiple rows. The adapter reads the current weights on each call, which may increase memory use and latency. To disable TF32, set `NVIDIA_TF32_OVERRIDE=0` before starting the worker.

## Optional short-context attention

Install the CUDA extras, enable the Jittor compatibility layer and select SGLang's torch_native attention backend. In each CUDA inference worker, call the following before the first inference or graph capture.

```python
from jittor_sglang import enable_bf16_sdpa

installed = enable_bf16_sdpa()
```

This option is off by default. It changes only the SGLang torch_native backend within the worker and applies to all models using that backend in the process. The first successful installation returns True. Restart the worker without this call to turn it off. You can use it independently of the QKV option.

The kernel targets NVIDIA GPUs with compute capability 8.0 or later. It handles BF16 inputs with batch size 1, head dimension 128 and up to 256 keys. It supports equal-length causal attention and single-row noncausal decoding. The original implementation handles explicit masks, nonzero dropout, tensors requiring gradients and other unsupported cases. The denominator and accumulator use FP32. Weights are rounded to BF16 before multiplication by V, so outputs may differ from the original implementation.

"""Single submission of the pinned conv, recurrent and gate kernels."""
import threading
from ._prefill_gdn import _policy

_last = threading.local()


def _packet(recipe, driver, *, external_output=False):
    # Only static ABI scalars are included in the source. CUfunctions are
    # process-local operands, never part of Jittor's persistent source cache.
    lines = ['static auto launch = reinterpret_cast<decltype(&cuLaunchKernel)>(dlsym(dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL), "cuLaunchKernel"));',
             'CHECK(launch != nullptr);']
    data = {}
    for i, (plan, info, grid, slots, _) in enumerate(recipe.recipes):
        func = driver.get_function(info['cubin'], info['name'])
        driver.ensure_dynamic_shared(func, info['shared'])
        address = getattr(func, 'value', func)
        if not isinstance(address, int) or not 0 < address < 2**53:
            return None
        data[f'kernel{i}'] = address
        params = ['&ptr' + str(j) for j in slots]
        for j, v in enumerate(plan.packed):
            bits = int.from_bytes(bytes(v), 'little')
            lines.append(f'uint64_t scalar{i}_{j} = {bits}ULL;')
            params.append(f'&scalar{i}_{j}')
        params.extend(['&null_slot'] * sum(plan.scratch_slots))
        if len(params) != info['n_ptx_params']:
            return None
        lines.append('void *params%d[] = {%s};' % (i, ','.join(params)))
        lines.append('CHECK(launch(reinterpret_cast<CUfunction>(uintptr_t(data["kernel%d"])), '
                     '%d,%d,%d, %d,1,1, %d, CU_STREAM_PER_THREAD, params%d, nullptr) == CUDA_SUCCESS);'
                     % (i, *grid, 32 * info['num_warps'], info['shared'], i))
    pointers = ['uint64_t null_slot = 0;']
    for j in range(16):
        src = f'in{j}_p'
        if not external_output and j >= 13:
            src = 'out0_p' if j == 13 else f'in{j-1}_p'
        pointers.append(f'void *ptr{j} = {src};')
    return '\n'.join(pointers + lines), data


def submit(recipe, backend, device, tensors):
    import jittor as jt
    import torch
    if (len(recipe.recipes) != 3 or len(tensors) != 16 or recipe.layout is None
            or not _policy(backend, jt, torch, device)
            or not recipe.bind(jt, tensors, device)):
        return None
    driver = backend._Driver.get(device)
    pair = getattr(_last, 'pair', None)
    if not pair or pair[0] is not recipe or pair[1] is not driver:
        driver.ensure_ctx()
        abi = _packet(recipe, driver)
        if abi is None:
            return None
        pair = _last.pair = (recipe, driver, abi)
    src, data = pair[2]
    from jittor._runtime.graph_replay import graph_replay_barrier
    graph_replay_barrier("GDN kernel packet updates the scheduler state")
    operands = list(tensors[:13] + tensors[14:])
    # Materialise the state change on this stream before returning. No retry
    # can occur once the first CUDA kernel has been launched.
    y = jt.code(tuple(tensors[13].shape), tensors[13].dtype, operands,
                cuda_header='#include <cuda.h>\n#include <dlfcn.h>\n',
                cuda_src=src, data=data)
    jt.sync([y], False, False)
    return y

"""Attention kernel compatibility entry points for the pinned SGLang."""


def merge_state_v2(prefix_output, prefix_lse, suffix_output, suffix_lse,
                   output=None, output_lse=None):
    """Use SGLang's own Triton implementation of attention-state merging."""
    from sglang.kernels.ops.attention.merge_state import merge_state_triton

    return merge_state_triton(
        prefix_output, prefix_lse, suffix_output, suffix_lse, output, output_lse,
    )

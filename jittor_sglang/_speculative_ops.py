"""Lazy bindings for optional CPU speculative decoding operators."""


def _call_cpu_op(name, *args):
    import torch

    try:
        operation = getattr(torch.ops.sgl_kernel, name).default
    except AttributeError as exc:
        raise NotImplementedError(f"CPU speculative decoding requires the registered {name} operator") from exc
    return operation(*args)


def assign_draft_cache_locs_contiguous_cpu(req_pool_indices, req_to_token, seq_lens,
                                          out_cache_loc, pool_len, topk, num_steps):
    return _call_cpu_op("assign_draft_cache_locs_contiguous_cpu", req_pool_indices, req_to_token,
                        seq_lens, out_cache_loc, pool_len, topk, num_steps)


def assign_extend_cache_locs_cpu(req_pool_indices, req_to_token, start_offset, end_offset,
                                 out_cache_loc, pool_len):
    return _call_cpu_op("assign_extend_cache_locs_cpu", req_pool_indices, req_to_token,
                        start_offset, end_offset, out_cache_loc, pool_len)


def build_tree_kernel_efficient_cpu(parent_list, selected_index, verified_seq_len, tree_mask,
                                    positions, retrive_index, retrive_next_token, retrive_next_sibling,
                                    topk, depth, draft_token_num, tree_mask_mode):
    return _call_cpu_op("build_tree_kernel_efficient_cpu", parent_list, selected_index,
                        verified_seq_len, tree_mask, positions, retrive_index, retrive_next_token,
                        retrive_next_sibling, topk, depth, draft_token_num, tree_mask_mode)


def fill_accept_out_cache_loc_cpu(accept_index, out_cache_loc, accept_out_cache_loc):
    return _call_cpu_op("fill_accept_out_cache_loc_cpu", accept_index, out_cache_loc,
                        accept_out_cache_loc)


def fill_bonus_tokens_cpu(accept_tokens, accept_lens, bonus_tokens, accept_stride):
    return _call_cpu_op("fill_bonus_tokens_cpu", accept_tokens, accept_lens, bonus_tokens,
                        accept_stride)


def verify_tree_greedy_cpu(predicts, accept_index, accept_token_num, candidates, retrive_index,
                           retrive_next_token, retrive_next_sibling, target_predict):
    return _call_cpu_op("verify_tree_greedy_cpu", predicts, accept_index, accept_token_num,
                        candidates, retrive_index, retrive_next_token, retrive_next_sibling,
                        target_predict)

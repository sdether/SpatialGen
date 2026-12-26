"""Attention kernel that uses xFormers on CUDA and PyTorch SDPA everywhere else (e.g. Apple MPS)."""

import torch
import torch.nn.functional as F

# Upper bound on attention-matrix elements (batch * query_tokens * key_tokens) per SDPA call.
# Multi-view attention spans all views, so passing the whole batch at once can need tens of GB.
MAX_ATTENTION_ELEMENTS = 2**28


def memory_efficient_attention(query, key, value, attn_bias=None, op=None, scale=None):
    """Drop-in for `xformers.ops.memory_efficient_attention` on (batch*heads, tokens, dim) inputs."""
    if query.is_cuda:
        import xformers.ops

        return xformers.ops.memory_efficient_attention(query, key, value, attn_bias=attn_bias, op=op, scale=scale)

    chunk = max(1, MAX_ATTENTION_ELEMENTS // (query.shape[1] * key.shape[1]))
    output = torch.empty_like(query)
    for start in range(0, query.shape[0], chunk):
        part = slice(start, start + chunk)
        mask = None if attn_bias is None else attn_bias[part]
        output[part] = F.scaled_dot_product_attention(
            query[part], key[part], value[part], attn_mask=mask, scale=scale
        )
    return output

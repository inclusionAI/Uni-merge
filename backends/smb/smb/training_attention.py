"""Memory-bounded recomputed attention for SMB training."""
import copy

import torch

from . import adapter


_TRAIN_SCORE_TILE_BYTES = 128 << 20
RECOMPUTE_ATTN_IMPL = 'smb_recompute_eager'


def training_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Recompute query tiles during backpropagation. Every tile attends to every key."""
    from torch.utils.checkpoint import checkpoint
    from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward

    batch, heads, queries, _ = query.shape
    rows = max(1, _TRAIN_SCORE_TILE_BYTES // (4 * batch * heads * key.shape[-2]))
    if not torch.is_grad_enabled() or queries <= rows or dropout or kwargs.get('output_attentions'):
        return adapter.calibration_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

    def tile(q, k, v, mask):
        return eager_attention_forward(module, q, k, v, mask, scaling, dropout, **kwargs)[0]

    pieces = []
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        mask = attention_mask
        if mask is not None and mask.ndim >= 2 and mask.size(-2) != 1:
            mask = mask[..., start:stop, :]
        pieces.append(checkpoint(tile, query[:, :, start:stop], key, value, mask,
                                 use_reentrant=False, preserve_rng_state=False))
    return torch.cat(pieces, dim=1), None


def configure_training_attention(block):
    from transformers.modeling_utils import AttentionInterface
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5VisionAttention
    AttentionInterface.register(RECOMPUTE_ATTN_IMPL, training_attention)
    for submodule in block.modules():
        if isinstance(submodule, (Qwen3_5Attention, Qwen3_5VisionAttention)):
            config = copy.copy(submodule.config)
            config._attn_implementation = RECOMPUTE_ATTN_IMPL
            submodule.config = config

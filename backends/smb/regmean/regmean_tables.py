"""Sufficient statistics and vocabulary-row solves shared by RegMean and RegMean++."""
import torch

TOKEN = 'model.language_model.embed_tokens.weight'
TOKEN_CAUSAL = 'model.embed_tokens.weight'
TOKEN_KEYS = (TOKEN, TOKEN_CAUSAL)
HEAD = 'lm_head.weight'
POSITION = 'model.visual.pos_embed.weight'


def token_ids(batch, config, tail=None):
    ids = batch['input_ids'].flatten()
    mask = batch.get('attention_mask')
    valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.flatten().bool()
    # Multimodal features replace the input embeddings at these positions.
    for name in ('image_token_id', 'video_token_id'):
        marker = getattr(config, name, None)
        if marker is not None:
            valid &= ids != marker
    if tail:
        ids, valid = ids[-tail:], valid[-tail:]
    return ids[valid]


def frequencies(tables, grams):
    result = torch.empty_like(tables[0], dtype=torch.bfloat16, device='cpu')
    for start in range(0, len(result), 1024):
        b = slice(start, start + 1024)
        freq = torch.stack([g[b] for g in grams]).float()
        total = freq.sum(0)
        denom = torch.where(total > 0, total, 1)
        coeff = torch.where(total > 0, freq / denom, 1 / len(tables))
        value = sum(w[b].float() * c[:, None] for w, c in zip(tables, coeff))
        result[b] = value
    if not torch.isfinite(result).all():
        raise ValueError('Non-finite token embedding')
    return result


def head_solve(tables, grams, alpha, device, base=None):
    # Factor once in FP64. A chunk contains only 1024 vocabulary outputs.
    gs = [g.to('cpu', torch.float64) for g in grams]
    gs = [alpha*g + (1-alpha)*g.diagonal().diag() for g in gs]
    system = sum(gs)
    active = system.diagonal() > 0
    if not torch.isfinite(system).all() or torch.any(system[~active] != 0):
        raise ValueError('Invalid head Gram')
    chol = torch.linalg.cholesky(system[active][:, active]) if active.any() else None
    # Apply per-expert mixing maps on the right. FP64 factor/solves operate
    # only on the small coefficient matrices; vocabulary products use FP32.
    maps = []
    if chol is not None:
        for g in gs:
            # G and A are symmetric; (A^-1 G)^T = G A^-1.
            mixing = torch.cholesky_solve(g[active], chol).T.contiguous()
            maps.append(mixing.to(device, torch.float32))
    active_device = active.to(device)
    result = torch.empty_like(tables[0], dtype=torch.bfloat16, device='cpu')
    for start in range(0, len(result), 1024):
        b = slice(start, start + 1024)
        weights = [w[b].to(device, torch.float32) for w in tables]
        out = base[b].to(device, torch.float32).clone() if base is not None else sum(weights)/len(weights)
        if maps:
            out[:, active_device] = sum(w @ mix for w, mix in zip(weights, maps))
        result[b] = out.cpu()
    if not torch.isfinite(result).all():
        raise ValueError('Non-finite head solution')
    return result

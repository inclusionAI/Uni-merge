"""ESM output-displacement statistics for Qwen's three external tables."""
import torch

from regmean.regmean_tables import HEAD, POSITION, TOKEN, token_ids
from backends.smb.regmean.regmean_position_embedding import PositionGramCollector
from . import adapter
from .kernels import Moments, esm_basis, esm_merge


def token_moment(delta, counts):
    # A lookup of token i contributes outer(delta[i], delta[i]).
    nonzero = counts.nonzero().flatten()
    moment = delta.new_zeros(delta.shape[1], delta.shape[1])
    for ids in nonzero.split(1024):
        rows = delta.index_select(0, ids.to(delta.device))
        weights = counts[ids].to(delta.device, delta.dtype)
        moment.addmm_(rows.T, rows * weights[:, None])
    return moment


@torch.no_grad()
def run(model, key, groups, readers, read_input):
    device = next(model.parameters()).device
    base = readers[0].get(key)
    deltas, bases, spectra, counts = [], [], [], []
    for reader, rows in zip(readers[1:], groups):
        delta = reader.get(key).to(device, torch.float32) - base.to(device, torch.float32)
        if key == HEAD:
            # The head takes the final normalized hidden states of the original expert.
            adapter.install_source(model, reader)
            stat = Moments(delta.shape[1], device)
            for row in rows:
                batch = adapter.gpu_inputs(read_input(row), device)
                model.model.rope_deltas = None
                hidden = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state
                mask = batch.get('attention_mask')
                stat.add(hidden if mask is None else hidden[mask.bool()])
            moment, count, mode = stat.sum, stat.count, 'input'
        elif key == TOKEN:
            hist = torch.zeros(delta.shape[0], dtype=torch.long)
            for row in rows:
                ids = token_ids(read_input(row), model.config).cpu()
                hist.scatter_add_(0, ids, torch.ones_like(ids))
            moment, count, mode = token_moment(delta, hist), int(hist.sum()), 'output'
        elif key == POSITION:
            stat = PositionGramCollector(model.model.visual)
            with stat:
                for row in rows:
                    if row.get('images'):
                        adapter.capture(model, 'model.visual.blocks.0', read_input(row))
            # Interpolated lookup: the captured Gram includes cross-tap products.
            moment = delta.T @ (stat.sum_gram.to(device) @ delta)
            count, mode = stat.count, 'output'
        else:
            raise ValueError('Unsupported ESM table: '+key)
        # Lookup maps one-hot/position inputs to hidden outputs, i.e. W = table.T.
        oriented = delta if key == HEAD else delta.T
        basis, ev = esm_basis(oriented, moment, count, mode, len(groups))
        deltas.append(oriented.cpu()); bases.append(basis.cpu()); spectra.append(ev.cpu())
        counts.append(count)
    # Keep cross-expert vocabulary-sized polar factors out of accelerator memory.
    update = esm_merge(deltas, bases, spectra)
    result = update if key == HEAD else update.T.contiguous()
    return {key: result}, {key: {'token_counts': counts, 'retained_ranks': [e.numel() for e in spectra]}}

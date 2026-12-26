"""Sequential RegMean++ / ModuleFit / CADS-Flow operators outside transformer/vision blocks."""
import time
import torch
from . import adapter
from .common import finite
from .kernels import Moments, regmean_merge
from regmean.regmean_tables import HEAD, POSITION, TOKEN_KEYS, frequencies, head_solve, token_ids
from backends.smb.regmean.regmean_position_embedding import PositionGramCollector


@torch.no_grad()
def run(model, block, rows, roles, readers, read_input, settings, cached=None, *,
        method='regmean-plusplus', base_path=None, anchor=None, cache=None, doctor=False):
    from core.checkpoint_audit.checkpoints import reader_touches_key
    started = time.perf_counter()
    key, = block['linear_keys']
    orig_roles = list(roles)
    active_pairs = [(role, r) for role, r in zip(orig_roles, readers[1:]) if reader_touches_key(r, key)]
    if not active_pairs:
        base_val = finite(readers[0].get(key), 'base ' + key).to(device='cpu', dtype=torch.bfloat16).contiguous()
        meta = {
            'rule': 'no_active_experts_copy_base',
            'counts': [0] * len(orig_roles),
            'token_counts': [0] * len(orig_roles),
            'prompt_counts': [0] * len(orig_roles),
            'stats_seconds': 0.0,
            'load_and_solve_seconds': time.perf_counter() - started,
        }
        return {key: base_val}, {key: meta}
    roles = [role for role, _ in active_pairs]
    readers = [readers[0], *(r for _, r in active_pairs)]
    if len(roles) == 1 and method in ('modulefit', 'regmean-plusplus', 'cads-flow', 'cads-flow-irls', 'calibflow'):
        donor_val = finite(readers[1].get(key), 'donor ' + key).to(device='cpu', dtype=torch.bfloat16).contiguous()
        donor_role = roles[0]
        prompt_counts = [sum(r['role'] == role for r in rows) if role == donor_role else 0 for role in orig_roles]
        meta = {
            'rule': 'single_active_expert_copy',
            'donor_role': donor_role,
            'counts': [0] * len(orig_roles),
            'token_counts': [0] * len(orig_roles),
            'prompt_counts': prompt_counts,
            'stats_seconds': 0.0,
            'load_and_solve_seconds': time.perf_counter() - started,
        }
        return {key: donor_val}, {key: meta}

    device = adapter.compute_device(model)
    size = readers[0].specs[key]['shape'][1 if key == HEAD else 0]
    lm_mod, lm_prefix = adapter._language_model_and_prefix(model)
    final_norm_attr = 'hyper_connection_mixer' if hasattr(lm_mod, 'hyper_connection_mixer') else 'norm'
    final_norm_path = f'{lm_prefix}.{final_norm_attr}'
    final_norm = getattr(lm_mod, final_norm_attr, None)
    catbal_head = (method == 'modulefit' and key == HEAD)
    if catbal_head:
        from . import modulefit as mf
        spec_ids = mf.special_token_ids(base_path or readers[0].root, model.config)
        image_id = getattr(model.config, 'image_token_id', None)
    grams, counts, prompts = [], [], []
    for role, reader in zip(roles, readers[1:]):
        group = [r for r in rows if r['role'] == role]
        hit = cache.load(group) if cache else None
        if hit is not None:
            grams.append(hit[key]['gram'])
            counts.append(hit[key]['tokens'])
            prompts.append(hit[key]['prompts'])
            continue
        if doctor:
            group = group[:1]
        if key in TOKEN_KEYS:
            hist = torch.zeros(size, dtype=torch.int64)
        elif key == POSITION:
            if anchor is not None:
                adapter.install_source(model, anchor)
            pos = PositionGramCollector(model.model.visual)
        elif catbal_head:
            if cached is None:
                adapter.install_source(model, anchor if anchor is not None else reader)
            g_sum = torch.zeros((size, size), dtype=torch.float64, device=device)
        else:
            if cached is None:
                adapter.install_source(model, anchor if anchor is not None else reader)
            moments = Moments(size, device)
        for row in group:
            batch = read_input(row) if (key != HEAD or cached is None or catbal_head) else None
            tail = settings.get('gram_tail_tokens') if not row.get('images') else None
            if key in TOKEN_KEYS:
                ids = token_ids(batch, model.config, tail).cpu()
                hist.scatter_add_(0, ids, torch.ones_like(ids))
            elif key == POSITION:
                if row.get('images'):
                    with pos:
                        adapter.capture(model, 'model.visual.blocks.0', batch)
            elif catbal_head:
                if cached is None:
                    with adapter.prefix_offload_hooks(model):
                        if hasattr(model.model, 'rope_deltas'):
                            model.model.rope_deltas = None
                        hidden = model.model(**adapter.gpu_inputs(batch, device), use_cache=False,
                                             return_dict=True).last_hidden_state
                else:
                    with adapter.active_block(model, final_norm_path):
                        hidden = final_norm(cached[row['id']]['h'].to(device))
                ids = batch['input_ids'][0]
                if tail and int(ids.numel()) > tail:
                    hidden = hidden[:, -tail:]
                    ids = ids[-tail:]
                w_tok, _ = mf.group_weights(ids, image_id, spec_ids)
                mf.accumulate_catbal_gram(g_sum, hidden, w_tok)
            else:
                if cached is None:
                    with adapter.prefix_offload_hooks(model):
                        if hasattr(model.model, 'rope_deltas'):
                            model.model.rope_deltas = None
                        hidden = model.model(**adapter.gpu_inputs(batch, device), use_cache=False,
                                             return_dict=True).last_hidden_state
                else:
                    with adapter.active_block(model, final_norm_path):
                        hidden = final_norm(cached[row['id']]['h'].to(device))
                moments.add(hidden[:, -tail:] if tail else hidden)
        if key in TOKEN_KEYS:
            count = int(hist.sum())
            gram = hist.float() / max(1, count)
        elif key == POSITION:
            count = pos.count
            if any(r.get('images') for r in group) and not count:
                raise RuntimeError(f'no visual position statistics for {role}: {key}')
            gram = pos.sum_gram / max(1, count)
        elif catbal_head:
            count = len(group)
            gram = (0.5 * (g_sum + g_sum.T) / max(1, count)).cpu()
        else:
            count = moments.count
            gram = moments.mean().cpu()
        if cache and not doctor:
            cache.store(group, {key: dict(gram=gram, tokens=count, prompts=len(group))})
        grams.append(gram)
        counts.append(count)
        prompts.append(len(group))
    stats_ready = time.perf_counter()
    order = sorted(range(len(roles)), key=roles.__getitem__)
    weights = [readers[i + 1].get(key) for i in order]
    grams = [grams[i] for i in order]
    alpha = settings['regmean_alpha']
    if len(weights) == 1:
        value = weights[0]
    elif key in TOKEN_KEYS:
        value = frequencies(weights, grams)
    elif key == HEAD:
        base_head = readers[0].get(key) if catbal_head else None
        value = head_solve(weights, grams, alpha, device, base=base_head)
    else:
        value = regmean_merge([w.T.to(device) for w in weights],
                              [g.to(device) for g in grams], alpha).T
    active_counts = dict(zip(roles, counts))
    aligned_counts = [active_counts.get(role, 0) for role in orig_roles]
    active_role_set = set(roles)
    aligned_prompts = [sum(r['role'] == role for r in rows) if role in active_role_set else 0 for role in orig_roles]
    meta = {
        'counts': aligned_counts,
        'token_counts': aligned_counts,
        'prompt_counts': aligned_prompts,
        'active_roles': roles,
        'stats_seconds': stats_ready - started,
        'load_and_solve_seconds': time.perf_counter() - stats_ready,
    }
    if catbal_head:
        meta['gram_mode'] = 'catbal_prompt_class_equal'
    return {key: value.to(device='cpu', dtype=torch.bfloat16).contiguous()}, {key: meta}

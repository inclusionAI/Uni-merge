from __future__ import annotations
from collections import Counter, defaultdict
import gc
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import torch
from core.checkpoint_audit.checkpoints import BYTES, Checkpoint, load_inputs, reader_touches_key, validate_pair
from core.checkpoint_audit.util import validate_output
from . import adapter, cads_flow as cf, gram_cache
from .cads_settings import GENERAL_ROLE
from .common import METHODS, clean, digest, event, finite, identity, lock, model_path, read, save, sha, tensors, write
from .data import check_images, encode, role_seed, sample_source
from .kernels import Moments, esm_basis, esm_merge, regmean_merge
from .numerics import POLICY

VISUAL = ('vision', 'merger')
VISUAL_POLICIES = ('exclude_text_only', 'include_all', 'freeze_base', 'weight_only', 'freeze_vision')
_VISUAL_POLICY_CANON = {
    'exclude_text_only': 'exclude_text_only',
    'include_all': 'include_all',
    'weight_only': 'include_all',
    'freeze_base': 'freeze_base',
    'freeze_vision': 'freeze_base',
}
VISUAL_POLICY_METHODS = ('regmean-plusplus', 'modulefit', *cf.METHODS)


def resolve_visual_policy(cfg, method=None) -> str:
    raw = cfg.get('visual_policy')
    if raw is None:
        raw = (cfg.get('settings', {}).get('cads_flow') or {}).get('visual_policy')
    if raw is None:
        pol = cfg.get('parameter_scope_policy') or {}
        raw = pol.get('visual_policy') or pol.get('cads_visual_policy')
    if raw is None:
        raw = 'exclude_text_only' if method in cf.METHODS else 'include_all'
    if raw not in _VISUAL_POLICY_CANON:
        raise ValueError(f'invalid visual_policy: {raw}')
    return _VISUAL_POLICY_CANON[raw]


def visual_roles(cfg, rows, method=None):
    roles = [e['role'] for e in cfg['experts']]
    policy = resolve_visual_policy(cfg, method)
    if policy == 'freeze_base':
        return []
    if policy == 'include_all':
        return roles
    calibrated = {r['role'] for r in rows if r.get('images')}
    return [role for role in roles if role in calibrated]


def apply_visual_policy(cfg, rows, blocks, scope, method=None):
    """Freeze the effective inventory before hashing it, including tables and biases."""
    active = visual_roles(cfg, rows, method)
    for row in scope:
        if row['family'] in VISUAL and (not active or row['action'] == 'copy_base'):
            row.update(action='copy_base', scaling_group=None, dtype=row['source_dtype'])
    return blocks if active else [b for b in blocks if b['family'] not in VISUAL]


def block_sources(state, block, readers):
    """Filter weights and calibration roles together, in the same order."""
    cfg = state['config']
    roles = [e['role'] for e in cfg['experts']]
    if state['method'] in VISUAL_POLICY_METHODS and block['family'] in VISUAL:
        active = visual_roles(cfg, state['samples'], state['method'])
        return active, [readers[0], *(r for role, r in zip(roles, readers[1:]) if role in active)]
    return roles, readers


def visual_fallback_readers(state, readers):
    """Readers participating in 1D/non-operator visual fallbacks (norms, biases, patch_embed)."""
    cfg = state['config']
    if state['method'] in VISUAL_POLICY_METHODS:
        roles = [e['role'] for e in cfg['experts']]
        active = visual_roles(cfg, state['samples'], state['method'])
        if active and len(active) < len(roles):
            return [readers[0], *(r for role, r in zip(roles, readers[1:]) if role in active)]
    return None


def single_donor_block(block, b_roles, b_readers, b_rows):
    """0-step lossless donor copy when only 1 image-calibrated expert participates in a visual block."""
    donor_role = b_roles[0]
    donor_reader = b_readers[1]
    values = {
        k: finite(donor_reader.get(k), 'donor ' + k).to(device='cpu', dtype=torch.bfloat16).contiguous()
        for k in block['linear_keys']
    }
    metrics = {
        k: {
            'rule': 'single_active_expert_copy',
            'donor_role': donor_role,
            'token_counts': [0],
            'prompt_counts': [len(b_rows)],
            'norm': float(torch.linalg.vector_norm(values[k].float())),
        }
        for k in block['linear_keys']
    }
    return values, metrics


def validate_config(cfg):
    if set(cfg)-{'export_name','parameter_scope_policy','parameter_scope_name','visual_policy','sample_seed_mode'}!={
        'schema_version','base_path','experts','compatibility','scope','base_provenance',
        'training_sources','seed','samples_per_domain','sampling_pool_per_domain','settings'}:
        raise ValueError('unknown/missing configuration fields')
    if 'visual_policy' in cfg and cfg['visual_policy'] is not None and cfg['visual_policy'] not in _VISUAL_POLICY_CANON:
        raise ValueError('invalid visual_policy')
    if 'parameter_scope_policy' in cfg:
        from core.parameter_scope import validate
        validate(cfg['parameter_scope_policy'])
    if cfg['schema_version']!=1 or cfg['scope']!='e0_full_vlm_matched' or not cfg['base_provenance']:
        raise ValueError('invalid schema/scope/base declaration')
    if any(e['role'] == GENERAL_ROLE or e.get('id') == GENERAL_ROLE for e in cfg['experts']):
        raise ValueError('reserved expert role: ' + GENERAL_ROLE)
    if cfg.get('sample_seed_mode', 'role_hash') not in ('role_hash', 'position', 'legacy'):
        raise ValueError('invalid sample_seed_mode')
    if len(cfg['experts'])<2 or len(set(tuple(e['role'] for e in cfg['experts'])))!=len(cfg['experts']):
        raise ValueError('at least two distinct expert roles required')
    if set(cfg['training_sources'])!=set(tuple(e['role'] for e in cfg['experts'])):
        raise ValueError('one calibration source per expert required')
    for key in ('seed','samples_per_domain','sampling_pool_per_domain'):
        if type(cfg[key]) is not int or cfg[key]<1:
            raise ValueError('positive integer required: '+key)
    if cfg['samples_per_domain']>cfg['sampling_pool_per_domain']:
        raise ValueError('sample budget exceeds pool')
    s=cfg['settings']
    if set(s)-{'gram_tail_tokens','modulefit','cads_flow'}!={
        'dtype','attention','max_pixels','max_input_tokens','cpu_threads','esm_scale','regmean_alpha',
        'esm_variant','input_mode','unsupported_selected_rule'}:
        raise ValueError('unknown/missing algorithm setting')
    if 'modulefit' in s and s['modulefit'] is not None:
        from . import modulefit as mf
        mf.validate_settings(s['modulefit'])
    if 'cads_flow' in s and s['cads_flow'] is not None:
        cf.validate_settings(s['cads_flow'])
    if 'gram_tail_tokens' in s and (type(s['gram_tail_tokens']) is not int or s['gram_tail_tokens'] < 1):
        raise ValueError('gram_tail_tokens must be a positive integer')
    if (s['dtype'],s['attention'],s['esm_variant'],s['input_mode'],s['unsupported_selected_rule']) != (
        'bfloat16','eager','pinned_cvpr_vit_static','image_question_only','mean_delta'):
        raise ValueError('unsupported algorithm/IO/precision variant')
    for key in ('max_pixels','max_input_tokens','cpu_threads'):
        if type(s[key]) is not int or s[key]<1:
            raise ValueError('invalid budget '+key)
    for key in ('esm_scale','regmean_alpha'):
        if type(s[key]) not in (int,float) or not math.isfinite(s[key]):
            raise ValueError('nonfinite setting')
    if not 0<s['esm_scale']<=2 or not 0<=s['regmean_alpha']<=1:
        raise ValueError('invalid scale/alpha')


def load_anchor(cfg, base):
    path = (cfg['settings'].get('cads_flow') or {}).get('anchor_model')
    if not path:
        return None
    if clean(path) == clean(cfg['base_path']):
        return base
    anchor = Checkpoint(path)
    # WUDI may omit the non-runtime MTP branch and a tied head alias.
    excluded = list(cfg.get('parameter_scope_policy', {}).get('exclude_prefixes', ())) + ['mtp.']
    if base.config.get('text_config', {}).get('tie_word_embeddings', base.config.get('tie_word_embeddings', False)):
        excluded.append('lm_head.')
    validate_pair([base, anchor], {'parameter_scope_policy': {'exclude_prefixes': excluded}})
    return anchor


def source_snapshots(cfg, readers, full=False):
    anchor = load_anchor(cfg, readers[0])
    return snapshots([*readers, anchor] if anchor is not None and anchor is not readers[0] else readers, full)


def snapshots(readers, full=False):
    values=[]
    for i,reader in enumerate(readers):
        state=reader.identity(False)
        if full:
            state['weight_sha256']={}
            for name in sorted(set(reader.weight_map.values())):
                event('hash_source_shard', source=i, file=name)
                state['weight_sha256'][name]=sha(reader.root/name)
        values.append(state)
    return values


def validate_encoded(value, sample_id, settings, *, has_images=True, require_image_grid_thw=True):
    required = {'input_ids', 'attention_mask'}
    image_fields = {'pixel_values', 'image_grid_thw'} if require_image_grid_thw else {'pixel_values'}
    if has_images:
        required |= image_fields
    elif {'pixel_values', 'image_grid_thw'}.intersection(value):
        raise ValueError('unexpected image tensors for text-only input: ' + sample_id)
    if not required.issubset(value):
        raise ValueError('missing encoded input fields: ' + sample_id)
    if value['input_ids'].ndim!=2 or value['input_ids'].shape[0]!=1:
        raise ValueError('batch size must be one')
    if value['attention_mask'].shape != value['input_ids'].shape:
        raise ValueError('attention mask shape mismatch: ' + sample_id)
    if not bool((value['attention_mask']==1).all()):
        raise ValueError('padding is not supported in block replay')
    if value['input_ids'].shape[1]>settings['max_input_tokens']:
        raise ValueError('input cap exceeded')
    if set(value)&{'labels','position_ids','past_key_values','pixel_values_videos'}:
        raise ValueError('unexpected labels/cache/video/position state')
    for name,v in value.items():
        finite(v,'encoded '+name)


def prepare(config_path, method, root, fixture=None):
    """fixture is ONLY a local test seam; CLI never exposes injected samples."""
    if method not in METHODS:
        raise ValueError('unknown baseline')
    cfg=read(config_path); root=clean(root)
    if not isinstance(cfg.get('settings'), dict):
        raise ValueError('missing algorithm settings')
    if root.exists():
        raise FileExistsError('run exists; use resume only for a fully prepared run')
    if method in cf.METHODS:
        cfg['settings']['cads_flow'] = cf.resolve_settings(cfg['settings'], method, base_path=cfg['base_path'])
    elif cfg['settings'].get('cads_flow'):
        raise ValueError('cads_flow settings require a CADS method')
    validate_config(cfg)
    options = cfg['settings'].get('cads_flow') or {}
    anchor = options.get('anchor_model')
    general = options.get('general_data')
    general_samples = options['general_samples'] if general else 0
    if options.get('gram_cache_dir') and cfg.get('export_name'):
        cache = clean(options['gram_cache_dir'])
        if cache.is_relative_to(root.parent) or root.parent.is_relative_to(cache):
            raise ValueError('run overlaps Gram cache')
    validate_output(root,[cfg['base_path'],*[e['path'] for e in cfg['experts']],*cfg['training_sources'].values(),
                          *[path for path in (anchor, general, options.get('gram_cache_dir')) if path]])
    readers=load_inputs(cfg)
    model_type = readers[0].config.get('model_type', 'qwen3_5')
    adapter.environment('cpu',cfg['seed'],cfg['settings']['cpu_threads'],model_type=model_type)
    from core.parameter_scope import activate, policy
    scope_policy = cfg.get('parameter_scope_policy') or policy(method)
    cfg['parameter_scope_policy'] = scope_policy
    solve_tables = bool(scope_policy.get('solve_external_tables', False))
    expert_mean_set = set(scope_policy.get('expert_mean_keys', ()))
    # Scope selection uses the shared environment-backed selector during inventory.
    # Freeze the effective policy in the run without leaking it into later prepares.
    previous_scope = os.environ.get('MERGE_PARAMETER_SCOPE_JSON')
    try:
        activate(scope_policy)
        blocks,scope=adapter.build_inventory(cfg['base_path'],readers[0].specs,solve_tables)
    finally:
        if previous_scope is None:
            os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)
        else:
            os.environ['MERGE_PARAMETER_SCOPE_JSON'] = previous_scope
    if method=='esm' and expert_mean_set:
        blocks = [b for b in blocks if not (b.get('table') and set(b['linear_keys']) <= expert_mean_set)]
        for row in scope:
            if row['key'] in expert_mean_set and row['action'] != 'copy_base':
                row.update(action='expert_mean', scaling_group=None)
        blocks.sort(key=lambda block: bool(block.get('table')))
        for i,block in enumerate(blocks):
            block['id']=f'{i:03d}'
    sources=source_snapshots(cfg,readers,True)
    rows=[]; data_sources={}; values={}
    if fixture is None:
        if model_type in adapter.QWEN_TEXT_MOE_MODEL_TYPES:
            from transformers import AutoTokenizer
            processor = AutoTokenizer.from_pretrained(cfg['base_path'], local_files_only=True, trust_remote_code=False)
        else:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(
                cfg['base_path'],
                local_files_only=True,
                trust_remote_code=(model_type in adapter.QWEN4_MOE_MODEL_TYPES),
            )
        for i,role in enumerate(tuple(e['role'] for e in cfg['experts'])):
            pool,info=sample_source(
                cfg['training_sources'][role], role, cfg['sampling_pool_per_domain'],
                role_seed(cfg['seed'], role, i, cfg.get('sample_seed_mode', 'role_hash')),
                require_unique_images=(method == 'esm'),
                legacy=cfg.get('sample_seed_mode') == 'legacy',
            )
            if method == 'esm' and any(not r['images'] for r in pool[:cfg['samples_per_domain']]):
                raise ValueError('ESM requires image calibration for this adapter: ' + role)
            rows+=pool[:cfg['samples_per_domain']]; data_sources[role]=info
        if general:
            seed = role_seed(cfg['seed'], GENERAL_ROLE, len(cfg['experts']), cfg.get('sample_seed_mode', 'role_hash'))
            samples, data_sources[GENERAL_ROLE] = sample_source(
                general, GENERAL_ROLE, general_samples, seed, legacy=cfg.get('sample_seed_mode') == 'legacy')
            rows.extend(samples)
        if method == 'esm':
            all_images=[h for row in rows for h in row['image_sha256'].values()]
            if len(all_images)!=len(set(all_images)):
                raise ValueError('cross-domain duplicate image bytes')
    else:
        rows,values=fixture; data_sources={'LOCAL_TEST_FIXTURE':True}
        if general:
            data_sources[GENERAL_ROLE] = {'fixture_only': True, 'path': general}
    quotas = Counter(r['role'] for r in rows)
    if (quotas.pop(GENERAL_ROLE, 0) != general_samples or
            quotas != {e['role']: cfg['samples_per_domain'] for e in cfg['experts']}):
        raise ValueError('exact sample quotas required')
    if len({r['id'] for r in rows})!=len(rows):
        raise ValueError('duplicate sample id')
    if method in VISUAL_POLICY_METHODS:
        blocks = apply_visual_policy(cfg, rows, blocks, scope, method)
    output_bytes = sum(math.prod(r['shape'])*BYTES[r['dtype']] for r in scope)
    required=int(output_bytes*(4 if method=='esm' else 3))+8*1024**3
    ancestor=root.parent
    while not ancestor.exists():
        ancestor=ancestor.parent
    if shutil.disk_usage(ancestor).free<required:
        raise ValueError('insufficient filesystem bytes; also check user quota')
    root.mkdir(parents=True,exist_ok=False)
    encoded={}
    req_grid = model_type not in adapter.GEMMA4_MODEL_TYPES
    for i,row in enumerate(rows):
        value = encode(processor,row,cfg['settings'],require_image_grid_thw=req_grid) if fixture is None else values[row['id']]
        validate_encoded(value, row['id'], cfg['settings'], has_images=bool(row.get('images')), require_image_grid_thw=req_grid)
        path=root/'inputs'/(row['id']+'.safetensors')
        encoded[row['id']]={'file':str(path.relative_to(root)),'sha256':save(path,value)}
        event('encode_input', done=i+1,total=len(rows),sample_id=row['id'])
        del value
    state={'schema_version':1,'method':method,'config':cfg,'scope':scope,'scope_sha256':digest(scope),
        'blocks':blocks,'samples':rows,'encoded':encoded,'data_sources':data_sources,'sources':sources,
        'compatibility':readers[0].compatibility_report,'code_identity':identity(),
        'output_bytes':output_bytes,'required_free_bytes':required,'fixture_only':fixture is not None,
        'status':'PREPARED_NOT_ONLINE_DOCTOR_TESTED_NOT_BUSINESS_EVALUATED'}
    if method in ('regmean-plusplus', 'modulefit'):
        state['numerics_policy']=POLICY
    state['run_id']=digest(state)
    write(root/'config.used.json',cfg); write(root/'run.json',state)
    write(root/'_PREPARED.json',{'run_id':state['run_id'],'run_sha256':sha(root/'run.json')})
    event('prepared',run=str(root),method=method,samples=len(rows),blocks=len(blocks),
          actions=dict(Counter(r['action'] for r in scope)),required_free_GiB=required/1024**3)
    return state


def load_run(root, sources=True, inputs=False):
    root=clean(root); state=read(root/'run.json')
    if read(root/'_PREPARED.json')!={'run_id':state['run_id'],'run_sha256':sha(root/'run.json')}:
        raise ValueError('prepared marker mismatch')
    if digest({k:v for k,v in state.items() if k!='run_id'})!=state['run_id']:
        raise ValueError('run identity mismatch')
    if state['code_identity']!=identity() or read(root/'config.used.json')!=state['config']:
        raise ValueError('code/config changed; use original release and run')
    validate_config(state['config'])
    if state['method'] in ('regmean-plusplus', 'modulefit') and state.get('numerics_policy')!=POLICY:
        raise ValueError('numerics policy mismatch')
    if sources and source_snapshots(state['config'],load_inputs(state['config']))!=[s|{'weight_sha256':None} for s in state['sources']]:
        raise ValueError('source metadata/sidecars changed')
    if inputs:
        check_images(state['samples'])
        for item in state['encoded'].values():
            if sha(clean(root/item['file']))!=item['sha256']:
                raise ValueError('frozen encoded input changed')
        for src in state['data_sources'].values():
            if isinstance(src,dict) and 'source_sha256' in src:
                if sha(src['path'])!=src['source_sha256']:
                    raise ValueError('training source changed after freeze')
    return state


def input_value(root,state,row):
    item=state['encoded'][row['id']]
    return tensors(root/item['file'],item['sha256'])


def block_path(root,block): return root/'blocks'/block['id']


def checked_block(root,state,block):
    folder=block_path(root,block)
    if not (folder/'_SUCCESS.json').exists(): return None
    receipt=read(folder/'_SUCCESS.json')
    if receipt['run_id']!=state['run_id'] or receipt['block']!=block:
        raise ValueError('block receipt identity mismatch')
    values=tensors(folder/'weights.safetensors',receipt['sha256'])
    if set(values)!=set(block['linear_keys']): raise ValueError('block weight inventory mismatch')
    expected={r['key']:r for r in state['scope']}
    for k,v in values.items():
        if list(v.shape)!=expected[k]['shape'] or v.dtype!=(torch.float32 if state['method']=='esm' else torch.bfloat16):
            raise ValueError('wrong block tensor shape/dtype')
    return values,receipt


def store_block(root,state,block,values,metrics, *, cache_counts=None):
    folder=block_path(root,block)
    checksum=save(folder/'weights.safetensors',values)
    receipt={'run_id':state['run_id'],'block':block,'sha256':checksum,'metrics':metrics,
             'meaning':'raw_update_before_group_scaling' if state['method']=='esm' else 'BF16_merged_block_used_for_next_prefix'}
    if cache_counts:
        receipt.update(cache_counts)
    write(folder/'_SUCCESS.json',receipt)
    return receipt


def gram_activations(x, sequence_tokens, tail_tokens):
    if tail_tokens is None or sequence_tokens <= tail_tokens:
        return x
    tokens = x.reshape(-1, x.shape[-1])
    if tokens.shape[0] != sequence_tokens:
        raise ValueError('cannot align operator activations with prompt token positions')
    return tokens[-tail_tokens:]


@torch.no_grad()
def collect(model, block, cached, rows, reader, base, method, expert_count=2, keep_outputs=True,
            gram_tail_tokens=None, settings=None, anchor=None):
    """Replay the activation carrier. Only expert readers provide solve weights."""
    import torch.nn.functional as F

    options = cf.resolve_settings(settings, method) if method in cf.METHODS else {}
    device=adapter.compute_device(model)
    stats={}; deltas={}; modes={}; handles=[]; outputs={}
    moe_stats = {}
    moe_groups = defaultdict(list)
    observed = set()
    sequence_tokens, tail_tokens = 0, None
    gram_mode = options.get('gram_mode', 'pooled_all_token')
    max_pos = options.get('max_positions_per_prompt', 32)
    with adapter.active_block(model, block['name']):
        adapter.install_source(model,anchor if anchor is not None else reader,block['name'])
        for key in block['linear_keys']:
            shape=reader.specs[key]['shape']
            if len(shape) == 3:
                num_e, d_out, d_in = shape
                moe_stats[key] = [Moments(d_in, device, gram_mode, max_pos) for _ in range(num_e)]
                parent_mod_name, param_leaf = key.rsplit('.', 1)
                moe_groups[parent_mod_name].append((key, param_leaf))
                continue
            if method=='esm':
                delta=finite(reader.get(key).to(device,dtype=torch.float32)-base.get(key).to(device,dtype=torch.float32),'delta')
                deltas[key]=delta; modes[key]='input' if shape[1]<=shape[0] else 'output'
                size=min(shape)
            else: size=shape[1]
            stats[key]=Moments(size,device,gram_mode,max_pos)
            def hook(module,args, key=key):
                observed.add(key)
                x=args[0]
                if method=='esm' and modes[key]=='output': x=x.float()@deltas[key].T
                stats[key].add(gram_activations(x, sequence_tokens, tail_tokens))
            handles.append(model.get_submodule(key[:-7]).register_forward_pre_hook(hook))

        for parent_mod_name, entries in moe_groups.items():
            def moe_hook(module, args, kwargs=None, entries=entries):
                kwargs = kwargs or {}
                if not args:
                    return
                hidden_states = args[0]
                top_k_index = args[1] if len(args) > 1 else kwargs.get('top_k_index')
                if top_k_index is None:
                    top_k_index = kwargs.get('selected_experts')
                if top_k_index is None:
                    top_k_index = kwargs.get('router_indices')
                flat_x = hidden_states.reshape(-1, hidden_states.shape[-1])
                gate_up_param = getattr(module, 'gate_up_proj', None)
                act_fn = getattr(module, 'act_fn', F.silu)
                for key, leaf in entries:
                    observed.add(key)
                if top_k_index is None:
                    # Fallback if custom module does not pass routing indices: shared input for gate_up_proj.
                    for key, leaf in entries:
                        if leaf == 'gate_up_proj':
                            for m_e in moe_stats[key]:
                                m_e.add(flat_x)
                    return
                flat_idx = top_k_index.reshape(flat_x.shape[0], -1)
                active_experts = torch.unique(flat_idx).tolist()
                num_e_ref = len(moe_stats[entries[0][0]])
                for e_idx in active_experts:
                    e_int = int(e_idx)
                    if not (0 <= e_int < num_e_ref):
                        continue
                    tok_mask = (flat_idx == e_int).any(dim=-1)
                    if not bool(tok_mask.any()):
                        continue
                    x_e = flat_x[tok_mask]
                    for key, leaf in entries:
                        if leaf == 'gate_up_proj':
                            moe_stats[key][e_int].add(x_e)
                        elif leaf == 'down_proj' and gate_up_param is not None:
                            w_gu = gate_up_param[e_int].float()
                            if w_gu.shape[-1] == x_e.shape[-1]:
                                proj = F.linear(x_e.float(), w_gu)
                            elif w_gu.shape[0] == x_e.shape[-1]:
                                proj = x_e.float() @ w_gu
                            else:
                                raise ValueError(f'incompatible 3D gate_up_proj shape {tuple(w_gu.shape)} for input dim {x_e.shape[-1]}')
                            gate_part, up_part = proj.chunk(2, dim=-1)
                            act_e = act_fn(gate_part) * up_part
                            moe_stats[key][e_int].add(act_e)
            handles.append(model.get_submodule(parent_mod_name).register_forward_pre_hook(moe_hook, with_kwargs=True))

        try:
            for i,row in enumerate(rows):
                inputs = cached[row['id']]
                if gram_tail_tokens and method in ('regmean-plusplus', 'modulefit') and block['family'] == 'language' and not row.get('images'):
                    hidden = inputs['h']
                    sequence_tokens = hidden.numel() // hidden.shape[-1]
                    tail_tokens = gram_tail_tokens
                else:
                    tail_tokens = None
                output=adapter.replay(model,block,inputs)
                if keep_outputs: outputs[row['id']]=output
                if (i+1)%32==0 or i+1==len(rows): event('block_inputs_collected',block=block['name'],role=row['role'],done=i+1,total=len(rows))
        finally:
            for h in handles: h.remove()
    results={}
    for key,m in stats.items():
        if method=='esm':
            p,ev=esm_basis(deltas[key],m.sum,m.count,modes[key],expert_count,
                           tensor_key=key, role=rows[0]['role'] if rows else None)
            results[key]={'basis':p.cpu(),'eigenvalues':ev.cpu(),'tokens':m.count,
                          'prompts':m.prompt_count,'moment_mode':modes[key]}
        else:
            gram = m.mean() if m.count else m.sum
            # A fired hook with only zero-energy general prompts is a valid
            # observation of zero curvature. Unrouted unpacked 2D sparse MoE
            # experts (e.g. Qwen3-MoE/Qwen2-MoE mlp.experts.<idx>.*) may also
            # receive zero routed tokens on small calibration pools and safely
            # fall back to weight-only curvature (valid_gram=False -> alpha=0).
            empty_general = rows and rows[0]['role'] == GENERAL_ROLE and key in observed
            unrouted_2d_moe = (not m.count) and bool(re.search(r'\.mlp\.experts\.\d+\.', key))
            if method in cf.METHODS and rows and block['family'] in VISUAL and not m.prompt_count and not empty_general:
                raise RuntimeError(f'no visual calibration activations for {rows[0]["role"]}: {key}')
            if not m.count and (block['family'] == 'language' or rows) and not empty_general and not unrouted_2d_moe:
                raise ValueError('expected calibration activations: ' + key)
            rec = {'gram':gram.cpu(),'tokens':m.count,'prompts':m.prompt_count}
            if unrouted_2d_moe:
                rec['unrouted_moe_expert'] = True
            results[key] = rec
    for key, slice_list in moe_stats.items():
        if rows and key not in observed:
            raise ValueError('expected MoE calibration hook firing: ' + key)
        grams_per_slice = [m_e.mean().cpu() if m_e.count else None for m_e in slice_list]
        total_toks = sum(m_e.count for m_e in slice_list)
        results[key] = {
            'grams_per_slice': grams_per_slice,
            'tokens': total_toks,
            'prompts': len(rows),
            'active_routed_slices': sum(1 for m_e in slice_list if m_e.count > 0),
        }
    del stats,deltas,moe_stats; gc.collect()
    return results,outputs


@torch.no_grad()
def combine(block, stats, readers, method, settings, device, diagnostic_reference=False, *, gen_stats=None):
    values={}; metrics={}
    for key in block['linear_keys']:
        participating = [reader_touches_key(r, key) for r in readers[1:]]
        if not any(participating):
            base_val = readers[0].get(key).to(device='cpu', dtype=torch.bfloat16).contiguous()
            values[key] = finite(base_val, key)
            metrics[key] = {
                'rule': 'no_active_experts_copy_base',
                'token_counts': [s[key]['tokens'] for s in stats],
                'prompt_counts': [s[key]['prompts'] for s in stats],
                'norm': float(torch.linalg.vector_norm(base_val.float())),
            }
            event('operator_complete', key=key, method=method, **metrics[key])
            continue
        is_3d = len(readers[0].specs[key]['shape']) == 3
        if is_3d:
            base = readers[0].get(key).to(device, dtype=torch.float32)
            if method in cf.METHODS:
                value, cads_info = cf.solve_cads_flow_layer_3d(
                    base,
                    readers[1:],
                    [s[key].get('grams_per_slice') for s in stats],
                    settings.get('cads_flow'),
                    method=method,
                    key=key,
                    general_grams_per_slice=gen_stats[key].get('grams_per_slice') if gen_stats else None,
                    participating=participating,
                )
                values[key] = finite(value, key).cpu()
                metrics[key] = {
                    'token_counts': [s[key]['tokens'] for s in stats],
                    'prompt_counts': [s[key]['prompts'] for s in stats],
                    'norm': float(torch.linalg.vector_norm(value.float())),
                    'cads_flow': cads_info,
                }
                if gen_stats:
                    metrics[key]['general_prompts'] = gen_stats[key]['prompts']
                    metrics[key]['general_tokens'] = gen_stats[key]['tokens']
            else:
                active_idx = [i for i, p in enumerate(participating) if p]
                out_3d = base.to(device='cpu', dtype=torch.bfloat16).clone()
                loaded = {i: (None if getattr(readers[i + 1], 'is_virtual_delta', getattr(readers[i + 1], 'is_lora', False)) else readers[i + 1].get(key)) for i in active_idx}
                for e in range(base.shape[0]):
                    b_e = base[e]
                    w_list, g_list = [], []
                    has_all_grams = True
                    for i in active_idx:
                        r = readers[i + 1]
                        if getattr(r, 'is_virtual_delta', getattr(r, 'is_lora', False)):
                            d_cpu = r.get_delta_slice(key, e)
                            if d_cpu is None and getattr(r, 'is_active_only', getattr(r, 'is_lora', False)):
                                continue
                            w_e = b_e if d_cpu is None else (b_e + d_cpu.to(device=device, dtype=torch.float32))
                        else:
                            w_e = loaded[i][e].to(device=device, dtype=torch.float32)
                        w_list.append(w_e)
                        g_ie = (stats[i][key].get('grams_per_slice') or [None] * base.shape[0])[e]
                        if g_ie is None:
                            has_all_grams = False
                        else:
                            g_list.append(g_ie.to(device=device, dtype=torch.float32))
                    if not w_list:
                        continue
                    if len(w_list) == 1:
                        merged_e = w_list[0].to(torch.bfloat16)
                    elif has_all_grams and len(g_list) == len(w_list):
                        merged_e = regmean_merge(w_list, g_list, settings['regmean_alpha']).to(torch.bfloat16)
                    else:
                        merged_e = (sum(w_list) / len(w_list)).to(torch.bfloat16)
                    out_3d[e].copy_(merged_e.cpu())
                values[key] = finite(out_3d, key)
                metrics[key] = {
                    'token_counts': [s[key]['tokens'] for s in stats],
                    'prompt_counts': [s[key]['prompts'] for s in stats],
                    'norm': float(torch.linalg.vector_norm(out_3d.float())),
                    'rule': 'sliced_3d_' + method,
                }
            event('operator_complete', key=key, method=method, **metrics[key])
            continue

        weights=[r.get(key).to(device,dtype=torch.float32) for r in readers[1:]]
        numerical=[]
        cads_info=None
        if method=='esm':
            active_idx = [i for i, p in enumerate(participating) if p]
            base=readers[0].get(key).to(device,dtype=torch.float32)
            deltas=[weights[i]-base for i in active_idx]
            value=esm_merge(deltas,[stats[i][key]['basis'].to(device) for i in active_idx],
                            [stats[i][key]['eigenvalues'].to(device) for i in active_idx])
        elif method in cf.METHODS:
            base=readers[0].get(key).to(device,dtype=torch.float32)
            part_arg = None if all(participating) else participating
            value,cads_info=cf.solve_cads_flow_layer(base,weights,[s[key]['gram'] for s in stats],
                                                     settings.get('cads_flow'),method=method,key=key,
                                                     general_gram=gen_stats[key]['gram'] if gen_stats else None,
                                                     participating=part_arg)
        else:
            active_idx = [i for i, p in enumerate(participating) if p]
            def diagnostic(report):
                numerical.append(report)
                event('regmean_numerics',block=block['name'],key=key,
                      token_counts=[stats[i][key]['tokens'] for i in active_idx],**report)
            if len(active_idx) == 1:
                value = weights[active_idx[0]].to(torch.bfloat16)
                numerical.append({'rule': 'single_active_expert_copy'})
            else:
                value=regmean_merge([weights[i] for i in active_idx],[stats[i][key]['gram'].to(device) for i in active_idx],
                                    settings['regmean_alpha'],
                                    diagnostics=diagnostic,compare_cpu=diagnostic_reference).to(torch.bfloat16)
        values[key]=finite(value,key).cpu()
        metrics[key]={'token_counts':[s[key]['tokens'] for s in stats],
                      'norm':float(torch.linalg.vector_norm(value.float()))}
        metrics[key]['prompt_counts'] = [s[key]['prompts'] for s in stats]
        if method=='esm':
            metrics[key]['retained_ranks']=[int(s[key]['basis'].shape[1]) for s in stats]
            metrics[key]['moment_modes']=[s[key]['moment_mode'] for s in stats]
        elif method in cf.METHODS:
            metrics[key]['cads_flow']=cads_info
            if gen_stats:
                metrics[key]['general_prompts'] = gen_stats[key]['prompts']
                metrics[key]['general_tokens'] = gen_stats[key]['tokens']
        else: metrics[key]['numerics']=numerical[-1]
        event('operator_complete',key=key,method=method,**metrics[key])
    return values,metrics


def calibration_rows(rows, block, method):
    if method in ('regmean-plusplus', 'modulefit', *cf.METHODS) and block['family'] in {'vision', 'merger'}:
        return [row for row in rows if row.get('images')]
    return rows


def captured_rows(root,state,model,block,rows):
    result={}
    for i,row in enumerate(rows):
        result[row['id']]=adapter.capture(model,block['name'],input_value(root,state,row))
        if (i+1)%16==0 or i+1==len(rows): event('prefix_captured',block=block['name'],done=i+1,total=len(rows))
    return result


def table_block(root,state,model,block,rows,readers,cached=None,*,anchor=None,cache=None,doctor=False):
    from .table_blocks import run
    from core.parameter_scope import equal_embedding_mean, policy
    scope_policy = state['config'].get('parameter_scope_policy') or policy(state['method'])
    expert_mean_set = set(scope_policy.get('expert_mean_keys', ()))
    roles, sources = block_sources(state, block, readers)
    if len(block['linear_keys']) == 1 and block['linear_keys'][0] in expert_mean_set:
        key = block['linear_keys'][0]
        ordered = sorted((role, r) for role, r in zip(roles, sources[1:]) if reader_touches_key(r, key))
        if not ordered:
            base_val = finite(sources[0].get(key), 'base ' + key).to(device='cpu', dtype=torch.bfloat16).contiguous()
            return {key: base_val}, {key: {'rule': 'no_active_experts_copy_base'}}
        return {key: equal_embedding_mean(r.get(key) for _, r in ordered)}, {key: {'rule': 'equal_expert_mean', 'active_roles': [role for role, _ in ordered]}}
    if state['method']=='esm':
        from .esm_tables import run as esm_run
        groups=[[row for row in rows if row['role']==role] for role in roles]
        return esm_run(model,block['linear_keys'][0],groups,sources,lambda row:input_value(root,state,row))
    return run(model,block,rows,roles,sources,lambda row:input_value(root,state,row),state['config']['settings'],
               cached,method=state['method'],base_path=state['config'].get('base_path'),anchor=anchor,cache=cache,doctor=doctor)


def doctor(root,device):
    root=clean(root); state=load_run(root,inputs=True)
    with lock(root/'.run.lock'):
        model_type = state['sources'][0].get('config', {}).get('model_type', 'qwen3_5')
        env=adapter.environment(device,state['config']['seed'],state['config']['settings']['cpu_threads'],True,model_type=model_type)
        if (root/'doctor/_SUCCESS.json').exists():
            checked_doctor(root,state,env); return read(root/'doctor/summary.json')
        model=adapter.load_model(state['config'],device); readers=load_inputs(state['config'])
        anchor = load_anchor(state['config'], readers[0])
        vis_readers = visual_fallback_readers(state, readers)
        settings = state['config']['settings']
        cases=[]
        ordinary=[b for b in state['blocks'] if not b.get('table')]
        checks=[next(b for b in ordinary if b['family']==family) for family in dict.fromkeys(b['family'] for b in ordinary)]
        for block in checks + [b for b in state['blocks'] if b.get('table')]:
            candidates = calibration_rows(state['samples'], block, state['method'])
            roles, sources = block_sources(state, block, readers)
            cache = gram_cache.for_block(state, block, anchor)
            groups = [[r for r in candidates if r['role'] == role] for role in roles]
            rows = [r for group in groups for r in group[:1]]
            adapter.install_source(model,readers[0])
            if block.get('table'):
                values,metrics=table_block(root,state,model,block,candidates if cache else rows,readers,anchor=anchor,cache=cache,doctor=True)
                cases.append({'block':block,'metrics':metrics,'finite_output':True})
                del values
                continue
            if state['method'] in ('modulefit', 'regmean-plusplus') and block['family'] in VISUAL and len(roles) == 1:
                values,metrics=single_donor_block(block,roles,sources,rows)
                cases.append({'block':block,'metrics':metrics,'finite_output':True})
                del values
                continue
            if state['method']=='modulefit':
                from . import modulefit as mf
                scope_policy=state['config'].get('parameter_scope_policy')
                if mf.is_modulefit_block(block,scope_policy):
                    adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers)
                    cached=captured_rows(root,state,model,block,rows)
                    if block['family']=='merger':
                        cached={k:{'h':v['h'],'kw':{}} for k,v in cached.items()}
                    mf_cfg=mf.resolve_settings(settings,scope_policy)
                    t_cache=mf.capture_teacher_entrances([model],[device],None,block,rows,roles,sources,lambda r:input_value(root,state,r))
                    if block['family']=='merger':
                        t_cache={k:{'h':v['h'],'kw':{}} for k,v in t_cache.items()}
                    need_sub = ('attention' in mf_cfg['stages'] or 'ffn' in mf_cfg['stages'])
                    t_targets=mf.step_teacher_block([model],[device],None,block,t_cache,rows,roles,sources,advance_cache=False,need_subtargets=need_sub)
                    adapter.install_source(model,readers[0])
                    adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers)
                    tok_meta=mf.build_token_metadata(rows,lambda r:input_value(root,state,r),state['config']['base_path'],model.config)
                    values,mf_doc=mf.refine_block([model],[device],None,block=block,student_cached=cached,teacher_targets=t_targets,token_meta=tok_meta,rows=rows,roles=roles,mf_cfg=mf_cfg,regmean_alpha=settings['regmean_alpha'],readers=sources,steps_override=1)
                    case_rec={'block':block,'metrics':{'modulefit':mf_doc},'finite_output':True,
                              'modulefit_doctor':{k:v['final_mean_loss'] for k,v in mf_doc.items() if isinstance(v,dict) and 'final_mean_loss' in v}}
                    cases.append(case_rec)
                    del values,cached,t_cache,t_targets
                    continue
            native = state['method'] in cf.METHODS
            cached = {} if native else captured_rows(root,state,model,block,rows)

            def probe(reader, group, *, general=False):
                # Doctor may reuse verified full statistics but never publishes a subset.
                hit = cache.load(group) if cache else None
                if hit is not None:
                    return hit
                subset = group if general else group[:1]
                inputs = cached
                if native:
                    adapter.install_source(model, anchor if anchor is not None else reader)
                    inputs = captured_rows(root,state,model,block,subset)
                return collect(model,block,inputs,subset,reader,readers[0],state['method'],len(roles),
                               keep_outputs=False, gram_tail_tokens=settings.get('gram_tail_tokens'),
                               settings=settings,anchor=anchor)[0]

            stats = [probe(reader, group) for reader, group in zip(sources[1:], groups)]
            general = [r for r in candidates if r['role'] == GENERAL_ROLE]
            gen_stats = probe(readers[0], general, general=True) if general else None
            values,metrics=combine(block,stats,sources,state['method'],settings,device,
                                   diagnostic_reference=True,gen_stats=gen_stats)
            case_rec={'block':block,'metrics':metrics,'finite_output':True}
            cases.append(case_rec)
            del values,stats,cached,gen_stats
        del model; gc.collect()
        result={'run_id':state['run_id'],'runtime':env,'cases':cases,
                'status':'ENGINEERING_DOCTOR_PASSED_NOT_METHOD_QUALITY_OR_INSIGHT_EVIDENCE'}
        write(root/'doctor/summary.json',result)
        write(root/'doctor/_SUCCESS.json',{'run_id':state['run_id'],'sha256':sha(root/'doctor/summary.json')})
        event('doctor_passed_not_insight_evidence',run=str(root)); return result


def checked_doctor(root,state,env):
    if read(root/'doctor/_SUCCESS.json')!={'run_id':state['run_id'],'sha256':sha(root/'doctor/summary.json')}:
        raise ValueError('doctor evidence corrupted')
    if read(root/'doctor/summary.json')['runtime']!=env: raise ValueError('doctor/runtime mismatch')


@torch.no_grad()
def run_blocks(root,state,model,readers,device,limit=None):
    """Resume at atomic block boundaries. RAM activations are rebuilt, never trusted from old files."""
    rows=state['samples']; method=state['method']; settings=state['config']['settings']
    completed=0
    if method == 'esm' or method in cf.METHODS:
        from .parallel import run_native_blocks

        class SerialLane:
            devices = [device]

            @staticmethod
            def map(fn, items):
                return [fn(model, device, item) for item in items]

        return run_native_blocks(root, state, SerialLane(), readers, limit)
    else:
        from . import modulefit as mf
        scope_policy=state['config'].get('parameter_scope_policy')
        mf_cfg=mf.resolve_settings(settings,scope_policy) if method=='modulefit' else None
        vis_readers = visual_fallback_readers(state, readers)
        adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers)
        first=0
        for i,block in enumerate(state['blocks']):
            previous=checked_block(root,state,block)
            if previous is None: first=i; break
            adapter.install_values(model,previous[0]); first=i+1
        if method=='modulefit' and first>0:
            mf.configure_fast_prefix_attention(model,device,state['blocks'][:first],scope_policy)
        if any(checked_block(root,state,b) is not None for b in state['blocks'][first:]):
            raise ValueError('noncontiguous RegMean++ block receipts')
        cached=None
        cached_row_ids=None
        teacher_cached=None
        teacher_family=None
        token_meta=None
        for i in range(first,len(state['blocks'])):
            block=state['blocks'][i]
            b_roles, b_readers = block_sources(state, block, readers)
            raw_b_rows = calibration_rows(rows,block,method)
            block_rows = [r for r in raw_b_rows if r['role'] in set(b_roles)]
            block_row_ids = tuple(r['id'] for r in block_rows)
            if block.get('table'):
                values,metrics=table_block(root,state,model,block,block_rows,readers,cached if cached_row_ids == block_row_ids else None)
                adapter.install_values(model,values)
                store_block(root,state,block,values,metrics)
                del values
                cached=None
                cached_row_ids=None
                teacher_cached=None
                teacher_family=None
                completed+=1
                if limit is not None and completed>=limit: return False
                continue
            if block['family'] in VISUAL and len(b_roles) == 1:
                values,metrics=single_donor_block(block,b_roles,b_readers,block_rows)
                adapter.install_fallbacks(model,state['scope'],readers,prefix=block['name'],visual_readers=vis_readers)
                adapter.install_values(model,values)
                store_block(root,state,block,values,metrics); del values
                cached=None
                cached_row_ids=None
                teacher_cached=None
                teacher_family=None
                completed+=1; event('block_complete',block=block['name'],reused=False,single_donor=b_roles[0])
                if limit is not None and completed>=limit: return False
                continue
            if cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or cached_row_ids != block_row_ids:
                cached=captured_rows(root,state,model,block,block_rows)
                cached_row_ids=block_row_ids
                teacher_cached=None
                teacher_family=None
            if block['family']=='merger': cached={k:{'h':v['h'],'kw':{}} for k,v in cached.items()}
            use_mf=(method=='modulefit' and mf.is_modulefit_block(block,scope_policy))
            if use_mf:
                if token_meta is None:
                    token_meta=mf.build_token_metadata(rows,lambda r:input_value(root,state,r),state['config']['base_path'],model.config)
                if block['family']=='merger' and teacher_cached is not None and teacher_family=='vision':
                    teacher_cached={k:{'h':v['h'],'kw':{}} for k,v in teacher_cached.items()}
                    teacher_family='merger'
                elif teacher_cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or teacher_family!=block['family']:
                    teacher_cached=mf.capture_teacher_entrances([model],[device],None,block,block_rows,b_roles,b_readers,lambda r:input_value(root,state,r))
                    if block['family']=='merger':
                        teacher_cached={k:{'h':v['h'],'kw':{}} for k,v in teacher_cached.items()}
                    teacher_family=block['family']
                    adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,visual_readers=vis_readers)
                    for pb in state['blocks'][:i]:
                        adapter.install_values(model,checked_block(root,state,pb)[0])
                    mf.configure_fast_prefix_attention(model,device,state['blocks'][:i],scope_policy)
                need_sub = ('attention' in mf_cfg['stages'] or 'ffn' in mf_cfg['stages'])
                t_targets=mf.step_teacher_block([model],[device],None,block,teacher_cached,block_rows,b_roles,b_readers,need_subtargets=need_sub)
                adapter.install_fallbacks(model,state['scope'],readers,include_operator=True,prefix=block['name'],visual_readers=vis_readers)
                values,mf_metrics=mf.refine_block([model],[device],None,block=block,student_cached=cached,teacher_targets=t_targets,token_meta=token_meta,rows=block_rows,roles=b_roles,mf_cfg=mf_cfg,regmean_alpha=settings['regmean_alpha'],readers=b_readers)
                metrics={'modulefit':mf_metrics}
                del t_targets
            else:
                teacher_cached=None
                teacher_family=None
                stats=[]
                for role,reader in zip(b_roles,b_readers[1:]):
                    s,_=collect(model,block,cached,[r for r in block_rows if r['role']==role],reader,readers[0],method,len(b_readers)-1,gram_tail_tokens=settings.get('gram_tail_tokens'))
                    stats.append(s)
                values,metrics=combine(block,stats,b_readers,method,settings,device)
                adapter.install_fallbacks(model,state['scope'],readers,prefix=block['name'],visual_readers=vis_readers)
                adapter.install_values(model,values)
                del stats
            store_block(root,state,block,values,metrics); del values
            with adapter.active_block(model, block['name']):
                cached={r['id']:adapter.replay(model,block,cached[r['id']]) for r in block_rows}
            completed+=1; event('block_complete',block=block['name'],reused=False)
            if limit is not None and completed>=limit: return False
    return True


def merge(root,device,limit=None):
    root=clean(root); state=load_run(root,inputs=True)
    with lock(root/'.run.lock'):
        model_type = state['sources'][0].get('config', {}).get('model_type', 'qwen3_5')
        env=adapter.environment(device,state['config']['seed'],state['config']['settings']['cpu_threads'],True,model_type=model_type)
        checked_doctor(root,state,env); write(root/'execution-runtime.json',env)
        if (model_path(root)/'_SUCCESS.json').exists(): return verify(root)
        readers=load_inputs(state['config'])
        all_complete=all(checked_block(root,state,b) is not None for b in state['blocks'])
        if not all_complete:
            model=adapter.load_model(state['config'],device)
            complete=run_blocks(root,state,model,readers,device,limit)
            del model; gc.collect()
            if device!='cpu': torch.cuda.empty_cache()
            if not complete: return {'status':'PARTIAL_BLOCK_RUN_NOT_EXPORTED'}
        return export(root,state,readers)


def calibration_manifest(state, records):
    cfg, method = state['config'], state['method']
    options = cf.resolve_settings(cfg['settings'], method) if method in cf.METHODS else {}
    roles = [e['role'] for e in cfg['experts']]
    visual = visual_roles(cfg, state['samples'], method) if method in VISUAL_POLICY_METHODS else roles
    has_visual = any(r['family'] in VISUAL and r['action'] != 'copy_base' for r in state['scope'])
    summaries = {}
    for role in roles + ([GENERAL_ROLE] if options.get('general_data') else []):
        rows = [r for r in state['samples'] if r['role'] == role]
        source = state['data_sources'].get(role, {})
        if not isinstance(source, dict):
            source = {}
        summaries[role] = {
            'selected_ids': [r['id'] for r in rows], 'num_total_rows': len(rows),
            'num_image_rows': sum(bool(r.get('images')) for r in rows),
            'sample_seed': source.get('sample_seed'), 'source_sha256': source.get('source_sha256'),
            'rejections': source.get('rejections', {}), 'source_lines': source.get('physical_lines'),
            'visual_excluded': not has_visual or (not any(r.get('images') for r in rows)
                                if role == GENERAL_ROLE else role not in visual),
            'collected_prompts': 0, 'collected_tokens': 0, 'by_family': {},
        }
    operators = {}
    for receipt in records:
        family = receipt['block']['family']
        participating = visual if family in VISUAL else roles
        metrics = receipt['metrics']
        if set(metrics.keys()) == {'modulefit'}:
            for key in receipt['block']['linear_keys']:
                operators[key] = {'roles': participating, 'rule': 'modulefit_4stage'}
            continue
        for key, metric in metrics.get('regmean_init', metrics).items():
            operators[key] = {'roles': participating, **metric}
            for label, field in (('tokens', 'token_counts'), ('prompts', 'prompt_counts')):
                counts = metric.get(field, [])
                if counts and len(counts) != len(participating):
                    raise ValueError('role count mismatch: ' + key)
                pairs = list(zip(participating, counts))
                if 'general_' + label in metric:
                    pairs.append((GENERAL_ROLE, metric['general_' + label]))
                for role, count in pairs:
                    summary = summaries[role]
                    summary['collected_' + label] += count
                    by_family = summary['by_family'].setdefault(family, {'prompts': 0, 'tokens': 0})
                    by_family[label] += count
    extra = {}
    if options.get('gram_cache_dir') or method == 'calibflow':
        cache_counts = {name: sum(r.get(name, 0) for r in records)
                        for name in ('gram_cache_hits', 'gram_cache_misses')}
        if method == 'calibflow':
            diagnostics = [m['cads_flow'] for m in operators.values() if 'cads_flow' in m]
            summary = {k: options[k] for k in ('lambda_gen', 'general_data', 'general_samples', 'reweight_mode')}
            summary.update(cache_counts, num_calibflow_operators=len(diagnostics),
                           total_saturated_count=sum(d.get('saturated_count', 0) for d in diagnostics),
                           max_abs_tanh_overall=max((d.get('max_abs_tanh') or 0. for d in diagnostics), default=0.))
            if summary['reweight_mode'] == 'smooth_tanh' and summary['total_saturated_count']:
                raise ValueError('CalibFlow smooth IRLS saturated')
            extra['calibflow_summary'] = summary
        else:
            extra['calibration_summary'] = cache_counts
    return {
        **extra,
        'parameter_scope': cfg.get('parameter_scope_name', cfg.get('parameter_scope_policy')),
        'parameter_scope_policy': cfg.get('parameter_scope_policy'),
        'visual_policy': resolve_visual_policy(cfg, method) if method in VISUAL_POLICY_METHODS else None,
        'cads_gram_mode': options.get('gram_mode'), 'cads_max_positions': options.get('max_positions_per_prompt'),
        'cads_anchor_mode': options.get('anchor_mode'), 'cads_anchor_model': options.get('anchor_model'),
        'cads_visual_policy': options.get('visual_policy'),
        'sample_seed_mode': cfg.get('sample_seed_mode', 'role_hash'), 'seed': cfg['seed'],
        'samples_per_expert': cfg['samples_per_domain'], 'base_path': cfg['base_path'],
        'expert_paths': {e['role']: e['path'] for e in cfg['experts']},
        'source_sha256': {s['path']: s['weight_sha256'] for s in state['sources']},
        'roles': summaries, 'operator_statistics': operators,
        'collection_units': 'Sum over operators. A prompt observed at two operators counts twice.',
    }


def delta_summary(value, base):
    """Bound temporary CPU storage even for vocabulary-sized tables."""
    digest_h = hashlib.sha256()
    squared = base_squared = merged_squared = 0.
    for output, original in zip(value.flatten().split(1 << 20), base.flatten().split(1 << 20)):
        output, original = output.float(), original.float()
        delta = output - original
        digest_h.update(delta.contiguous().numpy())
        squared += torch.linalg.vector_norm(delta).item() ** 2
        base_squared += torch.linalg.vector_norm(original).item() ** 2
        merged_squared += torch.linalg.vector_norm(output).item() ** 2
    return {'delta_sha256_fp32': digest_h.hexdigest(), 'delta_norm': math.sqrt(squared),
            'base_norm': math.sqrt(base_squared), 'merged_norm': math.sqrt(merged_squared)}


def export(root,state,readers):
    records=[]; norms={}; membership={}
    for block in state['blocks']:
        got=checked_block(root,state,block)
        if got is None: raise ValueError('incomplete blocks')
        values,receipt=got
        for k,v in values.items(): norms[k]=float(torch.linalg.vector_norm(v.float())); membership[k]=block
        records.append(receipt)
    groups=defaultdict(list)
    for row in state['scope']:
        if row['action']=='operator': groups[row['scaling_group']].append(norms[row['key']])
    means={g:sum(v)/len(v) for g,v in groups.items()}
    evidence = calibration_manifest(state, records)
    actions = {}
    output=model_path(root); weight_map={}; checksums={}; active_id=None; active_values={}
    for i,row in enumerate(state['scope']):
        key=row['key']
        if row['action']=='operator':
            block=membership[key]
            if active_id!=block['id']:
                active_values=checked_block(root,state,block)[0]; active_id=block['id']
            value=active_values[key]
            if state['method']=='esm':
                mean=means[row['scaling_group']]
                beta=(norms[key]/mean)**2 if mean>0 else 0.
                value=readers[0].get(key).float()+state['config']['settings']['esm_scale']*beta*value
            value=value.to(torch.bfloat16)
        else:
            _, sources = block_sources(state, row, readers)
            value=adapter.fallback_value(row,sources)
        action = evidence['operator_statistics'].get(key, {}).get('rule', row['action'])
        actions[key] = {'action': action, 'dtype': row['dtype']}
        if state['method'] in cf.METHODS and value.is_floating_point():
            actions[key].update(delta_summary(value, readers[0].get(key)))
        name='tensor-'+row['id']+'.safetensors'
        checksums[name]=save(output/name,{key:value}); weight_map[key]=name
        if (i+1)%25==0 or i+1==len(state['scope']): event('export_tensor',done=i+1,total=len(state['scope']))
    after=source_snapshots(state['config'],readers,True)
    if after!=state['sources']: raise ValueError('source hashes changed during merge')
    write(root/'sources.after.json',{'run_id':state['run_id'],'sources':after})
    for name,checksum in readers[0].assets.items():
        path=clean(output/name)
        if path.exists():
            if sha(path)!=checksum: raise ValueError('export sidecar changed')
        else:
            with path.open('xb') as stream: stream.write((readers[0].root/name).read_bytes())
        checksums[name]=checksum
    write(output/'model.safetensors.index.json',{'metadata':{'total_size':state['output_bytes']},'weight_map':weight_map})
    checksums['model.safetensors.index.json']=sha(output/'model.safetensors.index.json')
    manifest={**evidence, 'run_id':state['run_id'],'method':state['method'],'scope_sha256':state['scope_sha256'],
              'key_actions': actions, 'action_counts': dict(Counter(a['action'] for a in actions.values())),
              'settings':state['config']['settings'],'files':checksums,
              'block_receipts_sha256':digest(records),'esm_group_mean_norms':means if state['method']=='esm' else None,
              'status':'ENGINEERING_EXPORT_NOT_BUSINESS_EVALUATED','online_execution_claimed':not state['fixture_only']}
    if state['method'] in ('regmean-plusplus', 'modulefit'):
        manifest['numerics_policy']=POLICY
        manifest['migration']=state.get('migration')
    write(output/'merge_manifest.json',manifest)
    if state['method'] in cf.METHODS:
        write(output.parent/'merge_manifest.json',manifest)
    report=verify(root,require_success=False)
    write(root/'verify.json',report); write(root/'summary.json',report|{'actions':dict(Counter(r['action'] for r in state['scope']))})
    write(output/'_SUCCESS.json',{'run_id':state['run_id'],'manifest_sha256':sha(output/'merge_manifest.json')})
    event('export_complete_not_business_evaluated',output=str(output)); return report


def verify(root,require_success=True):
    root=clean(root); state=load_run(root,sources=False); output=model_path(root)
    manifest=read(output/'merge_manifest.json')
    if state['method'] in cf.METHODS and sha(output.parent/'merge_manifest.json') != sha(output/'merge_manifest.json'):
        raise ValueError('sibling merge manifest differs')
    if manifest['run_id']!=state['run_id'] or manifest['scope_sha256']!=state['scope_sha256'] or manifest['method']!=state['method']:
        raise ValueError('export identity mismatch')
    if state['method'] in ('regmean-plusplus', 'modulefit') and (manifest.get('numerics_policy')!=POLICY or manifest.get('migration')!=state.get('migration')):
        raise ValueError('export numerical policy/migration mismatch')
    if require_success and read(output/'_SUCCESS.json')!={'run_id':state['run_id'],'manifest_sha256':sha(output/'merge_manifest.json')}:
        raise ValueError('export success marker mismatch')
    expected={'tensor-'+r['id']+'.safetensors' for r in state['scope']}|set(state['sources'][0]['assets'])|{'model.safetensors.index.json'}
    if set(manifest['files'])!=expected: raise ValueError('export file inventory mismatch')
    actual={p.name for p in output.iterdir() if '.partial-' not in p.name}
    if actual-expected-{'merge_manifest.json','_SUCCESS.json'}: raise ValueError('unexpected export files')
    for name,want in manifest['files'].items():
        path=clean(output/name)
        if path.parent!=output or sha(path)!=want: raise ValueError('export checksum mismatch: '+name)
    reader=Checkpoint(output)
    if reader.assets!=state['sources'][0]['assets']: raise ValueError('base input sidecars differ')
    specs={k:{'shape':v['shape'],'dtype':v['dtype']} for k,v in reader.specs.items()}
    if specs!={r['key']:{'shape':r['shape'],'dtype':r['dtype']} for r in state['scope']}: raise ValueError('export tensor specs differ')
    return {'run_id':state['run_id'],'method':state['method'],'output':str(output),'tensors':len(specs),
            'status':'CHECKSUMS_VERIFIED_NOT_INFERENCE_OR_BUSINESS_TESTED'}


def smoke(root,device):
    root=clean(root); state=load_run(root,inputs=True); verify(root)
    with lock(root/'.run.lock'):
        model_type = state['sources'][0].get('config', {}).get('model_type', 'qwen3_5')
        env=adapter.environment(device,state['config']['seed'],state['config']['settings']['cpu_threads'],True,model_type=model_type)
        checked_doctor(root,state,env)
        if (root/'DELIVERY.json').exists():
            delivery=read(root/'DELIVERY.json')
            if delivery['run_id']!=state['run_id'] or delivery['manifest_sha256']!=sha(model_path(root)/'merge_manifest.json'):
                raise ValueError('delivery identity mismatch')
            return delivery
        cfg=dict(state['config']); cfg['base_path']=str(model_path(root))
        model=adapter.load_model(cfg,device); cases=[]
        dev = adapter.compute_device(model)
        with torch.no_grad(), adapter.prefix_offload_hooks(model):
            for role in tuple(e['role'] for e in state['config']['experts']):
                row=next(r for r in state['samples'] if r['role']==role)
                model.model.rope_deltas=None
                result=model(**adapter.gpu_inputs(input_value(root,state,row),dev),use_cache=False,
                             logits_to_keep=1,return_dict=True)
                finite(result.logits,'export multimodal logits')
                cases.append({'sample_id':row['id'],'logit_shape':list(result.logits.shape),'finite':True})
        del model; gc.collect()
        delivery={'run_id':state['run_id'],'method':state['method'],'model_path':str(model_path(root)),
                  'manifest_sha256':sha(model_path(root)/'merge_manifest.json'),'cases':cases,
                  'status':'ENGINEERING_READY_FOR_USER_EVALUATION','business_evaluated':False,'rubric_insight_validated':False}
        write(root/'DELIVERY.json',delivery); event('delivery_ready',**delivery); return delivery

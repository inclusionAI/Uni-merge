#!/usr/bin/env python3
"""One explicit, immutable request -> one verified baseline model.

No remote execution, resampling on resume, automatic deletion or old-run migration.
The wrapper is stdlib-only; numerical dependencies are loaded by stage processes.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
ONLINE = PACKAGE
WUDI = PACKAGE / 'backends/pmb/wudi'
REGMEAN = PACKAGE / 'backends/smb/regmean'
COMBINATIONS = {'ta-svc': 'svc', 'ta-csp': 'csp', 'mean-svc': 'svc', 'mean-csp': 'csp'}
METHODS = ('mean', 'ta', *COMBINATIONS, 'optmerge', 'poe-ebm', 'wudi', 'regmean',
           'esm', 'regmean-plusplus', 'modulefit', 'cads-flow', 'cads-flow-irls', 'calibflow',
           'invspec', 'pythafold', 'expert-merging-plus')
METHOD_CHOICES = (*METHODS, 'svc', 'csp')
CADS_METHODS = ('cads-flow', 'cads-flow-irls', 'calibflow')
SPECTRAL_FLOW_METHODS = (*CADS_METHODS, 'invspec')
CALIBFLOW_ONLY_FLAGS = (
    'calibflow_reweight_mode', 'calibflow_time_horizon', 'calibflow_gamma_max', 'calibflow_tau',
    'calibflow_min_scale', 'calibflow_init_mode', 'calibflow_trust_cap', 'calibflow_moe_lambda_ratio',
)
CALIBFLOW_FLAGS = ('general_data', 'lambda_gen', 'general_samples', *CALIBFLOW_ONLY_FLAGS)
INVSPEC_BOOL_FLAGS = frozenset({'invspec_project_proxy', 'invspec_conorm', 'invspec_consensus_anchor',
                                'invspec_use_struct_gate', 'invspec_use_dedup'})
INVSPEC_ONLY_FLAGS = (
    'invspec_solver', 'invspec_init_mode', 'invspec_time_horizon', 'invspec_tikhonov_tau',
    'invspec_tikhonov_mode', 'invspec_tikhonov_mix', 'invspec_project_proxy', 'invspec_beta_energy',
    'invspec_energy_deadzone', 'invspec_inv_energy_min', 'invspec_inv_energy_max', 'invspec_rho_gen',
    'invspec_lambda_iso', 'invspec_alpha_override', 'invspec_conorm', 'invspec_consensus_anchor',
    'invspec_scale_anchor_mode', 'invspec_use_struct_gate', 'invspec_use_dedup', 'invspec_max_dstar_ratio',
)
INVSPEC_FLAGS = ('general_data', 'lambda_gen', 'general_samples', *INVSPEC_ONLY_FLAGS)
PYTHAFOLD_BOOL_FLAGS = frozenset({
    'pythafold_use_scalar', 'pythafold_use_channel', 'pythafold_adapt_norms',
    'pythafold_auto_pd_gen_scale', 'pythafold_use_struct_gate', 'pythafold_use_dedup',
    'pythafold_offload_targets_cpu',
})
PYTHAFOLD_ONLY_FLAGS = (
    'pythafold_loss_mode', 'pythafold_basis_mode', 'pythafold_steps', 'pythafold_vis_steps',
    'pythafold_lr', 'pythafold_scalar_lr_mult', 'pythafold_batch_per_dom', 'pythafold_lora_rank',
    'pythafold_use_scalar', 'pythafold_use_channel', 'pythafold_adapt_norms', 'pythafold_mid_weight',
    'pythafold_rho_gen', 'pythafold_eta_traj', 'pythafold_eta_gen', 'pythafold_gamma_orth',
    'pythafold_auto_pd_gen_scale', 'pythafold_basis_norm_cap', 'pythafold_trust_mu',
    'pythafold_use_struct_gate', 'pythafold_use_dedup', 'pythafold_init_energy_beta',
    'pythafold_init_trust_cap', 'pythafold_offload_targets_cpu',
)
PYTHAFOLD_FLAGS = ('general_data', 'general_samples', *PYTHAFOLD_ONLY_FLAGS)
ALIASES = {
    'cads-flow-v2': 'calibflow', 'task-arithmetic': 'ta', 'regmean++': 'regmean-plusplus',
    'module-fit': 'modulefit', 'cads': 'cads-flow', 'cads-step1': 'cads-flow',
    'cads-irls': 'cads-flow-irls', 'empp': 'expert-merging-plus',
    'em++': 'expert-merging-plus', 'expert-merging++': 'expert-merging-plus', 'poe': 'poe-ebm',
    'inv-spec': 'invspec', 'calibflow-v2': 'invspec', 'calibflow-inv': 'invspec',
    'pytha-fold': 'pythafold', 'foldmerge': 'pythafold', 'fold-merge': 'pythafold', 'pd-fbt': 'pythafold',
}
SAMPLES = {
    'regmean': 256, 'esm': 32, 'regmean-plusplus': 256, 'modulefit': 256,
    'cads-flow': 256, 'cads-flow-irls': 256, 'calibflow': 256,
    'invspec': 256, 'pythafold': 24, 'expert-merging-plus': 10,
}
VISUAL_POLICIES = ('exclude_text_only', 'include_all', 'freeze_base', 'weight_only', 'freeze_vision')
VISUAL_POLICY_CANON = {'exclude_text_only': 'exclude_text_only', 'include_all': 'include_all', 'weight_only': 'include_all', 'freeze_base': 'freeze_base', 'freeze_vision': 'freeze_base'}
VISUAL_POLICY_METHODS = ('regmean-plusplus', 'modulefit', *SPECTRAL_FLOW_METHODS, 'pythafold')


def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(data): return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
def emit(event, **kw): print(json.dumps({'event':event, **kw}, ensure_ascii=False, allow_nan=False), flush=True)


def clean(value):
    p = Path(value)
    if not p.is_absolute() or '..' in p.parts or p.resolve() != p:
        raise ValueError('require absolute non-symlink non-aliased path: '+str(p))
    return p


def immutable(path, value):
    path = Path(path); clean(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)+'\n').encode()
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.'+path.name+'.')
    with os.fdopen(fd, 'wb') as stream: stream.write(data); stream.flush(); os.fsync(stream.fileno())
    try:
        try: os.link(name, path)
        except FileExistsError:
            if path.read_bytes() != data: raise ValueError('immutable metadata collision: '+str(path))
    finally: Path(name).unlink()  # ONLY our own just-created temporary metadata


def package_identity():
    manifest = {}
    skip = {'__pycache__', '.git', '.pytest_cache', 'runs'}
    for dirpath, dirnames, filenames in os.walk(PACKAGE):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        base = Path(dirpath)
        for fname in sorted(filenames):
            if Path(fname).suffix in {'.py', '.json'}:
                full = base / fname
                manifest[full.relative_to(PACKAGE).as_posix()] = sha(full)
    return digest(manifest)


def pairs(values, label):
    output = []
    for raw in values:
        if '=' not in raw: raise ValueError(label+' must be NAME=/absolute/path')
        name, path = raw.split('=', 1)
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', name) or name in {'base','optmerge'}:
            raise ValueError('invalid/reserved expert name: '+name)
        if label == 'data':
            if not Path(path).is_absolute():
                raise ValueError('Calibration path must be absolute: '+path)
            try:
                source = Path(path).resolve(strict=True)
                with source.open('rb') as stream:
                    stream.read(1)
            except OSError as exc:
                raise ValueError('Cannot read calibration file: '+path) from exc
        else:
            source = clean(path)
        output.append((name, str(source)))
    if len({x[0] for x in output}) != len(output): raise ValueError('duplicate '+label+' names')
    return output


def gpus(value):
    parts = value.split(',')
    if not parts or any(not x.isdigit() for x in parts) or len(set(parts)) != len(parts):
        raise ValueError('explicit distinct physical GPU IDs required, e.g. 0,1,2')
    return [int(x) for x in parts]


def request(args):
    from core.parameter_scope import preset, activate, selected as scope_selected
    method = ALIASES.get(args.method.lower(), args.method.lower())
    if method not in METHOD_CHOICES: raise ValueError('unknown method: '+method)
    scope_name = getattr(args, 'parameter_scope', 'with-vision')
    scope_policy = preset(scope_name, method)
    activate(scope_policy)
    experts = pairs(args.expert or [], 'expert')
    if args.experts_json:
        if experts: raise ValueError('use --expert OR --experts-json, not both')
        value = read(args.experts_json)
        if not isinstance(value, list) or any(set(e) != {'name','path'} for e in value):
            raise ValueError('experts JSON must be [{"name":"...","path":"..."}, ...]')
        experts = pairs([e['name']+'='+e['path'] for e in value], 'expert')
    if len(experts) < 2: raise ValueError('at least two experts required')
    base = str(clean(args.base)); output = clean(args.output)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', output.name) or output.name in {'state','logs','events','request.json','config.json','DELIVERY.json','merge_manifest.json'}:
        raise ValueError('unsafe output basename')
    owner = output.parent
    if owner == Path('/'):
        raise ValueError('output requires a dedicated new run directory')
    paths = [Path(base), *(Path(p) for _,p in experts)]
    if len(set(paths)) != len(paths): raise ValueError('source checkpoints must be distinct')
    options = {}
    if method in ('esm', 'regmean-plusplus', 'modulefit', *SPECTRAL_FLOW_METHODS, 'pythafold'):
        seed_mode = getattr(args, 'sample_seed_mode', None) or 'role_hash'
        if seed_mode not in ('role_hash', 'position', 'legacy'):
            raise ValueError('invalid sample seed mode')
        options['sample_seed_mode'] = seed_mode
        if getattr(args, 'use_response', False):
            options['use_response'] = True
    elif getattr(args, 'use_response', False):
        raise ValueError('--use-response requires an SMB activation-calibrated method')
    for mf_opt in ('modulefit_lr', 'modulefit_block_lr', 'modulefit_steps'):
        mf_val = getattr(args, mf_opt, None)
        if mf_val is not None:
            if method != 'modulefit':
                raise ValueError(f'--{mf_opt.replace("_", "-")} requires modulefit')
            options[mf_opt] = mf_val
    vp = getattr(args, 'visual_policy', None)
    cvp = getattr(args, 'cads_visual_policy', None)
    if vp is not None and cvp is not None and VISUAL_POLICY_CANON[vp] != VISUAL_POLICY_CANON[cvp]:
        raise ValueError('--visual-policy and --cads-visual-policy disagree')
    explicit_vp = vp if vp is not None else cvp
    if explicit_vp is not None and method not in VISUAL_POLICY_METHODS:
        raise ValueError('--visual-policy is only supported for RegMean++, ModuleFit, CADS, InvSpec, and PythaFold methods')
    anchor = getattr(args, 'cads_anchor_model', None)
    mode = getattr(args, 'cads_anchor_mode', None)
    cache = getattr(args, 'cads_gram_cache', None)
    if method != 'calibflow' and any(getattr(args, k, None) is not None for k in CALIBFLOW_ONLY_FLAGS):
        raise ValueError('CalibFlow options require calibflow')
    if method != 'invspec' and any(getattr(args, k, None) is not None for k in INVSPEC_ONLY_FLAGS):
        raise ValueError('InvSpec options require invspec')
    if method != 'pythafold' and any(getattr(args, k, None) is not None for k in PYTHAFOLD_ONLY_FLAGS):
        raise ValueError('PythaFold options require pythafold')
    if method not in ('calibflow', 'invspec', 'pythafold') and (
        getattr(args, 'general_data', None) is not None or getattr(args, 'general_samples', None) is not None
    ):
        raise ValueError('--general-data and --general-samples require calibflow, invspec, or pythafold')
    if method not in ('calibflow', 'invspec') and getattr(args, 'lambda_gen', None) is not None:
        raise ValueError('--lambda-gen requires calibflow or invspec')
    if method == 'calibflow':
        from backends.smb.smb.cads_settings import DEFAULT_CALIBFLOW, validate_settings
        if anchor is None and mode != 'expert_native':
            anchor = base
        for flag in CALIBFLOW_FLAGS:
            value = getattr(args, flag, None)
            options[flag] = DEFAULT_CALIBFLOW[flag.removeprefix('calibflow_')] if value is None else value
        validate_settings({'mode': method, **{k.removeprefix('calibflow_'): options[k] for k in CALIBFLOW_FLAGS}})
        if options['general_data']:
            general = pairs(['general=' + options['general_data']], 'data')[0][1]
            options['general_data'] = general
            paths.append(Path(general))
    elif method == 'invspec':
        from backends.smb.smb.invspec_settings import DEFAULT_INVSPEC, validate_settings as validate_invspec
        if anchor is None and mode != 'expert_native':
            anchor = base
        for flag in INVSPEC_FLAGS:
            value = getattr(args, flag, None)
            key = flag.removeprefix('invspec_')
            if value is None:
                options[flag] = DEFAULT_INVSPEC[key]
            elif flag in INVSPEC_BOOL_FLAGS:
                options[flag] = bool(value)
            else:
                options[flag] = value
        validate_invspec({'mode': 'invspec', **{k.removeprefix('invspec_'): options[k] for k in INVSPEC_FLAGS}})
        if options['general_data']:
            general = pairs(['general=' + options['general_data']], 'data')[0][1]
            options['general_data'] = general
            paths.append(Path(general))
    elif method == 'pythafold':
        from backends.smb.smb.pythafold_settings import DEFAULT_PYTHAFOLD, validate_settings as validate_pythafold
        for flag in PYTHAFOLD_FLAGS:
            value = getattr(args, flag, None)
            key = flag.removeprefix('pythafold_')
            if value is None:
                options[flag] = DEFAULT_PYTHAFOLD[key]
            elif flag in PYTHAFOLD_BOOL_FLAGS:
                options[flag] = bool(value)
            else:
                options[flag] = value
        validate_pythafold({'mode': 'pythafold', **{k.removeprefix('pythafold_'): options[k] for k in PYTHAFOLD_FLAGS}})
        if options['general_data']:
            general = pairs(['general=' + options['general_data']], 'data')[0][1]
            options['general_data'] = general
            paths.append(Path(general))
    if cache is not None:
        if method not in SPECTRAL_FLOW_METHODS or not anchor:
            raise ValueError('--cads-gram-cache requires a CADS or InvSpec frozen anchor')
        cache = clean(cache)
        if cache.exists() and not cache.is_dir():
            raise ValueError('--cads-gram-cache must be a directory')
        if owner.is_relative_to(cache) or cache.is_relative_to(owner):
            raise ValueError('run overlaps --cads-gram-cache')
        options['cads_gram_cache'] = str(cache)
    if method in SPECTRAL_FLOW_METHODS:
        if anchor is not None:
            anchor = str(clean(anchor))
            if anchor != base:
                paths.append(Path(anchor))
        expected = 'anchor' if anchor else 'expert_native'
        if mode is not None and mode != expected:
            raise ValueError('--cads-anchor-mode anchor requires --cads-anchor-model, expert_native forbids it')
        positions = getattr(args, 'cads_max_positions', 32)
        if positions < 1:
            raise ValueError('--cads-max-positions must be positive')
        chosen_vp = explicit_vp or scope_policy.get('visual_policy') or scope_policy.get('cads_visual_policy', 'exclude_text_only')
        options.update(cads_anchor_mode=expected, cads_anchor_model=anchor,
                       cads_gram_mode=getattr(args, 'cads_gram_mode', 'paper_prompt_norm'),
                       cads_max_positions=positions,
                       cads_visual_policy=chosen_vp,
                       visual_policy=chosen_vp)
    else:
        if mode is not None or anchor is not None:
            raise ValueError('CADS anchor options require a CADS or InvSpec method')
        if method in VISUAL_POLICY_METHODS:
            chosen_vp = explicit_vp or scope_policy.get('visual_policy') or scope_policy.get('cads_visual_policy')
            if chosen_vp is not None:
                options['visual_policy'] = chosen_vp
    if any(owner.is_relative_to(p) or p.is_relative_to(owner) for p in paths):
        raise ValueError('output/run overlaps source checkpoint')
    data = dict(pairs(args.data or [], 'data'))
    if method in SAMPLES:
        if set(data) != {n for n,p in experts}: raise ValueError('one --data NAME=TRAIN_JSONL per expert required')
        if any(owner.is_relative_to(Path(p)) or Path(p).is_relative_to(owner) for p in data.values()):
            raise ValueError('run overlaps original calibration data')
    elif data or args.samples_per_expert is not None:
        raise ValueError('data-free method does not consume --data or --samples-per-expert')
    n = args.samples_per_expert if args.samples_per_expert is not None else SAMPLES.get(method, 0)
    if method in SAMPLES and n < 1: raise ValueError('sample count must be positive')
    if args.seed < 1: raise ValueError('seed must be positive')
    carrier = getattr(args,'wudi_output',None)
    alpha = getattr(args,'regmean_alpha',None)
    if method == 'regmean':
        if carrier: raise ValueError('RegMean now runs independently; remove --wudi-output')
        if alpha is None: alpha=0.1
        if not 0 <= alpha <= 1: raise ValueError('regmean-alpha must be in [0,1]')
    elif carrier is not None or alpha is not None:
        raise ValueError('--wudi-output/--regmean-alpha are only valid for regmean')
    return {'wudi_output':carrier, 'regmean_alpha':alpha, 'schema_version':1, 'method':method, 'base':base,
            'experts':[{'name':name,'path':path} for name,path in experts],
            'output':str(output), 'run':str(owner), 'data':data,
            'samples_per_expert':n, 'seed':args.seed, **options,
            'base_provenance':args.base_provenance,
            'confirm_shared_base':bool(args.confirm_shared_base),
            'parameter_scope_name':scope_name, 'parameter_scope_policy':scope_policy,
            'input_contract':'base_all_models',
            'scope':('e0_full_vlm_matched' if scope_selected('model.visual.blocks.0.attn.qkv.weight', {'dtype':'BF16'}) else 'language_only'),
            'profile':'qwen35_dense_vlm', 'business_evaluated':False}


def backend_for(method):
    method = ALIASES.get(method, method)
    if method == 'wudi': return 'pmb'
    if method == 'regmean': return 'smb'
    return 'smb' if method in {'esm','regmean-plusplus','modulefit',*SPECTRAL_FLOW_METHODS,'pythafold'} else 'empp' if method == 'expert-merging-plus' else 'pmb'


def _use_streaming_pmb_wudi(req):
    if req['method'] != 'wudi':
        return False
    pol = req.get('parameter_scope_policy') or {}
    if req.get('parameter_scope_name') in ('qwen35-moe', 'qwen-moe', 'qwen4-moe', 'qwen4-exp') or bool(pol.get('slice_3d_regex')):
        return True
    from core.checkpoint_audit.lora import is_lora_checkpoint_dir
    from core.checkpoint_audit.sparse_delta import is_sparse_delta_dir
    return any(is_lora_checkpoint_dir(e['path']) or is_sparse_delta_dir(e['path']) for e in req['experts'])


def config_for(req):
    backend = backend_for(req['method'])
    template = 'esm.json' if backend == 'smb' else 'online_pair.json'
    cfg = read(PACKAGE/'backends'/backend/'configs'/template)
    cfg['base_path'] = req['base']
    cfg['experts'] = [{'id':e['name'], 'role':e['name'], 'path':e['path']} for e in req['experts']]
    cfg['base_provenance'] = req['base_provenance'] or '用户显式确认共同父基座；本次只验证结构/词表，不证明训练谱系'
    # Compare actual tensor inventories by default; config/assets differences
    # are informational. Keep the explicit historical MTP inventory exception.
    cfg['compatibility'] = None
    cfg['scope'] = req['scope'] if backend == 'empp' else 'e0_full_vlm_matched'
    from core.parameter_scope import policy
    cfg['parameter_scope_policy'] = req.get('parameter_scope_policy') or policy(req['method'])
    if backend != 'empp': cfg['export_name'] = Path(req['output']).name
    if req['method'] == 'regmean' or (req['method'] == 'wudi' and not _use_streaming_pmb_wudi(req)):
        cfg['settings'] = {'dtype':'bfloat16','iterations':300,'scale':1.0,
                           'alpha':req.get('regmean_alpha',0.1)}
        cfg['wudi_output']=req.get('wudi_output')
        cfg['training_sources']=req['data']; cfg['seed']=req['seed']
        cfg['samples_per_domain']=req['samples_per_expert']
    elif backend == 'pmb':
        cfg['settings']['svc']['alpha'] = 1 / len(req['experts'])
        cfg['settings']['final_scale'] = 1.
        if req['method'] in COMBINATIONS:
            cfg['settings']['carrier_scale'] = 1 / len(req['experts']) if req['method'].startswith('mean-') else 1.
    else:
        cfg['training_sources'] = req['data']; cfg['seed'] = req['seed']
        cfg['samples_per_domain'] = req['samples_per_expert']
        model_config = Path(req['base']) / 'config.json'
        if model_config.is_file():
            raw_cfg = read(model_config)
            text_cfg = raw_cfg.get('text_config') if isinstance(raw_cfg.get('text_config'), dict) else raw_cfg
            context = text_cfg.get('max_position_embeddings')
            if context is not None:
                reserve = 512 if backend == 'empp' else 0
                cfg['settings']['max_input_tokens'] = context - reserve
        if backend == 'smb': cfg['sampling_pool_per_domain'] = req['samples_per_expert']
        else:
            cfg['settings']['task_weights'] = {e['name']:1. for e in req['experts']}
            cfg['settings']['max_new_tokens'] = 512
    if req['method'] in ('esm', 'regmean-plusplus', 'modulefit', *SPECTRAL_FLOW_METHODS, 'pythafold'):
        cfg['sample_seed_mode'] = req.get('sample_seed_mode', 'role_hash')
        cfg['parameter_scope_name'] = req.get('parameter_scope_name', 'with-vision')
        if req.get('use_response'):
            cfg['settings']['input_mode'] = 'image_question_with_response'
    if 'visual_policy' in req and req['visual_policy'] is not None:
        cfg['visual_policy'] = req['visual_policy']
    if req['method'] == 'modulefit':
        pol = cfg['parameter_scope_policy']
        stages = list(pol.get('modulefit_stages', ['linear', 'attention', 'ffn', 'block']))
        cfg['settings']['modulefit'] = {
            'steps': int(req['modulefit_steps']) if req.get('modulefit_steps') is not None else int(pol.get('modulefit_steps', 100)),
            'lr': float(req['modulefit_lr']) if req.get('modulefit_lr') is not None else float(pol.get('modulefit_lr', 2e-6)),
            'block_lr': float(req['modulefit_block_lr']) if req.get('modulefit_block_lr') is not None else float(pol.get('modulefit_block_lr', 1e-6)),
            'lr_decay_every': int(pol.get('modulefit_lr_decay_every', 100)),
            'lr_multiplier': float(pol.get('modulefit_lr_multiplier', 0.5)),
            'stages': stages,
            'token_chunk': 65536,
        }
    if req['method'] in CADS_METHODS:
        from backends.smb.smb.cads_settings import resolve_settings
        c_opts = {name: req['cads_' + name] for name in ('gram_mode', 'anchor_mode', 'anchor_model', 'visual_policy')
                  if 'cads_' + name in req}
        if 'visual_policy' in req and 'visual_policy' not in c_opts:
            c_opts['visual_policy'] = req['visual_policy']
        if 'cads_max_positions' in req:
            c_opts['max_positions_per_prompt'] = req['cads_max_positions']
        if 'cads_gram_cache' in req:
            c_opts['gram_cache_dir'] = req['cads_gram_cache']
        c_opts.update({k.removeprefix('calibflow_'): req[k] for k in CALIBFLOW_FLAGS if k in req})
        cfg['settings']['cads_flow'] = resolve_settings({'cads_flow': c_opts}, req['method'], base_path=req['base'])
    if req['method'] == 'invspec':
        from backends.smb.smb.invspec_settings import resolve_settings as resolve_invspec
        i_opts = {name: req['cads_' + name] for name in ('gram_mode', 'anchor_mode', 'anchor_model', 'visual_policy')
                  if 'cads_' + name in req}
        if 'visual_policy' in req and 'visual_policy' not in i_opts:
            i_opts['visual_policy'] = req['visual_policy']
        if 'cads_max_positions' in req:
            i_opts['max_positions_per_prompt'] = req['cads_max_positions']
        if 'cads_gram_cache' in req:
            i_opts['gram_cache_dir'] = req['cads_gram_cache']
        i_opts.update({k.removeprefix('invspec_'): req[k] for k in INVSPEC_FLAGS if k in req})
        cfg['settings']['invspec'] = resolve_invspec({'invspec': i_opts}, base_path=req['base'])
    if req['method'] == 'pythafold':
        from backends.smb.smb.pythafold_settings import resolve_settings as resolve_pythafold
        p_opts = {k.removeprefix('pythafold_'): req[k] for k in PYTHAFOLD_FLAGS if k in req}
        if 'visual_policy' in req and req['visual_policy'] is not None:
            p_opts['visual_policy'] = req['visual_policy']
        cfg['settings']['pythafold'] = resolve_pythafold({'pythafold': p_opts})
    return cfg


SUPPORTED_BASE_ARCHITECTURES = {
    ('qwen3_5', ('Qwen3_5ForConditionalGeneration',)): 'qwen35_dense_vlm',
    ('gemma4_unified', ('Gemma4UnifiedForConditionalGeneration',)): 'gemma4_dense_vlm',
    ('gemma4', ('Gemma4ForConditionalGeneration',)): 'gemma4_dense_vlm',
    ('gemma4_text', ('Gemma4ForCausalLM',)): 'gemma4_dense_vlm',
    ('qwen3_5_moe', ('Qwen3_5MoeForConditionalGeneration',)): 'qwen35_moe_vlm',
    ('qwen3_vl_moe', ('Qwen3VLMoeForConditionalGeneration',)): 'qwen3_vl_moe_vlm',
    ('qwen3_moe', ('Qwen3MoeForCausalLM',)): 'qwen3_moe_causal',
    ('qwen2_moe', ('Qwen2MoeForCausalLM',)): 'qwen2_moe_causal',
    ('qwen4_moe', ('Qwen4MoeForConditionalGeneration',)): 'qwen4_moe_vlm',
    ('qwen4_exp', ('Qwen4ExpForConditionalGeneration',)): 'qwen4_exp_vlm',
}


def resolved_config(req):
    """Header-only audit selection. Never silently drop any non-MTP weights."""
    backend = backend_for(req['method'])
    from core.checkpoint_audit.checkpoints import Checkpoint, load_inputs, open_expert_checkpoint
    cfg = config_for(req)
    base_reader = Checkpoint(req['base'])
    readers = [base_reader, *(open_expert_checkpoint(e['path'], base_reader) for e in req['experts'])]
    # Base selects the supported runtime adapter; expert configs do not gate
    # tensor matching or parameter selection.
    base_sig = (base_reader.config.get('model_type'), tuple(base_reader.config.get('architectures') or ()))
    profile = SUPPORTED_BASE_ARCHITECTURES.get(base_sig)
    if profile is None:
        raise ValueError(
            f'unsupported base architecture {base_sig!r}; supported bases: '
            f'{sorted(SUPPORTED_BASE_ARCHITECTURES)}'
        )
    req['profile'] = profile
    mtp = {k for k in base_reader.specs if k.startswith('mtp.')}
    if (profile == 'qwen35_dense_vlm' and mtp
            and all((not getattr(r, 'is_virtual_delta', getattr(r, 'is_lora', False))) and (not any(k.startswith('mtp.') for k in r.specs)) for r in readers[1:])):
        cfg['compatibility'] = {'profile':'qwen35_base_io_v1','input_contract':'base_all_models',
            'mtp_policy':'copy_base_exclude_from_merge','expected_shared_tensors':len(base_reader.specs)-len(mtp),
            'expected_base_mtp_tensors':len(mtp)}
    load_inputs(cfg)  # exhaustive checkpoint inventory / tensor shape check
    for p in req['data'].values():
        if not Path(p).is_file(): raise FileNotFoundError('calibration input unavailable: '+p)
    return cfg


def environment(owner=None):
    env = dict(os.environ)
    env.pop('CUDA_VISIBLE_DEVICES', None)  # CLI IDs always PHYSICAL IDs
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env.pop('PYTHONPATH', None)
    if owner is not None:
        # Any generated runtime caches/scratch belong to this new run, not the
        # source checkpoints, author's machine, or another baseline's directory.
        for key,rel in {'TMPDIR':'tmp','HF_HOME':'cache/huggingface','TORCH_HOME':'cache/torch',
                        'XDG_CACHE_HOME':'cache/xdg'}.items():
            path=clean(Path(owner)/rel);path.mkdir(parents=True,exist_ok=True);env[key]=str(path)
    return env


def child(req, operation, extra=()):
    backend = backend_for(req['method']); root = Path(req['run'])/'state'
    return [sys.executable, '-B', '-m', backend, operation, '--run', str(root), *extra]


def stage(req, label, operation, extra=()):
    owner = Path(req['run']); backend = backend_for(req['method'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = owner/'logs'/(stamp+'-'+label+'.log'); path.parent.mkdir(exist_ok=True)
    command = child(req, operation, extra)
    emit('stage_start', stage=label, log=str(path), command=command)
    with path.open('x') as stream:
        stage_env = environment(owner)
        if backend == 'smb':
            # PPU Triton links temporary ELF objects on the host filesystem.
            stage_env['TMPDIR'] = '/tmp'
        proc = subprocess.Popen(command, cwd=PACKAGE/'backends'/backend, env=stage_env,
                                stdout=stream, stderr=subprocess.STDOUT)
        immutable(owner/'events'/(stamp+'-'+label+'-start.json'),
                  {'stage':label, 'pid':proc.pid, 'log':str(path), 'command':command})
        code = proc.wait()
    immutable(owner/'events'/(stamp+'-'+label+'-end.json'), {'stage':label,'exit_code':code,'log':str(path)})
    if code: raise RuntimeError(f'{label} failed (exit {code}); read {path}; no deletion or automatic restart')
    emit('stage_complete', stage=label, log=str(path))


def native_command(req, scratch, num_gpus=1):
    if num_gpus < 1:
        raise ValueError('At least one GPU required')
    work = Path(scratch) / 'work'
    if req['method'] == 'wudi':
        return [sys.executable, '-u', str(WUDI / 'runner.py'), '--base', req['base'],
                '--experts', *[e['path'] for e in req['experts']],
                '--output_path', req['output'], '--tmp_dir', str(work), '--num_gpus', str(num_gpus),
                '--torch_dtype', 'bfloat16', '--iter_num', '300', '--scaling_coefficient', '1.0']
    if req['method'] == 'regmean':
        return [sys.executable, '-u', str(REGMEAN / 'runner.py'), '--config', str(work / 'config.json'), '--num-gpus', str(num_gpus)]
    raise ValueError('native runner only supports wudi/regmean')


def prepare_inputs(req, scratch):
    if req['method'] == 'wudi':
        return
    import random
    if str(REGMEAN) not in sys.path:
        sys.path.insert(0, str(REGMEAN))
    from regmean_data import messages
    work = Path(scratch) / 'work'
    (work / 'samples').mkdir(parents=True, exist_ok=False)
    for i, e in enumerate(req['experts']):
        path = Path(req['data'][e['name']])
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        chosen = sorted(random.Random(req['seed']).sample(range(len(rows)), req['samples_per_expert']))
        records = []
        for index in chosen:
            row = rows[index]
            messages(row)
            for image in row.get('images', []):
                if not Path(image).is_file():
                    raise FileNotFoundError(image)
            records.append({'source': str(path), 'line_number': index,
                            'source_sha256': hashlib.sha256(raw).hexdigest(),
                            'reference_answer_consumed': False, 'row': row})
        (work / 'samples' / f'expert_{i}.jsonl').write_text(
            ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in records), encoding='utf-8')
    cfg = {'base': req['base'], 'experts': [e['path'] for e in req['experts']],
           'wudi_output': req['wudi_output'], 'output': req['output'], 'work': str(work),
           'input_mode': 'image_question_only', 'alpha': req['regmean_alpha'],
           'seed': req['seed'], 'samples_per_expert': req['samples_per_expert']}
    (work / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')


def verify_output_specs(req, base_specs, output_specs):
    expected = set(base_specs)
    actual = set(output_specs)
    if req['method'] == 'wudi' and req.get('parameter_scope_policy', {}).get('allow_omit_mtp_export', True):
        expected = {key for key in expected if not key.startswith('mtp.')}
        actual = {key for key in actual if not key.startswith('mtp.')}
    if expected != actual:
        raise ValueError(f'Output parameter keys differ from Base: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}')
    for key in sorted(expected):
        if base_specs[key]['shape'] != output_specs[key]['shape']:
            raise ValueError('Output shape mismatch: ' + key)


def verify_output(req):
    import torch
    from safetensors import safe_open
    from core.checkpoint_audit.checkpoints import Checkpoint
    base = Checkpoint(req['base'])
    out = Checkpoint(req['output'])
    verify_output_specs(req, base.specs, out.specs)
    marker = 'wudi_run_manifest.json' if req['method'] == 'wudi' else 'regmean_run_manifest.json'
    if not (Path(req['output']) / marker).is_file():
        raise ValueError('Runner completion manifest missing')
    paths = sorted(Path(req['output']).glob('*.safetensors'))
    for path in paths:
        with safe_open(str(path), framework='pt', device='cpu') as h:
            for key in h.keys():
                if req['method'] == 'wudi' and key.startswith('mtp.'):
                    continue
                if not torch.isfinite(h.get_tensor(key)).all():
                    raise ValueError('Non-finite output: ' + key)
    records = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(block)
        records[path.name] = {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}
    return {'tensor_count': len(out.specs), 'files': records, 'inference_smoke_tested': False}


def run_native(req, devices):
    if not devices or len(set(devices)) != len(devices) or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError('Specify one or more distinct nonnegative physical GPU IDs')
    owner = Path(req['run'])
    state = owner / 'state'
    state.mkdir(exist_ok=True)
    (owner / 'logs').mkdir(exist_ok=True)
    (owner / 'events').mkdir(exist_ok=True)
    if (owner / 'DELIVERY.json').exists():
        actual = verify_output(req)
        if actual != json.loads((state / 'verified.json').read_text()):
            raise ValueError('Delivered checkpoint changed')
        emit('ALREADY_DELIVERED', method=req['method'], output=req['output'])
        return
    if (state / 'started.json').exists() and not (state / 'runner_complete.json').exists():
        raise ValueError('Earlier launch has no success receipt; inspect logs/processes. No automatic duplicate merge.')
    if not (state / 'runner_complete.json').exists():
        scratch = Path(tempfile.mkdtemp(prefix='baseline-' + req['method'] + '-', dir=tempfile.gettempdir()))
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        for key, name in {'TMPDIR': 'tmp', 'HF_HOME': 'huggingface', 'TORCH_HOME': 'torch', 'XDG_CACHE_HOME': 'cache'}.items():
            dest = scratch / name
            dest.mkdir()
            env[key] = str(dest)
        env.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        probe_env = dict(env)
        probe_env.pop('CUDA_VISIBLE_DEVICES', None)
        try:
            subprocess.run([sys.executable, '-B', str(PACKAGE / 'core/resource_probe.py'), '--config',
                            str(owner / 'config.json'), '--method', req['method'],
                            '--gpus', ','.join(map(str, devices))], env=probe_env, check=True)
            from core.checkpoint_audit.checkpoints import Checkpoint
            b = Checkpoint(req['base'])
            import math
            weights = sum(math.prod(v['shape']) * 2 for v in b.specs.values())
            need = weights * (len(req['experts']) + 2)
            if req['method'] == 'regmean':
                need += sum(v['shape'][1] ** 2 * 4 for v in b.specs.values() if len(v['shape']) == 2) * len(req['experts'])
            if shutil.disk_usage(scratch).free < need:
                raise ValueError('Insufficient scratch capacity')
            if shutil.disk_usage(owner).free < weights * 1.15 + 8 * 1024 ** 3:
                raise ValueError('Insufficient output filesystem space')
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, devices))
            prepare_inputs(req, scratch)
            cmd = native_command(req, scratch, len(devices))
            immutable(state / '_PREPARED.json', {'method': req['method']})
            immutable(state / 'started.json', {'command': cmd, 'scratch': str(scratch), 'physical_gpus': devices})
            immutable(owner / 'events/01-merge-start.json', {'stage': 'merge', 'command': cmd, 'scratch': str(scratch)})
            emit('stage_start', method=req['method'], command=cmd, log=str(owner / 'logs/merge.log'))
            with (owner / 'logs/merge.log').open('x') as log:
                subprocess.run(cmd, cwd=WUDI if req['method'] == 'wudi' else REGMEAN, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            immutable(state / 'runner_complete.json', {'returncode': 0})
            immutable(owner / 'events/02-merge-complete.json', {'stage': 'merge', 'exit_code': 0})
        except BaseException:
            if not (state / 'started.json').exists():
                shutil.rmtree(scratch)
            raise
    scratch = Path(json.loads((state / 'started.json').read_text())['scratch'])
    verification = verify_output(req)
    immutable(state / 'verified.json', verification)
    selection = {}
    for path in (scratch / 'work/samples').glob('*.jsonl'):
        with path.open(encoding='utf-8') as records:
            selection[path.name] = [{k: v for k, v in json.loads(line).items() if k != 'row'}
                                    for line in records if line.strip()]
    immutable(state / 'calibration_selection.json', selection)
    immutable(owner / 'DELIVERY.json', {'method': req['method'], 'output': req['output'],
                                        'request_sha256': sha(owner / 'request.json'), 'package_sha256': package_identity(),
                                        'status': 'CHECKPOINT_VERIFIED_NOT_INFERENCE_SMOKE_TESTED', 'business_evaluated': False,
                                        'inference_smoke_tested': False})
    if scratch.parent == Path(tempfile.gettempdir()) and scratch.name.startswith('baseline-' + req['method'] + '-'):
        shutil.rmtree(scratch)
    emit('DELIVERED', method=req['method'], model=req['output'], business_evaluated=False, inference_smoke_tested=False)


def execute(req, devices):
    owner = Path(req['run']); root = owner/'state'; method = req['method']
    if method == 'regmean' or (method == 'wudi' and not _use_streaming_pmb_wudi(req)):
        return run_native(req, devices)
    backend = backend_for(method); first = 'cuda:'+str(devices[0])
    # Preflight cannot be bypassed on resume. Hardware inventory is checked before
    # model loading, independently of per-backend disk and numerical guards.
    probe = [sys.executable, '-B', str(PACKAGE/'core/resource_probe.py'), '--config',str(owner/'config.json'),
             '--method',method,'--gpus',','.join(map(str, devices))]
    subprocess.run(probe, cwd=PACKAGE, env=environment(owner), check=True)
    if not (root/'_PREPARED.json').is_file():
        if root.exists(): raise ValueError('partial prepare exists; do not overwrite/resample: '+str(root))
        extra = ['--config', str(owner/'config.json')]
        if backend != 'empp': extra += ['--method',COMBINATIONS.get(method, method)]
        if backend == 'smb': extra += ['--confirm-profile']
        stage(req,'prepare','prepare',extra)
        if backend == 'empp':
            import shutil
            required = read(root/'run.json')['audit']['space_for_merge_bytes']
            if shutil.disk_usage(root).free < required:
                raise OSError(f'Teacher caches and export require {required / 1024**3:.1f} GiB')
    if backend == 'pmb':
        stage(req,'doctor','doctor',['--device',first])
        stage(req,'merge','merge',['--gpus',','.join(map(str,devices))])
        stage(req,'verify','verify')
    elif backend == 'smb':
        # Preserve block order; parallelize experts/operators inside each block.
        stage(req,'doctor','doctor',['--device',first])
        stage(req,'merge','merge',['--gpus',','.join(map(str,devices))])
        stage(req,'verify','verify')
    else:
        # Each wave has at most one full teacher on each selected GPU.
        names = [e['name'] for e in req['experts']]
        for lo in range(0,len(names),len(devices)):
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                futures = [pool.submit(stage,req,'teacher-'+name,'teacher',
                                       ['--role',name,'--device','cuda:'+str(gpu)])
                           for name,gpu in zip(names[lo:lo+len(devices)],devices)]
                for f in futures: f.result()
        stage(req,'doctor','doctor',['--device',first])
        for s in ('stage1','stage2'): stage(req,s,'train',['--stage',s,'--device',first])
        stage(req,'verify-sources','verify-sources')
        output = ['--output',req['output'],'--stage','stage2']
        stage(req,'export','export',output); stage(req,'verify','verify',output)
    receipt = {}
    manifest = Path(req['output']) / 'merge_manifest.json'
    if backend == 'smb' and manifest.is_file():
        immutable(owner/'merge_manifest.json', read(manifest))
        receipt['merge_manifest_sha256'] = sha(owner/'merge_manifest.json')
    immutable(owner/'DELIVERY.json', {**receipt, 'method':method,'output':req['output'],
              'request_sha256':sha(owner/'request.json'), 'package_sha256':package_identity(),
              'status':'ENGINEERING_VERIFIED_READY_FOR_USER_EVALUATION',
              'business_evaluated':False,'insight_validated':False})
    emit('DELIVERED', method=method, model=req['output'], business_evaluated=False)


@contextmanager
def run_lock(owner):
    with (owner/'.unified.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(stream, fcntl.LOCK_UN)


def status(owner):
    req = read(owner/'request.json')['request']
    events = sorted((owner/'events').glob('*.json'))
    latest = [read(p) for p in events[-8:]]
    emit('STATUS_READ_ONLY', method=req['method'], run=str(owner), output=req['output'],
         prepared=(owner/'state/_PREPARED.json').is_file(),
         delivery=(owner/'DELIVERY.json').is_file(), latest_events=latest,
         note='events/markers only; not checksum verification or proof a PID is currently alive')


def add_calibration_options(parser):
    parser.add_argument('--general-data', help='Zero-target Base general-anchor prompt JSONL (CalibFlow, InvSpec, PythaFold)')
    parser.add_argument('--lambda-gen', type=float)
    parser.add_argument('--general-samples', type=int)
    parser.add_argument('--calibflow-reweight-mode', choices=('smooth_tanh', 'hard_clip', 'none'))
    parser.add_argument('--calibflow-time-horizon', type=float)
    parser.add_argument('--calibflow-gamma-max', type=float)
    parser.add_argument('--calibflow-tau', type=float)
    parser.add_argument('--calibflow-min-scale', type=float)
    parser.add_argument('--calibflow-init-mode', choices=('sum', 'mean', 'zero'))
    parser.add_argument('--calibflow-trust-cap', type=float)
    parser.add_argument('--calibflow-moe-lambda-ratio', type=float)
    # InvSpec options (Single-Cholesky RDR-8 Invariant Rational Spectral Flow)
    parser.add_argument('--invspec-solver', choices=('rdr8_f64', 'rdr8_f32', 'cram3', 'cholesky', 'chol64'))
    parser.add_argument('--invspec-init-mode', choices=('zero', 'mean', 'uniform_mean'))
    parser.add_argument('--invspec-time-horizon', type=float)
    parser.add_argument('--invspec-tikhonov-tau', type=float)
    parser.add_argument('--invspec-tikhonov-mode', choices=('quad_f64', 'quad_f32', 'linear_f64', 'linear_f32'))
    parser.add_argument('--invspec-tikhonov-mix', type=float)
    parser.add_argument('--invspec-project-proxy', type=int, choices=(0, 1))
    parser.add_argument('--invspec-beta-energy', type=float)
    parser.add_argument('--invspec-energy-deadzone', type=float)
    parser.add_argument('--invspec-inv-energy-min', type=float)
    parser.add_argument('--invspec-inv-energy-max', type=float)
    parser.add_argument('--invspec-rho-gen', type=float)
    parser.add_argument('--invspec-lambda-iso', type=float)
    parser.add_argument('--invspec-alpha-override', type=float)
    parser.add_argument('--invspec-conorm', type=int, choices=(0, 1))
    parser.add_argument('--invspec-consensus-anchor', type=int, choices=(0, 1))
    parser.add_argument('--invspec-scale-anchor-mode', choices=('proportional', 'fixed'))
    parser.add_argument('--invspec-use-struct-gate', type=int, choices=(0, 1))
    parser.add_argument('--invspec-use-dedup', type=int, choices=(0, 1))
    parser.add_argument('--invspec-max-dstar-ratio', type=float)
    # PythaFold options (Zero-Gram Foldable Pythagorean Block Transport)
    parser.add_argument('--pythafold-loss-mode', choices=('proj_decoupled', 'mse'))
    parser.add_argument('--pythafold-basis-mode', choices=('uncentered', 'centered'))
    parser.add_argument('--pythafold-steps', type=int)
    parser.add_argument('--pythafold-vis-steps', type=int)
    parser.add_argument('--pythafold-lr', type=float)
    parser.add_argument('--pythafold-scalar-lr-mult', type=float)
    parser.add_argument('--pythafold-batch-per-dom', type=int)
    parser.add_argument('--pythafold-lora-rank', type=int)
    parser.add_argument('--pythafold-use-scalar', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-use-channel', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-adapt-norms', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-mid-weight', type=float)
    parser.add_argument('--pythafold-rho-gen', type=float)
    parser.add_argument('--pythafold-eta-traj', type=float)
    parser.add_argument('--pythafold-eta-gen', type=float)
    parser.add_argument('--pythafold-gamma-orth', type=float)
    parser.add_argument('--pythafold-auto-pd-gen-scale', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-basis-norm-cap', type=float)
    parser.add_argument('--pythafold-trust-mu', type=float)
    parser.add_argument('--pythafold-use-struct-gate', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-use-dedup', type=int, choices=(0, 1))
    parser.add_argument('--pythafold-init-energy-beta', type=float)
    parser.add_argument('--pythafold-init-trust-cap', type=float)
    parser.add_argument('--pythafold-offload-targets-cpu', type=int, choices=(0, 1))
    parser.add_argument('--cads-gram-cache', help='Shared frozen-carrier Gram cache directory')
    parser.add_argument('--sample-seed-mode', choices=('role_hash', 'position', 'legacy'),
                        help='SMB sample seed and order: role hash (default), positional seed, or original positional reservoir')
    parser.add_argument('--use-response', action='store_true',
                        help='Consume specialist response text / token IDs from calibration JSONLs during SMB forward replay')
    parser.add_argument('--modulefit-lr', type=float, default=None,
                        help='ModuleFit attention/FFN initial learning rate (default: 2e-6)')
    parser.add_argument('--modulefit-block-lr', type=float, default=None,
                        help='ModuleFit block-stage initial learning rate (default: 1e-6)')
    parser.add_argument('--modulefit-steps', type=int, default=None,
                        help='ModuleFit optimization steps per stage (default: 100)')
    parser.add_argument('--visual-policy', choices=VISUAL_POLICIES, default=None,
                        help='Visual tower merge policy across RegMean++, ModuleFit, CADS-Flow, InvSpec, and PythaFold')
    parser.add_argument('--cads-gram-mode', choices=('paper_prompt_norm', 'pooled_all_token'), default='paper_prompt_norm')
    parser.add_argument('--cads-max-positions', type=int, default=32)
    parser.add_argument('--cads-anchor-model', help='Frozen activation carrier checkpoint (implies anchor mode)')
    parser.add_argument('--cads-anchor-mode', choices=('expert_native', 'anchor'))
    parser.add_argument('--cads-visual-policy', choices=VISUAL_POLICIES, default=None,
                        help='Alias for --visual-policy (default for CADS-Flow/InvSpec/PythaFold: exclude_text_only)')


def main():
    parser = argparse.ArgumentParser(description='统一 N 专家 baseline：一个请求、一个最终模型；不迁移旧运行')
    sub = parser.add_subparsers(dest='command', required=True)
    for op in ('plan','run'):
        p = sub.add_parser(op)
        p.add_argument('--method',required=True); p.add_argument('--base',required=True)
        p.add_argument('--expert',action='append'); p.add_argument('--experts-json')
        p.add_argument('--output',required=True); p.add_argument('--dataset','--data',dest='data',action='append')
        p.add_argument('--samples-per-expert',type=int); p.add_argument('--seed',type=int,default=42)
        add_calibration_options(p)
        p.add_argument('--base-provenance',default=''); p.add_argument('--confirm-shared-base',action='store_true')
        p.add_argument('--wudi-output',help='Deprecated: RegMean no longer consumes WUDI checkpoints')
        p.add_argument('--regmean-alpha',type=float,help='RegMean off-diagonal multiplier (default 0.1)')
        p.add_argument('--gpus',default='0')
        p.add_argument('--parameter-scope', default='with-vision', help="Scope preset ('with-vision' or 'without-vision') or path to custom scope directory/JSON")
    p = sub.add_parser('resume'); p.add_argument('--run',required=True); p.add_argument('--gpus',required=True)
    p = sub.add_parser('status'); p.add_argument('--run',required=True)
    sub.add_parser('verify-package')
    args = parser.parse_args()
    emit('purpose',purpose='统一配置生成同基座 N 专家 baseline 模型',stage='baseline_not_E1_or_E2',
         supports='提供可复核的外部合并对照；工程完成不等于业务有效或 rubric insight 验证',operation=args.command)
    identity = package_identity()
    if args.command == 'verify-package': emit('PACKAGE_VERIFIED',sha256=identity); return
    if args.command in ('plan','run'):
        req = request(args); devices = gpus(args.gpus)
        if args.command == 'plan':
            emit('PLAN_ONLY_NO_WRITES',request=req,backend=backend_for(req['method']),
                 settings=config_for(req)['settings'],physical_gpus=devices,
                 checkpoints_not_audited=True); return
        if not req['confirm_shared_base']: raise ValueError('run requires --confirm-shared-base; structural equality is not provenance')
        cfg = resolved_config(req)
        owner = Path(req['run']); owner.mkdir(parents=True, exist_ok=False)
        immutable(owner/'request.json',{'request':req,'package_sha256':identity,'config_sha256':digest(cfg)})
        immutable(owner/'config.json',cfg)
    else:
        owner = clean(args.run)
        if not (owner/'request.json').is_file(): raise ValueError('run request.json missing')
        if args.command == 'status': status(owner); return
        bound = read(owner/'request.json'); req = bound['request']; devices=gpus(args.gpus)
        if req['run'] != str(owner) or bound['package_sha256'] != identity or digest(read(owner/'config.json')) != bound['config_sha256']:
            raise ValueError('request/config/package changed; cannot resume')
    from core.parameter_scope import activate
    activate(req['parameter_scope_policy'])
    with run_lock(owner): execute(req,devices)


if __name__ == '__main__':
    try: main()
    except Exception as error:
        emit('UNIFIED_BASELINE_STOP',error_type=type(error).__name__,error=str(error),
             old_runs_modified=False,insight_validated=False)
        raise

"""Fresh source audit, data freeze and reproducible stage identity."""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil

from core.checkpoint_audit.checkpoints import FLOAT_DTYPES, load_inputs
from core.checkpoint_audit.util import validate_output
from .common import code_identity, digest, event, family, read, sha, write
from .data import check_images, sample_source


def validate_config(cfg):
    if 'parameter_scope_policy' in cfg:
        import sys
        package = str(Path(__file__).resolve().parents[3])
        if package not in sys.path:
            sys.path.insert(0, package)
        from core.parameter_scope import activate
        activate(cfg['parameter_scope_policy'])
    if cfg.get('scope') not in {'e0_full_vlm_matched', 'language_only'}:
        raise ValueError('unsupported explicit merge scope')
    if set(cfg.get('training_sources', {})) != {e['role'] for e in cfg['experts']}:
        raise ValueError('two task-partitioned training sources required')
    if type(cfg.get('samples_per_domain')) is not int or cfg['samples_per_domain'] < 1:
        raise ValueError('samples_per_domain must be positive')
    settings = cfg['settings']
    if settings['dtype'] != 'bfloat16' or settings['attention'] != 'eager':
        raise ValueError('online adapter requires audited BF16/eager profile')
    if settings['stage2_initialization'] != 'prior' or not settings['saved_tensors_cpu_offload']:
        raise ValueError('unsupported initialization/offload policy')
    if settings['input_mode'] not in {'prompt_only', 'teacher_rollout'}:
        raise ValueError('unlabeled prompt or expert-generated continuation only')
    if not 0 < settings['prior'] < 1:
        raise ValueError('prior must be inside sigmoid range')
    for name in ('learning_rate', 'temperature', 'budget_ratio', 'max_pixels', 'max_input_tokens',
                 'max_new_tokens', 'epochs', 'patience', 'accumulation', 'cpu_threads', 'max_shard_bytes'):
        if not math.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError('invalid setting: ' + name)
    if set(settings['task_weights']) != {e['role'] for e in cfg['experts']} or any(
            not math.isfinite(v) or v <= 0 for v in settings['task_weights'].values()):
        raise ValueError('positive task weights required')
    for name in ('gamma', 'kappa', 'hidden_weight', 'weight_decay'):
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError('invalid nonnegative setting: ' + name)
    if not cfg.get('base_provenance'):
        raise ValueError('record parent-base evidence and its limitations')


def selected(key, spec, scope):
    import sys
    root=str(Path(__file__).resolve().parents[3])
    if root not in sys.path: sys.path.insert(0,root)
    from core.parameter_scope import selected as shared_selected
    if scope == 'language_only' and re.match(r'^(?:model\.)?visual\.', key):
        return False
    return shared_selected(key, spec)


def snapshots(readers, hash_weights):
    reports = []
    for reader in readers:
        identity = reader.identity(False)
        if hash_weights:
            identity['weight_sha256'] = {}
            names = sorted(set(reader.weight_map.values()))
            for index, name in enumerate(names):
                event('hash_source_shard', path=str(reader.root), done=index + 1, total=len(names))
                identity['weight_sha256'][name] = sha(reader.root / name)
        reports.append(identity)
    return reports


def prepare(config, directory):
    cfg = read(config); validate_config(cfg)
    source_paths = [cfg['base_path'], *(e['path'] for e in cfg['experts']),
                    *cfg['training_sources'].values()]
    root = validate_output(directory, source_paths)
    # Dependencies are checked before any expensive scan. No old E0/E1 run dependency.
    for path in cfg['training_sources'].values():
        if not Path(path).is_file():
            raise FileNotFoundError('training input unavailable: ' + path)
    readers = load_inputs(cfg)
    rows = [{'key': key, 'shape': spec['shape'], 'numel': math.prod(spec['shape']),
             'family': family(key), 'merge': selected(key, spec, cfg['scope'])}
            for key, spec in sorted(readers[0].specs.items())]
    if not any(r['merge'] for r in rows):
        raise ValueError('empty scope')
    expected_families = ('language', 'vision', 'merger') if cfg['scope'] == 'e0_full_vlm_matched' else ('language',)
    if any(not any(r['merge'] and r['family'] == group for r in rows) for group in expected_families):
        raise ValueError('missing selected language/vision/merger family; tensor naming/scope requires review')
    ancestor = root.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    disk = shutil.disk_usage(ancestor)
    projected_weights = sum(r['numel'] * 2 for r in rows)
    # One final model + bounded teacher cache + atomic staging headroom.
    text_cfg = readers[0].config.get('text_config', {})
    vocab, hidden = text_cfg['vocab_size'], text_cfg['hidden_size']
    root.mkdir(parents=True)
    write(root / 'config.used.json', cfg)
    source_identity = snapshots(readers, True)
    samples, source_data = [], {}
    for offset, role in enumerate(tuple(e['role'] for e in cfg['experts'])):
        selected_rows, meta = sample_source(cfg['training_sources'][role], role,
                                           cfg['samples_per_domain'], cfg['seed'] + offset)
        samples.extend(selected_rows); source_data[role] = meta
    all_hashes = [h for row in samples for h in row['image_sha256'].values()]
    if len(all_hashes) != len(set(all_hashes)):
        raise ValueError('duplicate image bytes across calibration tasks')
    from transformers import AutoProcessor
    from .data import encode
    processor = AutoProcessor.from_pretrained(cfg['base_path'], local_files_only=True)
    prompt_lengths = {r['id']: int(encode(processor, r, cfg['settings'])['input_ids'].shape[1]) for r in samples}
    cache_tokens = sum(prompt_lengths.values()) + len(samples) * cfg['settings']['max_new_tokens']
    required = projected_weights * 2 + cache_tokens * (vocab + hidden) * 4 + 40 * 1024**3
    audit = {'models': source_identity, 'scope': rows,
             'compatibility': readers[0].compatibility_report,
             'selected_by_family': {f: sum(r['merge'] and r['family'] == f for r in rows)
                                    for f in ('language', 'vision', 'merger')},
             'projected_bf16_weight_GiB': projected_weights / 1024**3,
             'disk_free_GiB': disk.free / 1024**3,
             'source_data': source_data, 'prompt_lengths': prompt_lengths, 'space_for_merge_bytes': required}
    state = {'config': cfg, 'audit': audit, 'samples': samples, 'code_identity': code_identity(),
             'status': 'PREPARED_NOT_GPU_TESTED_NOT_BUSINESS_EVALUATED'}
    state['run_id'] = digest(state)
    write(root / 'run.json', state)
    write(root / '_PREPARED.json', {'run_id': state['run_id'], 'run_sha256': sha(root / 'run.json')})
    event('prepared', run=str(root), run_id=state['run_id'], samples=len(samples),
          selected=audit['selected_by_family'])
    return state


def load_run(root, check_sources=True):
    root = Path(root).resolve(strict=True)
    marker, run = read(root / '_PREPARED.json'), read(root / 'run.json')
    if marker['run_sha256'] != sha(root / 'run.json') or marker['run_id'] != run['run_id']:
        raise ValueError('prepared run hash mismatch')
    unbound = {k: v for k, v in run.items() if k != 'run_id'}
    if digest(unbound) != run['run_id'] or run['code_identity'] != code_identity():
        raise ValueError('experiment identity/code changed; prepare a fresh run')
    validate_config(run['config'])
    if check_sources:
        readers = load_inputs(run['config'])
        now = snapshots(readers, False)
        for saved, actual in zip(run['audit']['models'], now):
            saved = saved | {'weight_sha256': None}
            if saved != actual:
                raise ValueError('source metadata/file stats changed; fresh full audit required')
        check_images(run['samples'])
    return run


def verify_sources(root):
    run = load_run(root)
    current = snapshots(load_inputs(run['config']), True)
    if current != run['audit']['models']:
        raise ValueError('source weight hashes changed')
    write(Path(root) / 'sources.after.json', {'run_id': run['run_id'], 'models': current})
    event('source_weight_hashes_unchanged')

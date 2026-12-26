from __future__ import annotations
from .common import model_path

from collections import Counter
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from core.checkpoint_audit.checkpoints import BYTES, FLOAT_DTYPES, Checkpoint, load_inputs, reader_touches_key
from core.checkpoint_audit.util import validate_output
from .common import METHODS, ROOT, clean, code_identity, digest, event, family, lock, read, runtime, selected, sha, write


def validate_config(cfg):
    allowed = {'schema_version', 'base_path', 'experts', 'compatibility', 'scope', 'base_provenance', 'settings'}
    if set(cfg) - {'export_name', 'parameter_scope_policy'} != allowed or cfg['scope'] != 'e0_full_vlm_matched' or not cfg['base_provenance']:
        raise ValueError('unknown/missing config fields, scope or parent-base declaration')
    if 'parameter_scope_policy' in cfg:
        import sys
        package = str(Path(__file__).resolve().parents[3])
        if package not in sys.path:
            sys.path.insert(0, package)
        from core.parameter_scope import activate
        activate(cfg['parameter_scope_policy'])
    if type(cfg['schema_version']) is not int or cfg['schema_version'] != 1:
        raise ValueError('unsupported config schema_version')
    settings = cfg['settings']
    if set(settings) != {'dtype', 'final_scale', 'carrier_scale', 'nonmatrix_rule', 'svc', 'csp', 'poe'}:
        raise ValueError('unknown/missing operator knob')
    if settings['dtype'] != 'bfloat16' or settings['nonmatrix_rule'] != 'mean_delta':
        raise ValueError('only BF16 / mean nonmatrix profile is registered')
    for key in ('final_scale', 'carrier_scale'):
        if type(settings[key]) not in (float, int) or not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError('scale must be finite positive')
    if set(settings['svc']) != {'alpha', 'rank_tile'} or set(settings['csp']) != {'rank'} or set(settings['poe']) != {'block_rows', 'steps', 'jitter', 'tol'}:
        raise ValueError('unknown/missing per-method knob')
    alpha = settings['svc']['alpha']
    if type(alpha) not in (float, int) or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError('invalid alpha')
    for group, name in (('svc', 'rank_tile'), ('csp', 'rank'), ('poe', 'block_rows'), ('poe', 'steps')):
        if type(settings[group][name]) is not int or settings[group][name] < 1:
            raise ValueError('positive integer required: ' + name)
    for name in ('jitter', 'tol'):
        value = settings['poe'][name]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError('finite positive value required: ' + name)


def snapshots(readers, full=False):
    result = []
    for index, reader in enumerate(readers):
        state = reader.identity(False)
        if full:
            state['weight_sha256'] = {}
            for i, name in enumerate(sorted(set(reader.weight_map.values()))):
                event('hash_source', source=index, shard=i + 1)
                state['weight_sha256'][name] = sha(reader.root/name)
        result.append(state)
    return result


def prepare(config_path, method, directory):
    if method not in METHODS:
        raise ValueError('unregistered method')
    cfg = read(config_path); validate_config(cfg)
    root = clean(directory)
    validate_output(root, [cfg['base_path'], *(x['path'] for x in cfg['experts'])])
    from core.parameter_scope import activate, is_sliced_3d, preset, selected as scope_selected
    scope_policy = cfg.get('parameter_scope_policy') or preset('with-vision', method)
    activate(scope_policy)
    readers = load_inputs(cfg)
    nonmatrix_action = scope_policy.get('non_solver_policy', 'mean_delta')
    expert_mean_set = set(scope_policy.get('expert_mean_keys', ()))
    solver_ndim = scope_policy.get('solver_ndim', 2)
    rows = []
    for index, (key, spec) in enumerate(sorted(readers[0].specs.items())):
        use = selected(key, spec)
        if family(key) == 'other':
            raise ValueError('unrecognized tensor family: ' + key)
        if not use:
            action = 'copy_base'
        elif key in expert_mean_set:
            action = 'expert_mean'
        elif is_sliced_3d(key, spec, scope_policy):
            action = 'matrix_3d'
        elif len(spec['shape']) == solver_ndim:
            action = 'matrix'
        else:
            action = nonmatrix_action
        rows.append({'id': f'{index:06d}', 'key': key, 'shape': spec['shape'],
                     'dtype': 'BF16' if spec['dtype'] in FLOAT_DTYPES and not key.startswith('mtp.') else spec['dtype'],
                     'source_dtype': spec['dtype'], 'family': family(key),
                     'action': action,
                     'numel': math.prod(spec['shape'])})
    required_families = ('language', 'vision', 'merger') if scope_selected('model.visual.blocks.0.attn.qkv.weight', {'dtype':'BF16'}) else ('language',)
    for f in required_families:
        if any(r['family'] == f for r in rows) and not any(r['family'] == f and r['action'] in ('matrix', 'matrix_3d') for r in rows):
            raise ValueError('missing selected matrix family: ' + f)
    output_bytes = sum(r['numel'] * BYTES[r['dtype']] for r in rows)
    ancestor = root.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    available = shutil.disk_usage(ancestor).free
    required = int(output_bytes * 1.15) + 8 * 1024**3
    if available < required:
        raise ValueError('insufficient filesystem free bytes; quota must also be checked')
    source_state = snapshots(readers, True)
    root.mkdir(parents=True, exist_ok=False)
    write(root/'config.used.json', cfg)
    state = {'schema_version': 1, 'method': method, 'config': cfg, 'scope': rows,
             'scope_sha256': digest({'rows': rows}), 'sources': source_state,
             'compatibility': readers[0].compatibility_report, 'code_identity': code_identity(),
             'output_bytes': output_bytes, 'filesystem_free_bytes': available,
             'quota_verified': False, 'status': 'PREPARED_NOT_DOCTOR_TESTED_NOT_BUSINESS_EVALUATED'}
    state['run_id'] = digest(state)
    write(root/'run.json', state)
    write(root/'_PREPARED.json', {'run_id': state['run_id'], 'run_sha256': sha(root/'run.json')})
    event('prepared', run=str(root), method=method, tensors=len(rows), output_GiB=output_bytes/1024**3,
          actions=dict(Counter(r['action'] for r in rows)), quota_verified=False)
    return state


def load_run(root, sources=True):
    root = clean(root)
    marker, state = read(root/'_PREPARED.json'), read(root/'run.json')
    if marker != {'run_id': state['run_id'], 'run_sha256': sha(root/'run.json')}:
        raise ValueError('run marker/hash mismatch')
    if digest({k:v for k,v in state.items() if k != 'run_id'}) != state['run_id']:
        raise ValueError('run identity mismatch')
    if read(root/'config.used.json') != state['config']:
        raise ValueError('config.used.json differs from frozen run')
    if state['code_identity'] != code_identity():
        raise ValueError('code changed; use the original release or a new run')
    validate_config(state['config'])
    if sources:
        now = snapshots(load_inputs(state['config']))
        if now != [x | {'weight_sha256': None} for x in state['sources']]:
            raise ValueError('source stats/config/sidecars changed')
    return state


def compute(row, readers, state, device):
    import torch
    from .kernels import finite, merge_matrix, norm
    key, settings = row['key'], state['config']['settings']
    native = readers[0].get(key)
    if native.is_floating_point():
        finite(native, 'source base')
    all_pairs = list(zip(state['config']['experts'], readers[1:]))
    active_pairs = [(expert, reader) for expert, reader in all_pairs if reader_touches_key(reader, key)]
    active_ids = [expert['id'] for expert, _ in active_pairs]
    if row['action'] == 'copy_base' or not active_pairs:
        changed = []
        if row['action'] == 'copy_base':
            for expert, reader in active_pairs:
                if getattr(reader, 'is_virtual_delta', getattr(reader, 'is_lora', False)):
                    if reader.has_delta(key):
                        changed.append(expert['id'])
                else:
                    value = reader.get(key)
                    if value.is_floating_point():
                        finite(value, 'source expert')
                    if not torch.equal(native, value):
                        changed.append(expert['id'])
        meta = {'changed_experts': changed, 'active_experts': active_ids,
                'action': row['action'], 'family': row['family']}
        value = native.to(torch.bfloat16) if native.is_floating_point() and not key.startswith('mtp.') else native
        if value.is_floating_point():
            finite(native, 'base copy input'); finite(value, 'base copy output')
        return value.contiguous(), meta
    compute_dtype = torch.bfloat16 if state["method"] == "optmerge" else torch.float32
    if row['action'] == 'matrix_3d':
        if native.ndim != 3:
            raise ValueError(f'matrix_3d requires 3D tensor: {key} shape={list(native.shape)}')
        compact_svd = bool((state['config'].get('parameter_scope_policy') or {}).get('compact_svd', False))
        # Preload full-checkpoint 3D tensors once; keep virtual-delta readers (LoRA / SparseDelta) slice-wise.
        full_tensors = {}
        for expert, reader in active_pairs:
            if not getattr(reader, 'is_virtual_delta', getattr(reader, 'is_lora', False)):
                t = reader.get(key)
                if t.is_floating_point():
                    finite(t, 'source expert')
                full_tensors[expert['id']] = t
        out_3d = native.to(torch.bfloat16).clone()
        slices_modified = 0
        changed_set = set()
        for expert_idx in range(native.shape[0]):
            base_slice = native[expert_idx].to(device=device, dtype=compute_dtype)
            finite(base_slice, 'base slice')
            slice_deltas = []
            for expert, reader in active_pairs:
                is_virtual = getattr(reader, 'is_virtual_delta', getattr(reader, 'is_lora', False))
                is_active_only = getattr(reader, 'is_active_only', getattr(reader, 'is_lora', False))
                if is_virtual:
                    d_cpu = reader.get_delta_slice(key, expert_idx)
                    if d_cpu is None:
                        if is_active_only:
                            continue
                        d = torch.zeros_like(base_slice)
                    else:
                        d = d_cpu.to(device=device, dtype=compute_dtype)
                else:
                    src_slice = full_tensors[expert['id']][expert_idx]
                    if torch.equal(native[expert_idx], src_slice):
                        d = torch.zeros_like(base_slice)
                    else:
                        d = src_slice.to(device=device, dtype=compute_dtype) - base_slice
                finite(d, 'delta slice')
                if float(d.float().abs().max().item()) > 0.0:
                    changed_set.add(expert['id'])
                    slice_deltas.append(d)
                elif not is_active_only:
                    # Full checkpoints (and full-participation sparse deltas) with exact zero delta still participate.
                    slice_deltas.append(d)
            if not slice_deltas or not any(float(d.float().abs().max().item()) > 0.0 for d in slice_deltas):
                continue
            update, _ = merge_matrix(state['method'], base_slice, slice_deltas, settings, compact_svd=compact_svd)
            target_slice = base_slice + settings['final_scale'] * update
            finite(target_slice, 'merged 3D slice FP32')
            out_slice = target_slice.to(torch.bfloat16)
            finite(out_slice, 'merged 3D slice BF16')
            out_3d[expert_idx].copy_(out_slice.cpu())
            slices_modified += 1
        meta = {
            'changed_experts': sorted(changed_set),
            'active_experts': active_ids,
            'action': row['action'],
            'family': row['family'],
            'slices_total': int(native.shape[0]),
            'slices_modified': slices_modified,
            'kernel': {'rule': 'sliced_3d_' + state['method']},
        }
        return out_3d.contiguous(), meta

    if all(getattr(reader, 'is_virtual_delta', False) and not reader.has_delta(key) for _, reader in active_pairs):
        output = native.to(torch.bfloat16) if native.is_floating_point() and not key.startswith('mtp.') else native
        if output.is_floating_point():
            finite(output, 'zero-delta copy output')
        base_f = native.float() if output.is_floating_point() else None
        out_f = output.float() if output.is_floating_point() else None
        meta = {
            'changed_experts': [],
            'active_experts': active_ids,
            'action': row['action'],
            'family': row['family'],
            'kernel': {'rule': 'zero_delta_skip'},
            'delta_norms': [0.0] * len(active_pairs),
            'merged_update_norm_fp32': 0.0,
            'rounding_error_norm': norm(out_f - base_f) if out_f is not None else 0.0,
            'exported_update_norm': norm(out_f - base_f) if out_f is not None else 0.0,
        }
        return output.cpu().contiguous(), meta

    changed = []
    experts = []
    for expert, reader in active_pairs:
        value = reader.get(key)
        if value.is_floating_point():
            finite(value, 'source expert')
        if not torch.equal(native, value):
            changed.append(expert['id'])
        experts.append(value)
    meta = {'changed_experts': changed, 'active_experts': active_ids, 'action': row['action'], 'family': row['family']}
    if row['action'] == 'expert_mean':
        from core.parameter_scope import equal_embedding_mean
        output = equal_embedding_mean(experts)
        finite(output, 'mean ' + key)
        meta['kernel'] = {'rule': 'equal_expert_mean'}
        return output.contiguous(), meta
    # OptMerge reproduces BF16 task-vector and combination arithmetic of the saved run.
    base = native.to(device=device, dtype=compute_dtype)
    finite(base, 'base')
    deltas = [value.to(device=device, dtype=compute_dtype) - base for value in experts]
    for value in deltas:
        finite(value, 'delta')
    if row['action'] == 'matrix':
        compact_svd = bool((state['config'].get('parameter_scope_policy') or {}).get('compact_svd', False))
        update, kernel = merge_matrix(state['method'], base, deltas, settings, compact_svd=compact_svd)
    elif row['action'] == 'sum_delta':
        update = sum(deltas, torch.zeros_like(base)) * settings['carrier_scale']
        kernel = {'rule': 'sum_delta'}
    else:
        update = (torch.stack(deltas).mean(0) if state['method'] == 'optmerge'
                  else sum(deltas, torch.zeros_like(base)) / len(deltas))
        kernel = {'rule': 'mean_delta'}
    target = base + settings['final_scale'] * update
    finite(target, 'merged FP32')
    output = target.to(torch.bfloat16)
    finite(output, 'merged BF16')
    meta.update({'kernel': kernel, 'delta_norms': [norm(x) for x in deltas],
                 'merged_update_norm_fp32': norm(target - base),
                 'rounding_error_norm': norm(output.float() - target),
                 'exported_update_norm': norm(output.float() - base)})
    return output.cpu().contiguous(), meta


def doctor(root, device):
    root = clean(root); state = load_run(root)
    with lock(root/'doctor/.lock'):
        marker = root/'doctor/_SUCCESS.json'
        if marker.exists():
            info = read(marker)
            if info != {'run_id': state['run_id'], 'summary_sha256': sha(root/'doctor/summary.json')}:
                raise ValueError('doctor evidence changed')
            return read(root/'doctor/summary.json')
        env = runtime(device)
        readers = load_inputs(state['config'])
        chosen = []
        for f in ('language', 'vision', 'merger'):
            cands = [r for r in state['scope'] if r['family'] == f and r['action'] in ('matrix', 'matrix_3d')]
            if cands:
                chosen.append(max(cands, key=lambda r: r['numel']))
        m3d = next((r for r in state['scope'] if r['action'] == 'matrix_3d' and r not in chosen), None)
        if m3d:
            chosen.append(m3d)
        nonmatrix = next((r for r in state['scope'] if r['action'] in ('mean_delta', 'sum_delta')), None)
        if nonmatrix:
            chosen.append(nonmatrix)
        results = []
        for row in chosen:
            start = time.monotonic()
            event('doctor_tensor_start', key=row['key'], shape=row['shape'])
            value, meta = compute(row, readers, state, device)
            results.append({'key': row['key'], 'shape': list(value.shape),
                            'seconds': time.monotonic()-start, **meta})
        result = {'run_id': state['run_id'], 'method': state['method'], 'runtime': env,
                  'results': results, 'status': 'REAL_WEIGHT_KERNEL_SMOKE_NOT_INFERENCE_OR_BUSINESS_EVALUATION'}
        write(root/'doctor/summary.json', result)
        write(marker, {'run_id': state['run_id'], 'summary_sha256': sha(root/'doctor/summary.json')})
        event('doctor_complete', run=str(root), method=state['method'])
        return result


def tensor_paths(root, row):
    return clean(model_path(root)/('tensor-'+row['id']+'.safetensors')), clean(root/'receipts'/(row['id']+'.json'))


def checked_receipt(root, row, state):
    output, receipt = tensor_paths(root, row)
    if not receipt.exists():
        return None
    value = read(receipt)
    if (value['run_id'] != state['run_id'] or value['row'] != row
            or value['file'] != output.name or not output.is_file() or value['sha256'] != sha(output)):
        raise ValueError('cached tensor receipt mismatch: ' + row['key'])
    return value


def worker(root, device, ids):
    from safetensors.torch import save_file
    root = clean(root); state = load_run(root)
    environment = runtime(device)
    if environment != read(root/'execution-runtime.json'):
        raise ValueError('runtime/backend changed during resume')
    readers = load_inputs(state['config'])
    for identifier in ids:
        row = state['scope'][int(identifier)]
        if row['id'] != identifier:
            raise ValueError('invalid row id')
        with lock(root/'locks'/(identifier+'.lock')):
            if checked_receipt(root, row, state):
                event('tensor_reused', key=row['key']); continue
            output, receipt = tensor_paths(root, row)
            output.parent.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            value, meta = compute(row, readers, state, device)
            temp = clean(output.with_name(output.name + f'.partial-{os.getpid()}-{time.time_ns()}'))
            save_file({row['key']: value}, str(temp), metadata={'format': 'pt'})
            with temp.open('rb') as stream:
                os.fsync(stream.fileno())
            if output.exists():
                # Crash between data rename and receipt: recompute and require
                # equality, never bless an unbound existing shard as complete.
                if sha(temp) != sha(output):
                    raise ValueError('unreceipted shard differs from recomputation: ' + str(output))
                temp.unlink()  # only this worker's newly-created duplicate temp
            else:
                os.replace(temp, output)
            write(receipt, {'run_id': state['run_id'], 'row': row, 'file': output.name,
                            'sha256': sha(output), 'seconds': time.monotonic()-start, 'metrics': meta})
            event('tensor_complete', key=row['key'], device=device, seconds=time.monotonic()-start)


def verify(root, require_success=True):
    root = clean(root); state = load_run(root, sources=False); output = model_path(root)
    manifest = read(output/'merge_manifest.json')
    if manifest['run_id'] != state['run_id'] or manifest['method'] != state['method']:
        raise ValueError('output experiment identity differs')
    if require_success and read(output/'_SUCCESS.json') != {
            'run_id': state['run_id'], 'manifest_sha256': sha(output/'merge_manifest.json'),
            'status': 'ENGINEERING_EXPORT_NOT_BUSINESS_EVALUATED'}:
        raise ValueError('missing/mismatched export success marker')
    expected_names = {'tensor-'+r['id']+'.safetensors' for r in state['scope']}
    if set(p.name for p in output.glob('*.safetensors')) != expected_names:
        raise ValueError('extra/missing output shards')
    expected_files = expected_names | set(state['sources'][0]['assets']) | {'model.safetensors.index.json'}
    if set(manifest['file_sha256']) != expected_files:
        raise ValueError('manifest file inventory mismatch')
    actual_files = {p.name for p in output.iterdir() if '.partial-' not in p.name}
    permitted = expected_files | {'merge_manifest.json', '_SUCCESS.json'}
    if not actual_files.issubset(permitted):
        raise ValueError('unexpected output sidecar/file')
    for name, checksum in manifest['file_sha256'].items():
        path = clean(output/name)
        if path.parent != output or sha(path) != checksum:
            raise ValueError('output checksum mismatch: ' + name)
    reader = Checkpoint(output)
    expected_specs = {r['key']: {'shape':r['shape'], 'dtype':r['dtype']} for r in state['scope']}
    actual_specs = {k:{'shape':v['shape'], 'dtype':v['dtype']} for k,v in reader.specs.items()}
    if actual_specs != expected_specs or reader.assets != state['sources'][0]['assets']:
        raise ValueError('output shapes/dtypes/base sidecars differ')
    return {'run_id': state['run_id'], 'method': state['method'], 'output': str(output),
            'tensors': len(expected_names), 'status': 'CHECKSUMS_VERIFIED_NOT_BUSINESS_EVALUATED'}


def finish(root, state):
    output = model_path(root)
    records = [checked_receipt(root, row, state) for row in state['scope']]
    if any(r is None for r in records):
        raise ValueError('cannot export: incomplete tensor set')
    readers = load_inputs(state['config'])
    after = snapshots(readers, True)
    if after != state['sources']:
        raise ValueError('source hashes changed; output cannot be certified')
    write(root/'sources.after.json', {'run_id':state['run_id'], 'sources':after})
    for name, checksum in readers[0].assets.items():
        path = clean(output/name)
        if path.exists():
            if sha(path) != checksum:
                raise ValueError('existing sidecar differs')
        else:
            with path.open('xb') as stream:
                stream.write((readers[0].root/name).read_bytes())
    weight_map = {r['row']['key']:r['file'] for r in records}
    write(output/'model.safetensors.index.json', {'metadata':{'total_size':state['output_bytes']}, 'weight_map':weight_map})
    file_sha = {r['file']:r['sha256'] for r in records} | readers[0].assets
    file_sha['model.safetensors.index.json'] = sha(output/'model.safetensors.index.json')
    write(output/'merge_manifest.json', {'run_id':state['run_id'], 'method':state['method'],
        'scope_sha256':state['scope_sha256'], 'settings':state['config']['settings'],
        'input_protocol':'base_all_models', 'mtp_policy':'copy_base_original_dtype_disable_at_inference',
        'compatibility':state['compatibility'],
        'source_identities':state['sources'], 'file_sha256':file_sha,
        'copied_changed_tensors':sum(r['row']['action']=='copy_base' and bool(r['metrics']['changed_experts']) for r in records),
        'status':'ENGINEERING_EXPORT_NOT_BUSINESS_EVALUATED'})
    report = verify(root, require_success=False)
    write(root/'verify.json', report)
    write(root/'summary.json', report | {'actions':dict(Counter(r['action'] for r in state['scope'])),
                                       'scope_sha256':state['scope_sha256'], 'physical_full_model_copies':1})
    # Last durable marker: a completed model always has its verification receipts.
    write(output/'_SUCCESS.json', {'run_id':state['run_id'], 'manifest_sha256':sha(output/'merge_manifest.json'),
                                 'status':'ENGINEERING_EXPORT_NOT_BUSINESS_EVALUATED'})
    event('export_complete_not_business_evaluated', **report)
    return report


def merge(root, devices, limit=None, subprocesses=True):
    root = clean(root); state = load_run(root)
    if not devices or len(devices) != len(set(devices)):
        raise ValueError('unique nonempty device list required')
    with lock(root/'.merge.lock'):
        marker = read(root/'doctor/_SUCCESS.json')
        if marker != {'run_id':state['run_id'], 'summary_sha256':sha(root/'doctor/summary.json')}:
            raise ValueError('verified doctor required')
        environments = [runtime(d) for d in devices]
        if any(e != environments[0] for e in environments):
            raise ValueError('heterogeneous worker backends are not supported')
        if read(root/'doctor/summary.json')['runtime'] != environments[0]:
            raise ValueError('doctor and merge runtime differ; prepare a new run')
        write(root/'execution-runtime.json', environments[0])
        if (model_path(root)/'_SUCCESS.json').exists():
            return verify(root)
        pending = [r for r in state['scope'] if not checked_receipt(root,r,state)]
        # Largest first, deterministic least-cost bin scheduling.
        def _row_cost(r):
            if r['action'] == 'matrix':
                return r['numel'] * min(r['shape'])
            if r['action'] == 'matrix_3d':
                return r['numel'] * min(r['shape'][1], r['shape'][2])
            return r['numel']
        pending.sort(key=_row_cost, reverse=True)
        if limit is not None:
            pending = pending[:limit]
        tasks = [[] for d in devices]; loads = [0] * len(devices)
        for row in pending:
            i = min(range(len(devices)), key=lambda i:loads[i])
            tasks[i].append(row['id']); loads[i] += _row_cost(row)
        if not subprocesses:
            for device, ids in zip(devices, tasks):
                worker(root, device, ids)
        else:
            attempt = root/'logs'/str(time.time_ns()); attempt.mkdir(parents=True)
            children, streams = [], []
            try:
                for i, (device, ids) in enumerate(zip(devices,tasks)):
                    if not ids:
                        continue
                    path = attempt/f'jobs-{i}.json'; write(path, {'ids':ids})
                    stream = (attempt/f'worker-{i}.log').open('x'); streams.append(stream)
                    children.append(subprocess.Popen([sys.executable, '-m', 'pmb', 'worker', '--run', str(root),
                        '--device', device, '--jobs', str(path)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
                event('workers_started', devices=devices, jobs=len(pending), logs=str(attempt))
                last = 0
                while any(p.poll() is None for p in children):
                    if any(p.poll() not in (None, 0) for p in children):
                        raise RuntimeError('worker failed; see ' + str(attempt))
                    if time.monotonic()-last > 10:
                        event('progress', completed=len(list((root/'receipts').glob('*.json'))),
                              total=len(state['scope']), meaning='tensor_count_not_elapsed_percentage')
                        last = time.monotonic()
                    time.sleep(.2)
                if any(p.returncode != 0 for p in children):
                    raise RuntimeError('worker failed; see ' + str(attempt))
            finally:
                for p in children:
                    if p.poll() is None:
                        p.terminate()
                for p in children:
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill(); p.wait()
                for stream in streams:
                    stream.close()
        if limit is not None:
            return {'status':'PARTIAL_TEST_RUN_NOT_EXPORTED'}
        return finish(root, state)

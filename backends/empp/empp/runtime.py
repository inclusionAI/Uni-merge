"""HF Qwen3.5 adapter. No custom model code, no hub access, no source writes."""
from __future__ import annotations

import copy
import inspect
from pathlib import Path
import time
import torch

from core.checkpoint_audit.checkpoints import load_inputs
from .algorithm import install_mix
from .common import (assert_finite, checked_tensors, digest, event, family, lock,
                     read, save_tensors, sha, write)
from .data import append_tokens, encode
from .prepare import load_run


def configure(settings, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(settings['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Determinism failures stop explicitly; never silently flip algorithms.
    torch.use_deterministic_algorithms(True)


def check_device(device, minimum_gib=78):
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('online profile requires a CUDA-compatible device')
    # Vendor PPU reset_peak_memory_stats can fail before lazy initialization.
    torch.empty(1, device=device)
    free, total = torch.cuda.mem_get_info(device)
    if free < minimum_gib * 1024**3:
        raise ValueError(f'{device}: {free / 1024**3:.1f} GiB free; need {minimum_gib} GiB for initial run')
    event('device_ready', device=str(device), name=torch.cuda.get_device_name(device),
          free_GiB=free / 1024**3, total_GiB=total / 1024**3)
    return device


def checked_loading(info):
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        raise ValueError('missing/mismatched model weights: ' + repr(info))
    if any(not name.startswith('mtp.') for name in info.get('unexpected_keys', ())):
        raise ValueError('unexpected non-MTP model weights: ' + repr(info))
    # Never json.dump raw set-valued loader metadata.
    return {key: sorted(map(str, value)) if isinstance(value, (set, list, tuple)) else str(value)
            for key, value in info.items()}


def load_model(run, role, device, override=None):
    import transformers
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    if transformers.__version__ != '5.5.4':
        raise ValueError('this release is tested against transformers==5.5.4; do not silently use another version')
    cfg, settings = run['config'], run['config']['settings']
    configure(settings, cfg['seed'])
    path = override or (cfg['base_path'] if role == 'base' else next(
        e['path'] for e in cfg['experts'] if e['role'] == role))
    config = AutoConfig.from_pretrained(cfg['base_path'], local_files_only=True, trust_remote_code=False)
    if config.model_type != 'qwen3_5':
        raise ValueError('expected the audited Qwen3_5 conditional generation model')
    event('load_model_cpu', role=role, path=str(path))
    # No device_map allocation warmup on the vendor backend; load CPU first.
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, config=config, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation=settings['attention'],
        output_loading_info=True)
    diagnostics = checked_loading(info)
    model.eval().requires_grad_(False)
    if settings['attention'] == 'eager':
        from backends.smb.smb.adapter import configure_calibration_attention
        configure_calibration_attention(model)
    dtypes = {str(p.dtype) for p in model.parameters() if p.is_floating_point()}
    if dtypes != {'torch.bfloat16'}:
        raise ValueError('loaded runtime differs from declared all-BF16 export policy: ' + repr(dtypes))
    event('move_model_to_device', role=role, device=str(device))
    model.to(device)
    return model, {'torch': torch.__version__, 'transformers': transformers.__version__,
                   'qwen_modeling_sha256': sha(inspect.getfile(Qwen3_5ForConditionalGeneration)),
                   'loading_info': diagnostics, 'device': str(device), 'path': str(path)}


def to_device(inputs, device, dtype=torch.bfloat16):
    return {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()}


def forward_features(model, inputs):
    # HF hidden_states index floor(L/2): 0 is the embedding output, 1 is block 0.
    blocks = model.model.language_model.layers
    hidden_index = len(blocks) // 2
    if hidden_index < 1:
        raise ValueError('need at least two language blocks for middle-layer alignment')
    captured = {}
    def record(module, args, output):
        captured['hidden'] = output[0] if isinstance(output, tuple) else output
    hook = blocks[hidden_index - 1].register_forward_hook(record)
    try:
        model.model.rope_deltas = None
        result = model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
        return result.logits, captured['hidden']
    finally:
        hook.remove()


def cache_sample_path(root, row):
    return Path(root) / ('teacher-' + row['role']) / row['id']


def read_cache(root, row, run):
    folder = cache_sample_path(root, row)
    marker = read(folder / '_SUCCESS.json')
    if marker.get('run_id') != run['run_id'] or marker.get('sample_sha256') != digest(row):
        raise ValueError('teacher cache identity mismatch')
    values = checked_tensors(folder / 'tensors.safetensors', marker['sha256'])
    inputs = {key.removeprefix('input.'): value for key, value in values.items() if key.startswith('input.')}
    return inputs, values['teacher.logits'], values['teacher.hidden'], marker


def skip_reason(response, eos, limit, tokenizer):
    if response.numel() == 0:
        return 'empty'
    if response.shape[1] >= limit and int(response[0, -1]) not in eos:
        return 'truncated'
    if not tokenizer.decode(response[0], skip_special_tokens=True).strip():
        return 'empty'
    return None


def skipped(root, row, run):
    folder = cache_sample_path(root, row)
    path = folder / '_SKIPPED.json'
    if not path.exists():
        return False
    marker = read(path)
    if ((folder / '_SUCCESS.json').exists() or marker.get('run_id') != run['run_id']
            or marker.get('sample_sha256') != digest(row) or marker.get('reason') not in ('empty', 'truncated')):
        raise ValueError('invalid skip marker for ' + row['id'])
    return True


def training_samples(root, run):
    result = []
    for row in run['samples']:
        if skipped(root, row, run):
            continue
        if not (cache_sample_path(root, row) / '_SUCCESS.json').is_file():
            raise ValueError('incomplete teacher cache for ' + row['id'])
        result.append(row)
    if not result:
        raise ValueError('no usable teacher samples across all experts')
    return result


def teacher_cache(root, role, device):
    from transformers import AutoProcessor, GenerationConfig
    root = Path(root).resolve(strict=True)
    run = load_run(root); settings = run['config']['settings']
    folder = root / ('teacher-' + role)
    with lock(folder):
        rows = [row for row in run['samples'] if row['role'] == role]
        if not rows:
            raise ValueError('unknown teacher role')
        pending = []
        for row in rows:
            if skipped(root, row, run):
                continue
            if (cache_sample_path(root, row) / '_SUCCESS.json').is_file():
                read_cache(root, row, run)
            else:
                pending.append(row)
        if not pending:
            write(folder / '_SUCCESS.json', {'run_id': run['run_id'], 'samples': sum(not skipped(root, row, run) for row in rows), 'attempted': len(rows)})
            event('teacher_cache_already_verified', role=role)
            return
        device = check_device(device)
        model, environment = load_model(run, role, device)
        processor = AutoProcessor.from_pretrained(run['config']['base_path'],
                                                 local_files_only=True, trust_remote_code=False)
        if settings['input_mode'] == 'teacher_rollout':
            generation = GenerationConfig.from_pretrained(environment['path'], local_files_only=True)
            generation.do_sample = False; generation.num_beams = 1; generation.use_cache = False
            generation.max_new_tokens = settings['max_new_tokens']
        write(folder / 'runtime.json', environment)
        for index, row in enumerate(pending):
            start = time.monotonic()
            inputs = encode(processor, row, settings)
            prompt_length = inputs['input_ids'].shape[1]
            response = torch.empty((1, 0), dtype=torch.long)
            truncated = False
            with torch.no_grad():
                if settings['input_mode'] == 'teacher_rollout':
                    model.model.rope_deltas = None
                    output = model.generate(**to_device(inputs, device),
                                            generation_config=copy.deepcopy(generation))
                    response = output[:, prompt_length:].cpu()
                    eos = generation.eos_token_id
                    eos = set(eos if isinstance(eos, list) else [eos])
                    reason = skip_reason(response, eos, settings['max_new_tokens'], processor.tokenizer)
                    if reason:
                        marker = {'run_id': run['run_id'], 'sample_sha256': digest(row), 'reason': reason,
                                  'response_tokens': response.shape[1], 'max_new_tokens': settings['max_new_tokens']}
                        write(cache_sample_path(root, row) / '_SKIPPED.json', marker)
                        event('teacher_sample_skipped', role=role, id=row['id'], **marker)
                        continue
                    inputs = append_tokens(inputs, response)
                logits, hidden = forward_features(model, to_device(inputs, device))
                assert_finite(logits, 'teacher logits'); assert_finite(hidden, 'teacher hidden')
                values = {'input.' + key: value for key, value in inputs.items()}
                values |= {'teacher.logits': logits.cpu(), 'teacher.hidden': hidden.cpu(),
                           'teacher.response_ids': response}
            sample = cache_sample_path(root, row); sample.mkdir(exist_ok=True)
            checksum = save_tensors(sample / 'tensors.safetensors', values)
            marker = {'run_id': run['run_id'], 'sample_sha256': digest(row), 'sha256': checksum,
                      'input_mode': settings['input_mode'], 'prompt_tokens': prompt_length,
                      'response_tokens': response.shape[1], 'continuation_truncated': truncated,
                      'teacher_text': processor.tokenizer.decode(response[0], skip_special_tokens=True),
                      'seconds': time.monotonic() - start, 'label_usage': 'NONE'}
            write(sample / '_SUCCESS.json', marker)
            event('teacher_sample_complete', role=role, id=row['id'], done=index + 1, total=len(pending),
                  input_tokens=inputs['input_ids'].shape[1], seconds=marker['seconds'])
            del values, logits, hidden
        for row in rows:
            if not skipped(root, row, run):
                read_cache(root, row, run)
        write(folder / '_SUCCESS.json', {'run_id': run['run_id'], 'samples': sum(not skipped(root, row, run) for row in rows), 'attempted': len(rows)})
        event('teacher_complete', role=role, **read(folder / '_SUCCESS.json'))


def make_student(root, run, device, stage):
    from .algorithm import importance_and_allocation
    settings = run['config']['settings']
    scope = [r for r in run['audit']['scope'] if r['merge']]
    counts = {r['key']: 1 for r in scope}
    allocation = None
    if stage == 'stage2':
        saved = read(Path(root) / 'stage1' / '_SUCCESS.json')
        if saved['run_id'] != run['run_id']:
            raise ValueError('stage-1 identity mismatch')
        stats = read(Path(root) / 'stage1' / 'delta_stats.json')
        if sha(Path(root) / 'stage1' / 'delta_stats.json') != saved['stats_sha256']:
            raise ValueError('stage-1 vector statistics changed')
        coefficients = read(Path(root) / 'stage1' / 'coefficients.json')
        if sha(Path(root) / 'stage1' / 'coefficients.json') != saved['coefficients_sha256']:
            raise ValueError('stage-1 coefficients changed')
        allocation = importance_and_allocation(stats, coefficients, settings['budget_ratio'], settings['kappa'])
        counts = allocation['counts']
    model, environment = load_model(run, 'base', device)
    readers = load_inputs(run['config'])
    parameters = dict(model.named_parameters())
    missing = set(counts) - set(parameters)
    if missing:
        raise ValueError('selected source tensor not a loaded model parameter: ' + repr(sorted(missing)))
    mixes, stats = {}, {}
    for index, row in enumerate(scope):
        key = row['key']
        base = readers[0].get(key).float()
        deltas = [r.get(key).float() - base for r in readers[1:]]
        for delta in deltas:
            assert_finite(delta, key)
        stats[key] = {'numel': base.numel(), 'mean_abs': [float(d.abs().mean()) for d in deltas]}
        mixes[key] = install_mix(model, key, deltas, counts[key], settings['prior'])
        if index % 25 == 0 or index + 1 == len(scope):
            event('install_residuals', stage=stage, done=index + 1, total=len(scope))
    event('zero_delta_base_preserved', stage=stage,
          tensors=sum(m.is_zero_delta for m in mixes.values()),
          active_tensors=sum(m.count > 0 for m in mixes.values()))
    expected = {id(m.raw) for m in mixes.values() if m.count > 0}
    if {id(p) for p in model.parameters() if p.requires_grad} != expected:
        raise ValueError('trainable model weights detected outside coefficient bank')
    from .student_activations import checkpoint_long_decoder
    for layer in model.model.language_model.layers:
        layer.forward = checkpoint_long_decoder(layer.forward)
    return model, mixes, stats, allocation, environment

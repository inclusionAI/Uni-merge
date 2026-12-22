"""Stream one final HF model; output is always separate from source checkpoints."""
from __future__ import annotations

from pathlib import Path
import shutil
import torch

from core.checkpoint_audit.checkpoints import Checkpoint, FLOAT_DTYPES, load_inputs
from core.checkpoint_audit.util import safe_child, validate_output
from .algorithm import blend
from .common import assert_finite, checked_tensors, digest, event, lock, read, save_tensors, sha, write
from .prepare import load_run
from .runtime import check_device, forward_features, load_model, read_cache, to_device, training_samples


def stage_coefficients(root, run, stage):
    folder = Path(root) / stage
    receipt = read(folder / '_SUCCESS.json')
    if receipt['run_id'] != run['run_id'] or receipt['coefficients_sha256'] != sha(folder / 'coefficients.json'):
        raise ValueError('stage coefficient integrity failure')
    values = read(folder / 'coefficients.json')
    if set(values) != {row['key'] for row in run['audit']['scope'] if row['merge']}:
        raise ValueError('export coefficient scope differs')
    for key, matrix in values.items():
        tensor = torch.tensor(matrix)
        if tensor.ndim != 2 or tensor.shape[0] != len(run['config']['experts']) or tensor.shape[1] < 1:
            raise ValueError('invalid coefficient shape: ' + key)
        assert_finite(tensor, key)
        if torch.any(tensor < 0) or torch.any(tensor > 1):
            raise ValueError('sigmoid coefficient out of range')
    return values, receipt


def export_model(root, stage, output):
    root = Path(root).resolve(strict=True); run = load_run(root)
    with lock(root / ('export-lock-' + stage)):
        coefficients, receipt = stage_coefficients(root, run, stage)
        readers = load_inputs(run['config'])
        if Path(output).exists() and (Path(output) / '_SUCCESS.json').exists():
            return verify_export(root, output, stage)
        output = validate_output(output, [r.root for r in readers])
        if output == root or root.is_relative_to(output):
            raise ValueError('output may not contain the experiment directory')
        output.mkdir(parents=True)
        shards, mapping, tensors, size, total_size = {}, {}, {}, 0, 0
        maximum = run['config']['settings']['max_shard_bytes']
        def flush():
            nonlocal tensors, size
            if not tensors:
                return
            name = f'model-{len(shards) + 1:05d}.safetensors'
            shards[name] = save_tensors(output / name, tensors)
            for key in tensors:
                mapping[key] = name
            tensors, size = {}, 0
            event('export_shard_complete', file=name, tensors_done=len(mapping))
        with torch.no_grad():
            for index, (key, spec) in enumerate(sorted(readers[0].specs.items())):
                original = readers[0].get(key)
                # Match loaded student base BF16 exactly before adding FP32 source deltas.
                value = original.to(torch.bfloat16) if spec['dtype'] in FLOAT_DTYPES and not key.startswith('mtp.') else original
                if key in coefficients:
                    deltas = [reader.get(key).float() - original.float() for reader in readers[1:]]
                    if any(torch.count_nonzero(d).item() != 0 for d in deltas):
                        value = blend(value, deltas, torch.tensor(coefficients[key], dtype=torch.float32))
                    else:
                        value = original  # Identical experts: preserve Base exactly.
                if value.is_floating_point():
                    assert_finite(value, 'export: ' + key)
                nbytes = value.numel() * value.element_size()
                if tensors and size + nbytes > maximum:
                    flush()
                tensors[key] = value.cpu().contiguous()
                size += nbytes; total_size += nbytes
            flush()
        write(output / 'model.safetensors.index.json', {'metadata': {'total_size': total_size}, 'weight_map': mapping})
        for name in readers[0].assets:
            shutil.copyfile(safe_child(readers[0].root, name), output / name)
        metadata = {'method': 'Expert Merging++ Qwen3.5 full-VLM adaptation' if stage == 'stage2' else 'Expert Merging Qwen3.5 adaptation',
                    'run_id': run['run_id'], 'stage': stage, 'scope': run['config']['scope'],
                    'coefficients_sha256': receipt['coefficients_sha256'],
                    'input_protocol': 'base_all_models', 'mtp': 'base_copy_not_optimized',
                    'source_weight_hashes': [m['weight_sha256'] for m in run['audit']['models']],
                    'status': 'EXPORTED_NOT_INFERENCE_OR_BUSINESS_EVALUATED'}
        write(output / 'empp_manifest.json', metadata)
        files = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
        write(output / '_SUCCESS.json', {'run_id': run['run_id'], 'stage': stage, 'files': files,
                                        'status': 'OUTPUT_WRITTEN_NOT_INFERENCE_TESTED'})
        event('export_complete_not_quality_evidence', output=str(output), GiB=total_size / 1024**3)
        return verify_export(root, output, stage)


def verify_export(root, output, stage='stage2'):
    run = load_run(root); output = Path(output).resolve(strict=True)
    marker = read(output / '_SUCCESS.json')
    if marker['run_id'] != run['run_id'] or marker['stage'] != stage:
        raise ValueError('output belongs to a different experiment/stage')
    actual = {p.name for p in output.iterdir() if p.is_file() and p.name != '_SUCCESS.json'}
    if actual != set(marker['files']):
        raise ValueError('output file inventory changed')
    for name, expected in marker['files'].items():
        if sha(safe_child(output, name)) != expected:
            raise ValueError('export hash mismatch: ' + name)
    cp = Checkpoint(output)
    expected_keys = {r['key'] for r in run['audit']['scope']}
    if set(cp.specs) != expected_keys:
        raise ValueError('export tensor inventory differs from base including MTP')
    for row in run['audit']['scope']:
        if cp.specs[row['key']]['shape'] != row['shape']:
            raise ValueError('export tensor shape mismatch')
    coefficients, stage_marker = stage_coefficients(root, run, stage)
    manifest = read(output / 'empp_manifest.json')
    if manifest['coefficients_sha256'] != stage_marker['coefficients_sha256']:
        raise ValueError('export coefficients no longer match the trained stage')
    result = {'run_id': run['run_id'], 'output': str(output), 'files': len(marker['files']),
              'tensors': len(cp.specs), 'status': 'CHECKSUMS_VERIFIED_NOT_BUSINESS_EVALUATED'}
    write(Path(root) / (stage + '-verify.json'), result)
    event('export_verified', **result)
    return result


def inference_smoke(root, output, stage, device):
    root = Path(root).resolve(strict=True); run = load_run(root)
    samples = training_samples(root, run)
    verify_export(root, output, stage)
    device = check_device(device)
    model, environment = load_model(run, 'base', device, override=output)
    receipt = read(root / stage / '_SUCCESS.json')
    reference = checked_tensors(root / stage / 'export_reference.safetensors', receipt['reference_sha256'])
    results = []
    with torch.no_grad():
        for role in dict.fromkeys(row['role'] for row in samples):
            row = next(r for r in samples if r['role'] == role)
            inputs, _, _, _ = read_cache(root, row, run)
            logits, hidden = forward_features(model, to_device(inputs, device))
            assert_finite(logits, 'reloaded logits')
            actual = {'logits_tail': logits[:, -8:].cpu(), 'hidden_tail': hidden[:, -8:].cpu()}
            differences = {}
            for name, tensor in actual.items():
                expected = reference[role + '.' + name]
                differences[name] = float((tensor.float() - expected.float()).abs().max())
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0,
                                           msg='export roundtrip differs; do not accept a silent tolerance widening')
            results.append({'role': role, 'id': row['id'], 'max_abs_difference': differences})
    write(root / (stage + '-inference-smoke.json'), {'run_id': run['run_id'], 'output': str(output),
          'results': results, 'environment': environment,
          'status': 'AVAILABLE_TEACHER_INPUT_FORWARD_ROUNDTRIP_PASSED_NOT_BUSINESS_EVALUATED'})
    event('inference_roundtrip_passed_not_business_evaluation', output=str(output))

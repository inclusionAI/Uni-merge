"""Two-stage coefficient-only optimization with verified step checkpoints."""
from __future__ import annotations

import copy
from itertools import zip_longest
import math
import os
from pathlib import Path
import random
import tempfile
import time
import torch

from .algorithm import alignment_loss, coefficient_regularizer, coefficient_values
from .common import assert_finite, event, family, lock, read, save_tensors, sha, write
from .prepare import load_run
from .runtime import check_device, forward_features, make_student, read_cache, to_device, training_samples
from core.checkpoint_audit.util import safe_child


def objective(model, mixes, inputs, teacher_logits, teacher_hidden, settings, budget, role):
    logits, hidden = forward_features(model, inputs)
    alignment, parts = alignment_loss(logits, teacher_logits, hidden, teacher_hidden,
                                      settings['temperature'], settings['hidden_weight'])
    regularizer = coefficient_regularizer(mixes, settings['prior'], budget, len(settings['task_weights']))
    # Balanced data: N * E_over_mixture yields sum_k beta_k E_Dk in Eq. (3-5).
    loss = len(settings['task_weights']) * settings['task_weights'][role] * alignment + settings['gamma'] * regularizer
    assert_finite(loss, 'objective')
    return loss, {'loss': float(loss.detach()), 'kl': float(parts['kl'].detach()),
                  'hidden_mse': float(parts['hidden_mse'].detach()),
                  'regularizer': float(regularizer.detach())}


def gradients(mixes):
    group_norms = {f: 0.0 for f in ('language', 'vision', 'merger')}
    missing, count = [], 0
    for key, mix in mixes.items():
        if mix.count == 0:
            continue
        grad = mix.raw.grad
        if grad is None:
            missing.append(key)
        else:
            assert_finite(grad, 'coefficient gradient: ' + key)
            group_norms[family(key)] += float(grad.abs().sum())
            count += 1
    if missing:
        raise ValueError('disconnected coefficient gradients: ' + repr(missing[:12]))
    if sum(group_norms.values()) <= 0:
        raise ValueError('all coefficient gradients are zero')
    return {'group_abs_gradient_sums': group_norms, 'connected_parameter_tensors': count}


def coefficient_checkpoint(folder, payload, run_id):
    folder = Path(folder)
    fd, temporary = tempfile.mkstemp(prefix='.last-', suffix='.pt', dir=folder)
    os.close(fd)
    torch.save(payload, temporary)
    checksum = sha(temporary)
    name = f"step-{payload['epoch']:03d}-{payload['cursor']:05d}-{checksum[:12]}.pt"
    os.replace(temporary, folder / name)
    # Atomic pointer: a kill during publication never invalidates the prior step.
    write(folder / 'last.json', {'run_id': run_id, 'file': name, 'sha256': checksum})


def restore_checkpoint(folder, run_id, mixes, optimizer, scheduler):
    marker = read(folder / 'last.json')
    path = safe_child(folder, marker['file'])
    if marker['run_id'] != run_id or sha(path) != marker['sha256']:
        raise ValueError('optimizer checkpoint identity/hash mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if set(state['raw']) != set(mixes):
        raise ValueError('resumed coefficient inventory differs')
    with torch.no_grad():
        for key, mix in mixes.items():
            mix.raw.copy_(state['raw'][key].to(mix.raw.device))
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    return state


def capture_state(mixes, optimizer, scheduler, epoch, cursor, best, best_loss, bad_epochs, history):
    return {'raw': {key: m.raw.detach().cpu().clone() for key, m in mixes.items()},
            'optimizer': copy.deepcopy(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
            'epoch': epoch, 'cursor': cursor, 'best': best, 'best_loss': best_loss,
            'bad_epochs': bad_epochs, 'history': history}


def ordering(rows, epoch, seed):
    rng = random.Random(seed + epoch)
    domains = {role: [r for r in rows if r['role'] == role] for role in dict.fromkeys(r['role'] for r in rows)}
    for values in domains.values():
        rng.shuffle(values)
    return [row for pair in zip_longest(*domains.values()) for row in pair if row is not None]


def doctor(root, device):
    root = Path(root).resolve(strict=True); run = load_run(root)
    samples = training_samples(root, run)
    with lock(root / 'doctor'):
        marker = root / 'doctor' / '_SUCCESS.json'
        if marker.exists():
            if read(marker)['run_id'] != run['run_id']:
                raise ValueError('doctor identity changed')
            event('doctor_already_complete')
            return
        device = check_device(device)
        model, mixes, stats, allocation, environment = make_student(root, run, device, 'stage1')
        results = []
        for role in dict.fromkeys(row['role'] for row in samples):
            row = next(r for r in samples if r['role'] == role)
            inputs, logits, hidden, _ = read_cache(root, row, run)
            model.zero_grad(set_to_none=True)
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                loss, metrics = objective(model, mixes, to_device(inputs, device), logits, hidden,
                                          run['config']['settings'], len(mixes), role)
                loss.backward()
            grad_info = gradients(mixes)
            results.append({'role': role, 'id': row['id'], **metrics, **grad_info})
            event('doctor_gradient_complete', **results[-1])
        for group in ('language', 'vision', 'merger'):
            if any(family(k) == group and m.count > 0 for k, m in mixes.items()) and not any(
                    r['group_abs_gradient_sums'][group] > 0 for r in results):
                raise ValueError('no measured gradient in selected family: ' + group)
        write(root / 'doctor' / 'summary.json', {'run_id': run['run_id'], 'results': results,
                                                'environment': environment,
                                                'optimizer_steps': 0,
                                                'status': 'FORWARD_BACKWARD_CONNECTED_NOT_QUALITY_EVALUATED'})
        write(marker, {'run_id': run['run_id'], 'summary_sha256': sha(root / 'doctor' / 'summary.json')})
        event('doctor_passed_not_insight_evidence')


def train_stage(root, stage, device):
    root = Path(root).resolve(strict=True); run = load_run(root)
    samples = training_samples(root, run)
    settings = run['config']['settings']; folder = root / stage
    doctor_marker = read(root / 'doctor' / '_SUCCESS.json')
    if doctor_marker['run_id'] != run['run_id'] or doctor_marker['summary_sha256'] != sha(root / 'doctor' / 'summary.json'):
        raise ValueError('verified doctor required')
    with lock(folder):
        if (folder / '_SUCCESS.json').exists():
            success = read(folder / '_SUCCESS.json')
            if success['run_id'] != run['run_id'] or success['coefficients_sha256'] != sha(folder / 'coefficients.json'):
                raise ValueError('completed stage coefficients changed')
            event('stage_already_complete', stage=stage)
            return
        device = check_device(device)
        model, mixes, stats, allocation, environment = make_student(root, run, device, stage)
        budget = len(mixes) if allocation is None else allocation['requested_budget_per_expert']
        write(folder / 'delta_stats.json', stats)
        write(folder / 'allocation.json', allocation or {'counts': {k: m.count for k, m in mixes.items()},
                                                        'requested_budget_per_expert': budget})
        if (folder / 'runtime.json').exists():
            previous_runtime = read(folder / 'runtime.json')
            for key in ('torch', 'transformers', 'qwen_modeling_sha256'):
                if previous_runtime.get(key) != environment[key]:
                    raise ValueError('runtime changed during resume: ' + key + '; use a new run')
        write(folder / 'runtime.json', environment)
        params = [m.raw for m in mixes.values() if m.count > 0]
        optimizer = torch.optim.AdamW(params, lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
        steps_per_epoch = math.ceil(len(samples) / settings['accumulation'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps_per_epoch * settings['epochs'], eta_min=settings['learning_rate'] * 0.1)
        state = {'epoch': 0, 'cursor': 0, 'best': None, 'best_loss': float('inf'), 'bad_epochs': 0, 'history': []}
        if (folder / 'last.json').exists():
            state = restore_checkpoint(folder, run['run_id'], mixes, optimizer, scheduler)
            event('resume_verified_optimizer_step', stage=stage, epoch=state['epoch'], cursor=state['cursor'])
        epoch, cursor = state['epoch'], state['cursor']
        best, best_loss, bad_epochs, history = state['best'], state['best_loss'], state['bad_epochs'], state['history']
        while epoch < settings['epochs'] and bad_epochs < settings['patience']:
            rows = ordering(samples, epoch, run['config']['seed'])
            for offset in range(cursor, len(rows), settings['accumulation']):
                batch = rows[offset:offset + settings['accumulation']]
                optimizer.zero_grad(set_to_none=True)
                start = time.monotonic()
                measurements = []
                for row in batch:
                    inputs, tlogits, thidden, _ = read_cache(root, row, run)
                    with torch.autograd.graph.save_on_cpu(pin_memory=False):
                        loss, metrics = objective(model, mixes, to_device(inputs, device), tlogits, thidden,
                                                  settings, budget, row['role'])
                        (loss / len(batch)).backward()
                    measurements.append(metrics)
                grad_info = gradients(mixes)
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step(); scheduler.step()
                for param in params:
                    assert_finite(param, 'raw coefficient')
                cursor = offset + len(batch)
                checkpoint = capture_state(mixes, optimizer, scheduler, epoch, cursor, best,
                                            best_loss, bad_epochs, history)
                coefficient_checkpoint(folder, checkpoint, run['run_id'])
                event('coefficient_step', stage=stage, epoch=epoch + 1, cursor=cursor, total=len(rows),
                      mean_loss=sum(m['loss'] for m in measurements) / len(measurements),
                      seconds=time.monotonic() - start, **grad_info)
            # Selection uses CALIBRATION objective, not an independent test accuracy.
            total = 0.0
            with torch.no_grad():
                for row in rows:
                    inputs, tlogits, thidden, _ = read_cache(root, row, run)
                    loss, _ = objective(model, mixes, to_device(inputs, device), tlogits, thidden,
                                        settings, budget, row['role'])
                    total += float(loss)
            average = total / len(rows)
            history.append({'epoch': epoch + 1, 'calibration_objective': average})
            if average < best_loss:
                best_loss, best, bad_epochs = average, {key: m.raw.detach().cpu().clone() for key, m in mixes.items()}, 0
            else:
                bad_epochs += 1
            epoch += 1; cursor = 0
            coefficient_checkpoint(folder, capture_state(mixes, optimizer, scheduler, epoch, cursor, best,
                                   best_loss, bad_epochs, history), run['run_id'])
            write(folder / 'history.json', history)
            event('epoch_complete', stage=stage, epoch=epoch, calibration_objective=average,
                  best_calibration_objective=best_loss)
        if best is None:
            raise ValueError('no completed optimization epoch')
        with torch.no_grad():
            for key, mix in mixes.items():
                mix.raw.copy_(best[key].to(mix.raw.device))
        write(folder / 'coefficients.json', coefficient_values(mixes))
        references = {}
        with torch.no_grad():
            for role in dict.fromkeys(row['role'] for row in samples):
                row = next(r for r in samples if r['role'] == role)
                inputs, _, _, _ = read_cache(root, row, run)
                logits, hidden = forward_features(model, to_device(inputs, device))
                # Full vocabulary of last 8 positions; enough to catch export/wiring errors,
                # not a proof of equivalence on the whole input distribution.
                references[role + '.logits_tail'] = logits[:, -8:].cpu()
                references[role + '.hidden_tail'] = hidden[:, -8:].cpu()
        ref_sha = save_tensors(folder / 'export_reference.safetensors', references)
        write(folder / '_SUCCESS.json', {'run_id': run['run_id'], 'stage': stage,
              'status': 'COEFFICIENTS_OPTIMIZED_NOT_BUSINESS_EVALUATED',
              'coefficients_sha256': sha(folder / 'coefficients.json'),
              'stats_sha256': sha(folder / 'delta_stats.json'),
              'reference_sha256': ref_sha, 'calibration_objective': best_loss,
              'epochs_completed': epoch, 'trainable_coefficients': sum(p.numel() for p in params),
              'requested_budget_per_expert': budget,
              'history': history})
        event('coefficient_stage_complete', stage=stage, best_calibration_objective=best_loss)

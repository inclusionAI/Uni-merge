"""Independent paper-based EM/EM++ kernels; all trainable values are coefficients.

CPU task-vector storage + saved-tensor CPU offload bound GPU memory. No .data
mutation or no-grad functional_call is used to fake coefficient training.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn.utils import parametrize


def bounds(elements, count):
    if type(count) is not int or count < 1 or count > elements:
        raise ValueError('invalid chunk count')
    width = (elements + count - 1) // count
    # Exactly mirrors torch.chunk. Reject instead of silently ignoring coefficients.
    spans = [(start, min(start + width, elements)) for start in range(0, elements, width)]
    if len(spans) != count:
        raise ValueError('torch.chunk would produce fewer chunks than coefficients')
    return spans


def blend(base, deltas, values):
    if values.ndim != 2 or len(deltas) != values.shape[0]:
        raise ValueError('expert / coefficient shape mismatch')
    if any(d.shape != base.shape for d in deltas):
        raise ValueError('delta shape mismatch')
    dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
    result = base.to(dtype).clone().flatten()
    spans = bounds(base.numel(), values.shape[1])
    for expert, delta in enumerate(deltas):
        flat = delta.reshape(-1)
        for chunk, (lo, hi) in enumerate(spans):
            part = flat[lo:hi].to(device=base.device, dtype=dtype)
            result[lo:hi] += values[expert, chunk].to(device=base.device, dtype=dtype) * part
    return result.reshape(base.shape).to(base.dtype)


class StreamBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, raw, deltas):
        values = raw.sigmoid()
        ctx.deltas = deltas
        ctx.spans = bounds(base.numel(), raw.shape[1])
        ctx.save_for_backward(values)
        return blend(base, deltas, values)

    @staticmethod
    def backward(ctx, grad_output):
        (values,) = ctx.saved_tensors
        dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
        flat = grad_output.flatten().to(dtype)
        grad = torch.zeros_like(values)
        for k, delta in enumerate(ctx.deltas):
            for j, (lo, hi) in enumerate(ctx.spans):
                part = delta.reshape(-1)[lo:hi].to(device=flat.device, dtype=dtype)
                grad[k, j] = (flat[lo:hi] * part).sum()
        # The base and source deltas are deliberately frozen constants.
        return None, grad * values * (1 - values), None


class ResidualMix(nn.Module):
    def __init__(self, deltas, count, prior, dtype=torch.float32):
        super().__init__()
        if not 0 < prior < 1 or count < 0:
            raise ValueError('invalid prior or allocation')
        self.deltas = tuple(d.detach().cpu().contiguous() for d in deltas)
        self.is_zero_delta = all(torch.count_nonzero(d).item() == 0 for d in self.deltas)
        count = 0 if self.is_zero_delta else count
        self.count = count
        values = torch.full((len(deltas), max(1, count)), prior, dtype=dtype)
        self.raw = nn.Parameter(torch.logit(values), requires_grad=count > 0)

    def forward(self, original):
        if self.is_zero_delta:
            return original
        return StreamBlend.apply(original, self.raw, self.deltas)


def importance_and_allocation(stats, coefficients, budget_ratio=1.0, kappa=1.2):
    keys = sorted(stats)
    if not keys or set(keys) != set(coefficients) or budget_ratio <= 0 or kappa < 0:
        raise ValueError('invalid importance inputs')
    k = len(stats[keys[0]]['mean_abs'])
    totals = [sum(stats[key]['mean_abs'][i] for key in keys) for i in range(k)]
    raw = {}
    for key in keys:
        row, alpha = stats[key], coefficients[key]
        if len(alpha) != k or any(len(v) != 1 for v in alpha):
            raise ValueError('importance requires stage-1 scalar coefficients')
        if any(not math.isfinite(v) or v < 0 for v in row['mean_abs']):
            raise ValueError('invalid task-vector statistics')
        raw[key] = row['numel'] * sum(abs(alpha[i][0]) * row['mean_abs'][i] / totals[i]
                                      for i in range(k) if totals[i] > 0)
    total = sum(raw.values())
    if total <= 0 or not math.isfinite(total):
        raise ValueError('no nonzero expert residual importance')
    scores = {key: value / total for key, value in raw.items()}
    budget = max(1, math.floor(len(keys) * budget_ratio))
    powered = {key: value ** kappa for key, value in scores.items()}
    normalizer = sum(powered.values())
    counts = {key: math.floor(budget * powered[key] / normalizer + 1e-12) for key in keys}
    # Equation (6) is floor allocation, NOT largest-remainder redistribution.
    for key, count in counts.items():
        if count:
            bounds(stats[key]['numel'], count)
    if sum(counts.values()) == 0:
        raise ValueError('floor allocation leaves no trainable coefficients; change the declared budget')
    return {'importance': scores, 'counts': counts, 'requested_budget_per_expert': budget,
            'used_budget_per_expert': sum(counts.values()), 'kappa': kappa,
            'budget_ratio': budget_ratio, 'zero_chunk_rule': 'fixed_prior_not_zero_delta'}


def coefficient_regularizer(mixes, prior, budget, experts):
    terms = [(mix.raw.sigmoid() - prior).abs().sum() for mix in mixes.values() if mix.count > 0]
    if not terms:
        raise ValueError('no trainable coefficients')
    return torch.stack(terms).sum() / (budget * experts)


def alignment_loss(student_logits, teacher_logits, student_hidden, teacher_hidden,
                   temperature=1.0, hidden_weight=0.1, tile=32):
    if student_logits.shape != teacher_logits.shape or student_hidden.shape != teacher_hidden.shape:
        raise ValueError('teacher / student alignment shape mismatch')
    if student_logits.ndim != 3 or student_logits.shape[0] != 1:
        raise ValueError('this memory-bounded implementation requires batch size 1')
    loss = student_logits.new_zeros((), dtype=torch.float32)
    length = student_logits.shape[1]
    for lo in range(0, length, tile):
        student = student_logits[:, lo:lo + tile].float() / temperature
        teacher = teacher_logits[:, lo:lo + tile].to(student.device).float() / temperature
        target = teacher.softmax(-1)
        loss = loss + torch.nn.functional.kl_div(student.log_softmax(-1), target,
                                                reduction='sum') * temperature ** 2 / length
    hid = torch.nn.functional.mse_loss(student_hidden.float(), teacher_hidden.to(student_hidden.device).float())
    return loss + hidden_weight * hid, {'kl': loss, 'hidden_mse': hid}


def coefficient_values(mixes):
    return {key: mix.raw.detach().sigmoid().cpu().tolist() for key, mix in mixes.items()}


def install_mix(model, key, deltas, count, prior):
    parent, name = key.rsplit('.', 1)
    module = model.get_submodule(parent)
    original = getattr(module, name)
    if not isinstance(original, nn.Parameter) or original.requires_grad:
        raise ValueError('expected a frozen, directly addressable parameter: ' + key)
    mix = ResidualMix(deltas, count, prior).to(original.device)
    if mix.is_zero_delta:
        return mix  # Keep the original frozen Base parameter; no parametrization needed.
    parametrize.register_parametrization(module, name, mix, unsafe=True)
    return mix

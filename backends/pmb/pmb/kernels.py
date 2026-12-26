"""Independent FP32 implementations. See METHOD.md for Qwen adapter differences.

No sample inputs, no task-loss or test-set optimization. Non-matrix policy is
specified by the engine, not silently inferred by these matrix operators.
"""
from __future__ import annotations

import math
import torch


def finite(value, name):
    if not torch.isfinite(value).all().item():
        raise ValueError('nonfinite tensor: ' + name)


def matrices(values):
    if not values or any(v.ndim != 2 or v.numel() == 0 for v in values):
        raise ValueError('nonempty matrices required')
    if any(v.shape != values[0].shape or v.device != values[0].device for v in values):
        raise ValueError('matrix shape/device mismatch')
    for value in values:
        if value.dtype != torch.float32:
            raise ValueError('FP32 kernels require explicit float32 inputs')
        finite(value, 'kernel input')


def norm(value):
    return torch.linalg.vector_norm(value).item()


@torch.no_grad()
def svc(deltas, carrier, alpha, rank_tile=128):
    """Paper Eq.18--23; output-space coef_cal_multi_ranks, target=-1.

    Tiling the spectral ranks avoids materializing [rank, experts, input_dim].
    No SVD perturbation fallback: numerical failures stop rather than change D.
    """
    matrices([carrier, *deltas])
    if not math.isfinite(alpha) or not 0 < alpha <= 1 or type(rank_tile) is not int or rank_tile < 1:
        raise ValueError('invalid SVC settings')
    if not torch.count_nonzero(carrier).item():
        return torch.zeros_like(carrier), {'zero_carrier': True, 'rank': min(carrier.shape)}
    u, sigma, vh = torch.linalg.svd(carrier, full_matrices=False)
    factors = []
    for start in range(0, len(sigma), rank_tile):
        basis = u[:, start:start + rank_tile].T.contiguous()
        merged_response = basis @ carrier
        scores = []
        for delta in deltas:
            response = basis @ delta
            score = (merged_response * response).sum(-1) / response.square().sum(-1).clamp_min(1e-12)
            scores.append(score.clamp_min(alpha))
        factors.append(torch.stack(scores).mean(0).reciprocal())
    gamma = torch.cat(factors)
    result = (u * (sigma * gamma).unsqueeze(0)) @ vh
    finite(result, 'SVC result')
    return result, {'rank': len(sigma), 'alpha': alpha, 'rank_tile': rank_tile,
                    'gamma_min': gamma.min().item(), 'gamma_max': gamma.max().item(),
                    'gamma_mean': gamma.mean().item(), 'carrier_norm': norm(carrier),
                    'result_norm': norm(result), 'spectral_sum_before': sigma.sum().item(),
                    'spectral_sum_after': (sigma * gamma).sum().item()}


@torch.no_grad()
def csp(base, carrier, rank):
    """Official outout branch: (I-U_r U_r^T) D (I-V_r V_r^T)."""
    matrices([base, carrier])
    if type(rank) is not int or rank < 1:
        raise ValueError('CSP fixed integer rank must be positive')
    if not torch.count_nonzero(base).item():
        # No privileged singular basis exists for an all-zero base.
        return carrier.clone(), {'zero_base_identity_extension': True, 'effective_rank': 0}
    u, sigma, vh = torch.linalg.svd(base, full_matrices=False)
    r = min(rank, len(sigma))
    left, right = u[:, :r].contiguous(), vh[:r].T.contiguous()
    left_part = left @ (left.T @ carrier)
    right_part = (carrier @ right) @ right.T
    overlap = left @ (left.T @ carrier @ right) @ right.T
    result = carrier - left_part - right_part + overlap
    finite(result, 'CSP result')
    denominator = max(norm(carrier), 1e-30)
    return result, {'requested_rank': rank, 'effective_rank': r,
                    'base_core_energy_fraction': (sigma[:r].square().sum() / sigma.square().sum()).item(),
                    'carrier_norm': denominator, 'result_norm': norm(result),
                    'left_leak_relative': norm(left.T @ result) / denominator,
                    'right_leak_relative': norm(result @ right) / denominator}


@torch.no_grad()
def poe_block(deltas, steps, jitter, tol):
    """Cauchy IRLS mode kernel on one (possibly rectangular) row block.

    Equivalent quadratic via left Gram, avoiding an input_dim^2 product.
    Preserves upstream early-stop return convention (previous iterate on stop).
    Exact-zero experts are explicitly omitted; upstream gives 0/0 on them.
    """
    matrices(deltas)
    if type(steps) is not int or steps < 1 or any(not math.isfinite(x) or x <= 0 for x in (jitter, tol)):
        raise ValueError('invalid PoE settings')
    active = [a for a in deltas if torch.count_nonzero(a).item()]
    skipped = len(deltas) - len(active)
    if not active:
        return torch.zeros_like(deltas[0]), {'zero_experts_omitted': skipped, 'iterations': 0}
    a = torch.stack(active)
    grams = a @ a.transpose(-1, -2)
    rhs = grams @ a
    norm_sq = a.square().sum((1, 2))
    identity = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)

    def solve(coeff):
        h = (grams * coeff[:, None, None]).sum(0) + jitter * identity
        b = (rhs * coeff[:, None, None]).sum(0)
        finite(h, 'PoE normal matrix'); finite(b, 'PoE rhs')
        # No automatic jitter escalation; changed objective needs a new config.
        return torch.cholesky_solve(b, torch.linalg.cholesky(h))

    merged = solve(torch.ones(len(active), dtype=a.dtype, device=a.device))
    changes, converged = [], False
    for _ in range(steps):
        diff = merged.unsqueeze(0) - a
        quadratic = (diff * (grams @ diff)).sum((1, 2)).clamp_min(0)
        denominator = quadratic + tol * norm_sq
        alpha = denominator.reciprocal()
        finite(alpha, 'PoE expert precision')
        candidate = solve(alpha)
        change = norm(candidate - merged)
        changes.append(change)
        if change < 1e-5:
            converged = True
            break
        merged = candidate
    finite(merged, 'PoE result')
    return merged, {'zero_experts_omitted': skipped, 'iterations': len(changes),
                    'converged': converged, 'last_change': changes[-1],
                    'upstream_early_stop_previous_iterate': True}


@torch.no_grad()
def poe(deltas, block_rows, steps, jitter, tol):
    matrices(deltas)
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError('PoE block_rows must be positive')
    result = torch.empty_like(deltas[0]); records = []
    for start in range(0, result.shape[0], block_rows):
        end = min(start + block_rows, result.shape[0])
        block, meta = poe_block([a[start:end] for a in deltas], steps, jitter, tol)
        result[start:end] = block
        records.append({'row_start': start, 'row_end': end, **meta})
    return result, {'variant': 'qwen_rectangular_row_blocks', 'block_rows': block_rows,
                    'all_rows_processed': result.shape[0], 'blocks': records}


@torch.no_grad()
def merge_matrix(method, base, deltas, cfg, *, compact_svd=False, test_scope=None):
    if test_scope is not None:
        compact_svd = bool(test_scope)
    if method == 'optmerge':
        from .optmerge_kernel import merge_matrices, OptMergeSettings
        settings = OptMergeSettings()
        if compact_svd:
            from .blocked_objective import solve
            update = solve(deltas, method, settings.steps, settings.learning_rate,
                           base.device, settings.momentum, settings.rank_divisor)
            return update.to(base.device), {'variant': 'test_compact_svd',
                                           'rank': min(base.shape) // (settings.rank_divisor or len(deltas)),
                                           'steps': settings.steps}
        return merge_matrices(deltas, settings)
    if method == 'wudi':
        matrices([base, *deltas])
        if len(deltas) == 1:
            return deltas[0].clone(), {'variant': 'streaming_wudi_single_expert', 'steps': 0, 'lr': 1e-5, 'active_experts': 1}
        rows, cols = base.shape
        if cols <= 4096:
            # Exact algebraic reduction of WUDI objective:
            # L(M) = sum_i ||(M - D_i) D_i^T||_F^2 / ||D_i||_F^2
            # grad(M) = 2 * (M @ G_sum - B_sum) where G_sum = sum_i (D_i^T D_i)/||D_i||^2, B_sum = sum_i D_i (D_i^T D_i)/||D_i||^2.
            g_sum = torch.zeros((cols, cols), dtype=torch.float32, device=base.device)
            b_sum = torch.zeros((rows, cols), dtype=torch.float32, device=base.device)
            mean_init = torch.zeros((rows, cols), dtype=torch.float32, device=base.device)
            active_terms = 0
            for d in deltas:
                d_f = d.float()
                mean_init.add_(d_f)
                n_sq = d_f.square().sum()
                if float(n_sq.item()) <= 0.0:
                    continue
                inv_n = 1.0 / n_sq
                gram_i = (d_f.T @ d_f) * inv_n
                g_sum.add_(gram_i)
                b_sum.add_(d_f @ gram_i)
                active_terms += 1
            mean_init.div_(len(deltas))
            if active_terms == 0:
                return torch.zeros_like(base), {'variant': 'streaming_wudi_zero', 'steps': 0, 'lr': 1e-5, 'active_experts': 0}
            with torch.enable_grad():
                merged = torch.nn.Parameter(mean_init.clone())
                optimizer = torch.optim.Adam([merged], lr=1e-5)
                for step in range(300):
                    optimizer.zero_grad(set_to_none=True)
                    grad = 2.0 * (merged.detach() @ g_sum - b_sum)
                    if not bool(torch.isfinite(grad).all()):
                        raise FloatingPointError(f'wudi non-finite gradient at step {step}')
                    merged.grad = grad
                    optimizer.step()
            update = merged.detach().to(device=base.device, dtype=base.dtype)
            finite(update, 'WUDI result')
            return update, {'variant': 'streaming_wudi_gram_adam', 'steps': 300, 'lr': 1e-5, 'active_experts': active_terms}
        from .blocked_objective import solve
        update = solve(deltas, 'wudi', steps=300, lr=1e-5, device=base.device)
        update = update.to(device=base.device, dtype=base.dtype)
        finite(update, 'WUDI result')
        return update, {'variant': 'streaming_wudi_adam', 'steps': 300, 'lr': 1e-5, 'active_experts': len(deltas)}
    matrices([base, *deltas])
    if method == 'poe-ebm':
        return poe(deltas, **cfg['poe'])
    carrier = sum(deltas, torch.zeros_like(base)) * cfg['carrier_scale']
    if method == 'svc':
        return svc(deltas, carrier, **cfg['svc'])
    if method == 'csp':
        return csp(base, carrier, **cfg['csp'])
    if method == 'ta':
        return carrier, {'carrier': 'sum', 'carrier_scale': cfg['carrier_scale']}
    if method == 'mean':
        return sum(deltas, torch.zeros_like(base)) / len(deltas), {'carrier': 'mean'}
    raise ValueError('unknown method')

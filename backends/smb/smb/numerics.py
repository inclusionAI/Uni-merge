"""Same RegMean normal equation, diagnosed FP32 fast path and FP64 fallback.

No ridge, jitter, pseudo-inverse, alpha search, sample change or tolerance change.
FP64 reference solves the EXACT already-assembled FP32 A/B after casting, not a
new Gram estimate. Diagonal equilibration is a change of variables only.
"""
import math
import time
import torch
from .common import finite

POLICY = {
    'version': 'regmean-numerics-v1',
    'statistics_dtype': 'float32',
    'normal_equation_assembly_dtype': 'float32',
    'first_solver': 'original_device_float32',
    'fallback': 'cpu_float64_diagonally_equilibrated_solve',
    'relative_residual_tolerance': 5e-4,
    'fallback_checks': 'cpu_float64_same_A_B_before_and_after_float32_cast',
    'jitter': 0, 'alpha_changed': False, 'pseudoinverse': False,
    'bf16_export_residual_guard_added': False,
}
TOLERANCE = 5e-4


def number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def device_residual(a, solution, rhs):
    # Keep the old expression, including its FP32 accumulation, as fast-path gate.
    numerator = torch.linalg.vector_norm(a @ solution - rhs)
    denominator = torch.linalg.vector_norm(rhs).clamp_min(1e-30)
    if number(numerator) is None or number(denominator) is None: return None
    return number(numerator / denominator)


def passed(value): return value is not None and value <= TOLERANCE


def cpu_residual(a, solution, rhs):
    solution = solution.detach().to(device='cpu', dtype=torch.float64)
    return number(torch.linalg.vector_norm(a @ solution - rhs) /
                  torch.linalg.vector_norm(rhs).clamp_min(1e-30))


def reference_solve(a, rhs):
    """D^-1 A D^-1 Y = D^-1 B; X = D^-1 Y. Never alter A or B."""
    d = a.diagonal().sqrt()
    if not bool(torch.isfinite(d).all()) or bool((d <= 0).any()):
        raise ValueError('invalid active diagonal; no jitter permitted')
    scaled = (a / d[:, None] / d[None, :]).contiguous()
    target = (rhs / d[:, None]).contiguous()
    return torch.linalg.solve(scaled, target) / d[:, None]


def matrix_diagnostics(a):
    diagonal = a.diagonal()
    result = {
        'active_diagonal_min': number(diagonal.min()),
        'active_diagonal_max': number(diagonal.max()),
        'active_diagonal_ratio': number(diagonal.max() / diagonal.min()),
        'symmetry_relative_error_cpu64': number((a-a.T).norm()/a.norm().clamp_min(1e-30)),
    }
    # Diagnostic only; no symmetrization or spectral editing in either solve.
    if len(a) <= 2048:
        d = diagonal.sqrt()
        scaled = a / d[:, None] / d[None, :]
        result['condition_2_cpu64'] = number(torch.linalg.cond(a))
        result['equilibrated_condition_2_cpu64'] = number(torch.linalg.cond(scaled))
    else:
        result['condition_2_cpu64'] = None
        result['condition_skip_reason'] = 'dimension > 2048; avoid extra full SVD; diagonal ratio is NOT condition number'
    return result


def solve_regmean(weights, grams, alpha=.3, diagnostics=None, compare_cpu=False):
    report = {'policy': POLICY, 'alpha': float(alpha), 'status': 'STARTED',
              'device': str(weights[0].device) if weights else None,
              'weight_shape': list(weights[0].shape) if weights else None}
    started = time.monotonic()
    def emit():
        if diagnostics is not None: diagnostics(dict(report))
    try:
        if len(weights) < 2 or len(grams) != len(weights) or not 0 <= alpha <= 1:
            raise ValueError('invalid regression inputs')
        if weights[0].ndim != 2 or any(w.shape != weights[0].shape for w in weights[1:]):
            raise ValueError('weight shape mismatch')
        gs = []
        for g in grams:
            g = finite(g.float(), 'Gram')
            if g.shape != (weights[0].shape[1],)*2: raise ValueError('Gram shape mismatch')
            if bool((g.diagonal() < 0).any()): raise ValueError('negative Gram diagonal')
            gs.append(alpha*g + (1-alpha)*torch.diag(torch.diagonal(g)))
        a = finite(sum(gs), 'normal system')
        rhs = finite(sum(g @ finite(w.float(), 'expert weight').T for g,w in zip(gs,weights)), 'normal target')
        active = a.diagonal() > 0
        merged = sum(w.float() for w in weights) / len(weights)
        report['active_coordinates'] = int(active.sum())
        if not bool(active.any()):
            report.update(status='PASSED', solver='unobserved_mean', seconds=time.monotonic()-started)
            emit(); return finite(merged, 'RegMean++ weight')
        system, target = a[active][:,active], rhs[active]
        candidate = None; residual = None
        try:
            candidate = torch.linalg.solve(system, target)
            residual = device_residual(system, candidate, target)
        except getattr(torch, 'OutOfMemoryError', torch.cuda.OutOfMemoryError):
            raise
        except RuntimeError as error:
            report['original_solve_error_type'] = type(error).__name__
            report['original_solve_error'] = str(error)[:240]
        report['original_device_fp32_relative_residual'] = residual
        report['original_check_passed'] = passed(residual)
        needs_reference = not passed(residual) or (compare_cpu and len(system) <= 2048)
        if not needs_reference:
            report['cpu64_reference'] = 'not_needed_fast_path' if not compare_cpu else 'doctor_success_reference_capped_at_dimension_2048'
            solved = candidate
            report['solver'] = 'original_device_float32'
        else:
            report['status'] = 'CPU64_REFERENCE_STARTED'; emit()
            ac = system.detach().to(device='cpu', dtype=torch.float64)
            bc = target.detach().to(device='cpu', dtype=torch.float64)
            report.update(matrix_diagnostics(ac))
            candidate_error = cpu_residual(ac, candidate, bc) if candidate is not None else None
            report['original_solution_cpu64_relative_residual'] = candidate_error
            reference = finite(reference_solve(ac, bc), 'CPU64 reference solution')
            error64 = cpu_residual(ac, reference, bc)
            rounded = finite(reference.float(), 'FP32 rounded reference')
            error32 = cpu_residual(ac, rounded, bc)
            report.update(cpu64_reference_relative_residual=error64,
                          fp32_cast_solution_cpu64_relative_residual=error32)
            if not passed(error64) or not passed(error32):
                raise ValueError('same-equation CPU64/FP32-cast residual exceeds unchanged 5e-4 tolerance')
            if passed(residual) and passed(candidate_error):
                solved = candidate
                report['solver'] = 'original_device_float32'
                report['diagnosis'] = 'original_solution_and_check_agree_with_cpu64_residual'
            else:
                solved = rounded.to(device=system.device)
                report['solver'] = 'cpu_float64_diagonally_equilibrated_solve'
                report['diagnosis'] = ('original_device_residual_disagrees_with_cpu64_check'
                    if passed(candidate_error) else 'original_fp32_solution_failed_same_system_cpu64_check')
                try:
                    report['fallback_device_fp32_relative_residual_diagnostic_only'] = device_residual(system, solved, target)
                except getattr(torch, 'OutOfMemoryError', torch.cuda.OutOfMemoryError):
                    raise
                except RuntimeError as error:
                    report['fallback_device_residual_error_diagnostic_only'] = type(error).__name__+': '+str(error)[:160]
            if candidate is not None:
                report['original_vs_reference_weight_relative_difference'] = number(
                    (candidate.detach().to('cpu',torch.float64)-reference).norm()/reference.norm().clamp_min(1e-30))
        merged[:,active] = solved.T
        finite(merged, 'RegMean++ weight')
        report.update(status='PASSED', seconds=time.monotonic()-started)
        emit(); return merged
    except Exception as error:
        report.update(status='FAILED', error_type=type(error).__name__, error=str(error)[:240],
                      seconds=time.monotonic()-started)
        emit(); raise

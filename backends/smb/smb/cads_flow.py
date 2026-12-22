"""Conflict-Aware Dual-Subspace Spectral Flow (CADS-Flow) for SMB backend.

Supports:
  - calibflow: frozen-carrier spectral flow with an optional zero-target general anchor.
  - cads-flow (1-Pass): blind-spot alignment + log-compressed interference protection.
  - cads-flow-irls (2-Pass): blind-spot alignment + median-centered functional-residual IRLS.
"""
from __future__ import annotations
import math
import statistics
import sys
from collections.abc import Sequence
from typing import Any
import torch
from .common import event, finite

from .cads_settings import (
    COLLECTION_DEFAULTS, DEFAULT_CALIBFLOW, DEFAULT_IRLS, DEFAULT_STEP1,
    GENERAL_ROLE, METHODS, _ALLOWED, default_settings, resolve_settings, validate_settings,
)

EPS = 1e-12


def _log_residuals(residuals):
    if not len(residuals) or not all(map(math.isfinite, residuals)):
        raise ValueError("Expected nonempty finite residuals")
    logs = [math.log(max(r, EPS)) for r in residuals]
    center = statistics.median(logs)
    mad = 1.4826 * statistics.median(abs(x - center) for x in logs)
    return logs, center, mad


def smooth_irls_weights(
    residuals: Sequence[float],
    gamma_max: float = math.log(1.26),
    tau: float = 2.0,
    min_scale: float = 0.25,
) -> tuple[list[float], dict[str, Any]]:
    """Map robust log residuals to bounded raw weights, then normalize to mean one."""
    if not (0 <= gamma_max <= math.log(sys.float_info.max) and 0 < tau < math.inf and 0 < min_scale < math.inf):
        raise ValueError("Invalid smooth IRLS parameters")
    logs, center, mad = _log_residuals(residuals)
    scale = max(mad, min_scale)
    # libm can round tanh to +/-1, or exp to an endpoint even for an
    # interior tanh. Keep the open interval representable in both steps.
    limit = math.nextafter(1.0, 0.0)
    values = [math.tanh(((x - center) / scale) / tau) for x in logs]
    values = [math.copysign(limit, x) if abs(x) == 1.0 else x for x in values]
    upper = math.exp(gamma_max)
    inner_lo, inner_hi = math.nextafter(1.0 / upper, 1.0), math.nextafter(upper, 1.0)
    raw = [max(inner_lo, min(inner_hi, math.exp(gamma_max * x))) for x in values]
    avg = sum(raw) / len(raw)
    if not math.isfinite(avg):
        avg = statistics.mean(raw)
    return [w / avg for w in raw], {
        "raw_weights": raw,
        "median_log_res": center,
        "mad": mad,
        "scale": scale,
        "max_abs_tanh": max(map(abs, values)),
        "saturated_count": 0,
    }


def hard_clip_weights(
    residuals: Sequence[float],
    irls_gamma: float = 0.85,
    w_min: float = 0.84,
    w_max: float = 1.26,
) -> tuple[list[float], dict[str, Any]]:
    """Original median-centered IRLS control, clipping before normalization."""
    if not (0 <= irls_gamma < math.inf and 0 < w_min <= w_max < math.inf):
        raise ValueError("Invalid hard IRLS parameters")
    logs, center, mad = _log_residuals(residuals)
    lo, hi = math.log(w_min), math.log(w_max)
    updates = [irls_gamma * (x - center) for x in logs]
    raw = [w_min if x <= lo else w_max if x >= hi else math.exp(x) for x in updates]
    avg = statistics.mean(raw)
    return [w / avg for w in raw], {
        "raw_weights": raw,
        "median_log_res": center,
        "mad": mad,
        "saturated_count": sum(x <= lo or x >= hi for x in updates),
    }


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return 0.0 if n == 0 else (s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def _clipped_weight(log_weight, cfg):
    if log_weight >= math.log(cfg['w_max']):
        return cfg['w_max']
    if log_weight <= math.log(cfg['w_min']):
        return cfg['w_min']
    return math.exp(log_weight)


@torch.no_grad()
def safe_eigh(matrix: torch.Tensor, *, key: str | None = None, fp32_retry=False) -> tuple[torch.Tensor, torch.Tensor, bool]:
    sym = finite(0.5 * (matrix.float() + matrix.float().T), 'cads_eigh_input')
    try:
        ev, vec = torch.linalg.eigh(sym)
        if bool(torch.isfinite(ev).all()) and bool(torch.isfinite(vec).all()):
            return ev, vec, False
        del ev, vec
    except RuntimeError as exc:
        if not fp32_retry and 'out of memory' in str(exc).lower():
            raise
    if fp32_retry:
        event('calibflow_eigh_cpu_fp32_fallback', key=key, shape=list(sym.shape))
        ev, vec = torch.linalg.eigh(sym.cpu())
        if not bool(torch.isfinite(ev).all() & torch.isfinite(vec).all()):
            raise FloatingPointError('CPU eigh returned a non-finite eigendecomposition')
        return ev.to(matrix.device), vec.to(matrix.device), True
    event('cads_eigh_cpu_fp64_fallback', key=key, shape=list(sym.shape))
    ev64, vec64 = torch.linalg.eigh(sym.detach().to(device='cpu', dtype=torch.float64))
    return (
        finite(ev64.to(device=matrix.device, dtype=torch.float32), 'cads_eigh_evals'),
        finite(vec64.to(device=matrix.device, dtype=torch.float32), 'cads_eigh_vecs'),
        True,
    )


@torch.no_grad()
def spectral_flow(H: torch.Tensor, R: torch.Tensor, D_init: torch.Tensor, t_eff: float, *,
                  key: str | None = None, mask_nullspace: bool = False):
    if mask_nullspace:
        mu, vectors, fallback = safe_eigh(H, key=key, fp32_retry=True)
        mu.clamp_min_(0.0)
        z = t_eff * mu
        decay = -torch.expm1(-z)
        # phi_1(-z) = (1 - exp(-z)) / z, with continuous value 1 at z = 0.
        series = 1 + z * (-0.5 + z * (1 / 6 + z * (-1 / 24 + z / 120)))
        phi = t_eff * torch.where(z < 1e-4, series, decay / z.clamp_min(EPS))
        initial = D_init.float()
        update = (R.float() @ vectors) * phi - (initial @ vectors) * decay
        # The response vanishes on this subspace by construction. Suppress
        # projection noise only at exact zero, retaining all small positive modes.
        update.masked_fill_(mu == 0, 0)
        return initial + update @ vectors.T, fallback
    mu, V, fb = safe_eigh(H, key=key)
    mu = mu.clamp_min(0.0)
    z = t_eff * mu
    ome = -torch.expm1(-z)
    phi1 = torch.where(z < 1e-4, 1.0 - 0.5 * z + (z * z) / 6.0 - (z * z * z) / 24.0, ome / z.clamp_min(1e-12))
    D_out = D_init + ((R @ V) * (t_eff * phi1).unsqueeze(0) - (D_init @ V) * ome.unsqueeze(0)) @ V.T
    return finite(D_out, 'cads_spectral_flow'), fb


@torch.no_grad()
def unit_trace_gram(gram: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, bool]:
    g = gram.to(device=device, dtype=torch.float32)
    g = finite(0.5 * (g + g.T), 'cads_gram')
    tr = float(torch.trace(g).item())
    return (g / tr, True) if tr > 1e-12 else (torch.zeros_like(g), False)


@torch.no_grad()
def solve_cads_flow_layer(
    base: torch.Tensor,
    weights: list[torch.Tensor],
    grams: list[torch.Tensor],
    cads_cfg: dict[str, Any] | None = None,
    *,
    method: str = 'cads-flow',
    general_gram: torch.Tensor | None = None,
    key: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if not weights or len(weights) != len(grams):
        raise ValueError('matching nonempty expert weights and Grams required')
    if base.ndim != 2 or any(w.shape != base.shape for w in weights) or any(g.shape != (base.shape[1],)*2 for g in grams):
        raise ValueError('CADS weight or Gram shape mismatch')
    if method == 'cads-flow' and isinstance(cads_cfg, dict) and cads_cfg.get('mode') == 'calibflow':
        method = 'calibflow'
    cfg = resolve_settings({'cads_flow': cads_cfg}, method)
    base_f = finite(base.float(), 'cads_base')
    dev = base_f.device
    deltas = torch.stack([finite(w.to(device=dev, dtype=torch.float32) - base_f, 'cads_delta') for w in weights], dim=0)
    K, d_out, d_in = deltas.shape
    norms_sq = finite(torch.linalg.vector_norm(deltas.flatten(1), dim=1).square(), 'delta norms').tolist()
    active_exp = [ns > 1e-12 for ns in norms_sq]

    S_list, valid_gram = [], []
    for g in grams:
        sg, ok = unit_trace_gram(g, dev)
        S_list.append(sg); valid_gram.append(ok)

    # A zero delta with observed inputs still constrains the solution towards
    # base. An expert with neither update nor curvature must not change the
    # horizon, initial displacement or normalization of the active weights.
    contributing = [active_exp[e] or (valid_gram[e] and cfg['alpha_center'] > 0) for e in range(K)]
    k_eff = sum(contributing)
    t_eff = cfg['time_horizon'] * (d_in / k_eff if cfg['dim_scaled'] else 1.) if k_eff else 0.
    info = {'mode': cfg['mode'], 'k_eff': k_eff, 't_eff': t_eff, 'valid_grams': valid_gram}
    if cfg['mode'] == 'calibflow':
        if general_gram is not None and general_gram.shape != (d_in, d_in):
            raise ValueError('general Gram shape mismatch')
        sigma, valid = unit_trace_gram(general_gram, dev) if general_gram is not None else (None, False)
        delta, diagnostics = _calibflow_delta(deltas, norms_sq, S_list, contributing, cfg,
                                              sigma if valid else None, key)
        merged = finite((base_f + delta).to(torch.bfloat16), 'calibflow_merged_weight')
        return merged, info | diagnostics
    if not any(active_exp):
        return base_f.to(torch.bfloat16), info | {'zero_delta': True, 'alphas': [0.0] * K,
            'weights': [float(c) for c in contributing], 'aligns': [0.0] * K, 'cpu_eigh_fallback': False}

    def normalize(raw):
        mean = sum(w for w, use in zip(raw, contributing) if use) / k_eff
        return [w / mean if use else 0.0 for w, use in zip(raw, contributing)]

    G_wudi = []
    for e in range(K):
        if active_exp[e]:
            G_wudi.append((deltas[e].T @ deltas[e]) / norms_sq[e])
        else:
            deltas[e].zero_()
            G_wudi.append(deltas.new_zeros((d_in, d_in)))

    aligns = []
    for e in range(K):
        if active_exp[e] and valid_gram[e]:
            gn, sn = float(G_wudi[e].norm().item()), float(S_list[e].norm().item())
            aligns.append(float((G_wudi[e] * S_list[e]).sum().item()) / (gn * sn) if (gn > 1e-12 and sn > 1e-12) else 0.0)
        else:
            aligns.append(0.0)

    av = [e for e in range(K) if active_exp[e] and valid_gram[e]]
    mean_al = (sum(aligns[e] for e in av) / len(av)) if av else 0.0
    alphas = []
    for e in range(K):
        if not valid_gram[e]:
            alphas.append(0.0)
        elif cfg['alpha_gain'] > 0.0 and mean_al > 1e-8 and active_exp[e]:
            alphas.append(max(cfg['alpha_min'], min(cfg['alpha_max'], cfg['alpha_center'] + cfg['alpha_gain'] * (mean_al - aligns[e]) / mean_al)))
        else:
            alphas.append(cfg['alpha_center'])

    if k_eff == 1:
        # The only update is already a stationary point. Avoid introducing
        # tiny nonzero entries by projecting it into and out of an eigenbasis.
        index = contributing.index(True)
        norm = deltas[index].norm().item()
        return weights[index].to(device=dev, dtype=torch.bfloat16), info | {
            'zero_delta': False, 'alphas': alphas, 'aligns': aligns,
            'weights': [float(c) for c in contributing], 'cpu_eigh_fallback': False,
            'd_init_norm': norm, 'd_star_norm': norm,
        }

    G_list = [(1.0 - alphas[e]) * G_wudi[e] + alphas[e] * S_list[e] for e in range(K)]
    D_init = deltas.sum(dim=0)
    del G_wudi
    cpu_fb = False
    mode = cfg['mode']

    if mode == 'irls':
        H0, R0 = deltas.new_zeros((d_in, d_in)), deltas.new_zeros((d_out, d_in))
        for e in range(K):
            H0.add_(G_list[e]); R0.addmm_(deltas[e], G_list[e])
        D0, fb0 = spectral_flow(H0, R0, D_init, t_eff, key=key)
        cpu_fb |= fb0; del H0, R0
        res_b, act_lr = [], []
        for e in range(K):
            if active_exp[e]:
                diff = D0 - deltas[e]
                num = float(((diff @ G_list[e]) * diff).sum().item())
                den = float(((deltas[e] @ G_list[e]) * deltas[e]).sum().item())
                rv = num / max(den, 1e-12)
                res_b.append(rv); act_lr.append(math.log(max(rv, 1e-12)))
            else:
                res_b.append(0.0)
        if cfg['irls_gamma'] > 0.0 and act_lr:
            med_lr = _median(act_lr)
            w_e = normalize([_clipped_weight(cfg['irls_gamma'] * (math.log(max(res_b[e], 1e-12)) - med_lr), cfg)
                             if active_exp[e] else 1.0 for e in range(K)])
        else:
            w_e = normalize([1.0] * K)
        Hw, Rw = deltas.new_zeros((d_in, d_in)), deltas.new_zeros((d_out, d_in))
        for e in range(K):
            Hw.add_(G_list[e], alpha=w_e[e]); Rw.addmm_(deltas[e], G_list[e], alpha=w_e[e])
        D_star, fb1 = spectral_flow(Hw, Rw, D_init, t_eff, key=key)
        cpu_fb |= fb1; extra = {'residuals_before': res_b}
    else:
        log_i = []
        if cfg['conflict_beta'] > 0.0 and av:
            for e in range(K):
                if active_exp[e] and valid_gram[e]:
                    Se = S_list[e]
                    se_val = float(((deltas[e] @ Se) * deltas[e]).sum().item())
                    ot_val = sum(float(((deltas[j] @ Se) * deltas[j]).sum().item()) for j in range(K) if j != e and active_exp[j])
                    log_i.append(math.log1p(max(0.0, ot_val / max(se_val, 1e-12))))
                else:
                    log_i.append(0.0)
            mean_li = sum(log_i[e] for e in av) / len(av)
            w_e = normalize([_clipped_weight(cfg['conflict_beta'] * (log_i[e] - mean_li), cfg)
                             if active_exp[e] and valid_gram[e] else 1.0 for e in range(K)])
        else:
            log_i, w_e = [0.0] * K, normalize([1.0] * K)
        Hc, Rc = deltas.new_zeros((d_in, d_in)), deltas.new_zeros((d_out, d_in))
        for e in range(K):
            Hc.add_(G_list[e], alpha=w_e[e]); Rc.addmm_(deltas[e], G_list[e], alpha=w_e[e])
        D_star, fb1 = spectral_flow(Hc, Rc, D_init, t_eff, key=key)
        cpu_fb |= fb1; extra = {'log_interf': log_i}

    merged = finite(base_f + D_star, 'cads_merged_weight').to(torch.bfloat16)
    return merged, info | {
        'zero_delta': False, 'alphas': alphas, 'weights': w_e,
        'aligns': aligns, 'd_init_norm': float(D_init.norm().item()),
        'd_star_norm': float(D_star.norm().item()), 'cpu_eigh_fallback': cpu_fb, **extra,
    }


def _energy(delta, gram):
    value = float(((delta @ gram) * delta).sum())
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite functional energy")
    return value


def _calibflow_delta(work, norms, real, contributing, cfg, sigma, key):
    """FP32 solve before adding the Base and rounding for export."""
    width = work.shape[-1]
    k_eff = sum(contributing)
    active = [i for i, norm in enumerate(norms) if norm > EPS]
    lam = float(cfg['lambda_gen']) if sigma is not None else 0.0
    t_eff = cfg['time_horizon'] * (width / (k_eff + lam) if cfg['dim_scaled'] else 1.) if k_eff else 0.
    grams, aligns = [], []
    for delta, norm, s in zip(work, norms, real):
        if norm > EPS:
            p = (delta.T @ delta) / norm
        else:
            delta.zero_()
            p = torch.zeros_like(s)
        pn, sn = float(p.norm()), float(s.norm())
        if not math.isfinite(sn):
            raise ValueError('Non-finite specialist Gram norm')
        aligns.append(float((p * s).sum()) / (pn * sn) if pn > EPS and sn > EPS else 0.)
        grams.append(p)
    average = statistics.mean(a for a, use in zip(aligns, contributing) if use) if k_eff else 0.
    alphas = [cfg['alpha_center']] * len(work)
    if cfg['alpha_gain'] > 0. and average > 1e-8:
        alphas = [min(cfg['alpha_max'], max(cfg['alpha_min'],
                  cfg['alpha_center'] + cfg['alpha_gain'] * (average - a) / average)) for a in aligns]
    for p, s, alpha in zip(grams, real, alphas):
        p.mul_(1. - alpha).add_(s, alpha=alpha)

    initial = work.sum(0)
    weights = list(map(float, contributing))

    def flow():
        hessian = torch.zeros_like(grams[0])
        response = torch.zeros_like(initial)
        for delta, gram, weight in zip(work, grams, weights):
            hessian.add_(gram, alpha=weight)
            response.addmm_(delta, gram, alpha=weight)
        if lam:
            # The Base target is a zero delta, so only H changes.
            hessian.add_(sigma, alpha=lam)
        return spectral_flow(hessian, response, initial, t_eff, key=key, mask_nullspace=True)

    denominators = {i: max(_energy(work[i], grams[i]), EPS) for i in active}

    def residuals(result):
        return [_energy(result - d, g) / denominators[i] if i in denominators else 0.
                for i, (d, g) in enumerate(zip(work, grams))]

    result, fallback = flow() if active else (torch.zeros_like(initial), False)
    before = residuals(result)
    gen_init = gen_pilot = gen_final = ratio = None
    if sigma is not None:
        gen_init, gen_pilot = _energy(initial, sigma), _energy(result, sigma)

    mode = cfg['reweight_mode']
    observed = [before[i] for i in active]
    raw = weights.copy()
    if active and mode != 'none':
        if mode == 'smooth_tanh':
            updates, stats = smooth_irls_weights(observed, cfg['gamma_max'], cfg['tau'], cfg['min_scale'])
        else:
            updates, stats = hard_clip_weights(observed, cfg['irls_gamma'], cfg['w_min'], cfg['w_max'])
        # Updates already have mean one. Contributing zero deltas retain unit weight.
        for i, w, r in zip(active, updates, stats['raw_weights']):
            weights[i], raw[i] = w, r
        del result
        result, second_fb = flow()
        fallback |= second_fb
        after = residuals(result)
    else:
        _, center, mad = _log_residuals(observed or [0.])
        stats = {'median_log_res': center, 'mad': mad, 'saturated_count': 0}
        after = before
    if sigma is not None:
        gen_final = _energy(result, sigma) if active and mode != 'none' else gen_pilot
        ratio = gen_final / max(gen_init, EPS)
    return finite(result, 'calibflow_delta'), {
        'lambda_gen': cfg['lambda_gen'], 'eff_lambda_gen': lam, 'valid_general_gram': sigma is not None,
        't_eff': t_eff, 'reweight_mode': mode, 'saturated_count': stats['saturated_count'],
        'max_abs_tanh': stats.get('max_abs_tanh'), 'mad': stats['mad'], 'scale': stats.get('scale'),
        'median_log_res': stats['median_log_res'], 'residuals_before': before, 'residuals_after': after,
        'gen_energy_init': gen_init, 'gen_energy_pilot': gen_pilot, 'gen_energy_final': gen_final,
        'gen_damping_ratio': ratio, 'alphas': alphas, 'aligns': aligns, 'weights': weights,
        'raw_weights': raw, 'd_init_norm': float(initial.norm()), 'd_star_norm': float(result.norm()),
        'cpu_eigh_fallback': fallback, 'zero_delta': not active,
    }

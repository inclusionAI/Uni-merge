"""InvSpec (Invariant Rational Spectral Flow) solver for the SMB backend.

Unifies four scale-, noise-, clone-, and K-invariant mathematical upgrades over
CalibFlow v1 while remaining 100% real-SPD Cholesky safe across CUDA, PPU, and CPU:
  1. Quadruple-Invariant Expert Measure:
     - Zero-FLOP Marchenko-Pastur shape-invariant structural noise gate (exact 0 weight on isotropic noise).
     - Quality-weighted cosine deduplication with exact twin counting (exact clone invariance).
     - Deadzone-log scale-invariant functional energy weighting across cross-regime RL/SFT gaps.
     - Proportional general anchoring (rho_gen * K_eff) + isotropic Base prior (lambda_iso * K_eff / 4).
  2. Symplectic Quadratic FP64 Tikhonov Leverage Projection (`quad_f64`, `tau=8.0`, `mix=0.50`,
     `project_proxy=True`): mitigates severe rank collapse on wide projections (e.g. Gemma-4 / Qwen3.5).
  3. Single-Cholesky Restricted-Denominator Rational Flow (`RDR-8`, `a=0.11`):
     evaluates Y @ (t_eff * phi_1(t_eff * H)) via ONE real SPD Cholesky factorization of
     A = I + 0.11 * t_eff * H (lambda_min(A) >= 1.0) + 8 Horner triangular solves
     (<= 3.02e-4 uniform relative error, zero eigh, zero complex64, 23-35x faster than eigh).
  4. Native 3D-Batched Packed MoE Solver + 0-FLOP `CoNorm` Anchored Co-Merged 1D RMSNorms.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import dataclasses
import math
from typing import Any

import torch

from .common import finite
from .invspec_settings import (
    DEFAULT_INVSPEC,
    TIKHONOV_MODES,
    default_settings,
    resolve_settings,
    validate_settings,
)

EPS = 1e-12

# Universal CRAM-3 (6-pole, 3 conjugate pairs) minimax constants for phi_1(z) = (1 - exp(-z))/z
# Uniform relative error <= 9.02e-6 across z in [0, 1e6].
CRAM3_THETAS: tuple[complex, ...] = (
    0.0021664255 + 6.2721923133j,
    2.8116035023 + 3.8612719818j,
    3.7361611866 + 1.3621249201j,
)
CRAM3_WEIGHTS: tuple[complex, ...] = (
    0.1052529877 - 0.0678548257j,
    -1.4605442610 - 0.6252095396j,
    1.8552912733 + 4.1599070560j,
)

# Single-Cholesky Restricted-Denominator Rational (RDR-8) minimax constants for phi_1(z) = (1 - exp(-z))/z
# R_8(z) = sum_{k=1}^8 c_k / (1 + a*z)^k; uniform relative error <= 3.02e-4 across z in [0, 1e6].
RDR8_POLE_A: float = 0.11
RDR8_WEIGHTS: tuple[float, ...] = (
    0.11,
    0.10759876,
    0.17441065,
    -0.49011862,
    2.73477419,
    -5.7312221,
    6.40356253,
    -2.30930678,
)


@dataclass(frozen=True)
class InvSpecConfig:
    alpha_center: float = 0.42
    alpha_gain: float = 0.75
    alpha_min: float = 0.24
    alpha_max: float = 0.62
    alpha_override: float | None = None
    t_s: float = 2.5
    beta_energy: float = 0.65
    inv_energy_min: float = 0.10
    inv_energy_max: float = 25.0
    energy_deadzone: float = 3.0
    mp_rank_hi: float = 0.80
    mp_rank_span: float = 0.50
    q_min: float = 0.0
    dedup_power: float = 4.0
    scale_anchor_mode: str = 'proportional'
    rho_gen: float = 0.35
    lambda_iso: float = 0.50
    use_dedup: bool = True
    use_struct_gate: bool = True
    solver: str = 'rdr8_f64'
    init_mode: str = 'zero'
    tikhonov_tau: float = 8.0
    tikhonov_mode: str = 'quad_f64'
    tikhonov_mix: float = 0.50
    project_proxy: bool = True
    conorm: bool = True
    consensus_anchor: bool = False
    max_dstar_ratio: float = 12.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> 'InvSpecConfig':
        return cls(
            alpha_center=float(cfg.get('alpha_center', 0.42)),
            alpha_gain=float(cfg.get('alpha_gain', 0.75)),
            alpha_min=float(cfg.get('alpha_min', 0.24)),
            alpha_max=float(cfg.get('alpha_max', 0.62)),
            alpha_override=None if cfg.get('alpha_override') is None else float(cfg['alpha_override']),
            t_s=float(cfg.get('time_horizon', 2.5)),
            beta_energy=float(cfg.get('beta_energy', 0.65)),
            inv_energy_min=float(cfg.get('inv_energy_min', 0.10)),
            inv_energy_max=float(cfg.get('inv_energy_max', 25.0)),
            energy_deadzone=float(cfg.get('energy_deadzone', 3.0)),
            mp_rank_hi=float(cfg.get('mp_rank_hi', 0.80)),
            mp_rank_span=float(cfg.get('mp_rank_span', 0.50)),
            q_min=float(cfg.get('q_min', 0.0)),
            dedup_power=float(cfg.get('dedup_power', 4.0)),
            scale_anchor_mode=str(cfg.get('scale_anchor_mode', 'proportional')),
            rho_gen=float(cfg.get('rho_gen', 0.35)),
            lambda_iso=float(cfg.get('lambda_iso', 0.50)),
            use_dedup=bool(cfg.get('use_dedup', True)),
            use_struct_gate=bool(cfg.get('use_struct_gate', True)),
            solver=str(cfg.get('solver', 'rdr8_f64')),
            init_mode=str(cfg.get('init_mode', 'zero')),
            tikhonov_tau=float(cfg.get('tikhonov_tau', 8.0)),
            tikhonov_mode=str(cfg.get('tikhonov_mode', 'quad_f64')),
            tikhonov_mix=float(cfg.get('tikhonov_mix', 0.50)),
            project_proxy=bool(cfg.get('project_proxy', True)),
            conorm=bool(cfg.get('conorm', True)),
            consensus_anchor=bool(cfg.get('consensus_anchor', False)),
            max_dstar_ratio=float(cfg.get('max_dstar_ratio', 12.0)),
        )


def _validate_leverage_options(mode: str, mix: float) -> None:
    if mode not in TIKHONOV_MODES:
        raise ValueError(f'Unknown Tikhonov mode {mode!r}, expected one of {TIKHONOV_MODES}')
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f'Tikhonov mix must be in [0, 1], got {mix}')


@torch.no_grad()
def tikhonov_leverage_gram_with_stats(
    sigma: torch.Tensor,
    tau_scale: float,
    *,
    mode: str = 'quad_f64',
    mix: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return blended unit-trace Grams and the unblended leverage effective ranks."""
    _validate_leverage_options(mode, mix)
    if tau_scale <= 0.0:
        sigma = sigma.to(torch.float32)
        return sigma, sigma.new_ones(sigma.shape[:-2])

    unbatched = sigma.ndim == 2
    if unbatched:
        sigma = sigma.unsqueeze(0)
    b, d, _ = sigma.shape
    if b > 1 and d >= 4096:
        f_out = torch.empty((b, d, d), device=sigma.device, dtype=torch.float32)
        r_out = torch.empty((b,), device=sigma.device, dtype=torch.float32)
        for i in range(b):
            fi, ri = tikhonov_leverage_gram_with_stats(sigma[i], tau_scale, mode=mode, mix=mix)
            f_out[i].copy_(fi)
            r_out[i] = ri
            del fi
        return f_out, r_out

    work_dtype = torch.float64 if mode.endswith('_f64') else torch.float32
    s = sigma.to(work_dtype)
    s = (s + s.transpose(-1, -2)).mul_(0.5)
    tr = s.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    s.div_(torch.where(tr > EPS, tr, 1.0)[:, None, None])
    empty = (tr <= EPS)[:, None, None]
    s.masked_fill_(empty, 0.0)
    tau = float(tau_scale) / d

    a = s.clone()
    diagonal = a.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(tau)
    chol, info = torch.linalg.cholesky_ex(a)
    if bool((info != 0).any()):
        for jitter in (max(1e-6 * tau, 1e-8), 1e-4 * tau, 1e-2 * tau):
            del chol
            diagonal.add_((info != 0)[:, None] * jitter)
            chol, info = torch.linalg.cholesky_ex(a)
            if not bool((info != 0).any()):
                break
        else:
            raise RuntimeError(f'Tikhonov Cholesky failed for width {d}, tau_scale={tau_scale}')
    del a, diagonal

    m = torch.cholesky_solve(s, chol)
    del chol
    if mix == 1.0:
        del s
    quadratic = mode.startswith('quad')
    s_tilde = m.transpose(-1, -2) @ m if quadratic else m
    del m
    s_tilde = (s_tilde + s_tilde.transpose(-1, -2)).mul_(0.5)
    eff_rank = s_tilde.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(EPS)
    f = s_tilde.div_(eff_rank[:, None, None])
    if mix < 1.0:
        f.mul_(mix).add_(s, alpha=1.0 - mix)
        del s
    f = f.to(torch.float32)
    del s_tilde
    eff_rank = eff_rank.to(torch.float32)
    if not bool(torch.isfinite(f).all()):
        raise RuntimeError(f'Non-finite Tikhonov projection for width {d}, tau_scale={tau_scale}')
    if unbatched:
        f, eff_rank = f.squeeze(0), eff_rank.squeeze(0)
    return f, eff_rank


@torch.no_grad()
def tikhonov_leverage_gram(
    sigma: torch.Tensor,
    tau_scale: float,
    *,
    mode: str = 'quad_f64',
    mix: float = 0.50,
) -> torch.Tensor:
    return tikhonov_leverage_gram_with_stats(sigma, tau_scale, mode=mode, mix=mix)[0]


def _functional_energy(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return ((x @ g) * x).sum(dim=(-2, -1))


def normalized_weight_gram(deltas: torch.Tensor) -> torch.Tensor:
    energy = deltas.square().sum(dim=(-2, -1), keepdim=True)
    gram = deltas.transpose(-1, -2) @ deltas
    return torch.where(energy > EPS, gram / energy.clamp_min(EPS), 0.0)


@torch.no_grad()
def dual_metrics(
    deltas: torch.Tensor,
    sigmas: torch.Tensor,
    cfg: InvSpecConfig,
    pi_hat: torch.Tensor | None = None,
    *,
    proxies: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if proxies is None:
        proxies = normalized_weight_gram(deltas)
    if cfg.project_proxy and cfg.tikhonov_tau > 0.0:
        proxies = tikhonov_leverage_gram(
            proxies, cfg.tikhonov_tau, mode=cfg.tikhonov_mode, mix=cfg.tikhonov_mix,
        )
    if cfg.alpha_override is not None:
        a_ov = float(cfg.alpha_override)
        alpha = deltas.new_full((deltas.shape[0],), a_ov)
        if valid_mask is not None:
            alpha = torch.where(valid_mask, alpha, torch.zeros_like(alpha))
        a = alpha[:, None, None]
        metrics = (1.0 - a) * proxies + a * sigmas
        return metrics, proxies, alpha
    scale = torch.linalg.matrix_norm(proxies) * torch.linalg.matrix_norm(sigmas)
    align = (proxies * sigmas).sum(dim=(-2, -1)) / (scale + EPS)
    if valid_mask is not None:
        base_w = pi_hat if pi_hat is not None else torch.ones_like(align)
        valid_w = torch.where(valid_mask, base_w, torch.zeros_like(base_w))
        valid_w_sum = valid_w.sum()
        mean_a = (valid_w * align).sum() / valid_w_sum.clamp_min(EPS) if float(valid_w_sum.item()) > EPS else align.new_zeros(())
    else:
        mean_a = (pi_hat * align).sum() if pi_hat is not None else align.mean()
    contrast = (mean_a - align) / mean_a.clamp_min(1e-8)
    alpha = torch.where(mean_a > 1e-8, cfg.alpha_center + cfg.alpha_gain * contrast, cfg.alpha_center)
    alpha = alpha.clamp(cfg.alpha_min, cfg.alpha_max)
    if valid_mask is not None:
        alpha = torch.where(valid_mask, alpha, torch.zeros_like(alpha))
    a = alpha[:, None, None]
    metrics = (1.0 - a) * proxies + a * sigmas
    return metrics, proxies, alpha


@torch.no_grad()
def compute_invariant_measure(
    deltas: torch.Tensor,
    sigmas: torch.Tensor,
    proxies: torch.Tensor,
    cfg: InvSpecConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact clone- & noise-invariant expert measure pi_e = dedup_e * q_gate_e and K_eff = sum(pi_e)."""
    k, d_out, d_in = deltas.shape
    device = deltas.device

    p_frob_sq = proxies.square().sum(dim=(-2, -1)).clamp_min(EPS)
    mp_norm_rank = float(d_out + d_in + 1) / (float(d_out * d_in) * p_frob_sq)
    if cfg.use_struct_gate and min(d_out, d_in) >= 64:
        q_gate = ((cfg.mp_rank_hi - mp_norm_rank) / cfg.mp_rank_span).clamp(cfg.q_min, 1.0)
    else:
        q_gate = torch.ones(k, device=device, dtype=torch.float32)

    if cfg.use_dedup and k > 1:
        neutral_g = 0.5 * proxies + 0.5 * sigmas
        act_vecs = (deltas @ neutral_g).reshape(k, -1)
        act_unit = act_vecs / act_vecs.norm(dim=1, keepdim=True).clamp_min(EPS)
        sim = (act_unit @ act_unit.T).clamp_min(0.0).pow(cfg.dedup_power)
        clones = torch.ones_like(q_gate)
        candidates = (sim.triu(diagonal=1) > 0.9999).nonzero().tolist()
        for i, j in candidates:
            if torch.equal(deltas[i], deltas[j]) and torch.equal(sigmas[i], sigmas[j]):
                clones[i] += 1.0
                clones[j] += 1.0
        denom = (sim @ (q_gate / clones)).clamp_min(q_gate.clamp_min(EPS))
        dedup = 1.0 / (clones * denom)
    else:
        dedup = torch.ones(k, device=device, dtype=torch.float32)

    pi = dedup * q_gate
    k_eff = pi.sum().clamp_min(EPS)
    pi_hat = pi / k_eff
    return pi, pi_hat, k_eff, q_gate, mp_norm_rank


@torch.no_grad()
def compute_v2_weights(
    deltas: torch.Tensor,
    metrics: torch.Tensor,
    pi: torch.Tensor,
    pi_hat: torch.Tensor,
    k_eff: torch.Tensor,
    q_gate: torch.Tensor,
    mp_norm_rank: torch.Tensor,
    cfg: InvSpecConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute 1-pass scale-, clone-, noise-, and K-invariant specialist weights summing to K_eff."""
    k = deltas.shape[0]
    device = deltas.device
    e_func = _functional_energy(deltas, metrics).clamp_min(EPS)
    if cfg.beta_energy > 0.0:
        log_e_center = (pi_hat * e_func.log()).sum()
        log_ratio = log_e_center - e_func.log()
        if cfg.energy_deadzone > 1.0:
            dz = math.log(float(cfg.energy_deadzone))
            log_ratio = torch.sign(log_ratio) * (log_ratio.abs() - dz).clamp_min(0.0)
        inv_e = (cfg.beta_energy * log_ratio).exp().clamp(cfg.inv_energy_min, cfg.inv_energy_max)
    else:
        inv_e = torch.ones(k, device=device, dtype=torch.float32)

    raw = pi * inv_e
    target_sum = k_eff if cfg.scale_anchor_mode == 'proportional' else torch.tensor(float(k), device=device)
    w = raw * (target_sum / raw.sum().clamp_min(EPS))
    return w, {
        'e_func': e_func,
        'inv_e': inv_e,
        'eff_rank_ratio': mp_norm_rank,
        'q_gate': q_gate,
        'pi': pi,
        'k_eff': k_eff,
        'weights': w,
    }


@torch.no_grad()
def apply_phi1_cram3_torch(
    h: torch.Tensor,
    y: torch.Tensor,
    t_eff: float | torch.Tensor,
    *,
    work_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute Y @ (t_eff * phi_1(t_eff * H)) via 100% real Schur-SPD Cholesky CRAM-3."""
    is_batched = h.ndim == 3
    if not is_batched:
        h = h.unsqueeze(0)
        y = y.unsqueeze(0)
    b, d_in, _ = h.shape
    d_out = y.shape[1]
    hs = (0.5 * (h + h.transpose(-1, -2))).to(work_dtype)
    ts = torch.as_tensor(t_eff, device=h.device, dtype=work_dtype)
    if ts.ndim == 0:
        ts = ts.view(1, 1, 1)
    elif ts.ndim == 1:
        ts = ts.view(b, 1, 1)
    th = ts * hs
    yt = (ts * y.to(work_dtype)).transpose(-1, -2).contiguous()
    acc = torch.zeros((b, d_in, d_out), device=h.device, dtype=work_dtype)
    idx = torch.arange(d_in, device=h.device)
    for c_m, theta_m in zip(CRAM3_WEIGHTS, CRAM3_THETAS):
        a_re, b_im = float(theta_m.real), float(theta_m.imag)
        c_re, c_im = float(c_m.real), float(c_m.imag)
        m = th.clone()
        m[:, idx, idx] += a_re
        s = torch.bmm(m, m)
        s = 0.5 * (s + s.transpose(-1, -2))
        s[:, idx, idx] += b_im * b_im
        chol, info = torch.linalg.cholesky_ex(s)
        if bool((info != 0).any()):
            s[:, idx, idx] += 1e-6
            chol, _ = torch.linalg.cholesky_ex(s, check_errors=True)
        z = torch.cholesky_solve(yt, chol)
        mz = torch.bmm(m, z)
        acc.add_(c_re * mz + (c_im * b_im) * z, alpha=2.0)
    out = acc.transpose(-1, -2).contiguous().to(torch.float32)
    return out if is_batched else out.squeeze(0)


@torch.no_grad()
def apply_cholesky_torch(
    h: torch.Tensor,
    y: torch.Tensor,
    *,
    work_dtype: torch.dtype = torch.float32,
    jitter: float = 1e-8,
) -> torch.Tensor:
    """Compute exact equilibrium Y @ H^{-1} via 1 real SPD Cholesky solve (2D or 3D batched)."""
    is_batched = h.ndim == 3
    if not is_batched:
        h = h.unsqueeze(0)
        y = y.unsqueeze(0)
    _, d_in, _ = h.shape
    h_spd = (0.5 * (h + h.transpose(-1, -2))).to(work_dtype)
    diag_idx = torch.arange(d_in, device=h.device)
    if jitter > 0.0:
        h_spd = h_spd.clone()
        h_spd[:, diag_idx, diag_idx] += jitter
    yt = y.transpose(-1, -2).contiguous().to(work_dtype)
    chol, info = torch.linalg.cholesky_ex(h_spd)
    if bool((info != 0).any()):
        for bump in (1e-5, 1e-3):
            del chol
            h_spd = h_spd.clone()
            h_spd[:, diag_idx, diag_idx] += bump
            chol, info = torch.linalg.cholesky_ex(h_spd)
            if not bool((info != 0).any()):
                break
        else:
            chol, _ = torch.linalg.cholesky_ex(h_spd, check_errors=True)
    sol = torch.cholesky_solve(yt, chol).transpose(-1, -2).contiguous().to(torch.float32)
    return sol if is_batched else sol.squeeze(0)


@torch.no_grad()
def apply_phi1_rdr8_torch(
    h: torch.Tensor,
    y: torch.Tensor,
    t_eff: float | torch.Tensor,
    *,
    work_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute Y @ (t_eff * phi_1(t_eff * H)) via ONE real SPD Cholesky + 8 Horner back-solves."""
    is_batched = h.ndim == 3
    if not is_batched:
        h = h.unsqueeze(0)
        y = y.unsqueeze(0)
    b, d_in, _ = h.shape
    hs = (0.5 * (h + h.transpose(-1, -2))).to(work_dtype)
    ts = torch.as_tensor(t_eff, device=h.device, dtype=work_dtype)
    if ts.ndim == 0:
        ts = ts.view(1, 1, 1)
    elif ts.ndim == 1:
        ts = ts.view(b, 1, 1)

    a_mat = (RDR8_POLE_A * ts) * hs
    del hs
    diag_idx = torch.arange(d_in, device=h.device)
    a_mat[:, diag_idx, diag_idx] += 1.0
    chol, info = torch.linalg.cholesky_ex(a_mat)
    if bool((info != 0).any()):
        del chol
        a_mat[:, diag_idx, diag_idx] += 1e-6
        chol, _ = torch.linalg.cholesky_ex(a_mat, check_errors=True)
    del a_mat

    rhs = (ts * y.to(work_dtype)).transpose(-1, -2).contiguous()
    u = RDR8_WEIGHTS[-1] * rhs
    for ck in reversed(RDR8_WEIGHTS[:-1]):
        u = ck * rhs + torch.cholesky_solve(u, chol)
    out = torch.cholesky_solve(u, chol).transpose(-1, -2).contiguous().to(torch.float32)
    return out if is_batched else out.squeeze(0)


@torch.no_grad()
def _solve_flow(
    h: torch.Tensor,
    r: torch.Tensor,
    d0: torch.Tensor | None,
    t_eff: float | torch.Tensor,
    solver: str,
) -> torch.Tensor:
    if solver == 'cholesky':
        return apply_cholesky_torch(h, r, work_dtype=torch.float32, jitter=1e-8)
    if solver == 'chol64':
        return apply_cholesky_torch(h, r, work_dtype=torch.float64, jitter=1e-10)
    if d0 is None:
        rhs = r
    else:
        rhs = r - (torch.bmm(d0, h) if h.ndim == 3 else (d0 @ h))
    if solver == 'rdr8_f64':
        step = apply_phi1_rdr8_torch(h, rhs, t_eff, work_dtype=torch.float64)
    elif solver == 'rdr8_f32':
        step = apply_phi1_rdr8_torch(h, rhs, t_eff, work_dtype=torch.float32)
    elif solver == 'cram3':
        step = apply_phi1_cram3_torch(h, rhs, t_eff, work_dtype=torch.float64)
    else:
        raise ValueError(f'Unknown InvSpec solver: {solver}')
    return step if d0 is None else (d0 + step)


@torch.no_grad()
def solve_invspec_layer(
    base: torch.Tensor,
    weights: Sequence[torch.Tensor],
    grams: Sequence[torch.Tensor | None],
    invspec_cfg: dict[str, Any] | None = None,
    *,
    general_gram: torch.Tensor | None = None,
    participating: Sequence[bool] | None = None,
    key: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero-dilution 2D InvSpec layer solver matching the SMB combine() contract."""
    if not weights or len(weights) != len(grams):
        raise ValueError('matching nonempty expert weights and Grams required')
    if base.ndim != 2 or any(w.shape != base.shape for w in weights):
        raise ValueError('InvSpec weight shape mismatch')
    if participating is not None and len(participating) != len(weights):
        raise ValueError('participating mask length must match expert count')

    opts = resolve_settings({'invspec': invspec_cfg})
    cfg = InvSpecConfig.from_dict(opts)
    lambda_gen = float(opts.get('lambda_gen', 0.0))

    K = len(weights)
    part = [True] * K if participating is None else [bool(x) for x in participating]
    dev = base.device
    base_f = finite(base.float(), 'invspec_base')
    d_out, d_in = base_f.shape

    active_idx: list[int] = []
    d_list: list[torch.Tensor] = []
    s_list: list[torch.Tensor] = []
    vg_list: list[bool] = []
    raw_norms_all = [0.0] * K

    for k in range(K):
        if not part[k]:
            continue
        dk = finite(weights[k].to(device=dev, dtype=torch.float32) - base_f, 'invspec_delta')
        nrm = float(dk.norm().item())
        raw_norms_all[k] = nrm
        if nrm <= EPS:
            continue
        active_idx.append(k)
        d_list.append(dk)
        gk = grams[k]
        if gk is not None:
            if gk.shape != (d_in, d_in):
                raise ValueError(f'InvSpec Gram shape mismatch: got {tuple(gk.shape)}, expected {(d_in, d_in)}')
            g_sym = finite(0.5 * (gk.to(device=dev, dtype=torch.float32) + gk.to(device=dev, dtype=torch.float32).T), 'invspec_gram')
            tr = float(g_sym.diagonal().sum().item())
            if tr > EPS:
                s_list.append(g_sym / tr)
                vg_list.append(True)
            else:
                s_list.append(torch.zeros((d_in, d_in), device=dev, dtype=torch.float32))
                vg_list.append(False)
        else:
            s_list.append(torch.zeros((d_in, d_in), device=dev, dtype=torch.float32))
            vg_list.append(False)

    if not active_idx:
        return base_f.to(torch.bfloat16), {
            'mode': 'invspec',
            'solver': cfg.solver,
            'zero_delta': True,
            'active_count': 0,
            'weights': [0.0] * K,
            'q_gate': [0.0] * K,
            'mp_rank': [0.0] * K,
            'd_norms': [round(x, 5) for x in raw_norms_all],
            'k_eff': 0.0,
        }

    d = torch.stack(d_list, dim=0)
    s_raw = torch.stack(s_list, dim=0)
    vg_mask = torch.tensor(vg_list, device=dev, dtype=torch.bool)
    proxies0 = normalized_weight_gram(d)

    sg_raw = None
    if general_gram is not None:
        if general_gram.shape != (d_in, d_in):
            raise ValueError('general Gram shape mismatch')
        sg_sym = finite(0.5 * (general_gram.to(device=dev, dtype=torch.float32) + general_gram.to(device=dev, dtype=torch.float32).T), 'invspec_gen_gram')
        tr_g = float(sg_sym.diagonal().sum().item())
        if tr_g > EPS:
            sg_raw = sg_sym / tr_g

    sg_dev = sg_raw
    eff_exp = eff_gen = None
    proj_kw = dict(mode=cfg.tikhonov_mode, mix=cfg.tikhonov_mix)
    s = torch.zeros_like(s_raw)
    if cfg.tikhonov_tau > 0.0:
        eff_exp = torch.zeros(len(active_idx), device=dev, dtype=torch.float32)
        if bool(vg_mask.any()):
            s_proj, eff_v = tikhonov_leverage_gram_with_stats(s_raw[vg_mask], cfg.tikhonov_tau, **proj_kw)
            s[vg_mask] = s_proj
            eff_exp[vg_mask] = eff_v
        if sg_dev is not None:
            sg_dev, eff_gen = tikhonov_leverage_gram_with_stats(sg_dev, cfg.tikhonov_tau, **proj_kw)
    else:
        s = torch.where(vg_mask[:, None, None], s_raw, torch.zeros_like(s_raw))

    s_for_dedup = torch.where(vg_mask[:, None, None], s, proxies0)
    eff_cfg = dataclasses.replace(cfg, use_struct_gate=False) if (cfg.use_struct_gate and min(d_out, d_in) < 64) else cfg

    pi, pi_hat, k_eff, q_gate, mp_norm_rank = compute_invariant_measure(d, s_for_dedup, proxies0, eff_cfg)
    if float(k_eff.item()) < EPS:
        return base_f.to(torch.bfloat16), {
            'mode': 'invspec',
            'solver': cfg.solver,
            'zero_delta': True,
            'active_count': 0,
            'weights': [0.0] * K,
            'q_gate': [0.0] * K,
            'mp_rank': [0.0] * K,
            'd_norms': [round(x, 5) for x in raw_norms_all],
            'k_eff': 0.0,
        }

    metrics, proxies, alpha = dual_metrics(
        d, s_for_dedup, eff_cfg, pi_hat=pi_hat, proxies=proxies0, valid_mask=vg_mask,
    )
    del proxies, proxies0, s_for_dedup, s_raw
    w_act, diag = compute_v2_weights(d, metrics, pi, pi_hat, k_eff, q_gate, mp_norm_rank, eff_cfg)

    wg = w_act[:, None, None] * metrics
    del metrics
    h = wg.sum(dim=0)
    k_eff_val = float(k_eff.item())
    has_gen = sg_dev is not None and lambda_gen > 0.0
    if eff_cfg.scale_anchor_mode == 'proportional':
        eff_lam_gen = lambda_gen * eff_cfg.rho_gen * k_eff_val if has_gen else 0.0
        eff_lam_iso = eff_cfg.lambda_iso * (k_eff_val / 4.0) if eff_cfg.lambda_iso > 0.0 else 0.0
    else:
        eff_lam_gen = lambda_gen if has_gen else 0.0
        eff_lam_iso = eff_cfg.lambda_iso

    if eff_lam_gen > 0.0 and sg_dev is not None:
        h = h + eff_lam_gen * sg_dev
    if eff_lam_iso > 0.0:
        h.diagonal().add_(eff_lam_iso / float(d_in))

    r = (d @ wg).sum(dim=0)
    del wg
    if eff_cfg.consensus_anchor and eff_lam_gen > 0.0 and sg_dev is not None:
        w_norm = w_act / w_act.sum().clamp_min(EPS)
        d_wmean = (w_norm[:, None, None] * d).sum(dim=0)
        agree = d.sign().mean(dim=0).square()
        d_cons = d_wmean * agree
        r = r + eff_lam_gen * (d_cons @ sg_dev)

    t_eff = float(eff_cfg.t_s * d_in / max(float(w_act.sum().item()) + eff_lam_gen + eff_lam_iso, EPS))
    d_mean = d.mean(dim=0)
    if eff_cfg.init_mode == 'zero':
        d0 = None
    elif eff_cfg.init_mode == 'mean':
        w_norm = w_act / w_act.sum().clamp_min(EPS)
        d0 = (w_norm[:, None, None] * d).sum(dim=0)
    elif eff_cfg.init_mode == 'uniform_mean':
        d0 = d_mean
    else:
        raise ValueError(f'Unknown init_mode={eff_cfg.init_mode}')

    d_star = _solve_flow(h, r, d0, t_eff, eff_cfg.solver)
    d_star = finite(d_star, 'invspec_delta_star')

    # Clone-, noise-, and cancellation-invariant scale reference over clean deduplicated experts.
    ref_norm = float((pi_hat * d.flatten(1).norm(dim=1)).sum().item())
    dstar_vs_mean = float(d_star.norm().item()) / max(ref_norm, EPS)
    if eff_cfg.max_dstar_ratio > 0.0 and dstar_vs_mean > eff_cfg.max_dstar_ratio:
        raise RuntimeError(
            f'InvSpec layer delta norm exploded at {key or "layer"}: '
            f'dstar_vs_ref={dstar_vs_mean:.4f} > {eff_cfg.max_dstar_ratio}'
        )

    w_full = [0.0] * K
    q_full = [0.0] * K
    mp_full = [0.0] * K
    alpha_full = [0.0] * K
    for loc_i, orig_k in enumerate(active_idx):
        w_full[orig_k] = round(float(w_act[loc_i].item()), 6)
        q_full[orig_k] = round(float(q_gate[loc_i].item()), 4)
        mp_full[orig_k] = round(float(mp_norm_rank[loc_i].item()), 4)
        alpha_full[orig_k] = round(float(alpha[loc_i].item()), 4)

    info: dict[str, Any] = {
        'mode': 'invspec',
        'solver': eff_cfg.solver,
        'init_mode': eff_cfg.init_mode,
        'zero_delta': False,
        'active_count': len(active_idx),
        'active_indices': active_idx,
        'k_eff': round(k_eff_val, 4),
        't_eff': round(t_eff, 4),
        'eff_lam_gen': round(eff_lam_gen, 4),
        'eff_lam_iso': round(eff_lam_iso, 4),
        'weights': w_full,
        'q_gate': q_full,
        'mp_rank': mp_full,
        'alphas': alpha_full,
        'd_norms': [round(x, 5) for x in raw_norms_all],
        'd_star_norm': round(float(d_star.norm().item()), 5),
        'dstar_vs_mean': round(dstar_vs_mean, 4),
        'valid_grams': vg_list,
    }
    if sg_raw is not None:
        e_star = float(((d_star @ sg_raw) * d_star).sum().item())
        e_mean = max(float(((d_mean @ sg_raw) * d_mean).sum().item()), EPS)
        info['gen_vs_mean'] = round(e_star / e_mean, 4)
    if eff_exp is not None:
        info['eff_rank_exp'] = [round(float(x), 4) for x in eff_exp.cpu().tolist()]
    if eff_gen is not None:
        info['eff_rank_gen'] = round(float(eff_gen.item()), 4)

    merged = finite((base_f + d_star).to(torch.bfloat16), 'invspec_merged_weight')
    return merged, info


@torch.no_grad()
def _solve_moe_chunk(
    deltas_b: torch.Tensor,
    active_b: torch.Tensor,
    sigmas_b: torch.Tensor,
    valid_g_b: torch.Tensor,
    sigma_gen_b: torch.Tensor | None,
    valid_gen_b: torch.Tensor | None,
    *,
    cfg: InvSpecConfig,
    lambda_gen: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Vectorized batched InvSpec solve for B MoE expert slices simultaneously."""
    B, K, d_out, d_in = deltas_b.shape
    dev = deltas_b.device

    d = torch.where(active_b[:, :, None, None], deltas_b, torch.zeros_like(deltas_b))
    e_w = d.square().sum(dim=(-2, -1))
    proxies0 = torch.matmul(d.transpose(-1, -2), d)
    proxies0 = torch.where(
        (e_w > EPS)[:, :, None, None],
        proxies0 / e_w.clamp_min(EPS)[:, :, None, None],
        torch.zeros_like(proxies0),
    )

    s_proj = torch.zeros_like(sigmas_b)
    proj_kw = dict(mode=cfg.tikhonov_mode, mix=cfg.tikhonov_mix)
    if cfg.tikhonov_tau > 0.0:
        valid_flat = (active_b & valid_g_b).reshape(-1)
        if bool(valid_flat.any()):
            s_flat = sigmas_b.reshape(B * K, d_in, d_in)[valid_flat]
            sp_flat, _ = tikhonov_leverage_gram_with_stats(s_flat, cfg.tikhonov_tau, **proj_kw)
            s_proj.reshape(B * K, d_in, d_in)[valid_flat] = sp_flat
            del s_flat, sp_flat
    else:
        s_proj = torch.where((active_b & valid_g_b)[:, :, None, None], sigmas_b, torch.zeros_like(sigmas_b))

    sg_proj = None
    if sigma_gen_b is not None and valid_gen_b is not None and bool(valid_gen_b.any()):
        sg_proj = torch.zeros_like(sigma_gen_b)
        if cfg.tikhonov_tau > 0.0:
            sg_v, _ = tikhonov_leverage_gram_with_stats(sigma_gen_b[valid_gen_b], cfg.tikhonov_tau, **proj_kw)
            sg_proj[valid_gen_b] = sg_v
            del sg_v
        else:
            sg_proj[valid_gen_b] = sigma_gen_b[valid_gen_b]

    unrouted_act = active_b & (~valid_g_b)
    s_for_dedup = torch.where(unrouted_act[:, :, None, None], proxies0, s_proj)

    p_frob_sq = proxies0.square().sum(dim=(-2, -1)).clamp_min(EPS)
    mp_norm_rank = float(d_out + d_in + 1) / (float(d_out * d_in) * p_frob_sq)
    if cfg.use_struct_gate and min(d_out, d_in) >= 64:
        q_gate = ((cfg.mp_rank_hi - mp_norm_rank) / cfg.mp_rank_span).clamp(cfg.q_min, 1.0)
    else:
        q_gate = torch.ones((B, K), device=dev, dtype=torch.float32)
    q_gate = torch.where(active_b, q_gate, torch.zeros_like(q_gate))

    if cfg.use_dedup and K > 1:
        neutral_g = 0.5 * proxies0 + 0.5 * s_for_dedup
        act_vecs = torch.matmul(d, neutral_g).reshape(B, K, d_out * d_in)
        act_unit = act_vecs / act_vecs.norm(dim=-1, keepdim=True).clamp_min(EPS)
        act_unit = torch.where(active_b[:, :, None], act_unit, torch.zeros_like(act_unit))
        sim = torch.bmm(act_unit, act_unit.transpose(-1, -2)).clamp_min(0.0).pow(cfg.dedup_power)
        pair_act = active_b[:, :, None] & active_b[:, None, :]
        sim = torch.where(pair_act, sim, torch.zeros_like(sim))
        clones = torch.ones((B, K), device=dev, dtype=torch.float32)
        triu_mask = torch.triu(torch.ones((K, K), device=dev, dtype=torch.bool), diagonal=1)
        high_sim = (sim > 0.9999) & triu_mask.unsqueeze(0) & pair_act
        if bool(high_sim.any()):
            for b_i, i_k, j_k in high_sim.nonzero(as_tuple=False).tolist():
                if torch.equal(d[b_i, i_k], d[b_i, j_k]) and torch.equal(s_for_dedup[b_i, i_k], s_for_dedup[b_i, j_k]):
                    clones[b_i, i_k] += 1.0
                    clones[b_i, j_k] += 1.0
        q_over_c = (q_gate / clones).unsqueeze(-1)
        denom = torch.bmm(sim, q_over_c).squeeze(-1).clamp_min(q_gate.clamp_min(EPS))
        dedup = torch.where(active_b, 1.0 / (clones * denom), torch.zeros_like(q_gate))
        del neutral_g, act_vecs, act_unit, sim
    else:
        dedup = active_b.to(torch.float32)

    pi = dedup * q_gate
    k_eff = pi.sum(dim=-1)
    has_eff = k_eff > EPS
    pi_hat = pi / k_eff.clamp_min(EPS)[:, None]

    if cfg.project_proxy and cfg.tikhonov_tau > 0.0:
        proxies = torch.zeros_like(proxies0)
        act_flat = active_b.reshape(-1)
        if bool(act_flat.any()):
            p_flat = proxies0.reshape(B * K, d_in, d_in)[act_flat]
            pp_flat, _ = tikhonov_leverage_gram_with_stats(p_flat, cfg.tikhonov_tau, **proj_kw)
            proxies.reshape(B * K, d_in, d_in)[act_flat] = pp_flat
            del p_flat, pp_flat
    else:
        proxies = proxies0
    del proxies0

    s_for_dual = torch.where(unrouted_act[:, :, None, None], proxies, s_proj)
    if cfg.alpha_override is not None:
        alpha = torch.full((B, K), float(cfg.alpha_override), device=dev, dtype=torch.float32)
    else:
        p_norm = proxies.square().sum(dim=(-2, -1)).sqrt()
        s_norm = s_for_dual.square().sum(dim=(-2, -1)).sqrt()
        align = (proxies * s_for_dual).sum(dim=(-2, -1)) / (p_norm * s_norm + EPS)
        valid_pi = torch.where(active_b & valid_g_b, pi, torch.zeros_like(pi))
        valid_pi_sum = valid_pi.sum(dim=-1, keepdim=True)
        mean_a = torch.where(
            valid_pi_sum > EPS,
            (valid_pi * align).sum(dim=-1, keepdim=True) / valid_pi_sum.clamp_min(EPS),
            torch.zeros_like(valid_pi_sum),
        )
        contrast = (mean_a - align) / mean_a.clamp_min(1e-8)
        alpha = torch.where(mean_a > 1e-8, cfg.alpha_center + cfg.alpha_gain * contrast, cfg.alpha_center)
        alpha = alpha.clamp(cfg.alpha_min, cfg.alpha_max)
    alpha = torch.where(active_b & valid_g_b, alpha, torch.zeros_like(alpha))

    a_bc = alpha[:, :, None, None]
    metrics = torch.where(active_b[:, :, None, None], (1.0 - a_bc) * proxies + a_bc * s_for_dual, torch.zeros_like(proxies))
    del proxies, s_for_dual, s_proj

    dm = torch.matmul(d, metrics)
    e_func = (dm * d).sum(dim=(-2, -1)).clamp_min(EPS)
    if cfg.beta_energy > 0.0:
        log_e = e_func.log()
        log_e_center = (pi_hat * log_e).sum(dim=-1, keepdim=True)
        log_ratio = log_e_center - log_e
        if cfg.energy_deadzone > 1.0:
            dz = math.log(float(cfg.energy_deadzone))
            log_ratio = torch.sign(log_ratio) * (log_ratio.abs() - dz).clamp_min(0.0)
        inv_e = (cfg.beta_energy * log_ratio).exp().clamp(cfg.inv_energy_min, cfg.inv_energy_max)
    else:
        inv_e = torch.ones((B, K), device=dev, dtype=torch.float32)

    raw_w = pi * inv_e
    target_sum = k_eff if cfg.scale_anchor_mode == 'proportional' else active_b.sum(dim=-1).to(torch.float32)
    w = raw_w * (target_sum / raw_w.sum(dim=-1).clamp_min(EPS))[:, None]

    h = (w[:, :, None, None] * metrics).sum(dim=1)
    r = (w[:, :, None, None] * dm).sum(dim=1)
    del metrics, dm

    has_gen_mask = (
        valid_gen_b
        if (sg_proj is not None and valid_gen_b is not None)
        else torch.zeros(B, device=dev, dtype=torch.bool)
    )
    if cfg.scale_anchor_mode == 'proportional':
        eff_lam_gen = torch.where(
            has_gen_mask & (lambda_gen > 0.0),
            float(lambda_gen) * float(cfg.rho_gen) * k_eff,
            torch.zeros_like(k_eff),
        )
        eff_lam_iso = (float(cfg.lambda_iso) * (k_eff / 4.0)) if cfg.lambda_iso > 0.0 else torch.zeros_like(k_eff)
    else:
        eff_lam_gen = torch.where(
            has_gen_mask & (lambda_gen > 0.0),
            torch.full_like(k_eff, float(lambda_gen)),
            torch.zeros_like(k_eff),
        )
        eff_lam_iso = torch.full_like(k_eff, float(cfg.lambda_iso))

    if sg_proj is not None and bool((eff_lam_gen > 0.0).any()):
        h = h + eff_lam_gen[:, None, None] * sg_proj
        if cfg.consensus_anchor:
            w_norm = w / w.sum(dim=-1, keepdim=True).clamp_min(EPS)
            d_wmean = (w_norm[:, :, None, None] * d).sum(dim=1)
            n_act = active_b.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)[:, :, None]
            agree = (d.sign().sum(dim=1) / n_act).square()
            d_cons = d_wmean * agree
            r = r + eff_lam_gen[:, None, None] * torch.bmm(d_cons, sg_proj)

    if cfg.lambda_iso > 0.0:
        diag_idx = torch.arange(d_in, device=dev)
        h[:, diag_idx, diag_idx] += eff_lam_iso[:, None] / float(d_in)

    t_eff = float(cfg.t_s * d_in) / (w.sum(dim=-1) + eff_lam_gen + eff_lam_iso).clamp_min(EPS)

    if cfg.init_mode == 'zero':
        d0 = None
    elif cfg.init_mode == 'mean':
        w_norm = w / w.sum(dim=-1, keepdim=True).clamp_min(EPS)
        d0 = (w_norm[:, :, None, None] * d).sum(dim=1)
    elif cfg.init_mode == 'uniform_mean':
        n_act = active_b.sum(dim=-1).clamp_min(1).to(torch.float32)
        d0 = d.sum(dim=1) / n_act[:, None, None]
    else:
        raise ValueError(f'Unknown init_mode={cfg.init_mode}')

    d_star = _solve_flow(h, r, d0, t_eff, cfg.solver)
    d_star = torch.where(has_eff[:, None, None], d_star, torch.zeros_like(d_star))

    return d_star, {
        'weights': w.detach().cpu(),
        'q_gate': q_gate.detach().cpu(),
        'mp_rank': mp_norm_rank.detach().cpu(),
        'k_eff': k_eff.detach().cpu(),
        'd_norms': e_w.sqrt().detach().cpu(),
        'd_star_norm': d_star.flatten(1).norm(dim=1).detach().cpu(),
    }


@torch.no_grad()
def solve_invspec_layer_3d(
    base: torch.Tensor,
    expert_sources: Sequence[Any],
    grams_per_slice: Sequence[Sequence[torch.Tensor | None]] | None = None,
    invspec_cfg: dict[str, Any] | None = None,
    *,
    general_grams_per_slice: Sequence[torch.Tensor | None] | None = None,
    participating: Sequence[bool] | None = None,
    key: str | None = None,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Chunked 3D-Batched InvSpec solver for packed MoE weights [E, d_out, d_in]."""
    if base.ndim != 3:
        raise ValueError(f'Expected 3D tensor [E, d_out, d_in], got {tuple(base.shape)}')
    if not expert_sources:
        raise ValueError('nonempty expert_sources required')
    E, d_out, d_in = base.shape
    K = len(expert_sources)
    part = [True] * K if participating is None else [bool(x) for x in participating]
    if len(part) != K:
        raise ValueError('participating mask length must match expert_sources')

    opts = resolve_settings({'invspec': invspec_cfg})
    cfg = InvSpecConfig.from_dict(opts)
    lambda_gen = float(opts.get('lambda_gen', 0.0))
    dev = base.device

    if batch_size is None:
        batch_size = 32 if d_in >= 1536 else (64 if d_in >= 768 else min(E, 256))

    loaded_3d: list[torch.Tensor | None] = [None] * K
    is_virt = [False] * K
    for k, src in enumerate(expert_sources):
        if not part[k]:
            continue
        if isinstance(src, torch.Tensor):
            if src.shape != base.shape:
                raise ValueError(f'3D expert tensor shape mismatch: {tuple(src.shape)} vs {tuple(base.shape)}')
            loaded_3d[k] = src.cpu()
        else:
            if not key:
                raise ValueError('key is required when passing checkpoint readers to solve_invspec_layer_3d')
            if getattr(src, 'is_virtual_delta', getattr(src, 'is_lora', False)):
                is_virt[k] = True
            else:
                loaded_3d[k] = src.get(key).cpu()

    base_cpu = base.cpu()
    out = base_cpu.to(torch.bfloat16).clone()

    active_slices: list[int] = []
    slice_deltas_cache: dict[int, tuple[torch.Tensor, list[bool]]] = {}
    for e in range(E):
        b_e = base_cpu[e].float()
        d_e = torch.zeros((K, d_out, d_in), dtype=torch.float32)
        act_e = [False] * K
        any_nz = False
        for k in range(K):
            if not part[k]:
                continue
            if is_virt[k]:
                dk = expert_sources[k].get_delta_slice(key, e)
                if dk is not None:
                    dk_f = dk.float()
                    if float(dk_f.abs().max().item()) > 1e-12:
                        d_e[k] = dk_f
                        act_e[k] = True
                        any_nz = True
            else:
                dk_f = loaded_3d[k][e].float() - b_e
                if float(dk_f.abs().max().item()) > 1e-12:
                    d_e[k] = dk_f
                    act_e[k] = True
                    any_nz = True
        if any_nz:
            active_slices.append(e)
            slice_deltas_cache[e] = (d_e, act_e)
    del loaded_3d

    w_sum = torch.zeros(K, dtype=torch.float64)
    q_sum = torch.zeros(K, dtype=torch.float64)
    mp_sum = torch.zeros(K, dtype=torch.float64)
    dn_sum = torch.zeros(K, dtype=torch.float64)
    act_cnt = torch.zeros(K, dtype=torch.float64)
    routed_pairs = 0
    total_active_pairs = 0
    gen_routed_slices = 0
    d_star_norms: list[float] = []

    for start in range(0, len(active_slices), batch_size):
        chunk_idx = active_slices[start:start + batch_size]
        B = len(chunk_idx)
        deltas_b = torch.empty((B, K, d_out, d_in), dtype=torch.float32)
        active_b = torch.zeros((B, K), dtype=torch.bool)
        sigmas_b = torch.zeros((B, K, d_in, d_in), dtype=torch.float32)
        valid_g_b = torch.zeros((B, K), dtype=torch.bool)
        has_any_gen = general_grams_per_slice is not None
        sigma_gen_b = torch.zeros((B, d_in, d_in), dtype=torch.float32) if has_any_gen else None
        valid_gen_b = torch.zeros((B,), dtype=torch.bool) if has_any_gen else None

        for bi, e in enumerate(chunk_idx):
            d_e, act_e = slice_deltas_cache.pop(e)
            deltas_b[bi] = d_e
            for k in range(K):
                if act_e[k]:
                    active_b[bi, k] = True
                    total_active_pairs += 1
                    g_ke = None if grams_per_slice is None else grams_per_slice[k][e]
                    if g_ke is not None:
                        g_sym = 0.5 * (g_ke.float() + g_ke.float().T)
                        tr = float(g_sym.diagonal().sum().item())
                        if tr > EPS:
                            sigmas_b[bi, k] = g_sym / tr
                            valid_g_b[bi, k] = True
                            routed_pairs += 1
            if has_any_gen:
                gg = general_grams_per_slice[e]
                if gg is not None:
                    gg_sym = 0.5 * (gg.float() + gg.float().T)
                    tr_g = float(gg_sym.diagonal().sum().item())
                    if tr_g > EPS:
                        sigma_gen_b[bi] = gg_sym / tr_g
                        valid_gen_b[bi] = True
                        gen_routed_slices += 1

        d_star_b, cdiag = _solve_moe_chunk(
            deltas_b.to(dev),
            active_b.to(dev),
            sigmas_b.to(dev),
            valid_g_b.to(dev),
            sigma_gen_b.to(dev) if sigma_gen_b is not None else None,
            valid_gen_b.to(dev) if valid_gen_b is not None else None,
            cfg=cfg,
            lambda_gen=lambda_gen,
        )
        d_star_cpu = d_star_b.cpu()
        for bi, e in enumerate(chunk_idx):
            out[e].copy_((base_cpu[e].float() + d_star_cpu[bi]).to(torch.bfloat16))
        act_f = active_b.to(torch.float64)
        w_sum += (cdiag['weights'].to(torch.float64) * act_f).sum(dim=0)
        q_sum += (cdiag['q_gate'].to(torch.float64) * act_f).sum(dim=0)
        mp_sum += (cdiag['mp_rank'].to(torch.float64) * act_f).sum(dim=0)
        dn_sum += (cdiag['d_norms'].to(torch.float64) * act_f).sum(dim=0)
        act_cnt += act_f.sum(dim=0)
        d_star_norms.extend(cdiag['d_star_norm'].tolist())
        del deltas_b, sigmas_b, sigma_gen_b, d_star_b, d_star_cpu

    safe_cnt = act_cnt.clamp_min(1.0)
    mean_w = [round(float(x), 6) for x in (w_sum / safe_cnt).tolist()]
    diag = {
        'mode': 'invspec',
        'solver': cfg.solver,
        'participating': part,
        'slices_total': int(E),
        'slices_modified': len(active_slices),
        'slices_zero_delta': int(E - len(active_slices)),
        'gen_routed_slices': gen_routed_slices,
        'routed_expert_gram_frac': round(routed_pairs / max(total_active_pairs, 1), 4),
        'weights': mean_w,
        'mean_q_gate': [round(float(x), 4) for x in (q_sum / safe_cnt).tolist()],
        'mean_mp_rank': [round(float(x), 4) for x in (mp_sum / safe_cnt).tolist()],
        'mean_d_norm': [round(float(x), 5) for x in (dn_sum / safe_cnt).tolist()],
        'active_slice_counts': [int(x) for x in act_cnt.tolist()],
        'mean_d_star_norm': round(sum(d_star_norms) / max(len(d_star_norms), 1), 5),
        'zero_delta': len(active_slices) == 0,
    }
    return finite(out, 'invspec_3d_merged_weight'), diag


@torch.no_grad()
def conorm_1d_value(
    key: str,
    readers: Sequence[Any],
    expert_weights: Sequence[float],
    *,
    lambda_gen: float,
    rho_gen: float,
    scale_anchor_mode: str = 'proportional',
) -> torch.Tensor:
    """0-FLOP Base-Anchored Co-Merged 1D RMSNorm (CoNorm):
        delta_gamma* = (sum_e w_e * delta_gamma_e) / (sum_e w_e + lambda_gen_eff)
    """
    from core.checkpoint_audit.checkpoints import reader_touches_key

    base_val = finite(readers[0].get(key), 'base ' + key)
    w0 = base_val.float()
    d_list, w_list = [], []
    for i, reader in enumerate(readers[1:]):
        if not reader_touches_key(reader, key):
            continue
        if getattr(reader, 'is_virtual_delta', False) and not reader.has_delta(key):
            continue
        wi = float(expert_weights[i]) if i < len(expert_weights) else 0.0
        if wi <= 0.0:
            continue
        d_list.append(finite(reader.get(key), 'expert ' + key).float() - w0)
        w_list.append(wi)
    if not d_list:
        return base_val.to(torch.bfloat16) if base_val.is_floating_point() else base_val
    w_t = torch.tensor(w_list, dtype=torch.float32)
    w_sum = float(w_t.sum().item())
    if lambda_gen > 0.0:
        eff_lam = (lambda_gen * rho_gen * w_sum) if scale_anchor_mode == 'proportional' else lambda_gen
    else:
        eff_lam = 0.0
    d_stack = torch.stack(d_list, dim=0)
    d_star = (w_t.view(-1, *([1] * w0.ndim)) * d_stack).sum(dim=0) / max(w_sum + eff_lam, EPS)
    out = w0 + d_star
    return finite(out.to(torch.bfloat16) if base_val.is_floating_point() else out, 'invspec_conorm ' + key)


__all__ = [
    'DEFAULT_INVSPEC',
    'EPS',
    'CRAM3_THETAS',
    'CRAM3_WEIGHTS',
    'RDR8_POLE_A',
    'RDR8_WEIGHTS',
    'TIKHONOV_MODES',
    'InvSpecConfig',
    'default_settings',
    'resolve_settings',
    'validate_settings',
    'tikhonov_leverage_gram_with_stats',
    'tikhonov_leverage_gram',
    'normalized_weight_gram',
    'compute_invariant_measure',
    'dual_metrics',
    'compute_v2_weights',
    'apply_phi1_rdr8_torch',
    'apply_phi1_cram3_torch',
    'apply_cholesky_torch',
    'solve_invspec_layer',
    'solve_invspec_layer_3d',
    'conorm_1d_value',
]

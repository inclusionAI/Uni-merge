"""FP32 sufficient statistics and independently implemented, source-checked operators."""
from __future__ import annotations
import torch
from .common import event, finite


class Moments:
    def __init__(self, dimension, device, gram_mode='pooled_all_token', max_positions_per_prompt=32):
        if gram_mode not in ('pooled_all_token', 'paper_prompt_norm'):
            raise ValueError('unknown Gram mode')
        if type(max_positions_per_prompt) is not int or max_positions_per_prompt < 1:
            raise ValueError('max_positions_per_prompt must be a positive integer')
        self.gram_mode = gram_mode
        self.max_positions_per_prompt = max_positions_per_prompt
        self.sum = torch.zeros(dimension, dimension, device=device, dtype=torch.float32)
        self.count = 0
        self.prompt_count = 0

    def add(self, x):
        x = finite(x.detach().reshape(-1, x.shape[-1]).float(), 'activation')
        if x.shape[1] != self.sum.shape[0]: raise ValueError('moment shape mismatch')
        if self.gram_mode == 'paper_prompt_norm':
            # Batch size one: one hook call is one independently weighted prompt.
            length, k = x.shape[0], self.max_positions_per_prompt
            if length > k:
                idx = torch.arange(k, device=x.device) * length // k
                x = x.index_select(0, idx)
            gram = x.T @ x
            trace = finite(torch.trace(gram), 'prompt Gram trace').item()
            if trace <= 1e-12:
                return
            self.sum.add_(gram.div_(trace))
        else:
            self.sum.addmm_(x.T, x)
        self.prompt_count += 1
        self.count += x.shape[0]

    def mean(self):
        if not self.count: raise ValueError('no captured tokens')
        denominator = self.prompt_count if self.gram_mode == 'paper_prompt_norm' else self.count
        return finite(self.sum / denominator, 'mean Gram')


def esm_basis(delta, moment, count, mode, expert_count=2, *, tensor_key=None, role=None):
    try:
        return _esm_basis(delta, moment, count, mode, expert_count)
    except ValueError as exc:
        if str(exc) not in {'nonfinite ESD basis', 'nonfinite ESD eigenvalues', 'nonfinite ESD second moment'}:
            raise
        reason = str(exc)
    except torch.linalg.LinAlgError as exc:
        reason = str(exc)

    from .basis_fallback import verified_cpu_basis
    event('esm_basis_cpu_retry', key=tensor_key, role=role, shape=list(delta.shape),
          mode=mode, tokens=count, reason=reason)
    return verified_cpu_basis(delta, moment, count, mode, expert_count)


def _esm_basis(delta, moment, count, mode, expert_count):
    """Uncentered ΔO second moment, matching pinned official ESD (not centered PCA).

    Thin QR on a tall delta avoids an enormous d_out x d_out eigendecomposition.
    It is algebraically exact on the displacement support, not randomized SVD.
    """
    delta = finite(delta.float(), 'delta')
    if count < 2: raise ValueError('ESD needs at least two token observations')
    # An exactly unchanged expert contributes no displacement directions.
    if torch.count_nonzero(delta).item() == 0:
        return delta.new_empty((delta.shape[0], 0)), delta.new_empty((0,))
    if mode == 'input':
        if delta.shape[0] < delta.shape[1]: raise ValueError('input mode only for tall weights')
        q,r = torch.linalg.qr(delta, mode='reduced')
        covariance = r @ (moment / (count - 1)) @ r.T
    elif mode == 'output':
        q = None
        covariance = moment / (count - 1)
    else: raise ValueError('unknown ESD moment mode')
    covariance = finite((covariance + covariance.T)*.5, 'ESD second moment')
    ev,p = torch.linalg.eigh(covariance)
    ev,p = ev.flip(0).clamp_min(0), p.flip(1)
    if q is not None: p = q @ p
    # Rectangular/support cap is an explicit Qwen two-expert adaptation.
    k = min(max(1, delta.shape[0] // expert_count), p.shape[1], count)
    return finite(p[:,:k], 'ESD basis'), finite(ev[:k], 'ESD eigenvalues')


def polar_scaled(value):
    u,s,vh = torch.linalg.svd(finite(value, 'polar input'), full_matrices=False)
    return (u @ vh) * s.mean()


def esm_merge(deltas, bases, eigenvalues):
    """Pinned ESM-ViT static recipe, including eigenvalue/.15 and polar scale/*2.

    No ESM++ routing and no mixing in the newer U-only Llama recipe.
    Inter-layer polarization is applied once by the exporter, across matched
    family/module-type/shape groups. Zero-displacement tasks contribute no factors.
    """
    if len(deltas) < 2 or len(bases) != len(deltas) or len(eigenvalues) != len(deltas):
        raise ValueError('matching N-expert deltas, bases and spectra required')
    norms = torch.stack([torch.linalg.vector_norm(finite(d.float(), 'delta')) for d in deltas])
    if norms.sum() == 0: return torch.zeros_like(deltas[0], dtype=torch.float32)
    mean_norm = norms.mean()
    us, vs = [], []
    for d,p,ev,norm in zip(deltas,bases,eigenvalues,norms):
        if ev.numel() == 0 or ev.mean() == 0 or norm == 0: continue
        scale = (ev/ev.mean()).pow(.15); scale = scale/scale.mean()
        a = (p.T @ d.float()) * norm.pow(2)
        us.append(p * scale[None,:]); vs.append(a * scale[:,None])
    if not us: return torch.zeros_like(deltas[0], dtype=torch.float32)
    u,v = torch.cat(us,1), torch.cat(vs,0)/mean_norm.pow(2)
    column_norms = torch.linalg.vector_norm(v,dim=0)
    if column_norms.mean() == 0: return torch.zeros_like(deltas[0], dtype=torch.float32)
    v = v * (column_norms/column_norms.mean()).pow(2)[None,:]
    return finite(2 * (polar_scaled(u) @ polar_scaled(v)), 'ESM merged update')


def regmean_merge(weights, grams, alpha=.3, diagnostics=None, compare_cpu=False):
    """Same normal equation as official RegMean++; solve instead of inverse.

    Grams are per-task token means on expert blocks fed MERGED-prefix inputs.
    No cross-covariance fitting, gradient training or hidden alpha search.
    Coordinates unseen in all tasks use the mean (objective is indifferent).
    """
    from .numerics import solve_regmean
    return solve_regmean(weights, grams, alpha, diagnostics, compare_cpu)

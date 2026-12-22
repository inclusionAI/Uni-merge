"""CPU FP64 replay of the same ESD decomposition when the fast solver fails."""
import math
from threading import Lock

import torch

from .common import event, finite


_cpu_solver = Lock()


def verified_cpu_basis(delta, moment, count, mode, expert_count):
    with _cpu_solver:
        displacement = finite(delta.detach().to('cpu', torch.float64), 'ESD input delta')
        covariance = finite(moment.detach().to('cpu', torch.float64), 'ESD input moment') / (count - 1)
        if mode == 'input':
            projection, triangular = torch.linalg.qr(displacement, mode='reduced')
            covariance = triangular @ covariance @ triangular.T
        else:
            projection = None
        covariance = (covariance + covariance.T) * 0.5
        spectrum, directions = torch.linalg.eigh(covariance)
        rank = min(max(1, displacement.shape[0] // expert_count), directions.shape[1], count)
        directions = directions[:, -rank:].flip(1)
        spectrum = spectrum[-rank:].flip(0)
        residual = (torch.linalg.vector_norm(covariance @ directions - directions * spectrum)
                    / torch.linalg.vector_norm(covariance).clamp_min(1e-300)).item()
        basis = directions if projection is None else projection @ directions
        identity = torch.eye(rank, dtype=basis.dtype, device=basis.device)
        orthogonality = (torch.linalg.vector_norm(basis.T @ basis - identity) / math.sqrt(rank)).item()
        if not (math.isfinite(residual) and math.isfinite(orthogonality)
                and max(residual, orthogonality) <= 1e-7):
            raise ValueError(f'CPU ESD verification failed: {residual=} {orthogonality=}')
        basis = finite(basis.to(delta.device, torch.float32), 'CPU ESD basis after cast')
        spectrum = finite(spectrum.clamp_min(0).to(delta.device, torch.float32), 'CPU ESD spectrum after cast')
        event('esm_basis_cpu_verified', rank=rank, residual=residual, orthogonality=orthogonality)
        return basis, spectrum

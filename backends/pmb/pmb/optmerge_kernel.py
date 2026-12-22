"""OptMerge aligned with the main-document 20261031 Bei2 SGD snapshot.
Mean initialization, raw-SVD targets, SGD 1e-4 momentum .9, BF16 optimization.
Historical Adam implementation is preserved in the timestamped sibling backup.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any


from pathlib import Path
REFERENCE_SNAPSHOT = str(Path(__file__).resolve().parents[3] / "tests/reference/optmerge_main_document_20261031.py")
REFERENCE_SHA256 = "19de098823b060e22f67b7d1b8dd644da4f4b9d82f1ef3cd2041d2c10bb14404"


@dataclass(frozen=True)
class OptMergeSettings:
    steps: int = 300
    learning_rate: float = 1e-4
    momentum: float = 0.9
    # None reproduces upstream floor(min(matrix.shape) / inputs_per_call).
    rank_divisor: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if isinstance(self.learning_rate, bool) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.momentum) or self.momentum < 0:
            raise ValueError("momentum must be finite and nonnegative")
        if self.rank_divisor is not None and (
            not isinstance(self.rank_divisor, int) or self.rank_divisor < 2
        ):
            raise ValueError("rank_divisor must be an integer >= 2")


def merge_matrices(vectors: list[Any], settings: OptMergeSettings) -> tuple[Any, dict]:
    """Match the 20261031 four-expert SGD snapshot; return a BF16 delta."""
    import torch
    start = time.monotonic()
    if len(vectors) < 2:
        raise ValueError("OptMerge needs at least two task matrices")
    first = vectors[0]
    if first.ndim != 2 or min(first.shape) < 1:
        raise ValueError("OptMerge expects non-empty 2-D matrices")
    if any(v.shape != first.shape or v.device != first.device or not v.is_floating_point() for v in vectors):
        raise ValueError("Task matrices must have equal shapes/devices and floating dtype")
    values = torch.stack([v.detach().to(torch.bfloat16) for v in vectors])
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite BF16 task matrices")
    with torch.enable_grad():
        result = _snapshot_solve("optmerge", values, settings.steps,
                                 settings.learning_rate, settings.momentum, settings.rank_divisor)
    result = result.to(first.device)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite OptMerge output")
    return result, {"settings": asdict(settings), "input_count": len(vectors),
                    "rank": min(first.shape) // (settings.rank_divisor or len(vectors)),
                    "variant": "grounding1e6_20261031_sgd_bf16",
                    "seconds": time.monotonic() - start}

def _snapshot_solve(param_name, vectors, iter_num=300, learning_rate=1e-4, momentum=0.9, rank_divisor=None):
    """Verbatim per-matrix solver (reduced SVD + SGD); returns merged [m,n] on CPU.

    vectors: [num_experts, m, n] on CPU, model dtype.
    """
    import torch
    vectors_device_type = vectors.device.type
    original_dtype = vectors.dtype
    if not torch.isfinite(vectors).all():
        raise ValueError(f"Non-finite input task vectors: {param_name}")
    if torch.count_nonzero(vectors) == 0:
        return torch.zeros_like(vectors[0], device="cpu")
    vectors = vectors.to(torch.float32)  # this worker's GPU (set_device)
    average_vector = vectors.mean(dim=0)
    low_rank_list, taskvector_list = [], []
    for i in range(vectors.shape[0]):
        vector = vectors[i]
        # Only the reduced SVD is needed: the reference's full_matrices=True SVD
        # was redundant (its `u` is unused and its `s`/`v` duplicate the reduced
        # SVD's top-k rows). ~2-4x speedup on non-square matrices, identical math.
        u, s, v = torch.linalg.svd(vector, full_matrices=False)
        reduced_index_s = int(s.shape[0] / (rank_divisor or vectors.shape[0]))
        u = u[:, :reduced_index_s]
        s = s[:reduced_index_s]
        v = v[:reduced_index_s, :]
        # low-rank part: rows < reduced_index_s are s[i]*v[i,:], rest zero
        # (identical to the old S_matrix @ v_full_masked).
        low_rank = torch.zeros(vector.shape[0], vector.shape[1],
                               device=s.device, dtype=s.dtype)
        low_rank[:reduced_index_s] = s[:, None] * v
        low_rank_list.append(low_rank)
        taskvector_list.append(u @ torch.diag_embed(s) @ v)
        del u, s, v, low_rank
    low_rank = torch.stack(low_rank_list).to(original_dtype)
    taskvector = torch.stack(taskvector_list).to(original_dtype)

    merging_vector = torch.nn.Parameter(average_vector.to(original_dtype))
    optimizer = torch.optim.SGD([merging_vector], lr=learning_rate, momentum=momentum)
    l2_norms = torch.square(torch.norm(
        vectors.reshape(vectors.shape[0], -1), p=2, dim=-1))
    # A zero task vector contributes zero numerator; use denominator 1 for it.
    # Retain FP32 norms to avoid BF16 underflow/overflow in normalization.
    l2_norms = torch.where(l2_norms == 0, torch.ones_like(l2_norms), l2_norms)
    del vectors, low_rank_list, taskvector_list
    if vectors_device_type == "cuda":
        torch.cuda.empty_cache()

    for i in range(iter_num):
        disturbing = merging_vector.unsqueeze(0) - taskvector
        inner = torch.matmul(disturbing, low_rank.transpose(1, 2))
        loss = torch.sum(torch.square(inner.float())
                         / l2_norms.unsqueeze(-1).unsqueeze(-1))
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss: {param_name}, step={i}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return merging_vector.data.detach().cpu()


def pair_diagnostics(left: Any, right: Any) -> dict:
    """Symmetric parameter proxies; NOT a measure of business ability loss."""
    import torch

    with torch.no_grad():
        a, b = left.detach().float().flatten(), right.detach().float().flatten()
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("pair diagnostics require finite, equally shaped tensors")
        na, nb = float(a.norm()), float(b.norm())
        overlap = torch.minimum(a.abs(), b.abs())
        weight = float(overlap.sum())
        return {
            "left_norm": na, "right_norm": nb,
            "cosine": float(a.dot(b)) / (na * nb) if na and nb else None,
            "relative_l2": float((a - b).norm()) / (na + nb) if na + nb else 0.0,
            "overlap_weighted_sign_conflict": (
                float(overlap[a * b < 0].sum()) / weight if weight else None
            ),
        }

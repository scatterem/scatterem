"""Harmonic correlation of one pattern block against one plan's zone bank.

The shared core of the peak-list and dense matchers:
pattern coefficients in, best zone/mirror/angle per pattern out, under the
memory budget of :func:`~._chunking.correlate_chunks`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import matrix, quaternion

from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    balanced_blocks,
    correlate_bytes_per_pair,
    correlate_chunks,
    first_argmax,
    stream_zone_correlations,
)
from ._matching_math import (
    correlate_plan_gbz as _correlate_plan_gbz,
)
from ._matching_math import (
    parabolic_subbin as _parabolic_subbin,
)
from ._matching_math import (
    zone_separation_ok as _zone_separation_ok,
)
from .harmonics import pattern_harmonics
from .plan import OrientationPlan


def _table_harmonics(table: BraggPeakTable, plan: OrientationPlan) -> Tensor:
    """Return the sparse pattern coefficients used by matching."""
    return pattern_harmonics(
        batch_index=table.scan_index_per_peak(),
        qdet=table.qdet,
        intensity=table.intensity,
        n_patterns=int(table.offsets.numel()) - 1,
        q_shells=plan.q_shells,
        n_harmonics=plan.n_gamma // 2 + 1,
        delta=plan.delta,
        omega=plan.omega,
    )


def _orientation_from_zone_gamma(
    plan: OrientationPlan,
    zone: Tensor,
    gamma: Tensor,
    mirror: Tensor,
) -> Tensor:
    """Convert harmonic branch coordinates to crystal-to-lab quaternions.

    Direct branches use ``Rz(gamma) @ R_zone`` without inversion. Mirrored
    pattern harmonics require the proper ``diag(-1, 1, -1)`` left action,
    which retains the matched Laue-circle asymmetry.
    """
    dev = gamma.device
    rz = matrix.elementary("z", gamma.to(torch.float64).reshape(-1))
    r_full = rz @ plan.rotations.to(dev)[zone]
    mirror = mirror.bool()
    if bool(mirror.any()):
        flip = torch.diag(
            torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float64, device=dev)
        )
        r_full[mirror] = flip @ r_full[mirror]
    return quaternion.from_matrix(r_full.float())


def _match_harmonics(
    x: Tensor,
    plan: OrientationPlan,
    *,
    min_zone_sep_deg: float,
    zone_chunk_size: int | None = None,
    pattern_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Match harmonic coefficients (B,S,K) against one plan; see _match_one_plan.

    ``None`` chunk sizes are derived from ``max_working_bytes``
    (:func:`~._chunking.correlate_chunks`); every output row depends on its
    own pattern only, so the balanced pattern blocks
    (:func:`~._chunking.balanced_blocks`) are concatenated in order.
    """
    rows, zones = correlate_chunks(
        x.shape[0],
        plan.coeffs.shape[0],
        correlate_bytes_per_pair(plan.n_gamma, x.dtype),
        max_working_bytes,
        pattern_chunk_size=pattern_chunk_size,
        zone_chunk_size=zone_chunk_size,
    )
    if rows is None or rows >= x.shape[0]:
        return _match_block(
            x, plan, min_zone_sep_deg=min_zone_sep_deg, zone_chunk_size=zones
        )
    blocks = [
        _match_block(
            x[block],
            plan,
            min_zone_sep_deg=min_zone_sep_deg,
            zone_chunk_size=zones,
        )
        for block in balanced_blocks(x.shape[0], rows)
    ]
    quats, corr, reliability, mirror = (
        torch.cat(part) for part in zip(*blocks, strict=True)
    )
    return quats, corr, reliability, mirror


def _match_block(
    x: Tensor,
    plan: OrientationPlan,
    *,
    min_zone_sep_deg: float,
    zone_chunk_size: int | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Match one pattern block; ``zone_chunk_size=None`` correlates all zones."""
    n = x.shape[0]
    dev = x.device
    bidx = torch.arange(n, device=dev)
    if zone_chunk_size is None:
        # Reduce the scaled (G,B,Z) correlograms (the irfft applies the
        # n_gamma scale, see `correlate_plan_gbz`) without stacking them; the
        # (G,B,Z) layout skips the strided copy before the irfft.
        c, cm = _correlate_plan_gbz(x, plan)
        direct = c.amax(dim=0)  # (B,Z)
        mirrored = cm.amax(dim=0)
        per_zone = torch.maximum(direct, mirrored)
        best_zone = first_argmax(per_zone)  # (B,)
        best_mirror = first_argmax(
            torch.stack([direct[bidx, best_zone], mirrored[bidx, best_zone]], -1)
        )
        cg = torch.where(
            best_mirror.bool()[:, None],
            cm[:, bidx, best_zone].T,
            c[:, bidx, best_zone].T,
        )  # (B,G)
    else:
        per_zone, best_zone, best_mirror, cg = stream_zone_correlations(
            x, plan, zone_chunk_size
        )
    sep = _zone_separation_ok(plan.zones.to(dev), best_zone, min_zone_sep_deg)
    second = torch.where(sep, per_zone, torch.zeros_like(per_zone)).amax(dim=1)
    return _branch_result(plan, best_zone, best_mirror, cg, second)


def _branch_result(
    plan: OrientationPlan,
    best_zone: Tensor,
    best_mirror: Tensor,
    cg: Tensor,
    second: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Angle, score, reliability and quaternion from the winning correlogram.

    ``cg`` (B, G) is the correlogram of each pattern's best zone and branch;
    ``second`` (B,) the best score of the zones separated from it.
    """
    gidx = first_argmax(cg).unsqueeze(-1)
    frac = _parabolic_subbin(cg, gidx)
    gamma = (gidx.squeeze(-1).float() + frac.squeeze(-1)) * (
        2.0 * torch.pi / plan.n_gamma
    )
    corr = cg.gather(-1, gidx).squeeze(-1).clamp_min(0.0)
    reliability = torch.where(
        corr > 0,
        1.0 - second.clamp_min(0.0) / corr.clamp_min(1e-20),
        torch.zeros_like(corr),
    )
    mirror_mask = best_mirror.bool()
    quats = _orientation_from_zone_gamma(
        plan, best_zone, gamma, mirror_mask
    )  # crystal->lab
    return quats, corr, reliability, mirror_mask

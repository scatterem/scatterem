"""Peak attenuation for iterative ACOM matching."""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem._full_precision import full_precision
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import quaternion

from .plan import OrientationPlan

# Bytes allowed for one chunk's (patterns, peaks, reflections, 2) difference
# block; the distance pass is chunked over patterns to stay under it.
_BLOCK_BYTES = 256 * 2**20


def _nearest_template_distance(
    measured: Tensor, predicted: Tensor, keep: Tensor
) -> Tensor:
    """Distance from each measured peak to the nearest kept reflection.

    ``measured`` is ``(N, P, 2)``, ``predicted`` ``(N, M, 2)`` and ``keep``
    ``(N, M)``; returns ``(N, P)``, ``inf`` where a pattern keeps none.
    Explicit difference norms, not ``cdist``'s GEMM form, which cancels.
    """
    n, p = measured.shape[:2]
    m = predicted.shape[1]
    per_pattern = max(p * m * 2 * measured.element_size(), 1)
    chunk = max(_BLOCK_BYTES // per_pattern, 1)
    out = measured.new_empty(n, p)
    for i in range(0, n, chunk):
        diff = measured[i : i + chunk, :, None, :] - predicted[i : i + chunk, None]
        with full_precision():
            dist = torch.linalg.vector_norm(diff, dim=-1)  # (c, P, M)
        dist = dist.masked_fill(~keep[i : i + chunk, None, :], torch.inf)
        out[i : i + chunk] = dist.amin(dim=-1)
    return out


def attenuate_matched_peaks(
    table: BraggPeakTable,
    quats: Tensor,
    plan: OrientationPlan,
    *,
    tol_delete: float,
    ramp: float | None = None,
    min_rel_intensity: float = 1e-6,
    mask: Tensor | None = None,
) -> BraggPeakTable:
    """Return a table with peaks near the matched template attenuated.

    Peaks within ``tol_delete`` 1/A are zeroed; those beyond ``ramp`` are
    retained, with a linear transition. The template is the plan's model
    (``plan.model.predict``): its excited reflections above
    ``min_rel_intensity`` of the pattern's brightest one. ``mask`` restricts
    attenuation to selected patterns.
    """
    if table.intensity.numel() == 0:
        return table.with_intensity(table.intensity)
    measured, _, valid = table.to_padded()
    rotations = quaternion.to_matrix(quats).to(measured.device, measured.dtype)
    predicted, intensity, excited = plan.model.predict(rotations)
    floor = min_rel_intensity * intensity.amax(dim=1, keepdim=True).clamp_min(1e-30)
    keep = excited & (intensity > floor)
    distance = _nearest_template_distance(measured, predicted, keep)
    far = plan.delta if ramp is None else ramp
    scale = ((distance - tol_delete) / max(far - tol_delete, 1e-6)).clamp(0.0, 1.0)
    if mask is not None:
        scale = torch.where(mask.to(scale.device)[:, None], scale, 1.0)
    # same peaks, new intensities, on the table's device: rebuilding through
    # from_peak_list would send a CUDA table to the host and back every pass.
    # to_padded keeps each pattern's CSR order, so the valid entries in
    # row-major order are the table's peaks.
    return table.with_intensity(table.intensity * scale[valid].to(table.intensity))

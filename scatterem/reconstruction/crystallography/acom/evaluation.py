"""Evaluation metrics for ACOM peak predictions and orientation mixtures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation.matrix import check_rotation

from ._peak_distances import nearest_both, padded_peaks

__all__ = [
    "OrientationSetResult",
    "PeakSupportResult",
    "match_orientation_sets",
    "peak_support",
]


@dataclass(frozen=True)
class PeakSupportResult:
    """Directional detector-peak correspondence metrics.

    Distances use reciprocal Angstrom and flattened CSR peak order. Per-pattern
    rates are NaN when their respective denominator is empty.

    Parameters
    ----------
    measured_min_distance : torch.Tensor
        Distance of every measured peak to the nearest predicted peak of its
        pattern, ``(P_meas,)``; ``inf`` when the pattern predicts nothing.
    predicted_min_distance : torch.Tensor
        Distance of every predicted peak to the nearest measured peak,
        ``(P_pred,)``.
    measured_supported : torch.Tensor
        ``measured_min_distance <= tolerance``, bool ``(P_meas,)``.
    predicted_supported : torch.Tensor
        ``predicted_min_distance <= tolerance``, bool ``(P_pred,)``.
    measured_count : torch.Tensor
        Measured peaks per pattern, ``(N,)``.
    predicted_count : torch.Tensor
        Predicted peaks per pattern, ``(N,)``.
    measured_recall : torch.Tensor
        Supported share of each pattern's measured peaks, ``(N,)``.
    prediction_support : torch.Tensor
        Supported share of each pattern's predicted peaks, ``(N,)``.
    """

    measured_min_distance: Tensor
    predicted_min_distance: Tensor
    measured_supported: Tensor
    predicted_supported: Tensor
    measured_count: Tensor
    predicted_count: Tensor
    measured_recall: Tensor
    prediction_support: Tensor


@dataclass(frozen=True)
class OrientationSetResult:
    """Phase-aware permutation-invariant orientation-set comparison.

    Parameters
    ----------
    prediction_for_reference : torch.Tensor
        Index of the prediction assigned to each reference slot, int64
        ``(N, K_ref)``; -1 where unmatched.
    error_deg : torch.Tensor
        Symmetry-reduced error of each matched reference, degrees,
        ``(N, K_ref)``; NaN where unmatched.
    matched : torch.Tensor
        Whether each reference slot is matched, bool ``(N, K_ref)``.
    reference_count : torch.Tensor
        Active references per pattern, ``(N,)``.
    prediction_count : torch.Tensor
        Active predictions per pattern, ``(N,)``.
    matched_count : torch.Tensor
        Matched pairs per pattern, ``(N,)``.
    missed_count : torch.Tensor
        Unmatched references per pattern, ``(N,)``.
    spurious_count : torch.Tensor
        Unmatched predictions per pattern, ``(N,)``.
    """

    prediction_for_reference: Tensor
    error_deg: Tensor
    matched: Tensor
    reference_count: Tensor
    prediction_count: Tensor
    matched_count: Tensor
    missed_count: Tensor
    spurious_count: Tensor


def _validate_peak_tables(
    measured: BraggPeakTable, predicted: BraggPeakTable, tolerance: float
) -> None:
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if measured.scan_shape != predicted.scan_shape:
        raise ValueError("measured and predicted scan_shape must match")
    if measured.qdet.device != predicted.qdet.device:
        raise ValueError("measured and predicted tables must use the same device")
    if measured.qdet.dtype != predicted.qdet.dtype:
        raise ValueError("measured and predicted qdet must use the same dtype")
    if not bool(torch.isfinite(measured.qdet).all()):
        raise ValueError("measured qdet coordinates must be finite")
    if not bool(torch.isfinite(predicted.qdet).all()):
        raise ValueError("predicted qdet coordinates must be finite")


def _rates(
    mask: Tensor, count: Tensor, offsets: Tensor, *, dtype: torch.dtype
) -> Tensor:
    """Per-pattern mean of a per-peak CSR mask; NaN where a pattern has no peak."""
    device = mask.device
    sizes = offsets.to(device).diff()
    scan = torch.repeat_interleave(torch.arange(sizes.numel(), device=device), sizes)
    hits = torch.zeros(count.shape, dtype=dtype, device=device)
    hits.index_add_(0, scan, mask.to(dtype=dtype))
    rate = hits / count.to(device).clamp_min(1).to(dtype)
    return torch.where(count.to(device) > 0, rate, torch.nan).to(dtype)


def peak_support(
    measured: BraggPeakTable,
    predicted: BraggPeakTable,
    *,
    tolerance: float,
) -> PeakSupportResult:
    """Compare measured and predicted detector peaks in both directions.

    Parameters
    ----------
    measured : BraggPeakTable
        Measured detector peaks, with coordinates ``(qy, qx)`` in reciprocal
        Angstrom.
    predicted : BraggPeakTable
        Predicted detector peaks on the same scan grid, dtype, and device.
    tolerance : float
        Inclusive detector-space correspondence radius in reciprocal Angstrom.

    Returns
    -------
    PeakSupportResult
        Per-peak nearest distances and masks plus per-pattern measured recall
        and prediction support.
    """
    _validate_peak_tables(measured, predicted, tolerance)
    device = measured.qdet.device
    # All patterns at once: padded (pattern, measured, predicted) blocks.
    measured_q, measured_valid = padded_peaks(measured)
    predicted_q, predicted_valid = padded_peaks(predicted)
    near_measured, near_predicted = nearest_both(
        measured_q, measured_valid, predicted_q, predicted_valid
    )
    measured_distance = near_measured[measured_valid]
    predicted_distance = near_predicted[predicted_valid]

    measured_count = (measured.offsets[1:] - measured.offsets[:-1]).to(device)
    predicted_count = (predicted.offsets[1:] - predicted.offsets[:-1]).to(device)
    measured_supported = measured_distance <= tolerance
    predicted_supported = predicted_distance <= tolerance
    return PeakSupportResult(
        measured_min_distance=measured_distance,
        predicted_min_distance=predicted_distance,
        measured_supported=measured_supported,
        predicted_supported=predicted_supported,
        measured_count=measured_count,
        predicted_count=predicted_count,
        measured_recall=_rates(
            measured_supported,
            measured_count,
            measured.offsets,
            dtype=measured.qdet.dtype,
        ),
        prediction_support=_rates(
            predicted_supported,
            predicted_count,
            predicted.offsets,
            dtype=predicted.qdet.dtype,
        ),
    )


def _maximum_cardinality_assignment(
    cost: Tensor, feasible: Tensor, *, max_error_deg: float
) -> tuple[Tensor, Tensor]:
    """Return real-row/real-column matches, cardinality before total cost."""
    n_pred, n_ref = cost.shape
    device = cost.device
    if n_pred == 0 or n_ref == 0:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return empty, empty

    # One extra valid match replaces two unmatched penalties. P is larger than
    # the maximum total angular cost of every possible real match, so this
    # saving dominates all angular rearrangements and proves lexicographic
    # maximum-cardinality, then minimum-total-angle behavior.
    max_pairs = min(n_pred, n_ref)
    penalty = (max_pairs + 1) * (max_error_deg + 1.0)
    invalid = 4.0 * penalty + max_pairs * max_error_deg + 1.0
    augmented = torch.full(
        (n_pred + n_ref, n_ref + n_pred),
        invalid,
        dtype=torch.float64,
        device="cpu",
    )
    real_cost = cost.detach().to(device="cpu", dtype=torch.float64)
    real_feasible = feasible.detach().to(device="cpu")
    augmented[:n_pred, :n_ref] = torch.where(
        real_feasible, real_cost, torch.full_like(real_cost, invalid)
    )
    augmented[:n_pred, n_ref:] = penalty
    augmented[n_pred:, :n_ref] = penalty
    augmented[n_pred:, n_ref:] = 0.0
    row_np, col_np = linear_sum_assignment(augmented.numpy())
    row = torch.from_numpy(np.asarray(row_np)).to(device=device)
    col = torch.from_numpy(np.asarray(col_np)).to(device=device)
    real = (row < n_pred) & (col < n_ref)
    row, col = row[real], col[real]
    keep = feasible[row, col]
    return row[keep], col[keep]


def _validate_orientation_inputs(
    predicted_quats: Tensor,
    predicted_phase_id: Tensor,
    reference_quats: Tensor,
    reference_phase_id: Tensor,
    symmetry_ops: Sequence[Tensor],
    max_error_deg: float,
) -> None:
    if not math.isfinite(max_error_deg) or max_error_deg <= 0:
        raise ValueError("max_error_deg must be positive and finite")
    for name, quats in (
        ("predicted_quats", predicted_quats),
        ("reference_quats", reference_quats),
    ):
        if quats.ndim != 3 or quats.shape[-1] != 4:
            raise ValueError(f"{name} must have shape (N, K, 4)")
        if not quats.is_floating_point():
            raise ValueError(f"{name} must have a floating dtype")
    if predicted_phase_id.shape != predicted_quats.shape[:2]:
        raise ValueError("predicted_phase_id must match predicted_quats")
    if reference_phase_id.shape != reference_quats.shape[:2]:
        raise ValueError("reference_phase_id must match reference_quats")
    if predicted_quats.shape[0] != reference_quats.shape[0]:
        raise ValueError("predicted and reference pattern count must match")
    if reference_quats.dtype != predicted_quats.dtype:
        raise ValueError("predicted and reference quaternions must use the same dtype")
    if not symmetry_ops:
        raise ValueError("symmetry_ops must contain at least one phase")
    for phase, ops in enumerate(symmetry_ops):
        if not isinstance(ops, Tensor):
            raise ValueError(f"symmetry_ops[{phase}] must be a Tensor")
        if (
            ops.ndim != 3
            or ops.shape[0] == 0
            or ops.shape[-2:] != (3, 3)
            or not ops.is_floating_point()
        ):
            raise ValueError(f"symmetry_ops[{phase}] must have shape (S, 3, 3)")
        if not bool(torch.isfinite(ops).all()):
            raise ValueError(f"symmetry_ops[{phase}] must be finite")
        check_rotation(ops.to(torch.float64), tol=1e-5, name=f"symmetry_ops[{phase}]")
    tensors = (predicted_phase_id, reference_quats, reference_phase_id, *symmetry_ops)
    if any(t.device != predicted_quats.device for t in tensors):
        raise ValueError("all orientation inputs must use the same device")
    max_phase = len(symmetry_ops) - 1
    integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
    for name, phase_id in (
        ("predicted_phase_id", predicted_phase_id),
        ("reference_phase_id", reference_phase_id),
    ):
        if phase_id.dtype not in integer_dtypes:
            raise ValueError(f"{name} must use an integer dtype")
        if bool(((phase_id < -1) | (phase_id > max_phase)).any()):
            raise ValueError(f"{name} contains an invalid phase_id")
    for name, quats, phase_id in (
        ("predicted_quats", predicted_quats, predicted_phase_id),
        ("reference_quats", reference_quats, reference_phase_id),
    ):
        active = phase_id >= 0
        active_quats = quats[active]
        if not bool(torch.isfinite(active_quats).all()):
            raise ValueError(f"active {name} must be finite")
        if bool((active_quats.norm(dim=-1) <= 1e-12).any()):
            raise ValueError(f"active {name} must be nonzero")


def _pair_costs(
    predicted: Tensor,
    predicted_phase: Tensor,
    reference: Tensor,
    reference_phase: Tensor,
    symmetry_ops: Sequence[Tensor],
    max_error_deg: float,
) -> tuple[Tensor, Tensor]:
    cost = torch.full(
        (predicted.shape[0], reference.shape[0]),
        max_error_deg + 1.0,
        dtype=predicted.dtype,
        device=predicted.device,
    )
    feasible = torch.zeros_like(cost, dtype=torch.bool)
    for phase, ops in enumerate(symmetry_ops):
        pred_idx = (predicted_phase == phase).nonzero(as_tuple=True)[0]
        ref_idx = (reference_phase == phase).nonzero(as_tuple=True)[0]
        if pred_idx.numel() == 0 or ref_idx.numel() == 0:
            continue
        pred_grid = pred_idx[:, None].expand(-1, ref_idx.numel()).reshape(-1)
        ref_grid = ref_idx[None, :].expand(pred_idx.numel(), -1).reshape(-1)
        error = misorientation_deg_sym(
            predicted[pred_grid].to(torch.float64),
            reference[ref_grid].to(torch.float64),
            ops.to(torch.float64),
        ).to(predicted.dtype)
        phase_cost = error.reshape(pred_idx.numel(), ref_idx.numel())
        cost[pred_idx[:, None], ref_idx[None, :]] = phase_cost
        feasible[pred_idx[:, None], ref_idx[None, :]] = phase_cost <= max_error_deg
    return cost, feasible


def match_orientation_sets(
    predicted_quats: Tensor,
    predicted_phase_id: Tensor,
    reference_quats: Tensor,
    reference_phase_id: Tensor,
    symmetry_ops: Sequence[Tensor],
    *,
    max_error_deg: float,
) -> OrientationSetResult:
    """Match predicted and reference orientation sets by phase and symmetry.

    Parameters
    ----------
    predicted_quats : Tensor
        Predicted crystal-to-lab quaternions ``(w,x,y,z)``, shape
        ``(N, K_pred, 4)``. Active rows must be finite and nonzero and are
        normalized by the existing quaternion conversion.
    predicted_phase_id : Tensor
        Predicted phase IDs, shape ``(N, K_pred)``; ``-1`` marks padding.
    reference_quats : Tensor
        Reference crystal-to-lab quaternions, shape ``(N, K_ref, 4)``. Active
        rows follow the same normalization contract as `predicted_quats`;
        padded rows are ignored.
    reference_phase_id : Tensor
        Reference phase IDs, shape ``(N, K_ref)``; ``-1`` marks padding.
    symmetry_ops : sequence of Tensor
        Proper crystal-side operators ``(S_phase, 3, 3)`` for every phase.
    max_error_deg : float
        Inclusive maximum symmetry-reduced angular error in degrees.

    Returns
    -------
    OrientationSetResult
        Maximum-cardinality assignment, angular errors, and missed/spurious
        counts for every pattern.
    """
    _validate_orientation_inputs(
        predicted_quats,
        predicted_phase_id,
        reference_quats,
        reference_phase_id,
        symmetry_ops,
        max_error_deg,
    )
    device = predicted_quats.device
    n_patterns, _, _ = predicted_quats.shape
    n_reference = reference_quats.shape[1]
    assignment = torch.full(
        (n_patterns, n_reference), -1, dtype=torch.int64, device=device
    )
    error = torch.full(
        (n_patterns, n_reference),
        torch.nan,
        dtype=predicted_quats.dtype,
        device=device,
    )
    matched = torch.zeros((n_patterns, n_reference), dtype=torch.bool, device=device)
    prediction_count = (predicted_phase_id >= 0).sum(dim=1)
    reference_count = (reference_phase_id >= 0).sum(dim=1)
    matched_count = torch.zeros(n_patterns, dtype=torch.int64, device=device)

    for pattern in range(n_patterns):
        pred_active = (predicted_phase_id[pattern] >= 0).nonzero(as_tuple=True)[0]
        ref_active = (reference_phase_id[pattern] >= 0).nonzero(as_tuple=True)[0]
        if pred_active.numel() == 0 or ref_active.numel() == 0:
            continue
        cost, feasible = _pair_costs(
            predicted_quats[pattern, pred_active],
            predicted_phase_id[pattern, pred_active],
            reference_quats[pattern, ref_active],
            reference_phase_id[pattern, ref_active],
            symmetry_ops,
            max_error_deg,
        )
        pred_local, ref_local = _maximum_cardinality_assignment(
            cost, feasible, max_error_deg=max_error_deg
        )
        pred_global = pred_active[pred_local]
        ref_global = ref_active[ref_local]
        assignment[pattern, ref_global] = pred_global
        error[pattern, ref_global] = cost[pred_local, ref_local]
        matched[pattern, ref_global] = True
        matched_count[pattern] = pred_local.numel()

    return OrientationSetResult(
        prediction_for_reference=assignment,
        error_deg=error,
        matched=matched,
        reference_count=reference_count,
        prediction_count=prediction_count,
        matched_count=matched_count,
        missed_count=reference_count - matched_count,
        spurious_count=prediction_count - matched_count,
    )

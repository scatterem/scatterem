"""Joint refinement of fixed orientation mixtures on sparse Bragg peaks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable

from ._chunking import validate_chunk_size
from ._mixture_core import _component_columns as _component_columns
from ._mixture_core import _refine_core
from ._mixture_core import _relative_residual as _relative_residual
from ._mixture_core import _soft_responsibilities as _soft_responsibilities
from ._result import OrientationResult
from ._validation import finite_scalar
from .plan import OrientationPlan

__all__ = ["MixtureRefinementResult", "refine_orientation_mixtures"]


@dataclass(frozen=True)
class MixtureRefinementResult:
    """Joint orientation-mixture fit in measured-table CSR peak order.

    Weights are template-intensity scales, not phase or volume fractions. A
    seed slot that was padding stays padding: identity quaternion,
    ``phase_id`` -1, weight 0 and zero responsibility.

    Parameters
    ----------
    quats : torch.Tensor
        Refined crystal-to-lab orientations ``(w, x, y, z)``, ``(N, K, 4)``.
    phase_id : torch.Tensor
        Plan index of each component, int64 ``(N, K)``; -1 for padding.
    weights : torch.Tensor
        Nonnegative template-intensity weight of each component, ``(N, K)``.
    responsibilities : torch.Tensor
        Share of each measured peak owned by each component, ``(P, K)`` in
        table CSR order.
    unassigned : torch.Tensor
        Share of each measured peak owned by no component, ``(P,)``; sums
        with ``responsibilities`` to one.
    initial_relative_residual : torch.Tensor
        ``|y - A w| / |y|`` of the seeds, ``(N,)``.
    relative_residual : torch.Tensor
        The same for the returned orientations, ``(N,)``.
    score_relative_residual : torch.Tensor
        The returned orientations' residual on the scoring table (the
        validation table when one was given), ``(N,)``.
    accepted : torch.Tensor
        Whether each pattern's refinement was accepted, bool ``(N,)``.
    valid : torch.Tensor
        The seeds' slot mask, bool ``(N, K)``.
    """

    quats: Tensor
    phase_id: Tensor
    weights: Tensor
    responsibilities: Tensor
    unassigned: Tensor
    initial_relative_residual: Tensor
    relative_residual: Tensor
    score_relative_residual: Tensor
    accepted: Tensor
    valid: Tensor


def _validate_table(table: BraggPeakTable, name: str) -> None:
    if not bool(torch.isfinite(table.qdet).all()):
        raise ValueError(f"{name} qdet must be finite")
    if not bool(torch.isfinite(table.intensity).all()) or bool(
        (table.intensity < 0).any()
    ):
        raise ValueError(f"{name} intensity must be finite and nonnegative")


def _validate_seeds(
    table: BraggPeakTable, seeds: OrientationResult, n_plans: int
) -> None:
    seed_quats, phase_id, valid = seeds.quats, seeds.phase_id, seeds.valid
    n = len(table)
    if seed_quats.ndim != 3 or seed_quats.shape[0] != n or seed_quats.shape[2] != 4:
        raise ValueError(
            "seeds.quats shape must be (N, K, 4) with table pattern count N"
        )
    if not 1 <= seed_quats.shape[1] <= 8:
        raise ValueError("K must be between 1 and 8")
    integer = phase_id.dtype in (torch.int16, torch.int32, torch.int64)
    if phase_id.shape != seed_quats.shape[:2] or not integer:
        raise ValueError("seeds.phase_id must be integer with shape (N, K)")
    if valid.shape != seed_quats.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("seeds.valid must be bool with shape (N, K)")
    if not seed_quats.dtype.is_floating_point:
        raise ValueError("seeds.quats must be floating-point values")
    if seed_quats.dtype != table.qdet.dtype:
        raise ValueError("seeds.quats and table qdet must use the same dtype")
    devices = {seed_quats.device, phase_id.device, valid.device}
    if devices != {table.qdet.device}:
        raise ValueError("seeds and table must be on the same device")
    used = seed_quats[valid]
    if not bool(torch.isfinite(used).all()):
        raise ValueError("valid seeds.quats must be finite")
    if bool((used.norm(dim=-1) == 0).any()):
        raise ValueError("valid seeds.quats must be nonzero")
    used_phase = phase_id[valid]
    if not n_plans or bool(((used_phase < 0) | (used_phase >= n_plans)).any()):
        raise ValueError("valid seeds.phase_id values must index plans")


def _validate_inputs(
    table: BraggPeakTable,
    seeds: OrientationResult,
    plans: Sequence[OrientationPlan],
    validation_table: BraggPeakTable | None,
    rounds: int,
    steps_per_round: int,
) -> None:
    _validate_seeds(table, seeds, len(plans))
    _validate_table(table, "table")
    if validation_table is not None:
        if validation_table.scan_shape != table.scan_shape:
            raise ValueError("validation_table scan_shape must match table")
        if validation_table.qdet.device != table.qdet.device:
            raise ValueError("validation_table must be on the same device as table")
        _validate_table(validation_table, "validation_table")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if (
        not isinstance(steps_per_round, int)
        or isinstance(steps_per_round, bool)
        or steps_per_round <= 0
    ):
        raise ValueError("steps_per_round must be a positive integer")


def _slice_table(table: BraggPeakTable, i0: int, i1: int) -> BraggPeakTable:
    """Patterns ``[i0, i1)`` of a table, keeping its coordinate dtype."""
    i1 = min(i1, len(table))
    part = table.slice_scans(i0, i1)  # the constructor stores float32
    a, b = int(table.offsets[i0]), int(table.offsets[i1])
    part.qdet, part.intensity = table.qdet[a:b], table.intensity[a:b]
    return part


def _slice_seeds(seeds: OrientationResult, i0: int, i1: int) -> OrientationResult:
    """Patterns ``[i0, i1)`` of the seeds."""
    rows = slice(i0, i1)
    return OrientationResult(
        quats=seeds.quats[rows],
        corr=seeds.corr[rows],
        reliability=None if seeds.reliability is None else seeds.reliability[rows],
        phase_id=seeds.phase_id[rows],
        mirror=seeds.mirror[rows],
        scan_shape=(1, int(seeds.quats[rows].shape[0])),
        valid=seeds.valid[rows],
    )


def refine_orientation_mixtures(
    table: BraggPeakTable,
    seeds: OrientationResult,
    plans: Sequence[OrientationPlan],
    *,
    validation_table: BraggPeakTable | None = None,
    rounds: int = 4,
    steps_per_round: int = 15,
    lr: float = 2e-3,
    delta: float = 0.03,
    noise_floor: float = 1e-3,
    min_relative_improvement: float = 0.0,
    pattern_chunk_size: int | None = None,
) -> MixtureRefinementResult:
    """Jointly refine a fixed set of orientation components per pattern.

    Measured and predicted intensities remain raw and nonnegative throughout.
    ``validation_table``, when supplied, only scores proposals and must have the
    same scan shape/device. Otherwise acceptance protects the fit objective.
    Rejected patterns return their exact input quaternions and recomputed NNLS
    state. Tensors remain on the caller device; reciprocal coordinates and
    ``delta`` use 1/Angstrom. Each component's template is its plan's
    ``model`` (``|U|^2`` times the plan's excitation envelope). An invalid
    seed slot is an all-zero design column: the exhaustive NNLS gives it
    weight 0, it takes no gradient, and its output slot stays padding.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peaks of ``N`` patterns.
    seeds : OrientationResult
        ``K`` (1 to 8) crystal-to-lab seeds per pattern with their
        ``phase_id`` and ``valid`` mask;
        ``seeds.quats`` must have the table's dtype.
    plans : sequence of OrientationPlan
        One plan per phase; ``seeds.phase_id`` indexes it.
    validation_table : BraggPeakTable or None, optional
        Held-out peaks that score the acceptance instead of ``table``.
        Default None.
    rounds : int, optional
        Responsibility/NNLS rounds; 0 returns the seeds. Default 4.
    steps_per_round : int, optional
        Adam steps on the orientations per round. Default 15.
    lr : float, optional
        Adam learning rate on the 6D rotation representation. Default 2e-3.
    delta : float, optional
        Width of the Gaussian position kernel, 1/Angstrom. Default 0.03.
    noise_floor : float, optional
        Relative floor of the unassigned share. Default 1e-3.
    min_relative_improvement : float, optional
        Relative residual improvement a pattern needs to be accepted.
        Default 0.0.
    pattern_chunk_size : int or None, optional
        Refine at most this many patterns together, bounding the dense
        ``(patterns, peaks, reflections)`` stage; the blocks' results are
        concatenated in table order. The result depends on the block: the
        orientation loss is a mean over the block's usable terms, so the
        block size changes the gradient scale Adam sees (24 two-phase
        patterns in blocks of 9 moved the residuals by up to 1.4e-3).
        ``None`` (default) refines all patterns together.

    Returns
    -------
    MixtureRefinementResult
        Refined orientations, weights, responsibilities and residuals.

    Raises
    ------
    ValueError
        If the seeds, tables or scalars are inconsistent or out of range.
    """
    _validate_inputs(
        table,
        seeds,
        plans,
        validation_table,
        rounds,
        steps_per_round,
    )
    chunk = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    if chunk is not None and len(table) > chunk:
        kwargs = {
            "rounds": rounds,
            "steps_per_round": steps_per_round,
            "lr": lr,
            "delta": delta,
            "noise_floor": noise_floor,
            "min_relative_improvement": min_relative_improvement,
        }
        parts = [
            refine_orientation_mixtures(
                _slice_table(table, i0, i0 + chunk),
                _slice_seeds(seeds, i0, i0 + chunk),
                plans,
                validation_table=None
                if validation_table is None
                else _slice_table(validation_table, i0, i0 + chunk),
                **kwargs,
            )
            for i0 in range(0, len(table), chunk)
        ]
        return MixtureRefinementResult(
            **{
                f.name: torch.cat([getattr(part, f.name) for part in parts])
                for f in fields(MixtureRefinementResult)
            }
        )
    delta = finite_scalar("delta", delta)
    lr = finite_scalar("lr", lr)
    noise_floor = finite_scalar("noise_floor", noise_floor, allow_zero=True)
    min_relative_improvement = finite_scalar(
        "min_relative_improvement", min_relative_improvement, allow_zero=True
    )
    score_table = table if validation_table is None else validation_table
    valid = seeds.valid
    identity = seeds.quats.new_tensor([1.0, 0.0, 0.0, 0.0])
    seed_quats = torch.where(valid[..., None], seeds.quats, identity)
    # phase -1 matches no plan, so a padding slot is an all-zero column
    phase_id = torch.where(valid, seeds.phase_id.long(), -1)
    core = _refine_core(
        table,
        seed_quats,
        phase_id,
        plans,
        score_table,
        rounds=rounds,
        steps_per_round=steps_per_round,
        lr=lr,
        delta=delta,
        noise_floor=noise_floor,
        min_relative_improvement=min_relative_improvement,
    )
    core["quats"] = torch.where(valid[..., None], core["quats"], identity)
    return MixtureRefinementResult(**core, valid=valid.clone())

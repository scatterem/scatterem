from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import quaternion, sixd

from .phase import _nnls_exhaustive
from .plan import OrientationPlan
from .template import scored_by_any


def _component_columns(
    qdet: Tensor,
    valid: Tensor,
    rotations: Tensor,
    phase_id: Tensor,
    plans: Sequence[OrientationPlan],
    *,
    delta: float,
) -> Tensor:
    """Raw predicted intensity at measured peaks, shape ``(N, P, K)``.

    Each component's template is its plan's ``model.predict``, which is
    differentiable in the rotations through positions and envelope; its hard
    excitation mask switches a reflection by ``exp(-cut^2 / 2 sigma_s^2)`` of
    its peak (3e-4 at the default cutoff 0.08 and sigma_s 0.02), so the
    objective is continuous to that level.
    """
    n, p = qdet.shape[:2]
    k_count = rotations.shape[1]
    columns = qdet.new_zeros(n, p, k_count)
    # the direct beam is not fitted (most permissive rule over the plans)
    peak_valid = valid & scored_by_any(qdet, [plan.model for plan in plans])
    for component in range(k_count):
        for plan_index, plan in enumerate(plans):
            rows = phase_id[:, component] == plan_index
            if not bool(rows.any()):
                continue
            template_q, template_i, _ = plan.model.predict(rotations[rows, component])
            distance2 = (
                (qdet[rows, :, None, :] - template_q[:, None, :, :])
                .square()
                .sum(dim=-1)
            )
            affinity = torch.exp(-distance2 / (2.0 * delta**2))
            predicted = (affinity * template_i[:, None, :]).sum(dim=-1)
            columns[rows, :, component] = predicted * peak_valid[rows]
    return columns


def _relative_residual(
    columns: Tensor, measured: Tensor, weights: Tensor, valid: Tensor
) -> Tensor:
    """Return ``|y-Aw|/|y|`` per pattern, or one for empty patterns."""
    y = measured * valid
    reconstruction = torch.einsum("npk,nk->np", columns, weights) * valid
    numerator = (y - reconstruction).square().sum(dim=1)
    denominator = y.square().sum(dim=1)
    ratio = torch.sqrt(numerator / denominator.clamp_min(torch.finfo(y.dtype).tiny))
    return torch.where(denominator > 0, ratio, torch.ones_like(ratio))


def _soft_responsibilities(
    columns: Tensor,
    measured: Tensor,
    weights: Tensor,
    valid: Tensor,
    *,
    noise_floor: float,
) -> tuple[Tensor, Tensor]:
    """Split positive measured peaks among components and an unassigned share."""
    contributions = columns * weights[:, None, :]
    reconstruction = contributions.sum(dim=-1)
    residual = (measured - reconstruction).abs() + noise_floor * measured
    positive = valid & (measured > 0)
    total = contributions.sum(dim=-1) + residual
    responsibility = torch.where(
        positive[..., None],
        contributions / total.clamp_min(torch.finfo(columns.dtype).tiny)[..., None],
        torch.zeros_like(contributions),
    )
    unassigned = torch.where(
        positive,
        residual / total.clamp_min(torch.finfo(columns.dtype).tiny),
        valid.to(dtype=columns.dtype),
    )
    return responsibility, unassigned


def _fit_state(
    qdet: Tensor,
    measured: Tensor,
    valid: Tensor,
    rotations: Tensor,
    phase_id: Tensor,
    plans: Sequence[OrientationPlan],
    *,
    delta: float,
) -> tuple[Tensor, Tensor, Tensor]:
    columns = _component_columns(
        qdet,
        valid,
        rotations,
        phase_id,
        plans,
        delta=delta,
    )
    # the direct beam is not fitted
    scored = valid & scored_by_any(qdet, [plan.model for plan in plans])
    weights, _ = _nnls_exhaustive(columns, measured * scored)
    return columns, weights, _relative_residual(columns, measured, weights, scored)


def _orientation_loss(
    columns: Tensor,
    measured: Tensor,
    weights: Tensor,
    responsibility: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor]:
    assigned = responsibility.sum(dim=-1, keepdim=True)
    ownership = torch.where(
        assigned > 0,
        responsibility / assigned.clamp_min(torch.finfo(columns.dtype).tiny),
        torch.zeros_like(responsibility),
    )
    target = ownership * measured[..., None]
    predicted = columns * weights[:, None, :]
    reliability = assigned * valid[..., None]
    squared = (reliability * (predicted - target).square()).sum(dim=1)
    energy = (reliability * target.square()).sum(dim=1)
    pattern_energy = (reliability * measured[..., None].square()).sum(dim=1)
    stabilizer = torch.finfo(columns.dtype).eps * pattern_energy.clamp_min(
        torch.finfo(columns.dtype).tiny
    )
    return squared / (energy + stabilizer), energy > stabilizer


def _orientation_step(
    r6: Tensor,
    qdet: Tensor,
    measured: Tensor,
    valid: Tensor,
    phase_id: Tensor,
    plans: Sequence[OrientationPlan],
    weights: Tensor,
    responsibility: Tensor,
    good: Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    delta: float,
) -> Tensor:
    optimizer.zero_grad()
    columns = _component_columns(
        qdet,
        valid,
        sixd.to_matrix(r6),
        phase_id,
        plans,
        delta=delta,
    )
    loss, active = _orientation_loss(columns, measured, weights, responsibility, valid)
    finite_loss = torch.isfinite(loss).all(dim=1)
    good = good & finite_loss
    usable = torch.isfinite(loss) & active & good[:, None]
    if not bool(usable.any()):
        return good
    loss[usable].mean().backward()
    assert r6.grad is not None
    finite_gradient = torch.isfinite(r6.grad).all(dim=(1, 2))
    good = good & finite_gradient
    r6.grad[~good] = 0.0
    previous = r6.detach().clone()
    optimizer.step()
    finite_state = torch.isfinite(r6).all(dim=(1, 2))
    good = good & finite_state
    r6.data[~good] = previous[~good]
    return good


def _refine_rotations(
    initial_rotations: Tensor,
    qdet: Tensor,
    measured: Tensor,
    valid: Tensor,
    phase_id: Tensor,
    plans: Sequence[OrientationPlan],
    *,
    rounds: int,
    steps_per_round: int,
    lr: float,
    delta: float,
    noise_floor: float,
) -> tuple[Tensor, Tensor]:
    r6 = sixd.from_matrix(initial_rotations).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([r6], lr=lr)
    good = torch.ones(len(qdet), dtype=torch.bool, device=qdet.device)
    for _ in range(rounds):
        with torch.no_grad():
            columns, weights, _ = _fit_state(
                qdet,
                measured,
                valid,
                sixd.to_matrix(r6),
                phase_id,
                plans,
                delta=delta,
            )
            responsibility, _ = _soft_responsibilities(
                columns, measured, weights, valid, noise_floor=noise_floor
            )
        for _ in range(steps_per_round):
            good = _orientation_step(
                r6,
                qdet,
                measured,
                valid,
                phase_id,
                plans,
                weights.detach(),
                responsibility.detach(),
                good,
                optimizer,
                delta=delta,
            )
    return sixd.to_matrix(r6.detach()), good


def _score_state(
    table: BraggPeakTable,
    rotations: Tensor,
    phase_id: Tensor,
    plans: Sequence[OrientationPlan],
    weights: Tensor,
    *,
    delta: float,
) -> Tensor:
    qdet, measured, valid = table.to_padded()
    # the direct beam is not scored
    valid = valid & scored_by_any(qdet, [plan.model for plan in plans])
    columns = _component_columns(
        qdet,
        valid,
        rotations,
        phase_id,
        plans,
        delta=delta,
    )
    return _relative_residual(columns, measured, weights, valid)


@dataclass(frozen=True)
class _Proposal:
    initial_rotations: Tensor
    proposed_rotations: Tensor
    initial_weights: Tensor
    proposed_weights: Tensor
    initial_residual: Tensor
    finite: Tensor


def _make_proposal(
    qdet,
    measured,
    valid,
    seeds,
    phase_id,
    plans,
    *,
    rounds,
    steps_per_round,
    lr,
    delta,
    noise_floor,
) -> _Proposal:
    initial_rotations = quaternion.to_matrix(seeds)
    _, initial_weights, initial_residual = _fit_state(
        qdet,
        measured,
        valid,
        initial_rotations,
        phase_id,
        plans,
        delta=delta,
    )
    proposed_rotations, finite = _refine_rotations(
        initial_rotations,
        qdet,
        measured,
        valid,
        phase_id,
        plans,
        rounds=rounds,
        steps_per_round=steps_per_round,
        lr=lr,
        delta=delta,
        noise_floor=noise_floor,
    )
    _, proposed_weights, _ = _fit_state(
        qdet,
        measured,
        valid,
        proposed_rotations,
        phase_id,
        plans,
        delta=delta,
    )
    return _Proposal(
        initial_rotations,
        proposed_rotations,
        initial_weights,
        proposed_weights,
        initial_residual,
        finite,
    )


def _acceptance_mask(
    score_table,
    proposal,
    phase_id,
    plans,
    *,
    delta,
    rounds,
    min_relative_improvement,
) -> Tensor:
    initial = _score_state(
        score_table,
        proposal.initial_rotations,
        phase_id,
        plans,
        proposal.initial_weights,
        delta=delta,
    )
    proposed = _score_state(
        score_table,
        proposal.proposed_rotations,
        phase_id,
        plans,
        proposal.proposed_weights,
        delta=delta,
    )
    scale = initial.clamp_min(torch.finfo(initial.dtype).eps)
    improvement = (initial - proposed) / scale
    return (
        proposal.finite
        & torch.isfinite(proposed)
        & (proposed < initial)
        & (improvement >= min_relative_improvement)
        & (rounds > 0)
    )


def _assemble_result(
    qdet,
    measured,
    valid,
    seeds,
    phase_id,
    plans,
    score_table,
    proposal,
    accepted,
    *,
    delta,
    noise_floor,
) -> dict[str, Tensor]:
    rotations = torch.where(
        accepted[:, None, None, None],
        proposal.proposed_rotations,
        proposal.initial_rotations,
    )
    columns, weights, residual = _fit_state(
        qdet,
        measured,
        valid,
        rotations,
        phase_id,
        plans,
        delta=delta,
    )
    responsibility, unassigned = _soft_responsibilities(
        columns, measured, weights, valid, noise_floor=noise_floor
    )
    score = _score_state(
        score_table,
        rotations,
        phase_id,
        plans,
        weights,
        delta=delta,
    )
    proposed_quats = quaternion.from_matrix(proposal.proposed_rotations)
    quats = torch.where(accepted[:, None, None], proposed_quats, seeds)
    return {
        "quats": quats.detach(),
        "phase_id": phase_id.detach().clone(),
        "weights": weights.detach(),
        "responsibilities": responsibility[valid].detach(),
        "unassigned": unassigned[valid].detach(),
        "initial_relative_residual": proposal.initial_residual.detach(),
        "relative_residual": residual.detach(),
        "score_relative_residual": score.detach(),
        "accepted": accepted.detach(),
    }


def _refine_core(
    table,
    seeds,
    phase_id,
    plans,
    score_table,
    *,
    rounds,
    steps_per_round,
    lr,
    delta,
    noise_floor,
    min_relative_improvement,
):
    qdet, measured, valid = table.to_padded()
    proposal = _make_proposal(
        qdet,
        measured,
        valid,
        seeds,
        phase_id,
        plans,
        rounds=rounds,
        steps_per_round=steps_per_round,
        lr=lr,
        delta=delta,
        noise_floor=noise_floor,
    )
    accepted = _acceptance_mask(
        score_table,
        proposal,
        phase_id,
        plans,
        delta=delta,
        rounds=rounds,
        min_relative_improvement=min_relative_improvement,
    )
    return _assemble_result(
        qdet,
        measured,
        valid,
        seeds,
        phase_id,
        plans,
        score_table,
        proposal,
        accepted,
        delta=delta,
        noise_floor=noise_floor,
    )

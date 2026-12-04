"""Active reflection set of :func:`~.refine.refine_orientations` (``active_every``).

The gated refinement is dense over patterns x peaks x reflections. Most
reflections of a large cell are far from the Ewald sphere for a given
orientation, and their smooth excitation gate is negligible there; these
helpers restrict the template model to the reflections that can carry gated
weight within the largest rotation Adam can make before the next rebuild, and
group patterns so that consecutive blocks share their active reflections.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import torch
from torch import Tensor

from scatterem.rotation import quaternion
from scatterem.simulation.kinematic.phases import PhaseTable

from ._chunking import DEFAULT_MAX_WORKING_BYTES
from .template import TemplateModel

# Gate tail kept by the active set: beyond ``s_cut + _GATE_TAIL * width`` the
# smooth gate is below sigmoid(-20) = 2e-9.
_GATE_TAIL = 20.0
# Block size before halving when the caller gives no pattern_chunk_size.
_DEFAULT_ROWS = 1024


def _validate_active_every(active_every: int | None, objective: str) -> None:
    """Raise ``ValueError`` unless ``active_every`` is ``None`` or usable."""
    if active_every is None:
        return
    if objective != "gated":
        raise ValueError("active_every needs objective='gated'")
    if (
        isinstance(active_every, bool)
        or not isinstance(active_every, int)
        or active_every < 1
    ):
        raise ValueError(
            f"active_every must be a positive integer, got {active_every!r}"
        )


def _active_model(
    model: TemplateModel,
    r: Tensor,
    *,
    reach_rad: float,
    gate_width: float,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> TemplateModel:
    """``model`` restricted to the reflections that can carry gated weight.

    A rotation by at most ``reach_rad`` moves a reflection ``g`` by at most
    ``|g| reach_rad`` and its excitation error by at most
    ``|g| reach_rad / (1 - lambda |g|)**2``: ``|ds/dg_z|`` is at most
    ``1 / (1 - lambda g_z)**2`` and ``g_z <= |g|`` (the code caps
    ``lambda |g|`` at 0.5; TEM reflections have ``lambda |g| < 0.1``). A
    reflection is kept when, for some rotation of ``r`` (the block's current
    orientations, ``(B, 3, 3)``), its smallest excitation error over the quadrature is within that distance of
    the gate's tail ``s_cut + _GATE_TAIL * gate_width``; every dropped one
    has a gate below 2e-9 anywhere within ``reach_rad`` of ``r``. The
    ``(D, B, M)`` excitation errors are evaluated in pattern chunks within
    ``max_working_bytes`` (about six such values live at once).
    """
    m = int(model.phase.g.shape[0])
    d = 1 if model.beam_dirs is None else int(model.beam_dirs.shape[0])
    rows = max(1, max_working_bytes // max(6 * d * m * r.element_size(), 1))
    keep = torch.zeros(m, dtype=torch.bool, device=r.device)
    with torch.no_grad():
        g = model.phase.g.to(device=r.device, dtype=r.dtype).norm(dim=-1)
        reach = (
            model.excitation_cutoff_q
            + _GATE_TAIL * gate_width
            + g * reach_rad / (1.0 - (model.wavelength * g).clamp(max=0.5)) ** 2
        )
        for b0 in range(0, r.shape[0], rows):
            s = model._s(model.beam_frame(r[b0 : b0 + rows])).abs()
            s_min = s if model.beam_dirs is None else s.amin(dim=0)  # (B,M)
            keep |= (s_min < reach).any(dim=0)
    keep = keep.to(model.phase.g.device)
    ph = model.phase
    sub = PhaseTable(
        ph.name,
        ph.hkl[keep],
        ph.g[keep],
        ph.U[keep],
        ph.cell,
        ph.q_max,
        ph.sf,
        ph.laue_group,
    )
    q_min = model.direct_beam_radius(r.device)
    return replace(model, phase=sub, q_min=float(q_min))


def _adam_step_bound(steps: int, b1: float = 0.9, b2: float = 0.999) -> float:
    """Largest Adam step per coordinate within ``steps`` steps, in units of lr.

    By Cauchy-Schwarz on the moment sums, the bias-corrected step at step
    ``t`` is at most ``(1 - b1) / (1 - b1^t) * sqrt((1 - b2^t) / (1 - b2))
    * sqrt(sum_{k<t} (b1^2 / b2)^k)``, attained for ``|g_(t-k)|``
    proportional to ``(b1 / b2)^k``. It grows with ``t`` (3.1 at t = 200,
    toward 7.3), so the bound over a run is its value at ``t = steps``.
    """
    t = max(int(steps), 1)
    q = b1 * b1 / b2
    tail = math.sqrt((1.0 - q**t) / (1.0 - q))
    return (1.0 - b1) / (1.0 - b1**t) * math.sqrt((1.0 - b2**t) / (1.0 - b2)) * tail


def _active_reach(lr: float, every: int, steps: int) -> float:
    """Largest rotation (rad) Adam can make in ``every`` of ``steps`` steps.

    Each coordinate of the rotation vector moves by at most
    :func:`_adam_step_bound` times ``lr`` per step (the cosine schedule only
    lowers the step size), the vector by ``sqrt(3)`` times that. A run of
    fewer than ``every`` steps never rebuilds, so it needs the reach of its
    ``steps`` only.
    """
    return math.sqrt(3.0) * _adam_step_bound(steps) * lr * min(every, max(steps, 0))


def _direction_order(rotations: Tensor, cell_deg: float = 2.0) -> Tensor:
    """Patterns ordered by their beam direction in the crystal frame.

    The excitation errors, and so the active set, depend on the beam
    direction ``R^T e_z`` (the third row of ``R``) only, not on the rotation
    about it; sorting by it on a ``cell_deg`` grid makes consecutive blocks
    share their active reflections.
    """
    v = rotations[:, 2, :]
    theta = torch.rad2deg(torch.arccos(v[:, 2].clamp(-1.0, 1.0)))
    phi = torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])) + 180.0
    key = torch.floor(theta / cell_deg) * 1000.0 + torch.floor(phi / cell_deg)
    return torch.argsort(key, stable=True)


def _active_blocks(
    order: Tensor,
    rows: int,
    rotations: Tensor,
    qdet: Tensor,
    model: TemplateModel,
    *,
    reach_rad: float,
    gate_width: float,
    max_working_bytes: int,
    bytes_per_pattern: Callable[[Tensor, TemplateModel], int],
) -> list[Tensor]:
    """Blocks of ``order`` (``rows`` each), halved until their active set fits.

    ``bytes_per_pattern(qdet, model)`` is the refinement's working-set
    estimate of one pattern against ``model``. An empty ``order`` gives one
    empty block, so a caller's concatenation always has a part.
    """
    if order.numel() == 0:
        return [order]
    pending = [order[i : i + rows] for i in range(0, order.numel(), rows)]
    blocks = []
    while pending:
        idx = pending.pop(0)
        sub = _active_model(
            model,
            rotations[idx],
            reach_rad=reach_rad,
            gate_width=gate_width,
            max_working_bytes=max_working_bytes,
        )
        need = idx.numel() * bytes_per_pattern(qdet, sub)
        if need > max_working_bytes and idx.numel() > 1:
            half = idx.numel() // 2
            pending[0:0] = [idx[:half], idx[half:]]
        else:
            blocks.append(idx)
    return blocks


def _direction_blocks(
    q_seed: Tensor,
    qdet: Tensor,
    model: TemplateModel,
    *,
    rows: int | None,
    reach_rad: float,
    gate_width: float,
    max_working_bytes: int,
    bytes_per_pattern: Callable[[Tensor, TemplateModel], int],
) -> tuple[Tensor, list[Tensor]]:
    """Beam-direction order of the seeds and its blocks that fit the budget."""
    r_seed = quaternion.to_matrix(q_seed)
    order = _direction_order(r_seed)
    blocks = _active_blocks(
        order,
        _DEFAULT_ROWS if rows is None else rows,
        r_seed,
        qdet,
        model,
        reach_rad=reach_rad,
        gate_width=gate_width,
        max_working_bytes=max_working_bytes,
        bytes_per_pattern=bytes_per_pattern,
    )
    return order, blocks


def _unpermute(order: Tensor, *values: Tensor) -> tuple[Tensor, ...]:
    """``values`` (rows in ``order``) back to the table's pattern order."""
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return tuple(v[inverse] for v in values)

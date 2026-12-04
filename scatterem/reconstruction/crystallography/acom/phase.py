"""Non-negative phase decomposition of matched peak patterns."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import quaternion

from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    balanced_blocks,
    rows_for_budget,
    validate_working_bytes,
)
from .match import _attenuate_matched_peaks, _match_one_plan
from .plan import OrientationPlan
from .refine import refine_orientations
from .template import scored_by_any

logger = logging.getLogger(__name__)


@dataclass
class PhaseDecomposition:
    """Per-pattern non-negative phase weights.

    Parameters
    ----------
    weights : torch.Tensor
        Non-negative least-squares weight of each phase's template in each
        pattern, shape ``(N, n_phases)``; template units (a pattern generated
        by phase ``j`` alone gives ``weights[:, j] ~ 1`` and zeros elsewhere).
    explained : torch.Tensor
        Intensity each phase's template explains, ``weights * sum(column)``,
        shape ``(N, n_phases)`` -- the quantity phase fractions are made of.
    residual : torch.Tensor
        Relative residual ``|y - A w| / |y|`` of the fit, shape ``(N,)``;
        1 for an empty pattern.
    quats : torch.Tensor
        Best orientation of every phase in every pattern, ``(w, x, y, z)``
        crystal to lab, shape ``(N, n_phases, 4)``.
    corr : torch.Tensor
        Harmonic correlation score of each phase's match, ``(N, n_phases)``.
    scan_shape : tuple of int
        Raster scan shape ``(ny, nx)`` with ``N = ny * nx``.
    """

    weights: Tensor
    explained: Tensor
    residual: Tensor
    quats: Tensor
    corr: Tensor
    scan_shape: tuple[int, int]

    def fractions(self) -> Tensor:
        """Return each phase's share of the explained intensity per pattern.

        Returns
        -------
        torch.Tensor
            Phase fractions of shape ``(N, n_phases)`` summing to one; zeros
            where no phase received weight.
        """
        total = self.explained.sum(dim=1, keepdim=True)
        return torch.where(total > 0, self.explained / total.clamp_min(1e-30), 0.0)

    def weight_map(self) -> Tensor:
        """Return the weights on the scan grid.

        Returns
        -------
        torch.Tensor
            Weights of shape ``(ny, nx, n_phases)``.
        """
        ny, nx = self.scan_shape
        return self.weights.reshape(ny, nx, -1)

    def phase_map(self, *, min_fraction: float = 0.5) -> Tensor:
        """Return the dominant phase index on the scan grid.

        Parameters
        ----------
        min_fraction : float, optional
            Positions whose leading phase fraction is below this get ``-1``
            (mixed or empty). Default 0.5.

        Returns
        -------
        torch.Tensor
            Phase index of shape ``(ny, nx)``, int64, ``-1`` where undecided.
        """
        ny, nx = self.scan_shape
        frac = self.fractions()
        best = frac.argmax(dim=1)
        ok = frac.gather(1, best[:, None]).squeeze(1) >= min_fraction
        return torch.where(ok, best, torch.full_like(best, -1)).reshape(ny, nx)


def _template_columns(
    qdet: Tensor,
    valid: Tensor,
    quats: Tensor,
    plan: OrientationPlan,
    *,
    delta: float,
) -> Tensor:
    """Predicted intensity of one phase at every measured peak, (N, P).

    The plan's template model predicts the raw intensities; a Gaussian
    kernel of width ``delta`` carries them onto the measured peaks.
    """
    r = quaternion.to_matrix(quats).to(qdet.device)
    qt, it, _ = plan.model.predict(r)  # (N, M, 2), (N, M)
    d2 = (qdet[:, :, None, :] - qt[:, None, :, :]).square().sum(-1)  # (N, P, M)
    kern = torch.exp(-d2 / (2.0 * delta**2))
    return (kern * it[:, None, :]).sum(dim=2) * valid


def _nnls_exhaustive(a: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Batched NNLS for a few columns: best feasible active set by enumeration.

    a: (N, P, J), y: (N, P). Returns (weights (N, J) >= 0, residual (N,)),
    the residual being |y - a w|^2. Exact for J <= ~8.
    """
    n, _, j = a.shape
    dev = a.device
    gram = torch.einsum("npi,npj->nij", a, a)  # (N, J, J)
    # ridge: relative to the mean diagonal, with a floor so an all-zero column
    # (a template that hits none of the peaks) leaves the system solvable --
    # its weight then comes out 0 and the subset is simply infeasible
    diag_mean = gram.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    # The ridge has to exceed the dtype's own resolution, or it does not
    # restore rank at all: 1e-7 is float32 epsilon, so two components that
    # predict the same peaks -- which real seeds do produce -- left the system
    # singular. Found by running the mixture refiner over the AuAgPd scan,
    # where it raised on batch element 824 of 8,866.
    ridge = max(1e-7, 32.0 * torch.finfo(a.dtype).eps)
    gram = gram + (ridge * diag_mean + 1e-20) * torch.eye(j, dtype=a.dtype, device=dev)
    rhs = torch.einsum("npj,np->nj", a, y)  # (N, J)
    y2 = y.square().sum(dim=1)
    best_w = torch.zeros(n, j, dtype=a.dtype, device=dev)
    best_res = y2.clone()  # the empty set: w = 0
    for size in range(1, j + 1):
        for subset in itertools.combinations(range(j), size):
            idx = torch.tensor(subset, device=dev)
            g_s = gram[:, idx][:, :, idx]
            b_s = rhs[:, idx]
            # solve_ex reports a singular system instead of raising, so one
            # bad pattern in a batch of thousands cannot abort the whole scan;
            # such a subset is simply not feasible for that pattern.
            w_s, info = torch.linalg.solve_ex(g_s, b_s[..., None])
            w_s = torch.nan_to_num(w_s.squeeze(-1))  # (N, |S|)
            feasible = (info == 0) & (w_s > 0).all(dim=1)
            res = (
                y2
                - 2.0 * (w_s * b_s).sum(1)
                + torch.einsum("ni,nij,nj->n", w_s, g_s, w_s)
            )
            better = feasible & (res < best_res)
            if bool(better.any()):
                w_full = torch.zeros(n, j, dtype=a.dtype, device=dev)
                w_full[:, idx] = w_s
                best_w = torch.where(better[:, None], w_full, best_w)
                best_res = torch.where(better, res, best_res)
    return best_w, best_res.clamp_min(0.0)


def _phase_orientations(
    table: BraggPeakTable,
    plans: list[OrientationPlan],
    prior: tuple[list[Tensor], Tensor] | None,
    *,
    delta: float,
    refine_steps: int,
    refine_lr: float,
    refine_delta: float,
    min_zone_sep_deg: float,
    max_working_bytes: int,
) -> tuple[list[Tensor], list[Tensor]]:
    """Best (refined) orientation and score of every phase in every pattern.

    ``prior`` is the previous round's ``(orientations, explained fractions)``.
    With it, phase ``j`` is matched on the table with the peaks of every
    phase that explained MORE of that pattern attenuated -- hierarchically,
    so the dominant phase is matched on the untouched pattern and a minority
    phase is not matched onto the majority's peaks. Nothing else is removed:
    for near-degenerate pairs (fcc Au / bcc Fe) the wrong phase's template
    sits on the right phase's peaks, and taking those out would destroy the
    right match. The deletion window is tight (``delta`` to ``2 delta``,
    significant reflections only): refined positions are good to ~0.01 1/A.
    """
    quats, corr = [], []
    for j, plan in enumerate(plans):
        work = table
        if prior is not None:
            prev_q, frac = prior
            for k, other in enumerate(plans):
                dominates = frac[:, k] > frac[:, j]
                if k != j and bool(dominates.any()):
                    work = _attenuate_matched_peaks(
                        work,
                        prev_q[k],
                        other,
                        tol_delete=delta,
                        ramp=2.0 * delta,
                        min_rel_intensity=1e-2,
                        mask=dominates,
                    )
        q, c, _, _ = _match_one_plan(
            work,
            plan,
            min_zone_sep_deg=min_zone_sep_deg,
            max_working_bytes=max_working_bytes,
        )
        if refine_steps > 0:
            q, _ = refine_orientations(
                work,
                q,
                plan,
                steps=refine_steps,
                lr=refine_lr,
                delta=refine_delta,
                max_working_bytes=max_working_bytes,
            )
        quats.append(q)
        corr.append(c)
    return quats, corr


def _fit_round(
    qdet: Tensor,
    valid: Tensor,
    y: Tensor,
    quats: list[Tensor],
    plans: list[OrientationPlan],
    *,
    delta: float,
    max_working_bytes: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Columns for the given orientations, NNLS fit: (weights, explained, res).

    Patterns are independent, so the dense ``(N, P, M)`` column stage runs
    over pattern blocks that fit ``max_working_bytes`` (about five values per
    peak-reflection pair of the largest phase).
    """
    reflections = max(int(plan.phase.g.shape[0]) for plan in plans)
    per_pattern = (
        qdet.element_size() * qdet.shape[1] * (5 * reflections + 2 * len(plans))
    )
    n = qdet.shape[0]
    rows = rows_for_budget(n, per_pattern, max_working_bytes) or n
    parts = []
    for block in balanced_blocks(n, rows):
        columns = [
            _template_columns(qdet[block], valid[block], q[block], plan, delta=delta)
            for q, plan in zip(quats, plans, strict=True)
        ]
        a = torch.stack(columns, dim=-1)  # (B, P, J)
        w, res = _nnls_exhaustive(a, y[block])
        parts.append((w, w * a.sum(dim=1), res))
    if len(parts) == 1:
        return parts[0]
    w, explained, res = (torch.cat(part) for part in zip(*parts, strict=True))
    return w, explained, res


def decompose_phases(
    table: BraggPeakTable,
    plans: list[OrientationPlan],
    *,
    delta: float = 0.02,
    refine_steps: int = 40,
    refine_lr: float = 2e-3,
    refine_delta: float = 0.03,
    rounds: int = 2,
    min_zone_sep_deg: float = 5.0,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> PhaseDecomposition:
    """Fit non-negative phase weights to every pattern's peak intensities.

    Each plan is matched (and by default refined) to get every phase's best
    orientation per pattern; the template of that orientation
    (``plan.model.predict``: ``|U|^2`` times the plan's excitation envelope),
    evaluated at the measured peak positions through a Gaussian position
    kernel, is one column of a per-pattern design matrix, and the measured
    intensities are fitted by non-negative least squares (py4DSTEM's
    ``crystal_phase`` idea, batched over the scan and exact by active-set
    enumeration). From the second round on, each phase is matched with the
    other phases' peaks attenuated, so a minority phase in a mixed pattern is
    found rather than matched onto the majority's peaks. Phases whose
    reflections nearly coincide (fcc Au and bcc Fe, ``a_Au ~ sqrt(2) a_Fe``)
    are told apart by intensity, so the columns must sit on the peaks: keep
    ``refine_steps > 0`` unless the orientations were refined already.

    Parameters
    ----------
    table : BraggPeakTable
        Peak lists of one scan, detector coordinates ``(qy, qx)`` in
        1/Angstrom in the beam frame.
    plans : list of OrientationPlan
        One template bank per candidate phase.
    delta : float, optional
        Gaussian kernel width in 1/Angstrom assigning template reflections to
        measured peaks. Default 0.02.
    refine_steps : int, optional
        Adam steps of :func:`refine_orientations` applied to each phase's
        coarse match before building its column; 0 skips refinement.
        Default 40.
    refine_lr : float, optional
        Initial Adam step of that refinement on the rotation vector about
        the seed, in radians; it decays to zero on a cosine over
        ``refine_steps`` (about 2.3 degrees of total travel at the
        defaults). Default 2e-3.
    refine_delta : float, optional
        Kernel width of that refinement in 1/Angstrom, narrower than a
        plan's matching width because the columns need the template on the
        peaks. Default 0.03.
    rounds : int, optional
        Matching rounds; from the second on, each phase is matched with the
        peaks of the phases that explained more of the pattern attenuated.
        1 reproduces independent per-phase matching. Default 2.
    min_zone_sep_deg : float, optional
        Passed to the per-phase matcher's reliability ratio test. Default 5.0.
    max_working_bytes : int, optional
        Working-set budget in bytes of the matching, the refinement and the
        dense ``(N, P, M)`` column stage, each chunked over patterns to fit.
        Default 2e9.

    Returns
    -------
    PhaseDecomposition
        Weights, relative residual and every phase's orientation per pattern.
    """
    max_working_bytes = validate_working_bytes(max_working_bytes)
    qdet, inten, valid = table.to_padded()
    # the direct beam is not fitted
    valid = valid & scored_by_any(qdet, [plan.model for plan in plans])
    y = inten * valid
    prior: tuple[list[Tensor], Tensor] | None = None
    quats: list[Tensor] = []
    corr: list[Tensor] = []
    w = explained = res = torch.zeros(0)
    for _ in range(max(int(rounds), 1)):
        quats, corr = _phase_orientations(
            table,
            plans,
            prior,
            delta=delta,
            refine_steps=refine_steps,
            refine_lr=refine_lr,
            refine_delta=refine_delta,
            min_zone_sep_deg=min_zone_sep_deg,
            max_working_bytes=max_working_bytes,
        )
        w, explained, res = _fit_round(
            qdet,
            valid,
            y,
            quats,
            plans,
            delta=delta,
            max_working_bytes=max_working_bytes,
        )
        total = explained.sum(dim=1, keepdim=True).clamp_min(1e-30)
        prior = (quats, explained / total)
    norm = y.norm(dim=1)
    rel = torch.where(
        norm > 0, res.sqrt() / norm.clamp_min(1e-30), torch.ones_like(norm)
    )
    logger.info("decomposed %d patterns into %d phases", len(table), len(plans))
    return PhaseDecomposition(
        weights=w,
        explained=explained,
        residual=rel,
        quats=torch.stack(quats, dim=1),
        corr=torch.stack(corr, dim=1),
        scan_shape=(int(table.scan_shape[0]), int(table.scan_shape[1])),
    )

"""Choose the correlation kernel width ``delta`` from the measurement.

``delta`` sets how far a measured peak may sit from a template reflection and
still correlate with it. It cannot be derived from the crystal alone. On the
two benchmark datasets the value that works is 2.7x the measured radial
scatter for the AuAgPd nanowire and roughly 15x it for the WS2 polycrystal,
and ``0.5 * smallest shell gap`` -- the rule those datasets falsified --
lands below the measurement noise on both, because with tens of shells
enumerated to ``q_max`` the smallest gap is a near-degenerate pair.

What does transfer is scoring candidates against the data:
:func:`explained_peak_fraction` asks how much of the MEASUREMENT a solution
accounts for, and :func:`select_delta` picks the candidate that accounts for
most. On both datasets that has a clear interior optimum at the empirically
known-good value and rejects the falsified rule, which picks the worst
candidate measured in each case.

The score deliberately uses a fixed excitation cut and a fixed tolerance:
``delta`` enters only the plan and the matching, so the criterion never
scores itself.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import quaternion
from scatterem.simulation.kinematic.phases import PhaseTable

from ._peak_distances import nearest_both, padded_peaks
from ._validation import positive_number as _validate_positive
from .match import match_orientations
from .plan import DenseShellWarning, build_orientation_plan
from .template import TemplateModel

DEFAULT_CANDIDATES: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
DEFAULT_SIGMAS: tuple[float, ...] = (0.02, 0.04, 0.08, 0.12)
DEFAULT_OMEGAS: tuple[float, ...] = (0.25, 0.50, 0.75)


def _warn_if_tol_uninformative(table: BraggPeakTable, phase: PhaseTable, tol: float):
    """Warn when a derived ``tol`` exceeds the phase's typical radius gap.

    ``tol = 3 * radial_scatter`` assumes each measured peak sits near ONE
    theoretical shell. When the median gap between neighbouring distinct
    radii (within the measured ``q`` range) is smaller than ``tol``, every
    peak is near several shells, the scatter is meaninglessly small and so is
    the score it gates.
    """
    radii = table.qdet.double().norm(dim=1)
    if radii.numel() == 0:
        return
    shells = torch.unique(torch.round(phase.g.double().norm(dim=1) * 1e4) / 1e4)
    shells = shells[(shells > 1e-6) & (shells <= radii.max().to(shells.device))]
    if shells.numel() < 2:
        return
    gap = float((shells[1:] - shells[:-1]).median())
    if gap < tol:
        warnings.warn(
            f"the derived tol={tol:.4f} 1/A exceeds the median gap {gap:.4f} "
            "1/A between neighbouring |g| of this phase, so it is not "
            "informative (dense |g|: large or low-symmetry cell). Pass tol "
            'explicitly, and consider shells="grid" for the plan.',
            DenseShellWarning,
            stacklevel=3,
        )


def _nearest_shell(radii: Tensor, shells: Tensor) -> tuple[Tensor, Tensor]:
    """Distance to the nearest shell and its index, for sorted unique shells.

    A binary search keeps the memory linear in the peak count. A peak at the
    same distance from two shells takes the lower shell.
    """
    hi = torch.searchsorted(shells, radii).clamp(max=shells.numel() - 1)
    lo = (hi - 1).clamp(min=0)
    d_lo, d_hi = (radii - shells[lo]).abs(), (radii - shells[hi]).abs()
    take_hi = d_hi < d_lo
    return torch.where(take_hi, d_hi, d_lo), torch.where(take_hi, hi, lo)


def radial_scatter(
    table: BraggPeakTable, phase: PhaseTable, *, window: float = 0.03
) -> float:
    """Spread of measured peak radii about their nearest theoretical shell.

    A normalised median absolute deviation, so the tail of peaks belonging to
    another phase (or to no shell at all) cannot drag it the way a standard
    deviation can. This is the quantity that bounds ``delta`` from BELOW: a
    kernel narrower than the measurement noise rejects genuine peaks.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peak lists.
    phase : PhaseTable
        Reflection table whose shell radii the peaks are compared against.
    window : float, optional
        Peaks further than this from every shell are ignored as unassigned,
        in 1/Angstrom. Default 0.03.

    Returns
    -------
    float
        Robust scatter in 1/Angstrom, or ``nan`` when no peak falls inside
        ``window`` of a shell.
    """
    window = _validate_positive("window", window)
    radii = table.qdet.double().norm(dim=1)
    if radii.numel() == 0:
        return float("nan")
    shells = torch.unique(torch.round(phase.g.double().norm(dim=1) * 1e4) / 1e4)
    shells = shells[shells > 1e-6].to(radii.device)
    if shells.numel() == 0:
        return float("nan")
    residual, index = _nearest_shell(radii, shells)
    near = residual < window
    if not bool(near.any()):
        return float("nan")
    signed = radii[near] - shells[index[near]]
    return float(1.4826 * (signed - signed.median()).abs().median())


def _predicted_spots(
    quats: Tensor, phase: PhaseTable, wavelength: float, s_cut: float
) -> tuple[Tensor, Tensor]:
    """Detector ``(qy, qx)`` of the reflections ``quats`` excites, and a mask.

    The quaternions follow the table's device while the phase table may sit
    on the CPU -- a combination ``build_orientation_plan`` and
    ``match_orientations`` both accept -- so the reflections are moved to
    meet them rather than assumed to be co-located.

    The mask is the shared :class:`TemplateModel`'s ``excited`` rule, axial,
    in float64, at the FIXED ``s_cut`` -- never the plan's own cutoff, which
    moves with the parameters under test (see the module docstring). The
    envelope parameters do not enter a mask, so they are placeholders.
    """
    rot = quaternion.to_matrix(quats.double())
    g_beam = torch.einsum("bij,mj->bmi", rot, phase.g.double().to(rot.device))
    model = TemplateModel(
        phase=phase,
        wavelength=wavelength,
        sigma_s=s_cut,
        excitation_cutoff_q=s_cut,
        omega=1.0,
    )
    keep = model.excited(g_beam)
    qdet = torch.stack([g_beam[..., 1], g_beam[..., 0]], dim=-1)
    return qdet, keep


def explained_peak_fraction(
    table: BraggPeakTable,
    phase: PhaseTable,
    wavelength: float,
    *,
    delta: float,
    tol: float,
    point_group: str | None = None,
    zone_step_deg: float = 2.0,
    n_gamma: int = 360,
    num_matches: int = 4,
    s_cut: float = 0.05,
    sigma_s: float = 0.02,
    omega: float = 0.25,
    shells: str = "cluster",
    shell_tol: float = 0.01,
) -> float:
    """Fraction of measured peaks explained by the solution at this ``delta``.

    A measured peak counts as explained when any of the ``num_matches``
    orientations predicts an excited reflection within ``tol`` of it. This is
    the reverse of recall -- recall asks how much of the PREDICTION the data
    supports, and is a monotone function of ``s_cut`` rather than a property
    of the solution.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peak lists, detector ``(qy, qx)`` in 1/Angstrom.
    phase : PhaseTable
        Reflection table to index against.
    wavelength : float
        Electron wavelength in Angstrom.
    delta : float
        Correlation kernel width under test, in 1/Angstrom.
    tol : float
        How close a predicted spot must be to count, in 1/Angstrom. Set it
        from the data's own radial scatter (see :func:`radial_scatter`) and
        hold it fixed across candidates.
    point_group : str or None, optional
        Laue group for the zone sampling. ``None`` (default) uses
        ``phase.laue_group``; an explicit symbol wins.
    zone_step_deg : float, optional
        Zone-axis grid spacing in degrees. Default 2.0.
    n_gamma : int, optional
        In-plane angle samples. Default 360.
    num_matches : int, optional
        Orientations kept per pattern. Several grains overlap in projection,
        so a single match understates coverage. Default 4.
    s_cut : float, optional
        Excitation-error cut deciding which reflections a solution predicts,
        in 1/Angstrom. Held fixed across candidates. Default 0.05.
    sigma_s : float, optional
        Excitation-error envelope width of the plan, in 1/Angstrom. Default
        0.02, the library default -- but see :func:`select_plan_parameters`:
        it is an acquisition parameter, worth far more than its status as a
        constant suggests.
    omega : float, optional
        Intensity power law of the plan. Default 0.25, with the same caveat.
    shells : {"cluster", "grid"}, optional
        Radial shell construction of the plan, see
        :func:`~scatterem.reconstruction.crystallography.acom.plan.build_orientation_plan`.
        Use ``"grid"`` for dense ``|g|`` (large or low-symmetry cells).
        Default ``"cluster"``.
    shell_tol : float, optional
        Cluster tolerance or grid spacing of the shells, in 1/Angstrom.
        Default 0.01.

    Returns
    -------
    float
        The explained fraction in ``[0, 1]``; 0.0 for a table with no peaks.
    """
    delta = _validate_positive("delta", delta)
    tol = _validate_positive("tol", tol)
    s_cut = _validate_positive("s_cut", s_cut)
    sigma_s = _validate_positive("sigma_s", sigma_s)
    omega = _validate_positive("omega", omega)
    if table.qdet.numel() == 0:
        return 0.0

    plan = build_orientation_plan(
        phase,
        wavelength,
        point_group=point_group,
        zone_step_deg=zone_step_deg,
        n_gamma=n_gamma,
        delta=delta,
        sigma_s=sigma_s,
        omega=omega,
        shells=shells,
        shell_tol=shell_tol,
    )
    result = match_orientations(table, [plan], num_matches=num_matches)
    predictions = [
        _predicted_spots(result.quats[:, k].float(), phase, wavelength, s_cut)
        for k in range(num_matches)
    ]

    # All patterns at once: padded (pattern, peak, spot) distance blocks.
    measured, measured_valid = padded_peaks(table, torch.float64)
    nearest = torch.full(
        measured_valid.shape, torch.inf, dtype=torch.float64, device=measured.device
    )
    for qdet, keep in predictions:
        near, _ = nearest_both(measured, measured_valid, qdet, keep)
        nearest = torch.minimum(nearest, near)
    covered = int((nearest < tol)[measured_valid].sum())
    return covered / max(table.n_peaks, 1)


def select_delta(
    table: BraggPeakTable,
    phase: PhaseTable,
    wavelength: float,
    *,
    candidates: Sequence[float] = DEFAULT_CANDIDATES,
    tol: float | None = None,
    point_group: str | None = None,
    zone_step_deg: float = 2.0,
    n_gamma: int = 360,
    num_matches: int = 4,
    s_cut: float = 0.05,
    shells: str = "cluster",
    shell_tol: float = 0.01,
) -> tuple[float, dict[float, float]]:
    """Pick the ``delta`` that explains the most measured peaks.

    No reference library and no ground truth: the candidates are scored
    against the measurement itself. Cost is one plan build and one match per
    candidate, so keep the list short and the zone grid coarse when sweeping.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peak lists.
    phase : PhaseTable
        Reflection table to index against.
    wavelength : float
        Electron wavelength in Angstrom.
    candidates : sequence of float, optional
        Kernel widths to try, in 1/Angstrom. Default
        :data:`DEFAULT_CANDIDATES`.
    tol : float or None, optional
        Fixed scoring tolerance in 1/Angstrom. ``None`` derives it as three
        times :func:`radial_scatter`, which keeps dense-shell phases from
        scoring hits on neighbouring rings. A :class:`DenseShellWarning` is
        emitted when that derived value exceeds the median gap between
        neighbouring ``|g|`` of the phase (then every peak is near several
        shells and the scatter is uninformative); pass ``tol`` explicitly.
        Default None.
    point_group, zone_step_deg, n_gamma, num_matches, s_cut
        Passed through to :func:`explained_peak_fraction` unchanged, and held
        fixed across candidates.
    shells : {"cluster", "grid"}, optional
        Radial shell construction of every plan built; use ``"grid"`` for
        dense ``|g|``. Default ``"cluster"``.
    shell_tol : float, optional
        Cluster tolerance or grid spacing in 1/Angstrom. Default 0.01.

    Returns
    -------
    best : float
        The highest-scoring candidate.
    scores : dict of float to float
        The explained fraction of every candidate, for inspecting how sharp the
        optimum is -- a flat sweep means ``delta`` is not the limiting factor.
    """
    candidates = tuple(candidates)
    if not candidates:
        raise ValueError("candidates must not be empty")
    candidates = tuple(_validate_positive("candidate delta", d) for d in candidates)
    if tol is None:
        scatter = radial_scatter(table, phase)
        if scatter != scatter or scatter <= 0.0:
            raise ValueError(
                "tol could not be derived: no measured peak lies near a shell of "
                "this phase. Pass tol explicitly."
            )
        tol = 3.0 * scatter
        _warn_if_tol_uninformative(table, phase, tol)
    tol = _validate_positive("tol", tol)

    scores = {
        d: explained_peak_fraction(
            table,
            phase,
            wavelength,
            delta=d,
            tol=tol,
            point_group=point_group,
            zone_step_deg=zone_step_deg,
            n_gamma=n_gamma,
            num_matches=num_matches,
            s_cut=s_cut,
            shells=shells,
            shell_tol=shell_tol,
        )
        for d in candidates
    }
    return max(scores, key=lambda d: scores[d]), scores


@dataclass(frozen=True)
class PlanParameters:
    """The three acquisition parameters of a plan, and what they explained.

    Parameters
    ----------
    delta : float
        Correlation kernel width, 1/Angstrom.
    sigma_s : float
        Excitation-error envelope width, 1/Angstrom. Stands in for relrod
        length, so a thin crystal wants a wide one.
    omega : float
        Intensity power law on the template and measured weights.
    explained : float
        Fraction of measured peaks the resulting solution explains.
    """

    delta: float
    sigma_s: float
    omega: float
    explained: float


def select_plan_parameters(
    table: BraggPeakTable,
    phase: PhaseTable,
    wavelength: float,
    *,
    deltas: Sequence[float] = DEFAULT_CANDIDATES,
    sigmas: Sequence[float] = DEFAULT_SIGMAS,
    omegas: Sequence[float] = DEFAULT_OMEGAS,
    tol: float | None = None,
    point_group: str | None = None,
    zone_step_deg: float = 2.0,
    n_gamma: int = 360,
    num_matches: int = 4,
    s_cut: float = 0.05,
    shells: str = "cluster",
    shell_tol: float = 0.01,
) -> tuple[PlanParameters, dict[tuple[float, float, float], float]]:
    """Choose ``delta``, ``sigma_s`` and ``omega`` together from the data.

    :func:`select_delta` treats the other two as constants. They are not. On
    the AuAgPd nanowire, moving ``sigma_s`` from 0.02 to 0.12 and ``omega``
    from 0.25 to 0.75 took explained peaks from 50.0% to 57.9% -- enough to
    overtake py4DSTEM on the very patterns it had been winning. The same
    change cost WS2 3.8 points, so these are properties of an acquisition,
    not library constants.

    They also interact: at the wide ``sigma_s`` the ``delta`` that was best
    before collapses from 58.0% to 36.5%. That is why this searches the
    product rather than one axis at a time.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peak lists.
    phase : PhaseTable
        Reflection table to index against.
    wavelength : float
        Electron wavelength in Angstrom.
    deltas, sigmas, omegas : sequence of float, optional
        Values to try on each axis. The cost is one plan build and one match
        per combination, so keep the grids short and the zone step coarse.
    tol : float or None, optional
        Fixed scoring tolerance; ``None`` derives it from
        :func:`radial_scatter` as in :func:`select_delta`, including the
        :class:`DenseShellWarning` when the derived value is uninformative.
    point_group, zone_step_deg, n_gamma, num_matches, s_cut
        Passed through to :func:`explained_peak_fraction` and held fixed.
    shells : {"cluster", "grid"}, optional
        Radial shell construction of every plan the search builds. On dense
        ``|g|`` (large or low-symmetry cells) ``"cluster"`` chains shells
        and the search runs on collapsed plans; use ``"grid"``. Default
        ``"cluster"``.
    shell_tol : float, optional
        Cluster tolerance or grid spacing in 1/Angstrom. Default 0.01.

    Returns
    -------
    best : PlanParameters
        The highest-scoring combination.
    scores : dict
        ``(delta, sigma_s, omega)`` to explained fraction, for every point --
        a flat grid means none of the three is the limiting factor.
    """
    grids = {"deltas": tuple(deltas), "sigmas": tuple(sigmas), "omegas": tuple(omegas)}
    for name, values in grids.items():
        if not values:
            raise ValueError(f"{name} must not be empty")
        for value in values:
            _validate_positive(f"{name} entry", value)
    if tol is None:
        scatter = radial_scatter(table, phase)
        if scatter != scatter or scatter <= 0.0:
            raise ValueError(
                "tol could not be derived: no measured peak lies near a shell of "
                "this phase. Pass tol explicitly."
            )
        tol = 3.0 * scatter
        _warn_if_tol_uninformative(table, phase, tol)
    tol = _validate_positive("tol", tol)

    scores: dict[tuple[float, float, float], float] = {}
    for delta in grids["deltas"]:
        for sigma_s in grids["sigmas"]:
            for omega in grids["omegas"]:
                scores[(delta, sigma_s, omega)] = explained_peak_fraction(
                    table,
                    phase,
                    wavelength,
                    delta=delta,
                    tol=tol,
                    point_group=point_group,
                    zone_step_deg=zone_step_deg,
                    n_gamma=n_gamma,
                    num_matches=num_matches,
                    s_cut=s_cut,
                    sigma_s=sigma_s,
                    omega=omega,
                    shells=shells,
                    shell_tol=shell_tol,
                )
    key = max(scores, key=lambda k: scores[k])
    return PlanParameters(*key, explained=scores[key]), scores

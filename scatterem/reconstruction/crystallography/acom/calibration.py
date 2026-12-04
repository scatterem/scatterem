"""Hold a measured peak list against the phase it will be indexed with.

A peak list whose reciprocal pixel size is wrong indexes badly in a way that
looks like a matching problem. On the AuAgPd nanowire the py4DSTEM tutorial's
elliptical-distortion fit diverged on a beamstopped ring, dragged the
structure-factor pixel-size refinement 8.9% off, and silently corrupted the
input to both matchers; the error was only caught by checking the {111} ring
against its theoretical radius.

That check needs nothing dataset-specific. :func:`check_shell_calibration`
generalises it to any phase: take the shell carrying the most scattering
power, read the median measured radius in a window around it, and compare.
A miscalibrated list either shifts that median or empties the window, and
both are reported as failures. The honest place to call this is immediately
after peak extraction, refusing to go on when it fails.

One ring alone does not identify itself. At a wrong scale a neighbouring
shell can move into the window: for Au at a scale of ``sqrt(3)/2`` the
{200} ring sits exactly at the {111} radius. The check therefore also tests
every such alias from both sides. Under the alias scale, a strong shell can
put a ring where the reference scale puts none, and under the reference
scale a strong shell can put a ring where the alias puts none. A present
reference-only ring with no alias-only ring excludes the alias. An
alias-only ring with no reference-only ring confirms it. When both rings are
present (for example a second phase), or neither side has a strong shell to
test with, the check is inconclusive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.simulation.kinematic.phases import PhaseTable

__all__ = ["CalibrationCheck", "check_shell_calibration"]


@dataclass(frozen=True)
class CalibrationCheck:
    """Where a measured ring sits against the shell it should be.

    Parameters
    ----------
    shell_q : float
        Theoretical radius of the shell used, in 1/Angstrom.
    measured_q : float
        Median measured radius in the window, in 1/Angstrom, or ``nan`` when
        the window held too few peaks to read.
    relative_error : float
        ``(measured_q - shell_q) / shell_q``; positive means the peaks sit
        too far out, i.e. the reciprocal pixel size is too large. ``nan``
        when the ring was not found at all, which is itself a failure.
    n_peaks : int
        Measured peaks inside the window. Far below ``min_peaks`` while the
        table itself is dense means the ring is not where it should be.
    tolerance : float
        The fractional tolerance the check was made against.
    ring_width : float
        Robust width (normalised MAD) of the measured ring, in 1/Angstrom.
    max_detectable : float
        Largest fractional error this dataset can show: the room between the
        ring's width and the window's edge. Non-positive means the ring
        already fills the window and nothing can be read from it.
    conclusive : bool
        Whether the data can resolve an error of the size being tested for:
        ``max_detectable > tolerance``, and every alias scale (see
        ``alias_scale``) can be tested.
    ok : bool
        ``conclusive and abs(relative_error) <= tolerance`` and no alias
        found. Inconclusive fails closed: a guard that cannot tell must not
        wave data through.
    alias_scale : float
        ``nan`` when the data excludes every alias. Otherwise the scale at
        which another shell would sit in the window, for the first alias
        that the data confirms (``conclusive`` True) or cannot exclude
        (``conclusive`` False). ``ok`` is then False.
    """

    shell_q: float
    measured_q: float
    relative_error: float
    n_peaks: int
    tolerance: float
    ring_width: float
    max_detectable: float
    conclusive: bool
    ok: bool
    alias_scale: float = math.nan


# a discriminating shell must carry this share of the strongest shell's power
_ALIAS_MIN_POWER = 0.1
# a ring holding this share of the reference ring's peaks counts as present
_ALIAS_PRESENT = 0.2


def _shell_table(phase: PhaseTable) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct shell radii (ascending, 1/Angstrom) and the power of each."""
    radii = phase.g.double().norm(dim=1)
    power = phase.U.abs().square().double()
    shells = torch.unique(torch.round(radii * 1e4) / 1e4)
    shells = shells[shells > 1e-6]
    if shells.numel() == 0:
        raise ValueError("phase has no reflections with |g| > 0")
    per_shell = torch.stack([power[(radii - q).abs() < 1e-4].sum() for q in shells])
    return shells, per_shell


def _shell_radii(phase: PhaseTable) -> tuple[float, float]:
    """(radius, half-window) of the shell carrying the most scattering power.

    Power is summed ``|U_g|^2`` over each shell, so multiplicity counts: the
    strongest shell is the one a measurement populates best. The half-window
    is half the gap to the nearest other shell, so the neighbour cannot be
    mistaken for it, capped so a dense-shelled phase still gets a usable one.
    """
    shells, per_shell = _shell_table(phase)
    best = int(per_shell.argmax())
    q = float(shells[best])
    if shells.numel() == 1:
        return q, 0.08 * q
    gap = float((shells - shells[best]).abs()[shells != shells[best]].min())
    return q, min(0.5 * gap, 0.08 * q)


def _read_ring(
    ring: torch.Tensor, *, shell_q: float, half_width: float
) -> tuple[float, float, float]:
    """Radius scale, robust ring width, and the largest error it could show.

    The radius is a MEDIAN, which is what makes it robust to peak-position
    scatter: on the AuAgPd list that scatter is 0.0186 1/A, four times wider
    than any "within 1% of theory" window, so a narrow hard window would
    reject most genuine peaks instead of measuring them.

    ``max_detectable`` is the room left between the ring's own width and the
    window's edge. Once a shift truncates the ring, the median is dragged back
    toward the centre and the reading stops meaning anything -- on the AuAgPd
    list, whose ring nearly fills its window, the response is not even
    monotonic: a x1.089 error read +1.4% and passed, x1.12 was rejected, and
    x1.15 read +2.2% and passed again. Reporting the limit lets the caller
    refuse to certify data that cannot answer the question.
    """
    ring_width = 1.4826 * float((ring - ring.median()).abs().median())
    max_detectable = (half_width - 2.0 * ring_width) / shell_q
    return float(ring.median()) / shell_q, ring_width, max_detectable


def _count(sorted_radii: torch.Tensor, lo: float, hi: float) -> int:
    """Number of measured radii in ``[lo, hi)``."""
    edges = torch.tensor([lo, hi], dtype=sorted_radii.dtype, device=sorted_radii.device)
    lo_i, hi_i = torch.searchsorted(sorted_radii, edges).tolist()
    return int(hi_i - lo_i)


def _ring_present(
    sorted_radii: torch.Tensor,
    shells: torch.Tensor,
    power: torch.Tensor,
    *,
    scale: float,
    other_scale: float,
    read_power: float,
    rel_half: float,
    n_ref: int,
) -> bool | None:
    """Whether the strongest ring that only ``scale`` predicts holds peaks.

    The ring is the strongest shell ``q_j`` whose radius ``scale * q_j`` is
    far from every radius ``other_scale * q_k``. Under ``scale`` it holds
    about ``n_ref * P_j / read_power`` peaks, where ``read_power`` is the
    power of the shell that ``scale`` says fills the reference window. A
    share of :data:`_ALIAS_PRESENT` of that count marks it as present.
    ``None`` when no strong shell has such a ring inside the data range and
    inside the radii that both shell tables cover.
    """
    limit = min(float(sorted_radii[-1]), float(other_scale * shells[-1]))
    other = other_scale * shells
    for j in torch.argsort(power, descending=True).tolist():
        if power[j] < _ALIAS_MIN_POWER * power.max():
            return None
        pos = scale * float(shells[j])
        if pos * (1.0 + 0.5 * rel_half) > limit:
            continue
        if bool(((pos / other - 1.0).abs() <= 1.5 * rel_half).any()):
            continue  # the other scale also puts a ring here
        need = min(1.0, float(power[j]) / read_power) * _ALIAS_PRESENT * n_ref
        half = 0.5 * rel_half * pos
        return _count(sorted_radii, pos - half, pos + half) >= need
    return None


def _alias_scale(
    sorted_radii: torch.Tensor,
    phase: PhaseTable,
    *,
    scale: float,
    rel_half: float,
    n_ref: int,
    tolerance: float,
) -> tuple[float, bool]:
    """Test each shell that could fill the reference window at a wrong scale.

    If the ring read at ``scale * q_ref`` is in fact shell ``q'``, the true
    scale is ``s_a = scale * q_ref / q'``. Each alias is tested from both
    sides with :func:`_ring_present`: the strongest ring that only ``s_a``
    predicts, and the strongest ring that only ``scale`` predicts. The
    aliases are tested nearest to 1 first.

    Returns
    -------
    tuple of (float, bool)
        ``(nan, True)`` when the data excludes every alias. Otherwise the
        first alias scale that is confirmed (``True``) or that the data
        cannot exclude (``False``).
    """
    shells, power = _shell_table(phase)
    ref = int(power.argmax())
    q_ref = float(shells[ref])
    common = {"sorted_radii": sorted_radii, "shells": shells, "power": power}
    aliases = [(scale * q_ref / float(q), k) for k, q in enumerate(shells) if k != ref]
    for s_a, k in sorted(aliases, key=lambda a: abs(a[0] - 1.0)):
        if abs(s_a - 1.0) <= tolerance:
            continue
        alias_ring = _ring_present(
            **common,
            scale=s_a,
            other_scale=scale,
            read_power=float(power[k]),
            rel_half=rel_half,
            n_ref=n_ref,
        )
        ref_ring = _ring_present(
            **common,
            scale=scale,
            other_scale=s_a,
            read_power=float(power[ref]),
            rel_half=rel_half,
            n_ref=n_ref,
        )
        if alias_ring is not True and (
            ref_ring is True or (alias_ring is False and ref_ring is None)
        ):
            continue  # excluded: the data hold the reference, not the alias
        # confirmed when only the alias ring is there; both rings, or no
        # ring to test with, leave the alias open
        return s_a, alias_ring is True and ref_ring is not True
    return math.nan, True


def check_shell_calibration(
    table: BraggPeakTable,
    phase: PhaseTable,
    *,
    tolerance: float = 0.03,
    min_peaks: int = 500,
) -> CalibrationCheck:
    """Check that a phase's strongest ring is where the peaks put it.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peak lists, detector ``(qy, qx)`` in 1/Angstrom.
    phase : PhaseTable
        Phase the peaks will be indexed against.
    tolerance : float, optional
        Fractional deviation treated as acceptable. Default 0.03, the value
        that caught an 8.9% pixel-size error on the AuAgPd nanowire while
        passing its correctly calibrated 0.28%.
    min_peaks : int, optional
        Minimum peaks the table must contain. Too few and the fit is not a
        measurement, so this raises rather than returning a pass -- a
        silently unchecked table is the failure mode the guard exists to
        prevent. Default 500.

    Returns
    -------
    CalibrationCheck
        The comparison, including ``ok``. Refusing to continue when ``ok``
        is False is the intended use.

    Raises
    ------
    ValueError
        If ``tolerance`` is not positive, the table is empty, the phase has
        no reflections, or the table holds fewer than ``min_peaks`` peaks.

    Examples
    --------
    >>> check = check_shell_calibration(table, phase)  # doctest: +SKIP
    >>> if not check.ok:  # doctest: +SKIP
    ...     raise SystemExit(
    ...         f"calibration off by {check.relative_error:+.1%}; refusing to index"
    ...     )
    """
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(f"tolerance must be positive and finite, got {tolerance!r}")
    if table.qdet.numel() == 0:
        raise ValueError("table is empty: no peaks to check the calibration against")

    shell_q, half_width = _shell_radii(phase)
    radii = table.qdet.double().norm(dim=1)

    if radii.numel() < int(min_peaks):
        raise ValueError(
            f"only {int(radii.numel())} peaks in the table, need "
            f"min_peaks={int(min_peaks)} to check anything. Lower min_peaks only "
            "if this really is a sparse measurement -- a handful of peaks does "
            "not check a calibration."
        )
    near = (radii - shell_q).abs() < half_width
    n_peaks = int(near.sum())
    if n_peaks < int(min_peaks):
        # the table is not sparse, so an empty window means the ring is not
        # where this phase says it should be
        return CalibrationCheck(
            shell_q=shell_q,
            measured_q=math.nan,
            relative_error=math.nan,
            n_peaks=n_peaks,
            tolerance=tolerance,
            ring_width=math.nan,
            max_detectable=math.nan,
            conclusive=False,
            ok=False,
        )
    scale, ring_width, max_detectable = _read_ring(
        radii[near], shell_q=shell_q, half_width=half_width
    )
    alias_scale, alias_testable = _alias_scale(
        torch.sort(radii).values,
        phase,
        scale=scale,
        rel_half=half_width / shell_q,
        n_ref=n_peaks,
        tolerance=tolerance,
    )
    conclusive = max_detectable > tolerance and alias_testable

    measured_q = shell_q * scale
    relative_error = scale - 1.0
    return CalibrationCheck(
        shell_q=shell_q,
        measured_q=measured_q,
        relative_error=relative_error,
        n_peaks=n_peaks,
        tolerance=tolerance,
        ring_width=ring_width,
        max_detectable=max_detectable,
        conclusive=conclusive,
        ok=conclusive and abs(relative_error) <= tolerance and math.isnan(alias_scale),
        alias_scale=alias_scale,
    )

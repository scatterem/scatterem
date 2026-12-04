"""Catch a miscalibrated peak list before it reaches a matcher.

The paper's py4DSTEM peak extraction ends by checking that the {111} ring lands within
3% of its theoretical radius and refusing to export if it does not. That check
is what caught the diverging ellipse fit, which dragged the pixel size 8.9%
off and silently corrupted the input to BOTH matchers. The same check is
generic: every ACOM input can be held against its phase's strongest shell.
"""

import math

import numpy as np
import pytest
import torch
from test_acom_match import _FCC_FRAC, _gold_phase, _synthetic_table

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom.calibration import (
    CalibrationCheck,
    _shell_table,
    check_shell_calibration,
)
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.phases import make_phase


@pytest.fixture(scope="module")
def gold_table():
    phase = _gold_phase()
    return phase, _synthetic_table(phase, random_quaternions(48, seed=11))


def _rescale(table: BraggPeakTable, factor: float) -> BraggPeakTable:
    """A peak list whose pixel size is wrong by `factor` -- the ellipse trap."""
    return BraggPeakTable(
        offsets=table.offsets.clone(),
        qdet=table.qdet * factor,
        intensity=table.intensity.clone(),
        scan_shape=table.scan_shape,
    )


def test_a_correctly_calibrated_table_passes(gold_table) -> None:
    phase, table = gold_table
    result = check_shell_calibration(table, phase, min_peaks=20)
    assert isinstance(result, CalibrationCheck)
    assert result.ok
    assert abs(result.relative_error) < 0.01
    assert result.n_peaks >= 20


def test_the_pixel_size_error_that_caught_the_ellipse_fit_is_rejected(
    gold_table,
) -> None:
    """8.9% was the real miscalibration; 3% is the documented tolerance.

    A shift that large carries the ring out of the window entirely, which is
    reported as a failure with no measured radius -- catching the error is
    the job, not quantifying it.
    """
    phase, table = gold_table
    result = check_shell_calibration(_rescale(table, 1.089), phase, min_peaks=20)
    assert not result.ok
    assert math.isnan(result.relative_error)
    assert result.n_peaks < 20


def test_a_small_error_inside_the_tolerance_still_passes(gold_table) -> None:
    phase, table = gold_table
    result = check_shell_calibration(_rescale(table, 1.01), phase, min_peaks=20)
    assert result.ok
    assert result.relative_error == pytest.approx(0.01, abs=0.005)


def test_the_tolerance_is_adjustable(gold_table) -> None:
    phase, table = gold_table
    shifted = _rescale(table, 1.02)
    assert check_shell_calibration(shifted, phase, min_peaks=20, tolerance=0.03).ok
    assert not check_shell_calibration(shifted, phase, min_peaks=20, tolerance=0.005).ok


def test_too_few_peaks_raises_rather_than_passing_silently(gold_table) -> None:
    """Silently passing an unchecked table is the failure mode being avoided."""
    phase, table = gold_table
    with pytest.raises(ValueError, match="min_peaks"):
        check_shell_calibration(table, phase, min_peaks=10**9)


def test_it_reports_the_shell_it_used(gold_table) -> None:
    phase, table = gold_table
    result = check_shell_calibration(table, phase, min_peaks=20)
    # Au's strongest reflection is {111} at sqrt(3)/a
    assert result.shell_q == pytest.approx(3**0.5 / 4.0782, abs=1e-3)


def test_validation_of_arguments(gold_table) -> None:
    phase, table = gold_table
    with pytest.raises(ValueError, match="tolerance"):
        check_shell_calibration(table, phase, tolerance=0.0, min_peaks=20)
    with pytest.raises(ValueError, match="empty"):
        empty = BraggPeakTable.from_peak_list(
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, 2),
            torch.zeros(0),
            scan_shape=(1, 2),
        )
        check_shell_calibration(empty, phase, min_peaks=1)


def test_a_ring_too_broad_to_read_is_inconclusive_not_a_pass(gold_table) -> None:
    """The AuAgPd case: a ring as wide as its window cannot certify anything.

    That list's {111} has a robust width of 0.0202 1/A inside a 0.0329 1/A
    window, and the response to a deliberate error is not even monotonic --
    x1.089 read +1.4% and passed, x1.12 was rejected, x1.15 read +2.2% and
    passed again. A guard that cannot tell must not wave data through.
    """
    phase, table = gold_table
    generator = torch.Generator().manual_seed(5)
    smeared = BraggPeakTable(
        offsets=table.offsets.clone(),
        qdet=table.qdet
        * (1.0 + 0.05 * torch.randn(len(table.qdet), 1, generator=generator)),
        intensity=table.intensity.clone(),
        scan_shape=table.scan_shape,
    )
    result = check_shell_calibration(smeared, phase, min_peaks=20)
    assert not result.conclusive
    assert not result.ok
    assert result.max_detectable < result.tolerance


def test_a_sharp_ring_is_conclusive(gold_table) -> None:
    phase, table = gold_table
    result = check_shell_calibration(table, phase, min_peaks=20)
    assert result.conclusive
    assert result.max_detectable > result.tolerance
    assert result.ring_width < 0.01


@pytest.mark.parametrize("factor", [0.89, 3**0.5 / 2])
def test_a_neighbouring_shell_aliased_into_the_window_is_refused(
    gold_table, factor
) -> None:
    """A wrong scale can move {200} into the {111} window.

    At ``sqrt(3)/2`` the {200} ring sits at the {111} radius, and at 0.89 it
    reads +2.7%, inside the 3% tolerance. The ring is sharp, so its width
    alone says "conclusive". The {111} ring then sits where the reference
    scale puts no shell, and the check must find it.
    """
    phase, table = gold_table
    result = check_shell_calibration(_rescale(table, factor), phase, min_peaks=20)
    assert abs(result.relative_error) < result.tolerance  # the ring alone passes
    assert not result.ok
    assert result.alias_scale == pytest.approx(factor, rel=0.01)


def test_a_correct_scale_excludes_every_alias(gold_table) -> None:
    phase, table = gold_table
    result = check_shell_calibration(table, phase, min_peaks=20)
    assert result.ok
    assert math.isnan(result.alias_scale)


def _cubic_phase(name: str, frac: np.ndarray, z: list[int], a: float):
    structure = structure_from_arrays(frac, z, [a] * 3, title=name)
    return make_phase(structure, eV=300e3, q_max=1.5, name=name)


_DIAMOND_FRAC = np.concatenate([_FCC_FRAC, _FCC_FRAC + 0.25])
_ROCKSALT_FRAC = np.concatenate([_FCC_FRAC, _FCC_FRAC + [0.5, 0.0, 0.0]])
_PHASES = {
    # diamond Ge: {220} carries more power than {111} below it
    "Ge": (_DIAMOND_FRAC, [32] * 8, 5.658),
    # rock-salt MgO: {200} is strongest, {111} is weak (Mg - O)
    "MgO": (_ROCKSALT_FRAC, [12] * 4 + [8] * 4, 4.212),
    # diamond Si: {111} and {220} are within 6% in power
    "Si": (_DIAMOND_FRAC, [14] * 8, 5.431),
}


@pytest.fixture(scope="module", params=sorted(_PHASES))
def cubic_table(request):
    phase = _cubic_phase(request.param, *_PHASES[request.param])
    return phase, _synthetic_table(phase, random_quaternions(48, seed=11))


def test_ge_and_mgo_have_a_strongest_shell_above_the_lowest() -> None:
    """The premise of the next tests: the reference is not the lowest shell."""
    for name in ("Ge", "MgO"):
        _, power = _shell_table(_cubic_phase(name, *_PHASES[name]))
        assert int(power.argmax()) > 0


@pytest.mark.parametrize("factor", [1.0, 1.01, 0.98])
def test_a_correct_scale_passes_when_the_strongest_shell_is_not_the_lowest(
    cubic_table, factor
) -> None:
    """An alias with ``s_a > 1`` has no alias-only ring.

    Every radius it predicts lies near a reference ring or past the data.
    The reference-only ring below the reference shell (Ge {111}) excludes
    it, so the alias test must look at both sides.
    """
    phase, table = cubic_table
    result = check_shell_calibration(_rescale(table, factor), phase, min_peaks=20)
    assert result.ok
    assert result.conclusive
    assert math.isnan(result.alias_scale)


def test_every_shell_aliased_into_the_reference_window_is_refused(
    cubic_table,
) -> None:
    """Each lower and higher shell planted at the reference radius fails."""
    phase, table = cubic_table
    shells, power = _shell_table(phase)
    ref = int(power.argmax())
    for k in range(min(6, len(shells))):
        factor = float(shells[ref] / shells[k])
        if k == ref or power[k] < 0.1 * power.max():
            continue  # a weak shell does not fill the window
        result = check_shell_calibration(_rescale(table, factor), phase, min_peaks=20)
        assert not result.ok, (phase.name, k, factor)


def test_a_second_phase_ring_at_an_alias_radius_is_inconclusive_not_an_alias(
    gold_table,
) -> None:
    """An unrelated ring is not proof of an alias.

    A ring at 0.368 1/A is where Au {111} sits at the scale ``sqrt(3)/2``.
    The Au {200} ring at 0.490 1/A, which that alias does not predict, is
    also there. The data hold both readings: the check must not certify the
    table, and must not call it aliased either.
    """
    phase, table = gold_table
    n_extra = 40
    angle = torch.linspace(0.0, 2.0 * math.pi, n_extra + 1)[:-1]
    radius = 3**0.5 / 2 * 3**0.5 / 4.0782
    extra = radius * torch.stack([angle.sin(), angle.cos()], dim=1)
    rows = torch.cat([table.scan_index_per_peak(), torch.arange(n_extra) % len(table)])
    mixed = BraggPeakTable.from_peak_list(
        rows,
        torch.cat([table.qdet, extra.to(table.qdet.dtype)]),
        torch.cat([table.intensity, torch.full((n_extra,), 1e-3)]),
        scan_shape=table.scan_shape,
    )
    result = check_shell_calibration(mixed, phase, min_peaks=20)
    assert not result.ok
    assert not result.conclusive
    assert result.alias_scale == pytest.approx(3**0.5 / 2, rel=0.01)

import math

import numpy as np
import pytest

from scatterem.reconstruction.crystallography.acom import (
    ShellFitCheck,
    check_shell_fit,
    fit_pixel_size,
)

# fcc Au (a = 4.078 A) shells 111 ... 331, 420, 422, 333/511 and their relative ring
# populations in a polycrystalline film
AU = (0.4247, 0.4904, 0.6935, 0.8133, 0.8494, 0.9808, 1.0688, 1.0966, 1.2013, 1.2741)
POPULATION = (1.0, 0.5, 0.6, 0.5, 0.3, 0.35, 0.3, 0.3, 0.2, 0.2)
DK = 0.0039


def _radii_px(sigma: float, n: int = 10_000, background: float = 0.1) -> np.ndarray:
    """Disk radii in pixels on the Au rings, plus a uniform floor of stray detections."""
    rng = np.random.default_rng(0)
    q = [rng.normal(s, sigma, int(n * p)) for s, p in zip(AU, POPULATION, strict=True)]
    q.append(rng.uniform(0.3, 1.3, int(background * n * sum(POPULATION))))
    return np.concatenate(q) / DK


def test_narrow_rings_at_the_fitted_scale_pass() -> None:
    r = _radii_px(0.003)
    fit = fit_pixel_size(r, AU, dk_guess=1.01 * DK)
    chk = check_shell_fit(fit, r, AU)
    assert isinstance(chk, ShellFitCheck)
    assert fit.dk == pytest.approx(DK, rel=1e-3)
    assert chk.conclusive and chk.ok
    assert chk.shells == fit.shells
    assert max(abs(e) for e in chk.relative_errors) < 1e-3
    assert chk.unexplained < 0.05


@pytest.mark.parametrize("alias", [math.sqrt(3) / 2, 2 / math.sqrt(3)])
def test_scale_alias_fails_although_the_fit_residuals_look_fine(alias: float) -> None:
    # Au 200 sits at 2/sqrt(3) of 111 (and 400 of 222): a fit started near that
    # alias maps rings onto the wrong shells and drops the rest
    r = _radii_px(0.003)
    fit = fit_pixel_size(r, AU, dk_guess=alias * DK)
    assert abs(fit.dk / DK - 1) > 0.1
    assert len(fit.shells) >= 3
    assert all(abs(e) < 0.01 for e in fit.residuals)  # the fit alone looks fine
    chk = check_shell_fit(fit, r, AU)
    assert not chk.ok


def test_broad_rings_are_inconclusive_and_fail_closed() -> None:
    r = _radii_px(0.02)
    fit = fit_pixel_size(r, AU, dk_guess=1.01 * DK)
    chk = check_shell_fit(fit, r, AU)
    assert fit.dk == pytest.approx(DK, rel=5e-3)
    assert not chk.conclusive
    assert not chk.ok
    assert sum(room > chk.tolerance for room in chk.room) < 3


@pytest.mark.parametrize("tol", [0.0, -0.1, float("nan"), float("inf")])
def test_tolerance_must_be_positive_and_finite(tol: float) -> None:
    r = _radii_px(0.003, n=5_000)
    fit = fit_pixel_size(r, AU, dk_guess=DK)
    with pytest.raises(ValueError, match="tolerance"):
        check_shell_fit(fit, r, AU, tolerance=tol)


def test_max_unexplained_must_be_a_fraction() -> None:
    r = _radii_px(0.003, n=5_000)
    fit = fit_pixel_size(r, AU, dk_guess=DK)
    with pytest.raises(ValueError, match="max_unexplained"):
        check_shell_fit(fit, r, AU, max_unexplained=1.5)


def test_one_readable_shell_off_scale_is_a_conclusive_failure() -> None:
    # broad rings, fit started at the 2/sqrt(3) alias: it lands 2.9% off. Only
    # 220 leaves room to read 1%, too few shells for a pass, but 220 is off by
    # more than the tolerance: that is a verdict, not an inconclusive check
    r = _radii_px(0.02)
    fit = fit_pixel_size(r, AU, dk_guess=2 / math.sqrt(3) * DK)
    assert abs(fit.dk / DK - 1) > 0.02
    chk = check_shell_fit(fit, r, AU)
    assert sum(room > chk.tolerance for room in chk.room) < 3
    assert chk.conclusive and not chk.ok


def test_inner_ring_below_the_first_shell_counts_as_unexplained() -> None:
    # only 111 and 200 populated, fit at sqrt(3)/2: 200 lands on 111 and the
    # real 111 ring falls below the 111 window. It must count as unexplained.
    rng = np.random.default_rng(1)
    q = np.concatenate(
        [rng.normal(AU[0], 0.003, 10_000), rng.normal(AU[1], 0.003, 5_000)]
    )
    r = q / DK
    fit = fit_pixel_size(r, AU, dk_guess=math.sqrt(3) / 2 * DK)
    assert fit.dk / DK == pytest.approx(math.sqrt(3) / 2, rel=1e-3)
    chk = check_shell_fit(fit, r, AU, min_shells=1)
    assert chk.unexplained > 0.5
    assert chk.conclusive and not chk.ok

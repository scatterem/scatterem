import math

import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom.alignment import (
    EllipseFit,
    correct_ellipticity,
    fit_ellipticity,
    fit_pixel_size,
    pixels_to_q,
    track_direct_beam,
)


def _beam_stack(
    centers: np.ndarray, size: int = 96, sigma: float = 2.5, peak: float = 3000.0
) -> np.ndarray:
    """Gaussian direct beams at the given (row, col) plus a bright off-window disk."""
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    out = np.empty((len(centers), size, size))
    for i, (cy, cx) in enumerate(centers):
        out[i] = peak * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        out[i] += 40.0 * np.exp(-((yy - 10) ** 2 + (xx - 80) ** 2) / 8.0)  # Bragg disk
    return out


def test_tracks_subpixel_drift_to_a_few_hundredths_of_a_pixel() -> None:
    rng = np.random.default_rng(0)
    truth = np.array([48.0, 47.0]) + rng.uniform(-8, 8, size=(64, 2))
    found, peak = track_direct_beam(_beam_stack(truth), nominal_center=(48, 47))
    assert found.shape == (64, 2) and peak.shape == (64,)
    assert (found.numpy() - truth).std() < 0.03
    assert np.abs(found.numpy() - truth).max() < 0.1
    assert float(peak.min()) > 2000.0


def test_default_nominal_center_is_the_mean_pattern_maximum() -> None:
    truth = np.array([30.0, 60.0]) + np.random.default_rng(1).uniform(-2, 2, (8, 2))
    found, _ = track_direct_beam(_beam_stack(truth), half_window=8)
    assert np.abs(found.numpy() - truth).max() < 0.1


def test_accepts_integer_detector_counts_and_chunks() -> None:
    truth = np.array([[40.2, 50.7]] * 5)
    stack = np.rint(_beam_stack(truth)).astype(np.uint16)
    a, _ = track_direct_beam(stack, (40, 51), chunk_size=2)
    b, _ = track_direct_beam(stack, (40, 51), chunk_size=1000)
    assert torch.equal(a, b)
    assert np.abs(a.numpy() - truth).max() < 0.1


def test_window_is_clipped_at_the_detector_edge() -> None:
    truth = np.array([[2.0, 3.0]])
    found, _ = track_direct_beam(
        _beam_stack(truth), nominal_center=(2, 3), half_window=6
    )
    assert np.abs(found.numpy() - truth).max() < 0.3


def test_pattern_without_signal_gets_the_nominal_center() -> None:
    found, peak = track_direct_beam(np.zeros((3, 40, 40)), nominal_center=(20, 21))
    assert torch.allclose(found, torch.tensor([[20.0, 21.0]] * 3))
    assert float(peak.max()) == 0.0


def test_a_flat_topped_beam_is_flagged_by_its_peak_value() -> None:
    stack = np.minimum(_beam_stack(np.array([[48.0, 47.0]]), peak=9000.0), 4094.0)
    _, peak = track_direct_beam(stack, (48, 47))
    assert float(peak[0]) >= 4094.0  # the caller can compare with the saturation value


@pytest.mark.parametrize(
    "kwargs",
    [{"threshold_rel": 1.0}, {"threshold_rel": -0.1}, {"half_window": 0}],
)
def test_track_rejects_bad_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        track_direct_beam(np.ones((2, 20, 20)), (10, 10), **kwargs)
    with pytest.raises(ValueError, match="must be"):
        track_direct_beam(np.ones((20, 20)), (10, 10))
    with pytest.raises(ValueError, match="outside"):
        track_direct_beam(np.ones((2, 20, 20)), (90, 90))


def _ring_disks(
    eps: float,
    angle_deg: float,
    radii: tuple[float, ...],
    n: int,
    seed: int = 0,
    noise: float = 0.0,
) -> np.ndarray:
    """Disks on rings squeezed by an exact ellipse (long axis ``1+eps``, short ``1-eps``)."""
    rng = np.random.default_rng(seed)
    out = []
    for r0 in radii:
        phi = rng.uniform(0, 2 * np.pi, n)
        t = phi - math.radians(angle_deg)
        # exact ellipse: r(t) from x = (1+eps) r cos, y = (1-eps) r sin of a circle of radius r0
        k = np.sqrt(((1 + eps) * np.cos(t)) ** 2 + ((1 - eps) * np.sin(t)) ** 2)
        ang = np.arctan2((1 - eps) * np.sin(t), (1 + eps) * np.cos(t)) + math.radians(
            angle_deg
        )
        rad = r0 * k + rng.normal(0, noise, n)
        out.append(np.stack([rad * np.sin(ang), rad * np.cos(ang)], axis=1))  # (qy, qx)
    return np.concatenate(out)


@pytest.mark.parametrize("eps,angle", [(0.0035, 3.0), (0.01, 40.0), (0.02, 125.0)])
def test_fit_recovers_known_ellipticity(eps: float, angle: float) -> None:
    pts = _ring_disks(eps, angle, (0.37, 0.64, 0.98), 2000, noise=0.002)
    fit = fit_ellipticity(pts, (0.37, 0.64, 0.98), window=0.05)
    assert fit.eps == pytest.approx(eps, rel=0.05, abs=2e-4)
    d = (fit.angle_deg - angle + 90.0) % 180.0 - 90.0
    assert abs(d) < 3.0 if eps > 0.005 else abs(d) < 25.0
    assert fit.axis_ratio == pytest.approx((1 + eps) / (1 - eps), rel=0.06)
    assert fit.n_disks == 6000


def test_fit_is_unbiased_for_a_round_pattern_and_unaffected_by_outliers() -> None:
    pts = _ring_disks(0.0, 0.0, (0.37, 0.64), 3000, noise=0.002)
    junk = np.random.default_rng(3).uniform(-1.2, 1.2, (500, 2))  # not on any ring
    fit = fit_ellipticity(np.concatenate([pts, junk]), (0.37, 0.64), window=0.03)
    assert fit.eps < 5e-4


def test_fit_is_not_fooled_by_azimuthal_texture() -> None:
    """Disks bunched at a few azimuths (a textured sample) must not fake an ellipse."""
    rng = np.random.default_rng(5)
    phi = rng.choice(np.radians([5.0, 65.0, 125.0]), 4000) + rng.normal(0, 0.05, 4000)
    r = 0.5 + rng.normal(0, 0.002, 4000)
    pts = np.stack([r * np.sin(phi), r * np.cos(phi)], axis=1)
    assert fit_ellipticity(pts, (0.5,), window=0.05).eps < 5e-4


def test_fit_validates_input() -> None:
    with pytest.raises(ValueError, match=r"\(P, 2\)"):
        fit_ellipticity(np.ones((10, 3)), (0.5,), window=0.1)
    with pytest.raises(ValueError, match="no ring has"):
        fit_ellipticity(np.full((100, 2), 0.1), (0.9,), window=0.01)


def test_correction_round_trips_the_fit() -> None:
    pts = _ring_disks(0.01, 30.0, (0.4, 0.7), 3000, noise=0.0005)
    fit = fit_ellipticity(pts, (0.4, 0.7), window=0.06)
    fixed = correct_ellipticity(pts, fit).numpy()
    r = np.hypot(*fixed.T)
    for r0 in (0.4, 0.7):
        ring = r[np.abs(r - r0) < 0.03]
        assert ring.std() < 0.0012  # was ~r0 * eps / sqrt(2) = 0.003–0.005 before
    again = fit_ellipticity(fixed, (0.4, 0.7), window=0.06)
    assert again.eps < 5e-4


def test_correction_accepts_a_tuple_and_leaves_the_shape_alone() -> None:
    pts = torch.randn(4, 5, 2)
    out = correct_ellipticity(pts, (0.0, 0.0))
    assert out.shape == pts.shape and torch.allclose(out, pts.double())
    with pytest.raises(ValueError, match="last axis"):
        correct_ellipticity(torch.zeros(3, 3), (0.0, 0.0))


def test_ellipse_fit_properties() -> None:
    f = EllipseFit(a=0.003, b=0.004)
    assert f.eps == pytest.approx(0.005)
    assert f.angle_deg == pytest.approx(0.5 * math.degrees(math.atan2(0.004, 0.003)))
    assert f.axis_ratio == pytest.approx(1.005 / 0.995)


def test_pixels_to_q_removes_drift_and_scales() -> None:
    rng = np.random.default_rng(7)
    n, per = 50, 6
    drift = rng.uniform(-6, 6, (n, 2))
    true_q = rng.uniform(-0.5, 0.5, (n * per, 2))
    dk = 0.017
    scan_index = np.repeat(np.arange(n), per)
    pos_px = true_q / dk + drift[scan_index] + np.array([96.0, 96.0])
    centers = drift + np.array([96.0, 96.0])
    q = pixels_to_q(pos_px, scan_index, centers, dk)
    assert q.dtype == torch.float32
    assert np.abs(q.numpy() - true_q).max() < 1e-5
    # without the per-pattern centres the same disks are off by up to the drift
    naive = (pos_px - np.array([96.0, 96.0])) * dk
    assert np.abs(naive - true_q).max() > 0.05


def test_pixels_to_q_applies_the_ellipse_correction() -> None:
    pts = _ring_disks(0.01, 20.0, (0.5,), 1500)
    fit = fit_ellipticity(pts, (0.5,), window=0.05)
    q = pixels_to_q(
        pts, np.zeros(len(pts), int), np.zeros((1, 2)), 1.0, ellipticity=fit
    )
    assert np.hypot(*q.numpy().T).std() < 0.0015
    plain = pixels_to_q(pts, np.zeros(len(pts), int), np.zeros((1, 2)), 1.0)
    assert np.hypot(*plain.numpy().T).std() > 0.003


def test_pixels_to_q_validates_input() -> None:
    with pytest.raises(ValueError, match="outside"):
        pixels_to_q(np.zeros((2, 2)), np.array([0, 3]), np.zeros((2, 2)), 0.01)
    with pytest.raises(ValueError, match="must be"):
        pixels_to_q(np.zeros((3, 2)), np.array([0, 0]), np.zeros((1, 2)), 0.01)
    with pytest.raises(ValueError, match="beam_centers"):
        pixels_to_q(np.zeros((2, 2)), np.array([0, 0]), np.zeros((1, 3)), 0.01)


CANDIDATES = (
    0.371,
    0.402,
    0.422,
    0.547,
    0.643,
    0.742,
    0.982,
)  # kinematic shells of a phase
PRESENT = (0.371, 0.643, 0.742, 0.982)  # a fibre-textured film shows only these


def _textured_radii(dk: float, seed: int = 0, junk: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = np.concatenate(
        [
            rng.normal(s, 0.0035, n)
            for s, n in zip(PRESENT, (40000, 30000, 15000, 12000), strict=True)
        ]
    )
    stray = rng.uniform(0.3, 1.1, junk)  # disks on no ring
    return np.concatenate([q, stray]) / dk


def test_pixel_size_uses_only_the_shells_the_data_populate() -> None:
    fit = fit_pixel_size(_textured_radii(0.0170), CANDIDATES, dk_guess=0.0176)
    assert fit.dk == pytest.approx(0.0170, rel=5e-4)
    assert fit.shells == PRESENT  # the absent 0.402, 0.422, 0.547 are dropped
    assert max(abs(x) for x in fit.residuals) < 1e-3
    assert min(fit.occupancy) > 0.1 and max(fit.occupancy) == 1.0
    assert fit.n_disks > 90000


def test_pixel_size_is_unbiased_by_absent_shells_that_a_naive_comb_would_chase() -> (
    None
):
    radii = _textured_radii(0.0170, seed=2)
    aware = fit_pixel_size(radii, CANDIDATES, dk_guess=0.0172).dk
    # the same fit if every candidate shell were assumed present (weighted least squares
    # of the nearest-shell assignment, as a plain comb fit would settle on)
    near = np.abs(radii[:, None] * 0.0172 - np.array(CANDIDATES)[None]).argmin(1)
    naive = float((np.array(CANDIDATES)[near] * radii).sum() / (radii**2).sum())
    assert abs(aware / 0.0170 - 1) < 5e-4
    assert abs(naive / 0.0170 - 1) > 3 * abs(aware / 0.0170 - 1)


def test_pixel_size_rejects_data_without_rings() -> None:
    junk = np.random.default_rng(4).uniform(10, 60, 5000)
    with pytest.raises(ValueError, match="no shell has"):
        fit_pixel_size(junk, (0.9, 1.4), dk_guess=0.017, window=0.002)


def test_pixel_size_does_not_mistake_a_ring_tail_for_a_neighbouring_absent_ring() -> (
    None
):
    """0.742 is present, 0.758 only 0.016 away is absent: its tail must not occupy it."""
    rng = np.random.default_rng(8)
    q = np.concatenate(
        [rng.normal(0.371, 0.004, 40000), rng.normal(0.742, 0.005, 40000)]
    )
    fit = fit_pixel_size(q / 0.0170, (0.371, 0.742, 0.758), dk_guess=0.0173)
    assert fit.shells == (0.371, 0.742)
    assert fit.dk == pytest.approx(0.0170, rel=5e-4)

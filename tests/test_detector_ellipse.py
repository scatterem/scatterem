"""The bright-field disk fit as an ellipse (``data.calibration.detector_ellipse``).

Planted ellipses with a soft edge: centre, radius, ellipticity, tilt and the
detector warp they give; the moment seed, the edge refinement and the refusals.
"""

import math

import numpy as np
import pytest
import torch

from scatterem.data import AcquisitionMetadata
from scatterem.data.calibration.detector_ellipse import fit_detector_ellipse
from scatterem.data.detector_warp import detector_warp_matrix


def _ellipse_pattern(shape, centre, a, b, tilt_deg, edge=1.0):
    """A uniform disk with a soft (logistic) edge, ``a`` along ``tilt_deg``."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    t = math.radians(tilt_deg)
    dy, dx = yy - centre[0], xx - centre[1]
    u = math.cos(t) * dy + math.sin(t) * dx
    v = -math.sin(t) * dy + math.cos(t) * dx
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    return 1.0 / (1.0 + np.exp((rho - 1.0) * math.sqrt(a * b) / edge))


@pytest.mark.parametrize("tilt", [30.0, -55.0, 89.0])
def test_the_fit_recovers_a_planted_ellipse(tilt):
    a, e = 40.0, 0.12
    centre = (101.3, 87.6)
    frame = _ellipse_pattern((192, 192), centre, a, a * (1 - e), tilt)
    frame = 100.0 * frame + 3.0
    mask = np.zeros(frame.shape, bool)
    mask[95:97, 80:83] = True  # bad pixels on the disk read 0
    frame[mask] = 0.0
    fit = fit_detector_ellipse(frame, mask=mask)
    assert fit.refined
    assert abs(fit.ellipticity - e) < 2e-3
    assert abs(((fit.tilt_deg - tilt + 90.0) % 180.0) - 90.0) < 0.5
    assert np.allclose(fit.center_yx_px, centre, atol=0.05)
    assert abs(fit.radius_px - a * math.sqrt(1 - e)) < 0.1
    np.testing.assert_allclose(fit.warp(), detector_warp_matrix(e, tilt), atol=2e-3)


def test_a_round_disk_gives_a_warp_close_to_the_identity():
    frame = _ellipse_pattern((96, 96), (48.0, 48.0), 25.0, 25.0, 0.0)
    fit = fit_detector_ellipse(frame)
    assert fit.ellipticity < 2e-3
    np.testing.assert_allclose(fit.warp(), np.eye(2), atol=2e-3)


def test_the_fit_writes_its_warp_and_can_skip_the_edge_refinement():
    frame = _ellipse_pattern((96, 96), (48.0, 47.0), 25.0, 22.0, 15.0)
    seed = fit_detector_ellipse(frame, refine_edge=False)
    assert not seed.refined
    assert abs(seed.ellipticity - 0.12) < 0.03
    meta = AcquisitionMetadata(
        energy=200e3, semiconvergence_angle=2e-3, sampling=(1.0, 1.0, 0.05, 0.05)
    )
    seed.apply(meta)
    torch.testing.assert_close(meta.detector_warp, torch.as_tensor(seed.warp()))


def test_a_disk_at_the_detector_edge_keeps_the_moment_seed():
    """No radial window fits inside the detector: the seed is kept."""
    frame = _ellipse_pattern((96, 96), (4.0, 48.0), 20.0, 18.0, 0.0)
    assert not fit_detector_ellipse(frame).refined


def test_the_edge_fit_needs_enough_edge_points():
    from scatterem.data.calibration.detector_ellipse import _fit_disk_edge

    frame = _ellipse_pattern((96, 96), (48.0, 48.0), 25.0, 22.0, 0.0)
    assert _fit_disk_edge(frame, (48.0, 48.0), 23.5) is not None
    # 360 azimuths can never reach 1000 edge points.
    assert _fit_disk_edge(frame, (48.0, 48.0), 23.5, min_points=1000) is None


def test_the_conic_refuses_a_hyperbola():
    from scatterem.data.calibration.detector_ellipse import _conic_ellipse

    t = np.linspace(-1.0, 1.0, 50)
    assert _conic_ellipse(np.cosh(t), np.sinh(t)) is None


def test_the_fit_refuses_a_pattern_with_no_finite_pixel():
    with pytest.raises(ValueError, match="threshold"):
        fit_detector_ellipse(np.full((16, 16), np.nan))


def test_the_fit_refuses_a_pattern_that_is_not_2d():
    with pytest.raises(ValueError, match="2-D"):
        fit_detector_ellipse(np.zeros((2, 8, 8)))

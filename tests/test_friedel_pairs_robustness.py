"""Edge cases of the Friedel-pair package.

Blank or masked inputs must give a clear error or a defined result, never NaN
maps or a silently empty cube; the live detector must score every frame it
received and must survive bad frames and concurrent callers.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import scatterem.reconstruction.crystallography.friedel_pairs as fp
from scatterem.reconstruction.crystallography.friedel_pairs._noise import var_factor
from scatterem.reconstruction.crystallography.friedel_pairs.polar import _clean

K = 0.02  # 1/nm per px
BANDS = {"100": (0.52, 0.70), "control": (1.20, 1.40)}


def _noise_cube(n=24, nr=96, na=72, seed=0):
    rng = np.random.default_rng(seed)
    r = np.arange(nr)
    npix = np.maximum(2 * np.pi * (r + 0.5) / na, 0.2)[:, None] * np.ones(na)
    lam = (50 * np.exp(-0.5 * (r / 2.0) ** 2) + 0.8 / (1 + (r / 20) ** 2))[:, None]
    P = rng.poisson(np.broadcast_to(lam * npix, (n, n, nr, na)))
    return P.astype(np.float32), npix


@pytest.fixture(scope="module")
def cube():
    return _noise_cube()


def _frames(sy, sx, q=48, seed=1):
    """Direct beam near the detector centre plus a ring, Poisson counts."""
    rng = np.random.default_rng(seed)
    qi, qj = np.indices((q, q))
    rr = np.hypot(qi - 23.5, qj - 24.2)
    lam = (
        400 * np.exp(-0.5 * (rr / 2) ** 2)
        + 2
        + 4 * np.exp(-0.5 * ((rr - 12) / 1.5) ** 2)
    )
    return rng.poisson(np.broadcast_to(lam, (sy, sx, q, q))).astype(np.float32)


RING = {"ring": (10, 14), "control": (16, 20)}


# ------------------------------------------------------ polar transform
def test_beam_centers_blank_subsample_and_blank_stack():
    d = np.zeros((2, 2, 16, 16), np.float32)
    d[1, 1, 8, 8] = 100  # (0, 0), the only sampled pattern, is blank
    cy, cx = fp.beam_centers(d)
    assert np.isfinite(cy).all() and (cy == 8).all() and (cx == 8).all()
    P, _ = fp.polar_cube(d, cy, cx, nr=8)
    assert P.sum() == pytest.approx(100)
    with pytest.raises(ValueError, match="no counts"):
        fp.beam_centers(np.zeros((2, 2, 16, 16), np.float32))


def test_polar_cube_checks_centres_and_handles_negative_cx():
    d = np.random.default_rng(0).poisson(5.0, (2, 2, 32, 32)).astype(np.float32)
    c = np.full((2, 2), 16.0)
    with pytest.raises(ValueError, match="finite"):
        fp.polar_cube(d, np.where(np.eye(2, dtype=bool), np.nan, c), c, nr=8)
    with pytest.raises(ValueError, match="shapes"):
        fp.polar_cube(d, c[:, :1], c[:, :1], nr=8)
    with pytest.raises(ValueError, match="even"):
        fp.polar_cube(d, c, c, nr=8, na=71)
    with pytest.raises(ValueError, match="even"):
        fp.PolarTransform((32, 32), na=71)
    neg = np.full((2, 2), -1.0)  # centre left of the detector
    P, _ = fp.polar_cube(d, c, neg, nr=8)
    T = fp.PolarTransform((32, 32), nr=8)
    np.testing.assert_allclose(P[0, 1], T(d[0, 1], 16.0, -1.0), rtol=1e-6)
    assert P.sum() > 0


def test_invalid_value_compared_before_float32_cast():
    f = np.array([[2**32 - 2, 2**32 - 1, 7]], np.uint32)
    out = _clean(f, None, 2**32 - 1)
    assert out[0, 1] == 0 and out[0, 0] > 0 and out[0, 2] == 7


# ----------------------------------------------------------- core and blanks
def test_empty_core_raises_and_constant_core_stays_finite(cube):
    P, _ = cube
    blank = P.copy()
    blank[:, :, 2:8] = 0  # a beam stop over the core radii
    for m in ("harm", "glrt", "peaks"):
        with pytest.raises(ValueError, match="core radii"):
            fp.run_methods(blank, K, BANDS, methods=(m,))
    flat = P.copy()
    flat[:, :, 2:8] = 5.0  # counts, but no variation over the scan
    o = fp.run_methods(flat, K, BANDS, methods=("harm", "glrt", "peaks"))
    for s, _ in o["maps"].values():
        assert np.isfinite(s).all()


def test_zb_features_mode_count(cube):
    P, _ = cube
    assert fp.zb_features(P, n_modes=0).shape == (P.shape[0] * P.shape[1], 2)
    assert fp.zb_features(P, n_modes=3).shape[1] == 5
    with pytest.raises(ValueError, match="n_modes"):
        fp.zb_features(P, n_modes=73)


def test_harmonics_blank_positions_do_not_poison_alpha(cube):
    P, _ = cube
    Q = P.copy()
    Q[:12] = 0  # a blank region wider than the smoothing kernel
    r0, r1 = fp.band_px(K, *BANDS["100"])
    z, ang, alpha = fp.harmonics(Q, r0, r1)
    assert np.isfinite(alpha) and 0.7 < alpha < 1.4
    assert np.isnan(z[:4]).all() and np.isfinite(z[16:]).all()
    assert (ang >= -np.pi / 2).all() and (ang < np.pi / 2).all()


def test_harmonic_angle_is_half_open():
    z, ang = fp.band_z(np.full((1, 1, 2), -1 + 0j), np.ones((1, 1, 2)), 0, 2, 1.0)
    assert ang[0, 0] == pytest.approx(-np.pi / 2)


# ------------------------------------------------------- bins without counts
def test_empty_polar_bin_has_no_weight(cube):
    P, _ = cube
    r0, r1 = fp.band_px(K, *BANDS["100"])
    Q = P.copy()
    Q[:, :, r0 + 3, 10] = 0  # e.g. a masked pixel that empties one bin
    Q[:, :, r0 + 4, [20, 56]] = 0  # both halves of one folded bin
    s0, _ = fp.glrt(P, r0, r1, K)
    s1, _ = fp.glrt(Q, r0, r1, K)
    assert np.percentile(s1, 99) < 1.3 * np.percentile(s0, 99)
    p0, _ = fp.polar_peaks(P, r0, r1)
    p1, _ = fp.polar_peaks(Q, r0, r1)
    assert p1.max() < 1.3 * p0.max()


# ----------------------------------------------------- thresholds and inputs
def test_threshold_and_valid_need_data(cube):
    with pytest.raises(ValueError, match="finite"):
        fp.threshold(np.full(10, -np.inf))
    P, _ = cube
    with pytest.raises(ValueError, match="valid"):
        fp.run_methods(
            P, K, BANDS, methods=("harm",), valid=np.zeros(P.shape[:2], bool)
        )


def test_vdf_of_integer_cube_matches_float(cube):
    P, _ = cube
    r0, r1 = fp.band_px(K, *BANDS["100"])
    a = fp.vdf(P.astype(np.int32), r0, r1)
    b = fp.vdf(P, r0, r1)
    np.testing.assert_array_equal(a[0], b[0])


@pytest.mark.parametrize("sigma", [1.0, 5.0, 8.0])
def test_smoothing_sumw2_matches_interior_var_factor(sigma):
    n = 2 * int(4 * sigma + 1) + 41
    assert fp.smoothing_sumw2(sigma) == pytest.approx(
        np.asarray(var_factor((n, n), sigma))[n // 2, n // 2], rel=1e-9
    )


def test_bad_parameters_are_refused(cube):
    P, npix = cube
    r0, r1 = fp.band_px(K, *BANDS["100"])
    with pytest.raises(ValueError, match="alpha"):
        fp.glrt(P, r0, r1, K, alpha=-1.0)
    with pytest.raises(ValueError, match="arc_deg"):
        fp.glrt(P, r0, r1, K, arc_deg=0.0)
    with pytest.raises(ValueError, match="divide"):
        fp.angle_of_bin(np.arange(5), 5, 36)
    cen, th = fp.injection_grid((6, 6))
    assert cen.shape == (0, 2) and th.shape == (0,)
    with pytest.raises(ValueError, match="radial support"):
        fp.inject(P, npix, K, 5.0, 1.0, np.zeros(1), np.array([[5, 5]]))
    with pytest.raises(ValueError, match="outside"):
        fp.isotropic_level(P, npix, K, 5.0)
    args = (npix, K, 0.61, 500.0, np.zeros(1), np.array([[5, 5]]))
    Q = fp.inject(P.astype(np.uint8), *args)  # no wrap-around above 255
    np.testing.assert_array_equal(Q, fp.inject(P, *args))
    assert Q.dtype == np.float32 and Q.max() > 255


# ------------------------------------------------------------ live detector
def test_live_finish_scores_trailing_row_and_pending_frames():
    data = _frames(10, 6)
    live = fp.LivePairDetector((10, 6), data.shape[2:], nr=24)
    for k in range(9 * 6 + 2):  # rows 0-8 and two frames of row 9
        live.on_image(k, data[k // 6, k % 6])
    assert live.finished_rows == 9
    live.finish({"type": "end"})
    assert live.finished_rows == 10
    o = live.evaluate(1.0, RING, methods=("harm",))
    assert (o["rows"], o["missing"]) == (10, 4)
    # a short scan below start_counts: every frame is pending until finish()
    few = fp.LivePairDetector((2, 2), data.shape[2:], nr=24, start_counts=1e12)
    for k in range(4):
        few.on_image(k, data[0, k])
    assert not few.filled.any()
    few.finish()
    assert few.filled.all() and few.finished_rows == 2
    few.reset()
    assert not few.ended and few.finished_rows == 0


def test_live_evaluate_refuses_rows_without_frames():
    data = _frames(12, 4)
    live = fp.LivePairDetector((12, 4), data.shape[2:], nr=24, center=(23.5, 24.2))
    live.on_image(9 * 4, data[9, 0])  # one late frame: rows 0-8 count as finished
    assert live.finished_rows == 9
    with pytest.raises(ValueError, match="hold no frame"):
        live.evaluate(1.0, RING)
    with pytest.raises(ValueError, match="outside scan"):
        live.add(-1, 0, data[0, 0])


def test_live_on_image_never_raises():
    data = _frames(3, 3)

    def to_yx(i, sx):
        if i == 4:
            raise RuntimeError("bad id")
        return divmod(i, sx)

    live = fp.LivePairDetector((3, 3), data.shape[2:], nr=24, image_id_to_yx=to_yx)
    for k in range(9):
        frame = data[k // 3, k % 3]
        live.on_image(k, frame.ravel() if k == 2 else frame)  # flat: reshaped
    live.on_image(5, np.zeros((3, 3)))  # wrong size
    assert live.bad_frames == 2 and live.filled.sum() == 8 and live.filled[0, 2]


def test_live_worker_pool_matches_serial():
    data = _frames(8, 6)
    sy, sx = data.shape[:2]
    serial = fp.LivePairDetector((sy, sx), data.shape[2:], nr=24)
    pooled = fp.LivePairDetector((sy, sx), data.shape[2:], nr=24)
    pooled.transform._cache_size = 2  # force cache evictions under contention
    for k in range(sy * sx):
        serial.on_image(k, data[k // sx, k % sx])
    # the start centre needs the same frames in both: send them first
    for k in range(4):
        pooled.on_image(k, data[0, k])
    with ThreadPoolExecutor(8) as ex:
        list(
            ex.map(
                lambda k: pooled.on_image(k, data[k // sx, k % sx]), range(4, sy * sx)
            )
        )
    assert pooled.bad_frames == 0 and pooled.filled.all()
    np.testing.assert_allclose(pooled.cube, serial.cube, rtol=1e-6)

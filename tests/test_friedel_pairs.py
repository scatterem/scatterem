"""Friedel-pair detection on synthetic polar cubes.

Detectors must find injected pairs at the right angle, thresholds must hold
their false-alarm rate on pure noise, and the noise of the smoothing must be
exact at the scan edges. Ported from ``oscem`` (tests/test_sced_detect.py),
where the same functions are validated against the published analysis.
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, maximum_filter

import scatterem.reconstruction.crystallography.friedel_pairs as fp
from scatterem.reconstruction.crystallography.friedel_pairs._noise import _wmat
from scatterem.reconstruction.crystallography.friedel_pairs.methods import (
    ALL_METHODS,
    MATCHED,
    METHODS,
)

K = 0.02  # 1/nm per px
BANDS = {"100": (0.52, 0.70), "control": (1.20, 1.40), "control2": (0.85, 1.00)}


def noise_cube(n=40, nr=96, na=72, seed=0):
    """Direct-beam core + isotropic background, Poisson; npix ~ 2 pi r / na."""
    rng = np.random.default_rng(seed)
    r = np.arange(nr)
    npix = np.maximum(2 * np.pi * (r + 0.5) / na, 0.2)[:, None] * np.ones(na)
    lam = (50 * np.exp(-0.5 * (r / 2.0) ** 2) + 0.8 / (1 + (r / 20) ** 2))[:, None]
    lam = lam * npix
    P = rng.poisson(np.broadcast_to(lam, (n, n, nr, na))).astype(np.float32)
    return P, npix


@pytest.fixture(scope="module")
def cube():
    return noise_cube()


def _injected(P, npix, c, seed, theta=None, grid_seed=1, **kw):
    cen, th = fp.injection_grid(P.shape, spacing=7, margin=3, seed=grid_seed)
    th = th if theta is None else theta
    A = c * fp.isotropic_level(P, npix, K, 0.61)
    Q = fp.inject(P, npix, K, 0.61, A, th, cen, rng=np.random.default_rng(seed), **kw)
    return Q, cen, th


def test_threshold_false_alarm_on_noise(cube):
    P, _ = cube
    o = fp.run_methods(P, K, BANDS, fa=0.05)
    for m in METHODS:
        # pure noise: both reflection-free bands obey the control threshold;
        # two-sided, so a constant or a dead score does not pass
        assert 0.01 < o["frac"][m]["control2"] < 0.15, (m, o["frac"][m])
        assert 0.01 < o["frac"][m]["100"] < 0.15, (m, o["frac"][m])
    assert 0.5 < o["alpha"]["100"] < 2.0


def test_run_methods_rejects_missing_control_and_unknown_method(cube):
    P, _ = cube
    with pytest.raises(ValueError, match="control band"):
        fp.run_methods(P, K, {"100": BANDS["100"]})
    with pytest.raises(ValueError, match="unknown method"):
        fp.run_methods(P[:8, :8], K, BANDS, methods=("nope",))


def test_injection_recovered_at_right_angle(cube):
    P, npix = cube
    Q, cen, th = _injected(P, npix, 3.0, 3)
    o = fp.run_methods(Q, K, BANDS)
    rec, aerr = fp.recovery(o, "100", cen, th)
    for m in ("harm", "glrt"):
        assert rec[m] > 0.8, (m, rec)
        assert aerr[m] < 10, (m, aerr)
    ag = fp.agreement(o, "100")
    both, within = ag["100:harm-glrt"]
    assert both > 0.01 and within > 0.9


def test_injection_benchmark_baseline_subtracted(cube, caplog):
    P, npix = cube
    caplog.set_level("INFO", logger="scatterem")
    res = fp.injection_benchmark(
        P, npix, K, BANDS, band="100", levels=(0.0, 3.0), methods=("harm", "glrt")
    )
    for m in ("harm", "glrt"):
        assert abs(res["0.0"]["recovery"][m]) < 1e-12  # level 0 = uninjected cube
        assert res["3.0"]["recovery"][m] > 0.7
    assert res["n_blocks"] == 25
    assert "injection 3.0 x A0" in caplog.text


def test_vdf_recovers_injection_at_sector_angle(cube):
    """30-deg sectors: every pair found, angle error ~ uniform over +-15 deg."""
    P, npix = cube
    Q, cen, th = _injected(P, npix, 3.0, 3)
    o = fp.run_methods(Q, K, BANDS, methods=("vdf",))
    rec, rms = fp.recovery(o, "100", cen, th, tol_deg=20)
    assert rec["vdf"] > 0.9, rec
    assert rms["vdf"] is not None and rms["vdf"] < 12, rms
    s, a = o["maps"][("vdf", "100")]
    sectors = fp.angle_of_bin(np.arange(6), 6, 36)
    assert np.isin(np.round(a, 12), np.round(sectors, 12)).all()


def test_bands_beyond_the_cube_are_refused(cube):
    P, _ = cube
    small = P[:8, :8, :50]  # 50 px = 1.0 1/nm: the control band is outside
    with pytest.raises(ValueError, match="band 'control'"):
        fp.run_methods(small, K, BANDS, methods=("harm",))
    ok = {"100": BANDS["100"], "control": (0.85, 0.96)}  # px [42, 49) < 50
    fp.run_methods(small, K, ok, methods=("harm",))
    with pytest.raises(ValueError, match="nr - 2"):
        fp.run_methods(small, K, ok, methods=("peaks",))
    with pytest.raises(ValueError, match="exceeds nr"):
        fp.polar_peaks(small, 42, 49)
    with pytest.raises(ValueError, match="non-empty"):
        fp.run_methods(small, K, {"control": (0.9, 0.5)}, methods=("harm",))


def test_glrt2_finds_second_pair(cube):
    P, npix = cube
    Q, cen, _ = _injected(P, npix, 4.0, 4, theta=np.full(25, -0.6), grid_seed=2)
    Q, _, _ = _injected(Q, npix, 4.0, 5, theta=np.full(25, 0.6), grid_seed=2)
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    c0, c1 = fp.band_px(K, 1.20, 1.40)
    X = fp.zb_features(Q)
    s1, a1, s2, a2 = fp.glrt2(Q, r0, r1, K, X=X)
    thr = fp.threshold(fp.glrt2(Q, c0, c1, K, X=X)[0])
    i, j = cen[:, 0], cen[:, 1]
    assert ((s1[i, j] > thr) & (s2[i, j] > thr)).mean() > 0.7
    found = np.sort(np.stack([a1[i, j], a2[i, j]]), 0)
    assert np.median(np.abs(found[0] + 0.6)) < np.radians(6)
    assert np.median(np.abs(found[1] - 0.6)) < np.radians(6)


def test_angle_conventions():
    assert fp.angle_error(np.pi / 2 - 0.01, -np.pi / 2 + 0.01) == pytest.approx(0.02)
    a = fp.angle_of_bin(np.arange(36), 36)
    assert a.min() >= -np.pi / 2 and a.max() < np.pi / 2
    assert len(np.unique(np.round(a, 9))) == 36
    assert fp.band_px(0.02, 0.52, 0.70) == (26, 36)
    x = np.arange(8.0)
    np.testing.assert_array_equal(fp.fold(x), [4, 6, 8, 10])


def test_separation_deg_on_grid():
    nf = 36
    j1, j2 = np.repeat(np.arange(nf), nf), np.tile(np.arange(nf), nf)
    a1, a2 = fp.angle_of_bin(j1, nf, nf), fp.angle_of_bin(j2, nf, nf)
    sep = fp.separation_deg(a1, a2)
    assert set(np.unique(sep)) == set(np.arange(0, 95, 5.0))
    counts = {s: int((sep == s).sum()) for s in np.arange(5, 95, 5.0)}
    assert all(c == 2 * nf for s, c in counts.items() if s < 90)
    assert counts[90.0] == nf
    # an edge at exactly 30 deg: rounded separations stay put, float degrees do not
    edges = [27.5, 30.0, 32.5]
    assert np.histogram(sep, bins=edges)[0][1] == 2 * nf
    assert np.histogram(np.degrees(fp.angle_error(a1, a2)), bins=edges)[0][1] < 2 * nf
    for g in (0.0, -5.0, 7.0):
        with pytest.raises(ValueError):
            fp.separation_deg(a1, a2, grid_deg=g)


# ------------------------------------------------------------- matched references
def _peaks_published(P, r0, r1, core=(2, 8)):
    """Frozen copy of the published peak finder, the reference for sigma = 0."""
    nf = P.shape[-1] // 2
    lo = max(r0 - 2, 0)
    pf = fp.fold(P[:, :, lo : r1 + 2]).astype(np.float64)
    corec = P[:, :, core[0] : core[1]].sum((2, 3))
    kk = corec / corec.mean()
    ref = pf.reshape(-1, *pf.shape[2:]).mean(0)
    res = pf - kk[..., None, None] * ref
    modes = ["nearest", "nearest", "nearest", "wrap"]
    res = gaussian_filter(res, (0, 0, 1.0, 2.0), mode=modes)
    zz = res / np.sqrt(np.maximum(kk[..., None, None] * ref, 1e-6))
    loc = zz == maximum_filter(zz, size=(1, 1, 3, 3), mode=modes)
    inb = np.zeros(zz.shape[2], bool)
    inb[r0 - lo : r0 - lo + (r1 - r0)] = True
    zz = np.where(loc & inb[None, None, :, None], zz, -np.inf)
    flat = zz.reshape(*zz.shape[:2], -1)
    return flat.max(-1), fp.angle_of_bin(flat.argmax(-1) % nf, nf, nf)


def test_matched_variants_false_alarm_on_noise(cube):
    P, _ = cube
    o = fp.run_methods(P, K, BANDS, fa=0.05, methods=MATCHED)
    for m in ("vdf_n", "glrt_mw"):
        # two-sided: a constant or a dead score must not pass
        assert 0.01 < o["frac"][m]["control2"] < 0.15, (m, o["frac"][m])
        assert 0.01 < o["frac"][m]["100"] < 0.15, (m, o["frac"][m])
    # the pooled peak threshold does not transfer to other count levels
    assert o["frac"]["peaks_s1"]["control2"] < 0.15
    assert o["frac"]["peaks_s1"]["100"] < 0.15
    assert set(o["thr"]) == set(MATCHED)


def test_vdf_noise_unit_scale_on_poisson(cube):
    """Interior scores follow the max of six standardised multinomial fractions."""
    P, _ = cube
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    s, _ = fp.vdf_noise(P, r0, r1, alpha=1.0)
    rng = np.random.default_rng(0)
    T = 1e5
    v = rng.multinomial(int(T), [1 / 6] * 6, size=100_000) / T
    ref = np.median(((v - 1 / 6) / np.sqrt((1 / 6) * (5 / 6) / T)).max(1))
    assert np.median(s[3:-3, 3:-3]) == pytest.approx(ref, rel=0.15)
    s4, _ = fp.vdf_noise(P, r0, r1, alpha=4.0)
    np.testing.assert_allclose(s4, s / 2, rtol=1e-12)
    with pytest.raises(ValueError):
        fp.vdf_noise(P, r0, r1, alpha=0.0)


def test_vdf_noise_empty_sector_stays_finite(cube):
    P, _ = cube
    Q = P.copy()
    Q[..., :6] = 0  # bins 0-5 and their Friedel mates 36-41: one empty sector
    Q[..., 36:42] = 0
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    s, a = fp.vdf_noise(Q, r0, r1)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    assert not np.any(np.isclose(a, fp.angle_of_bin(0, 6, 36)))
    s0, _ = fp.vdf_noise(np.zeros_like(P[:4, :4]), r0, r1)
    np.testing.assert_array_equal(s0, 0.0)


def test_matched_variants_recover_injection(cube):
    P, npix = cube
    Q, cen, th = _injected(P, npix, 3.0, 3)
    o = fp.run_methods(Q, K, BANDS, methods=ALL_METHODS)
    rec, _ = fp.recovery(o, "100", cen, th)
    assert rec["vdf_n"] >= rec["vdf"] and rec["vdf_n"] > 0.6, rec
    assert rec["glrt_mw"] > 0.8, rec
    # pooling lifts the peak finder: per pattern it misses a third at 1 x A0
    Q1, _, _ = _injected(P, npix, 1.0, 3)
    o1 = fp.run_methods(Q1, K, BANDS, methods=("peaks", "peaks_s1"))
    rec1, _ = fp.recovery(o1, "100", cen, th)
    assert rec1["peaks_s1"] > 0.9 and rec1["peaks"] < 0.8, rec1


def test_peaks_sigma0_is_published_version(cube):
    P, _ = cube
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    s_ref, a_ref = _peaks_published(P, r0, r1)
    for kw in ({}, {"sigma": 0.0}):
        s, a = fp.polar_peaks(P, r0, r1, **kw)
        np.testing.assert_array_equal(s, s_ref)
        np.testing.assert_array_equal(a, a_ref)
    s1, _ = fp.polar_peaks(P, r0, r1, sigma=1.0)
    assert not np.allclose(s1, s_ref)


def test_glrt_multi_reproduces_glrt(cube):
    P, npix = cube
    Q, _, _ = _injected(P, npix, 2.0, 6)
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    X = fp.zb_features(Q)
    widths = (8.0, 12.0, 20.0)
    L, J = fp.glrt_multi(Q, r0, r1, K, alpha=1.7, widths=widths, X=X)
    assert L.shape == Q.shape[:2] + (3,)
    nf = Q.shape[-1] // 2
    for k, wd in enumerate(widths):
        s, a = fp.glrt(Q, r0, r1, K, alpha=1.7, X=X, arc_deg=wd)
        np.testing.assert_allclose(np.sqrt(L[..., k]), s, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(fp.angle_of_bin(J[..., k], nf, nf), a)
    o = fp.run_methods(Q, K, BANDS, methods=("glrt", "glrt_mw"), widths=(12.0,))
    g, gm = o["maps"][("glrt", "100")], o["maps"][("glrt_mw", "100")]
    np.testing.assert_allclose(gm[0], g[0], rtol=1e-12)
    np.testing.assert_array_equal(gm[1], g[1])


@pytest.mark.parametrize("widths", [(), (0.0,), (-8.0,), (12.0, 90.0)])
def test_glrt_multi_rejects_bad_widths(cube, widths):
    P, _ = cube
    with pytest.raises(ValueError):
        fp.glrt_multi(P[:2, :2], 30, 40, K, widths=widths, X=np.ones((4, 1)))


def test_zb_features_rejects_bad_sectors(cube):
    P, _ = cube
    with pytest.raises(ValueError, match="must divide"):
        fp.zb_features(P[:4, :4], n_sectors=7)


def test_glrt_multi_estimates_arc_width(cube):
    P, npix = cube
    widths = (6.0, 12.0, 24.0)
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    for k, wd in enumerate(widths):
        Q, cen, _ = _injected(P, npix, 6 * 12.0 / wd, 7, arc_deg=wd)
        L, _ = fp.glrt_multi(Q, r0, r1, K, alpha=1.0, widths=widths)
        best = L[cen[:, 0], cen[:, 1]].argmax(-1)
        assert np.mean(best == k) > 0.6, (wd, np.bincount(best, minlength=3))


# ------------------------------------------------------------- smoothing variance
def test_var_factor_interior_edge_corner():
    V = fp.var_factor((30, 40), 1.0)
    s = fp.smoothing_sumw2(1.0)
    assert V.shape == (30, 40)
    np.testing.assert_allclose(V[10:-10, 10:-10], s, rtol=1e-12)
    assert V[15, 0] / s == pytest.approx(1.95, abs=0.01)
    assert V[0, 0] / s == pytest.approx(3.81, abs=0.01)
    assert fp.var_factor((30, 40), 1.0, exact=False) == s
    np.testing.assert_array_equal(fp.var_factor((5, 6), 0.0), 1.0)
    # brute force: variance of the smoothed field = sum of squared weights
    eye = np.eye(30 * 40)
    W = np.stack(
        [
            gaussian_filter(eye[i].reshape(30, 40), 1.0, mode="nearest").ravel()
            for i in range(1200)
        ]
    )
    np.testing.assert_allclose((W**2).sum(0).reshape(30, 40), V, rtol=1e-10)


def test_exact_var_removes_edge_false_alarms(cube):
    """With the interior variance the 1-px rim collects most false alarms."""
    P, _ = cube
    rim = np.ones(P.shape[:2], bool)
    rim[1:-1, 1:-1] = False
    bands = {"control2": BANDS["control2"], "control": BANDS["control"]}
    ms = ("vdf_n", "peaks_s1", "glrt")
    for exact, lo, hi in ((False, 0.4, 1.0), (True, 0.0, 0.25)):
        o = fp.run_methods(P, K, bands, fa=0.05, methods=ms, exact_var=exact)
        for m in ms:
            det = o["maps"][(m, "control")][0] > o["thr"][m]
            share = det[rim].sum() / max(det.sum(), 1)
            assert lo <= share <= hi, (exact, m, share, rim.mean())


def test_peaks_pooled_variance_uses_neighbour_counts(cube):
    """A pattern at 2 % of the dose among normal ones is not a detection."""
    P, _ = cube
    Q = P.copy()
    Q[20, 20] = np.random.default_rng(5).poisson(P.mean((0, 1)) * 0.02)
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    s_old, _ = fp.polar_peaks(Q, r0, r1, sigma=1.0, exact_var=False)
    s_new, _ = fp.polar_peaks(Q, r0, r1, sigma=1.0)
    others = np.delete(s_new.ravel(), 20 * Q.shape[1] + 20)
    assert s_old[20, 20] == s_old.max() and s_old[20, 20] > 5 * np.median(s_old)
    assert s_new[20, 20] < others.max()
    kk = Q[:, :, 2:8].sum((2, 3))
    kk = kk / kk.mean()
    g = np.zeros((9, 9))
    g[4, 4] = 1
    g = gaussian_filter(g, 1.0)
    kv = (g**2 * kk[16:25, 16:25]).sum()
    my2, mx2 = _wmat(Q.shape[0], 1.0) ** 2, _wmat(Q.shape[1], 1.0) ** 2
    assert (my2 @ kk @ mx2.T)[20, 20] == pytest.approx(kv, rel=1e-9)


def test_exact_var_false_is_interior_scalar(cube):
    P, _ = cube
    r0, r1 = fp.band_px(K, 0.52, 0.70)
    X = fp.zb_features(P)
    a, _ = fp.glrt(P, r0, r1, K, alpha=1.7, X=X)
    b, _ = fp.glrt(P, r0, r1, K, alpha=1.7, X=X, exact_var=False)
    np.testing.assert_allclose(a[5:-5, 5:-5], b[5:-5, 5:-5], rtol=1e-10)
    assert (b[0, 1:-1] > a[0, 1:-1]).all()

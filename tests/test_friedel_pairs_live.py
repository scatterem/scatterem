"""Polar transform, beam centres, noise references and the live detector."""

import numpy as np
import pytest

import scatterem.reconstruction.crystallography.friedel_pairs as fp

K = 0.02  # 1/nm per px
BANDS = {"100": (0.52, 0.70), "control": (1.20, 1.40)}


def _poisson_cube(n=40, nr=96, na=72, seed=0, modulate=None):
    rng = np.random.default_rng(seed)
    r = np.arange(nr)
    npix = np.maximum(2 * np.pi * (r + 0.5) / na, 0.2)[:, None] * np.ones(na)
    lam = (50 * np.exp(-0.5 * (r / 2.0) ** 2) + 0.8 / (1 + (r / 20) ** 2))[:, None]
    lam = np.broadcast_to(lam * npix, (n, n, nr, na))
    if modulate is not None:
        lam = lam * modulate(rng, n, nr, na)
    return rng.poisson(lam).astype(np.float32), npix


def _three_fold(rng, n, nr, na):
    """Random-phase three-fold modulation of 10 % at radii 20-40 px only.

    Outside the direct-beam core, so the core model cannot remove it (like the
    spike star of a filtered scan).
    """
    phi = fp.phi_bins(na)
    ph = rng.uniform(0, 2 * np.pi, (n, n, 1, 1))
    r = np.arange(nr)[None, None, :, None]
    amp = 0.1 * ((r >= 20) & (r < 40))
    return 1 + amp * np.cos(3 * phi[None, None, None, :] - ph)


@pytest.fixture(scope="module")
def noise():
    return _poisson_cube()


def test_noise_factor_odd_orders_agree_on_poisson(noise):
    P, _ = noise
    r0, r1 = fp.band_px(K, *BANDS["100"])
    prep = fp.harmonic_prep(P, orders=(2, 3, 5, 7))
    sw = fp.var_factor(P.shape[:2], 1.0)
    al = {m: fp.noise_factor(prep, r0, r1, sw, (m,)) for m in (3, 5, 7)}
    for m, a in al.items():
        assert 0.8 < a < 1.25, (m, al)
    both = fp.noise_factor(prep, r0, r1, sw, (5, 7))
    assert both == pytest.approx((al[5] + al[7]) / 2)
    for bad in ((), (2,), (3, 4)):
        with pytest.raises(ValueError, match="odd"):
            fp.noise_factor(prep, r0, r1, sw, bad)


def test_three_fold_artefact_inflates_only_alpha3():
    """A three-fold component raises alpha_3, not alpha_5/7; (5, 7) then scores higher."""
    P, _ = _poisson_cube(modulate=_three_fold)
    r0, r1 = fp.band_px(K, *BANDS["100"])
    z3, a3, al3 = fp.harmonics(P, r0, r1)
    z57, a57, al57 = fp.harmonics(P, r0, r1, noise_orders=(5, 7))
    assert al3 > 2 * al57 and 0.8 < al57 < 1.3, (al3, al57)
    np.testing.assert_allclose(z57, z3 * np.sqrt(al3 / al57), rtol=1e-12)
    np.testing.assert_array_equal(a3, a57)
    o = fp.run_methods(P, K, BANDS, methods=("harm", "glrt"), noise_orders=(5, 7))
    assert o["alpha"]["100"] == pytest.approx(al57)


def test_harmonics_default_prep_matches_explicit(noise):
    P, _ = noise
    r0, r1 = fp.band_px(K, *BANDS["100"])
    prep = fp.harmonic_prep(P, fp.HarmonicParams(), orders=(2, 3))
    a = fp.harmonics(P, r0, r1, prep=prep)
    b = fp.harmonics(P, r0, r1)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[2] == b[2]
    c = fp.harmonics(P, r0, r1, prep=fp.harmonic_prep(P, zb_model=False))
    assert not np.allclose(c[0], a[0])


def test_antisymmetric_glrt_is_a_null_on_poisson(noise):
    """Pair and antisymmetric GLRT have nearly the same null (coarse check; the
    measured ratio is tested in test_antisymmetric_null_ratio_and_calibration)."""
    P, _ = noise
    r0, r1 = fp.band_px(K, *BANDS["100"])
    X = fp.zb_features(P)
    sp, _ = fp.glrt(P, r0, r1, K, alpha=1.0, X=X)
    sa, aa = fp.glrt_antisymmetric(P, r0, r1, K, alpha=1.0, X=X)
    t = fp.threshold(sp, fa=0.05)
    assert 0.02 < (sa > t).mean() < 0.09
    assert np.all(np.abs(aa) <= np.pi / 2)


def test_antisymmetric_glrt_ignores_friedel_pairs_sees_single_arcs(noise):
    P, npix = noise
    cen, th = fp.injection_grid(P.shape, seed=1)
    A = 4 * fp.isotropic_level(P, npix, K, 0.61)
    Q = fp.inject(P, npix, K, 0.61, A, th, cen, rng=np.random.default_rng(3))
    r0, r1 = fp.band_px(K, *BANDS["100"])
    X = fp.zb_features(Q)
    sp, _ = fp.glrt(Q, r0, r1, K, alpha=1.0, X=X)
    sa, _ = fp.glrt_antisymmetric(Q, r0, r1, K, alpha=1.0, X=X)
    c0, c1 = fp.band_px(K, *BANDS["control"])
    t = fp.threshold(fp.glrt(Q, c0, c1, K, alpha=1.0, X=X)[0])
    i, j = cen[:, 0], cen[:, 1]
    assert (sp[i, j] > t).mean() > 0.9
    assert (sa[i, j] > t).mean() < 0.2  # a centrosymmetric pair does not project
    # one arc without its Friedel mate (e.g. a tilted crystallite) does
    one = Q.copy()
    na = Q.shape[-1]
    one[..., : na // 2] = P[..., : na // 2]  # remove the half 180-360 deg
    sa1, _ = fp.glrt_antisymmetric(one, r0, r1, K, alpha=1.0, X=X)
    assert np.median(sa1[i, j]) > np.median(sa[i, j]) + 2


def test_antisymmetric_sign_and_rotation(noise):
    """A 180-deg rotation swaps the two signs; the both-sign rate is invariant."""
    P, npix = noise
    cen, th = fp.injection_grid(P.shape, seed=1)
    Q = fp.inject(P, npix, K, 0.61, 4 * fp.isotropic_level(P, npix, K, 0.61), th, cen)
    one = Q.copy()
    one[..., :36] = P[..., :36]  # single arcs, one half of the directions
    rot = np.roll(one, 36, axis=-1)
    r0, r1 = fp.band_px(K, *BANDS["100"])
    kw = dict(alpha=1.0, X=fp.zb_features(one))
    sp, _ = fp.glrt_antisymmetric(one, r0, r1, K, sign=1, **kw)
    sm, _ = fp.glrt_antisymmetric(one, r0, r1, K, sign=-1, **kw)
    rp, _ = fp.glrt_antisymmetric(rot, r0, r1, K, sign=1, **kw)
    np.testing.assert_allclose(rp, sm, rtol=1e-9, atol=1e-9)
    t = 3.5
    f1 = fp.antisymmetric_false_alarm(one, r0, r1, K, t, **kw)
    f2 = fp.antisymmetric_false_alarm(rot, r0, r1, K, t, **kw)
    assert f1 == pytest.approx(f2)
    assert f1 == pytest.approx(((sp > t).mean() + (sm > t).mean()) / 2)
    with pytest.raises(ValueError, match="sign"):
        fp.glrt_antisymmetric(one, r0, r1, K, sign=0, **kw)
    with pytest.raises(ValueError, match="min_order"):
        fp.glrt_antisymmetric(one, r0, r1, K, min_order=40, **kw)


def test_antisymmetric_estimate_matches_true_false_alarms(noise):
    """In a band with pairs the estimate is close to the rate on the same noise."""
    P, npix = noise
    r0, r1 = fp.band_px(K, *BANDS["100"])
    X = fp.zb_features(P)
    sp, _ = fp.glrt(P, r0, r1, K, alpha=1.0, X=X)
    t = fp.threshold(sp, fa=0.05)  # true rate on the noise: 0.05
    cen, th = fp.injection_grid(P.shape, seed=1)
    A = 4 * fp.isotropic_level(P, npix, K, 0.61)
    Q = fp.inject(P, npix, K, 0.61, A, th, cen, rng=np.random.default_rng(3))
    est = fp.antisymmetric_false_alarm(Q, r0, r1, K, t, alpha=1.0, X=fp.zb_features(Q))
    assert 0.02 < est < 0.09, est
    assert (fp.glrt(Q, r0, r1, K, alpha=1.0)[0] > t).mean() > 0.15  # pairs found


def test_antisymmetric_null_ratio_and_calibration():
    """Ratio of the in-band estimate to the true pair rate on Poisson noise.

    Mean of 6 cubes (60 x 60) at the 5 % control-band threshold: about 1.0
    for min_order=3 and 1.2 for min_order=5 (conservative); the control-band
    calibration brings min_order=5 back to about 1 (null.py docstring).
    """
    r0, r1 = fp.band_px(K, *BANDS["100"])
    c0, c1 = fp.band_px(K, *BANDS["control"])
    raw3, raw5, cal5 = [], [], []
    for seed in range(6):
        P, _ = _poisson_cube(n=60, seed=seed)
        X = fp.zb_features(P)
        t = fp.threshold(fp.glrt(P, c0, c1, K, alpha=1.0, X=X)[0], fa=0.05)
        true = (fp.glrt(P, r0, r1, K, alpha=1.0, X=X)[0] > t).mean()
        kw = {"alpha": 1.0, "X": X}
        raw3.append(
            fp.antisymmetric_false_alarm(P, r0, r1, K, t, min_order=3, **kw) / true
        )
        raw5.append(
            fp.antisymmetric_false_alarm(P, r0, r1, K, t, min_order=5, **kw) / true
        )
        cal5.append(
            fp.antisymmetric_false_alarm(
                P, r0, r1, K, t, min_order=5, control=(c0, c1), **kw
            )
            / true
        )
    assert 0.9 < np.mean(raw3) < 1.1, raw3
    assert 1.1 < np.mean(raw5) < 1.35, raw5
    assert 0.9 < np.mean(cal5) < 1.15, cal5
    assert abs(np.mean(cal5) - 1) < abs(np.mean(raw5) - 1)
    with pytest.raises(ValueError, match="control band"):
        fp.antisymmetric_false_alarm(P, r0, r1, K, 1e9, control=(c0, c1), **kw)


def test_agreement_counts_valid_positions_only(noise):
    """agreement uses the population of run_methods' frac (the valid mask)."""
    P, _ = noise
    P = P.copy()
    valid = np.ones(P.shape[:2], bool)
    valid[:5] = False
    P[:5] *= 3.0  # invalid rows with an inflated signal must not count
    out = fp.run_methods(P, K, BANDS, methods=("harm", "glrt"), valid=valid)
    np.testing.assert_array_equal(out["valid"], valid)
    (s1, _), (s2, _) = out["maps"][("harm", "100")], out["maps"][("glrt", "100")]
    both = (s1 > out["thr"]["harm"]) & (s2 > out["thr"]["glrt"])
    got = fp.agreement(out, "100")["100:harm-glrt"][0]
    assert got == pytest.approx(both[valid].mean())


def test_harmonic_prep_on_memmap_matches_array(noise, tmp_path):
    """The row-wise prep gives the same anisotropies for a memory map."""
    P, _ = noise
    mm = np.lib.format.open_memmap(tmp_path / "p.npy", "w+", np.float32, P.shape)
    mm[:] = P
    a = fp.harmonic_prep(P, orders=(2, 3))
    b = fp.harmonic_prep(mm, orders=(2, 3))
    for m in (2, 3):
        np.testing.assert_array_equal(a.anis[m], b.anis[m])


def test_antisymmetric_min_order_5_ignores_three_fold_artefact():
    """With m = 3 kept a three-fold artefact inflates the estimate; m >= 5 not."""
    P, _ = _poisson_cube(modulate=_three_fold)
    r0, r1 = fp.band_px(K, *BANDS["100"])
    _, _, al57 = fp.harmonics(P, r0, r1, noise_orders=(5, 7))
    X = fp.zb_features(P)
    sp, _ = fp.glrt(P, r0, r1, K, alpha=al57, X=X)
    t = fp.threshold(sp, fa=0.05)  # no pairs: the true rate is 0.05
    kw = dict(alpha=al57, X=X)
    f3 = fp.antisymmetric_false_alarm(P, r0, r1, K, t, min_order=3, **kw)
    f5 = fp.antisymmetric_false_alarm(P, r0, r1, K, t, min_order=5, **kw)
    assert f3 > 0.15, f3
    assert 0.02 < f5 < 0.09, f5


# ------------------------------------------------------------- polar transform
def _stack(sy=6, sx=7, q=64, seed=0):
    rng = np.random.default_rng(seed)
    qi, qj = np.indices((q, q))
    data = np.empty((sy, sx, q, q), np.float32)
    cy = 32.3 + 0.3 * np.sin(np.arange(sy))[:, None] * np.ones((1, sx))
    cx = 31.6 + 0.2 * np.arange(sx)[None, :] * np.ones((sy, 1))
    for i in range(sy):
        for j in range(sx):
            rr = np.hypot(qi - cy[i, j], qj - cx[i, j])
            t = np.arctan2(qi - cy[i, j], qj - cx[i, j])
            ring = (
                20
                * np.exp(-0.5 * ((rr - 15) / 2) ** 2)
                * (1 + np.cos(2 * (t - 0.4 * j)))
            )
            data[i, j] = rng.poisson(2000 * np.exp(-0.5 * (rr / 2) ** 2) + ring + 1)
    return data, cy, cx


def test_beam_centers_and_polar_cube_sums():
    data, cy, cx = _stack()
    ey, ex = fp.beam_centers(data, sample_step=2)
    # thresholded centroid: ~0.1 px pixelation bias
    assert np.abs(ey - cy).max() < 0.2 and np.abs(ex - cx).max() < 0.2
    P, npix = fp.polar_cube(data, ey, ex, nr=30)
    assert P.shape == (6, 7, 30, 72) and P.dtype == np.float32
    q = data.shape[-1]
    qi, qj = np.indices((q, q))
    for i, j in ((0, 0), (3, 5)):
        rr = np.hypot(qi - np.round(ey[i, j] * 4) / 4, qj - np.round(ex[i, j] * 4) / 4)
        r0 = np.floor(rr).astype(int)
        f = rr - r0
        S = np.zeros(int(rr.max()) + 2)
        np.add.at(S, r0.ravel(), (data[i, j] * (1 - f)).ravel())
        np.add.at(S, (r0 + 1).ravel(), (data[i, j] * f).ravel())
        np.testing.assert_allclose(P[i, j].sum(-1), S[:30], rtol=1e-4)
    # the two-fold harmonic follows the ring rotation 0.4 rad per column
    C = (P[..., 13:18, :] @ np.exp(2j * fp.phi_bins(72))).sum(-1)
    ang = 0.5 * np.angle(C)
    np.testing.assert_allclose(
        fp.angle_error(ang, 0.4 * np.arange(7)[None, :]), 0, atol=np.radians(3)
    )
    assert npix.sum() == pytest.approx(
        np.sum(np.hypot(qi - 32, qj - 32) < 29.5), rel=0.02
    )


def test_polar_cube_memmap_and_transform_agree(tmp_path):
    data, cy, cx = _stack(3, 4)
    P, _ = fp.polar_cube(data, cy, cx, nr=30, out=tmp_path / "p.npy")
    T = fp.PolarTransform(data.shape[2:], nr=30, cache_size=2)
    for i in range(3):
        for j in range(4):
            np.testing.assert_allclose(
                T(data[i, j], cy[i, j], cx[i, j]), P[i, j], rtol=1e-5, atol=1e-3
            )
    assert len(T._cache) == 2
    np.testing.assert_array_equal(np.load(tmp_path / "p.npy", mmap_mode="r"), P)


# ------------------------------------------------------------- live detector
def _live_stack(sy=12, sx=10, q=64, seed=1):
    """Ring at r = 15 with a Friedel pair at a per-column angle, drifting centre."""
    rng = np.random.default_rng(seed)
    qi, qj = np.indices((q, q))
    data = np.empty((sy, sx, q, q), np.float32)
    for i in range(sy):
        for j in range(sx):
            c = (31.0 + 0.05 * i, 32.0 - 0.04 * j)
            rr, t = np.hypot(qi - c[0], qj - c[1]), np.arctan2(qi - c[0], qj - c[1])
            pair = (
                6.0 * np.exp(-0.5 * ((rr - 15) / 1.5) ** 2) * np.cos(t - 0.3 * j) ** 8
            )
            data[i, j] = rng.poisson(500 * np.exp(-0.5 * (rr / 2) ** 2) + 2 + pair)
    return data


def test_live_detector_matches_batch():
    data = _live_stack()
    sy, sx = data.shape[:2]
    live = fp.LivePairDetector((sy, sx), data.shape[2:], nr=30)
    ids = np.random.default_rng(0).permutation(sy * sx)
    first = ids[ids // sx < 9]  # rows 0-8 complete, out of order
    for k in first:
        live.on_image(int(k), data[k // sx, k % sx])
    live.on_image(sy * sx + 5, data[0, 0])  # out of range: counted, skipped
    live.on_image(3, data[0, 0, :10])  # wrong shape: counted, skipped
    live.add(9, 3, data[9, 3])  # row 9 started, nothing after it
    assert live.finished_rows == 9
    assert live.filled.sum() == 9 * sx + 1
    assert (live.out_of_range, live.bad_frames) == (1, 1)
    truth_y = 31.0 + 0.05 * np.arange(9)[:, None] * np.ones((1, sx))
    assert np.abs(live.cy[:9] - truth_y).max() < 0.2
    P, _ = fp.polar_cube(data[:9], live.cy[:9], live.cx[:9], nr=30)
    np.testing.assert_allclose(live.cube[:9], P, rtol=1e-5, atol=1e-3)
    bands = {"ring": (13, 18), "control": (22, 27)}
    o = live.evaluate(1.0, bands, methods=("harm", "glrt"))
    ref = fp.run_methods(np.array(live.cube[:9]), 1.0, bands, methods=("harm", "glrt"))
    assert (o["rows"], o["missing"]) == (9, 0)
    for key, (s, a) in ref["maps"].items():
        np.testing.assert_array_equal(o["maps"][key][0], s)
        np.testing.assert_array_equal(o["maps"][key][1], a)
    assert o["thr"] == ref["thr"]
    z, ang = o["maps"][("harm", "ring")]
    err = fp.angle_error(ang, 0.3 * np.arange(sx)[None, :])
    # neighbouring columns differ by 17 deg; the smoothing mixes them
    assert np.median(np.degrees(err)) < 8


def test_live_detector_survives_dropped_frames():
    data = _live_stack()
    sy, sx = data.shape[:2]
    live = fp.LivePairDetector((sy, sx), data.shape[2:], nr=30)
    dropped = {3 * sx + 4, 5 * sx}  # row 3 col 4, row 5 col 0
    for k in range(10 * sx):  # rows 0-9
        if k not in dropped:
            live.on_image(k, data[k // sx, k % sx])
    assert live.finished_rows == 10
    bands = {"ring": (13, 18), "control": (22, 27)}
    o = live.evaluate(1.0, bands, methods=("harm",))
    assert (o["rows"], o["missing"]) == (10, 2)
    z, _ = o["maps"][("harm", "ring")]
    assert np.isnan(z[3, 4]) and np.isnan(z[5, 0])
    assert np.isfinite(np.delete(z.ravel(), [3 * sx + 4, 5 * sx])).all()
    # thresholds and fractions leave the filled-in positions out
    ok = ~o["missing_mask"]
    zc = o["maps"][("harm", "control")][0]
    assert o["thr"]["harm"] == fp.threshold(zc[ok])


def test_live_detector_guards(tmp_path):
    data = _live_stack(4, 3)
    live = fp.LivePairDetector(
        (4, 3),
        data.shape[2:],
        nr=30,
        center=(31.0, 32.0),
        image_id_to_yx=lambda i, sx: (i % 4, i // 4),  # column-major ids
        out=tmp_path / "live.npy",
    )
    with pytest.raises(ValueError, match="frame shape"):
        live.add(0, 0, data[0, 0, :10])
    for k in range(4):
        live.on_image(k, data[k, 0])
    assert live.filled[:, 0].all() and not live.filled[:, 1:].any()
    assert live.finished_rows == 3  # the last row is neither full nor followed
    with pytest.raises(ValueError, match="finished rows"):
        live.evaluate(1.0, {"ring": (13, 18), "control": (22, 27)})
    blank = np.zeros(data.shape[2:], np.float32)
    live.add(0, 1, blank)  # no counts: falls back to the start centre
    assert (live.cy[0, 1], live.cx[0, 1]) == (31.0, 32.0)
    live.reset()
    assert not live.filled.any() and live.bad_frames == 0
    assert not np.asarray(live.cube).any()
    live.on_image(0, data[0, 0])  # the next series starts from scratch
    assert live.filled.sum() == 1


def test_live_start_centre_ignores_stray_counts_and_bad_pixels():
    data = _live_stack(3, 4)
    sat = np.iinfo(np.uint32).max
    stray = np.zeros(data.shape[2:], np.float32)
    stray[10, 50] = 1  # beam still blanked: one stray count
    frames = [data[i, j].astype(np.uint32) for i in range(3) for j in range(4)]
    for f in frames:
        f[10, 60] = sat  # an ARINA-masked pixel
    for kw in ({"invalid_value": sat}, {"mask": np.pad([[True]], ((10, 53), (60, 3)))}):
        live = fp.LivePairDetector((3, 4), data.shape[2:], nr=30, **kw)
        live.add(0, 0, stray)
        assert live._center is None  # 1 count < start_counts: kept, not used
        for k, f in enumerate(frames[1:], 1):
            live.on_image(k, f)
        assert np.hypot(live._center[0] - 31.0, live._center[1] - 32.0) < 0.5
        assert np.abs(live.cy[0, 1:] - 31.0).max() < 0.2
        assert live.cube.max() < 1e5  # the masked pixel is not in the cube
    # without a mask the masked pixel captures the start centre
    live = fp.LivePairDetector((3, 4), data.shape[2:], nr=30)
    live.on_image(0, frames[0])
    assert live._center == (10.0, 60.0)


def test_polar_cube_mask_drops_pixels_and_npix():
    data, cy, cx = _stack(3, 4)
    mask = np.zeros(data.shape[2:], bool)
    mask[40, 20:30] = True
    bad = data.copy()
    bad[..., 40, 20:30] = 4e9
    P0, n0 = fp.polar_cube(data, cy, cx, nr=30)
    P1, n1 = fp.polar_cube(bad, cy, cx, nr=30, mask=mask, chunk=5)
    zeroed = data.copy()
    zeroed[..., mask] = 0
    Pz, _ = fp.polar_cube(zeroed, cy, cx, nr=30, chunk=1)
    np.testing.assert_allclose(P1, Pz, rtol=1e-6)
    assert P1.max() < 1e5 and (P1 <= P0 + 1e-3).all()
    # every masked pixel within 30 px is no longer counted
    assert n0.sum() - n1.sum() == pytest.approx(10, abs=1e-3)
    ey, ex = fp.beam_centers(bad, sample_step=1, mask=mask)
    assert np.abs(ey - cy).max() < 0.2 and np.abs(ex - cx).max() < 0.2
    with pytest.raises(ValueError, match="mask shape"):
        fp.polar_cube(data, cy, cx, nr=30, mask=mask[:10])

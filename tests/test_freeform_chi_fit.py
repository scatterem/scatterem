"""Closed-form free-form aberration-phase fit from bright-field shifts.

The references are analytic wherever one exists:

* the cubic B-spline basis against the closed-form basis polynomials (knot values,
  partition of unity, reproduction of linear fields, endpoint interpolation);
* the shift forward against scatterem's own analytic
  :func:`~scatterem.utils.transfer.aberrations_to_image_shifts`, which is exact
  for a quadratic phase (central differences of a quadratic and a cubic
  resample of the resulting linear field are both exact);
* recovery of planted phases -- vortices of several charges, off-axis
  non-vortex aberrations, lateral-electrode tilt + quadrupole -- including one
  planted through analytic shifts rather than through the fit's own forward.

Ported from the tests of the research code of the fast stage 1. Its two
registration tests are in ``test_freeform_seed.py``.
"""

import math

import numpy as np
import pytest
import torch
from scipy.ndimage import binary_erosion

from scatterem.physics.constants import debroglie_at
from scatterem.physics.optics import lens_wavefront
from scatterem.reconstruction.ptychography.direct import (
    FreeformAperture,
    FreeformChiFit,
    complex_aperture_from_bright_field_shifts,
    fit_freeform_chi_to_bright_field_shifts,
)
from scatterem.reconstruction.ptychography.direct._freeform_chi_basis import (
    _cubic_bspline_basis_1d,
    _curvature_prior,
    _excluded_half_ray_band,
    _polar_spline_basis,
    _polar_uv,
    _seam_winding,
)
from scatterem.reconstruction.ptychography.direct._freeform_chi_operator import (
    _chi_to_bright_field_shifts,
    _shift_operator,
    _solve_chi,
)
from scatterem.utils.transfer import aberrations_to_image_shifts

F64 = torch.float64
DK = 0.0016  # 1/Angstrom per detector pixel (the research calibration)


# --------------------------------------------------------------------------- #
# the cubic B-spline basis
# --------------------------------------------------------------------------- #
def test_bspline_basis_matches_the_closed_form_polynomials():
    n = 5
    du = 1.0 / (n - 1)
    # interior knot k: (1, 4, 1) / 6 on k-1, k, k+1
    x = torch.tensor([2 * du], dtype=F64)
    np.testing.assert_allclose(
        _cubic_bspline_basis_1d(x, n)[0].numpy(),
        [0, 1 / 6, 4 / 6, 1 / 6, 0],
        atol=1e-15,
    )
    # segment midpoint t = 1/2: (1, 23, 23, 1) / 48
    x = torch.tensor([1.5 * du], dtype=F64)
    np.testing.assert_allclose(
        _cubic_bspline_basis_1d(x, n)[0].numpy(),
        [1 / 48, 23 / 48, 23 / 48, 1 / 48, 0],
        atol=1e-15,
    )


def test_bspline_basis_interpolates_the_ends_and_clamps_outside():
    n = 6
    B = _cubic_bspline_basis_1d(torch.tensor([-0.3, 0.0, 1.0, 1.7], dtype=F64), n)
    e0, e_last = torch.zeros(n, dtype=F64), torch.zeros(n, dtype=F64)
    e0[0], e_last[-1] = 1.0, 1.0
    for row, ref in zip(B, (e0, e0, e_last, e_last), strict=True):
        torch.testing.assert_close(row, ref, atol=1e-15, rtol=0)


def test_bspline_basis_is_a_partition_of_unity_that_reproduces_lines():
    n = 7
    x = torch.linspace(0, 1, 1001, dtype=F64)
    B = _cubic_bspline_basis_1d(x, n)
    torch.testing.assert_close(B.sum(1), torch.ones_like(x), atol=1e-14, rtol=0)
    knots = torch.linspace(0, 1, n, dtype=F64)
    torch.testing.assert_close(
        B @ (3.0 - 2.5 * knots), 3.0 - 2.5 * x, atol=1e-13, rtol=0
    )
    # but not curvature: a sampled parabola is smoothed, not interpolated
    assert float((B @ knots**2 - x**2).abs().max()) > 1e-3


def test_polar_spline_basis_is_the_row_major_tensor_product():
    res = (4, 6)
    uv = torch.rand(50, 2, dtype=F64, generator=torch.Generator().manual_seed(0))
    B = _polar_spline_basis(res, uv)
    Bu = _cubic_bspline_basis_1d(uv[:, 0], res[0])
    Bv = _cubic_bspline_basis_1d(uv[:, 1], res[1])
    a, b = 2, 5
    torch.testing.assert_close(B[:, a * res[1] + b], Bu[:, a] * Bv[:, b])
    # a control grid linear in (u, v) is reproduced exactly on the whole domain
    u = torch.linspace(0, 1, res[0], dtype=F64)[:, None]
    v = torch.linspace(0, 1, res[1], dtype=F64)[None]
    ctrl = (1.0 + 2.0 * u - 3.0 * v + 0.5 * u * v).reshape(-1)
    ref = 1.0 + 2.0 * uv[:, 0] - 3.0 * uv[:, 1] + 0.5 * uv[:, 0] * uv[:, 1]
    torch.testing.assert_close(B @ ctrl, ref, atol=1e-13, rtol=0)


def test_polar_uv_puts_the_seam_on_the_requested_azimuth():
    shape, center = (33, 41), (16.0, 20.0)
    uv, r_max = _polar_uv(shape, center, 90.0, "cpu", F64)
    uv = uv.reshape(*shape, 2)
    assert r_max == pytest.approx(math.hypot(16.0, 20.0))
    assert float(uv[..., 0].max()) == pytest.approx(1.0)
    assert float(uv[16, 20, 0]) == 0.0
    # azimuth is atan2(dy, dx), y pointing down the rows: +90 deg is straight down
    assert float(uv[26, 20, 1]) == pytest.approx(0.0)  # on the seam
    assert float(uv[16, 30, 1]) == pytest.approx(0.75)  # azimuth 0 = 270 deg past it
    assert float(uv[6, 20, 1]) == pytest.approx(0.5)  # opposite ray
    assert float(uv[26, 21, 1]) > 0.9  # just clockwise of the seam: v -> 1


def test_excluded_half_ray_band_covers_only_the_half_ray():
    band = _excluded_half_ray_band((41, 41), (20.0, 20.0), 0.0, 2.0)
    assert band[20, 20] and band[20, 40] and band[22, 30] and band[18, 30]
    assert not band[23, 30]  # 3 px off the ray
    assert not band[20, 10]  # opposite half-ray
    diag = _excluded_half_ray_band((41, 41), (20.0, 20.0), 45.0, 1.0)
    assert diag[30, 30] and not diag[10, 10] and not diag[30, 10]


def test_curvature_prior_leaves_every_winding_free():
    res = (12, 24)
    P = _curvature_prior(res, "cpu", F64)
    n_r, n_t = res
    assert P.shape == (n_r * (n_t - 2) + (n_r - 2) * n_t, n_r * n_t)
    u = torch.linspace(0, 1, n_r, dtype=F64)[:, None].expand(n_r, n_t)
    v = torch.linspace(0, 1, n_t, dtype=F64)[None].expand(n_r, n_t)
    for field in (
        2 * math.pi * 7.3 * v,
        2 * math.pi * (-4 + 3 * u) * v,
        5 * u - 2 * v + 1,
    ):
        assert float((P @ field.reshape(-1)).abs().max()) < 1e-12
    assert float((P @ (u**2).reshape(-1)).abs().max()) > 1e-3  # curvature is penalized
    assert float((P @ (v**2).reshape(-1)).abs().max()) > 1e-3


def test_seam_winding_reads_rows_inside_the_data():
    res = (5, 8)
    v = torch.linspace(0, 1, res[1], dtype=F64)
    ells = torch.tensor([9.0, 1.0, 2.0, 3.0, 4.0], dtype=F64)
    cpts = 2 * math.pi * ells[:, None] * v[None]
    np.testing.assert_allclose(_seam_winding(cpts, res).numpy(), ells.numpy())
    # knot radii 0, 10, 20, 30, 40 px: only 0 < r <= 25 are kept
    np.testing.assert_allclose(
        _seam_winding(cpts, res, r_data=25.0, r_max=40.0).numpy(), [1.0, 2.0]
    )


# --------------------------------------------------------------------------- #
# the shift forward
# --------------------------------------------------------------------------- #
def _q_grid(shape, dk):
    """fftshifted (qy, qx) with spacing dk, zero at pixel (H//2, W//2)."""
    qy = (torch.arange(shape[0], dtype=F64) - shape[0] // 2) * dk
    qx = (torch.arange(shape[1], dtype=F64) - shape[1] // 2) * dk
    return torch.meshgrid(qy, qx, indexing="ij")


def _interior(shape, radius):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return np.hypot(yy - shape[0] // 2, xx - shape[1] // 2) < radius


# torch's bicubic kernel (Keys, a = -0.75) does not reproduce a linear field: it reads
# it at a position off by delta(t), |delta| <= 0.0481 px per axis (t the fractional
# pixel offset; delta = 0 at t = 0). A property of the research forward being ported.
BICUBIC_POSITION_BIAS_PX = 0.0481


def _analytic_case(shape, rot, coefficients):
    lam = debroglie_at(200e3)
    ab = torch.zeros(12, dtype=F64)
    for i, c in coefficients.items():
        ab[i] = c
    qy, qx = _q_grid(shape, DK)
    ours = _chi_to_bright_field_shifts(
        lens_wavefront(ab, qy, qx, lambda_a=lam), DK, rot
    )
    sampling = (1.0 / (shape[0] * DK), 1.0 / (shape[1] * DK))
    ref = aberrations_to_image_shifts(
        ab, torch.tensor([rot], dtype=F64), sampling, lam, shape
    )
    return ours, ref.permute(2, 0, 1)


QUADRATIC = {0: 8000.0, 1: 1500.0, 2: -900.0}  # C1, C12a, C12b [A]


@pytest.mark.parametrize("shape", [(64, 64), (48, 64)])
def test_shift_forward_matches_scatterem_analytic_shifts_unrotated(shape):
    """Units, sign and axis order against the analytic shifts: for a quadratic chi the
    central difference is exact and at zero rotation the bicubic resample reads whole
    pixels, so the two must agree to rounding -- float32 rounding, because the
    reference builds its frequency grid in float32 before casting it."""
    ours, ref = _analytic_case(shape, 0.0, QUADRATIC)
    m = torch.as_tensor(_interior(shape, 20))
    scale = float(ref[:, m].abs().max())
    assert scale > 1.0
    torch.testing.assert_close(ours[:, m], ref[:, m], atol=4 * 2.0**-23 * scale, rtol=0)


@pytest.mark.parametrize(("shape", "rot"), [((64, 64), 17.0), ((48, 64), -33.0)])
def test_shift_forward_matches_scatterem_analytic_shifts_rotated(shape, rot):
    """Rotation direction and centre (the optical-axis pixel), on a square and a
    non-square detector. The shift of a quadratic chi is linear in the pixel position,
    so the only error is the bicubic position bias: per component at most
    0.0481 px * (|ds/drow| + |ds/dcol|). A half-pixel error in the rotation centre
    would already cost ~0.15 px at 17 deg; a wrong sign ~10 px."""
    ours, ref = _analytic_case(shape, rot, QUADRATIC)
    m = torch.as_tensor(_interior(shape, 18))
    for comp in (0, 1):
        slope = float(
            ref[comp].diff(dim=0).abs().max() + ref[comp].diff(dim=1).abs().max()
        )
        err = float((ours[comp] - ref[comp])[m].abs().max())
        assert err <= BICUBIC_POSITION_BIAS_PX * slope + 1e-9
    # coma + trefoil: a cubic chi adds only the O(dk^2) central-difference error
    ours, ref = _analytic_case(
        shape, rot, {**QUADRATIC, 3: 4e5, 4: -3e5, 5: 2e5, 6: 1e5}
    )
    err = float((ours[:, m] - ref[:, m]).abs().max())
    assert err < 5e-3 * float(ref[:, m].abs().max())


def test_shift_operator_is_the_linear_map_of_the_forward():
    shape, res, rot = (48, 48), (6, 12), 1.84
    uv, _ = _polar_uv(shape, (24.0, 23.0), 260.0, "cpu", F64)
    mask = torch.as_tensor(_interior(shape, 18))
    B = _polar_spline_basis(res, uv)
    M = _shift_operator(B, shape, DK, rot, mask, chunk=5)  # chunked on purpose
    ctrl = torch.randn(
        res[0] * res[1], dtype=F64, generator=torch.Generator().manual_seed(0)
    )
    ref = _chi_to_bright_field_shifts((B @ ctrl).reshape(shape), DK, rot)
    torch.testing.assert_close(M @ ctrl, torch.cat([ref[0][mask], ref[1][mask]]))


# --------------------------------------------------------------------------- #
# planted-phase recovery (ported research tests)
# --------------------------------------------------------------------------- #
SHAPE = (96, 96)
CENTER = (48.0, 48.0)
SEAM = 260.0
ROT = 1.84
R_AP = 40
BAND = 7.0


def _disk_coords(r_ap=R_AP, r_min=0.0):
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    r = np.hypot(yy - CENTER[0], xx - CENTER[1])
    return torch.as_tensor(np.argwhere((r < r_ap) & (r >= r_min)))


def _polar_fields():
    uv, _ = _polar_uv(SHAPE, CENTER, SEAM, "cpu", F64)
    return uv[:, 0].reshape(SHAPE), uv[:, 1].reshape(SHAPE)


def _cartesian_fields():
    yy, xx = torch.meshgrid(
        torch.arange(SHAPE[0], dtype=F64),
        torch.arange(SHAPE[1], dtype=F64),
        indexing="ij",
    )
    return yy - CENTER[0], xx - CENTER[1]


def _planted_shifts(chi_true, coords, rot=ROT):
    s = _chi_to_bright_field_shifts(chi_true, DK, rot)
    return torch.stack(
        [s[0][coords[:, 0], coords[:, 1]], s[1][coords[:, 0], coords[:, 1]]], 1
    )


def _fit(shifts, coords, **kw):
    kw.setdefault("rotation_deg", ROT)
    kw.setdefault("polar_center", CENTER)
    kw.setdefault("seam_deg", SEAM)
    kw.setdefault("excluded_band_half_width", BAND)
    kw.setdefault("subtract_mean_shift", False)
    return fit_freeform_chi_to_bright_field_shifts(shifts, coords, SHAPE, DK, **kw)


def _chi_err(fit, chi_true, erode=4):
    """Max error of the fitted chi up to a constant inside the fit mask, away from its
    edge (the one-sided edge stencil makes the forward ill-defined right at the edge);
    and the peak-to-mean scale of the truth there."""
    m = torch.as_tensor(binary_erosion(fit.fit_mask.numpy(), iterations=erode))
    d = (fit.chi - chi_true)[m]
    t = chi_true[m]
    return float((d - d.mean()).abs().max()), float((t - t.mean()).abs().max())


@pytest.mark.parametrize("ell", [0.0, 6.0, -11.0])
def test_vortex_is_recovered_without_being_told_the_charge(ell):
    u, v = _polar_fields()
    chi_true = 2 * math.pi * ell * v
    chi_true = (
        chi_true
        + 3 * u**2 * torch.cos(2 * math.pi * v)
        + 2 * u * torch.sin(4 * math.pi * v)
    )
    coords = _disk_coords()
    fit = _fit(
        _planted_shifts(chi_true, coords), coords, smoothness=1e-4, huber_delta=None
    )
    err, scale = _chi_err(fit, chi_true)
    assert err < 0.03 * max(scale, 1.0)
    assert abs(float(fit.seam_winding.median()) - ell) < 0.1
    assert fit.fit_rms < 1e-2 * float(_planted_shifts(chi_true, coords).abs().max())


def test_non_vortex_aberrations_are_not_forced_onto_a_vortex():
    """Off-axis pins: astigmatism + coma + trefoil in CARTESIAN coordinates, centred off
    the polar origin -- no winding, so the seam jump must read ~0."""
    dy, dx = _cartesian_fields()
    y, x = (dy - 5) / 40, (dx + 8) / 40
    chi_true = (
        6 * (x**2 - y**2)
        + 4 * x * y
        + 5 * (x**2 + y**2) * x
        + 3 * (x**3 - 3 * x * y**2)
    )
    coords = _disk_coords()
    fit = _fit(
        _planted_shifts(chi_true, coords), coords, smoothness=1e-4, huber_delta=None
    )
    err, scale = _chi_err(fit, chi_true)
    assert err < 0.05 * scale
    # The innermost knot row (r = 6.2 px) sits within the band half-width of the
    # origin, where the band removes half the disc and the row is set mostly by the
    # prior: the research implementation reads -0.093 there, this one -0.125 (it
    # rotates about the optical-axis pixel, not the array centre). Every row with
    # data around it reads < 0.03.
    assert float(fit.seam_winding[0].abs()) < 0.15
    assert float(fit.seam_winding[1:].abs().max()) < 0.03


@pytest.mark.parametrize("delta", [None, 5.0])
def test_huber_irls_ignores_outliers(delta):
    _, v = _polar_fields()
    chi_true = 2 * math.pi * 2 * v
    coords = _disk_coords()
    clean = _planted_shifts(chi_true, coords, rot=0.0)
    shifts = clean.clone()
    bad = torch.randperm(len(coords), generator=torch.Generator().manual_seed(1))[:30]
    shifts[bad] += 1e4  # wild pixels (core / band-edge registration failures)
    fit = _fit(
        shifts,
        coords,
        rotation_deg=0.0,
        smoothness=1e-4,
        huber_delta=delta,
        n_irls=10,
        subtract_mean_shift=False,
    )
    keep = torch.ones(len(coords), dtype=torch.bool)
    keep[bad] = False
    keep &= fit.fit_mask[coords[:, 0], coords[:, 1]]
    err = float((fit.predicted_shifts - clean)[keep].abs().median())
    if delta is None:
        assert err > 1.0  # plain LS is dragged by the outliers
        assert fit.inlier_fraction == 1.0
    else:
        assert err < 1.0
        assert 0.9 < fit.inlier_fraction < 1.0


def test_lateral_electrode_terms_at_the_default_prior():
    """2 tilts + 1 quadrupole on top of a vortex, recovered at the DEFAULT smoothness.
    Tilt is a probe translation and the mean shift is removed, so the comparison is up
    to a plane."""
    _, v = _polar_fields()
    dy, dx = _cartesian_fields()
    y, x = dy / 40, dx / 40
    quad = 25 * (x**2 - y**2) + 15 * x * y
    chi_true = 2 * math.pi * 6 * v + quad + 40 * x - 30 * y
    coords = _disk_coords()
    fit = _fit(_planted_shifts(chi_true, coords), coords, subtract_mean_shift=True)
    m = binary_erosion(fit.fit_mask.numpy(), iterations=4)
    d = (fit.chi - chi_true).numpy()[m]
    A = np.stack([np.ones(m.sum()), y.numpy()[m], x.numpy()[m]], 1)
    d = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
    assert np.abs(d).max() < 0.1 * np.ptp(quad.numpy()[m])
    assert abs(float(fit.seam_winding.median()) - 6) < 0.2


def _wrapped_err(fit, chi_true, mask):
    d = torch.angle(torch.exp(1j * (fit.chi - chi_true)))[mask]
    d = torch.angle(torch.exp(1j * (d - torch.angle(torch.exp(1j * d).mean()))))
    return float(d.abs().max())


def test_vortex_planted_through_analytic_shifts(caplog):
    """Not the fit's own forward: the shifts are scatterem's analytic low-order shifts
    plus the analytic gradient of an l = 4 vortex centred on the optical axis, at the
    rotated coordinates. The vortex core (r < 6 px) is left out of the data."""
    lam = debroglie_at(200e3)
    ell, rot = 4, 4.0
    ab = torch.zeros(12, dtype=F64)
    ab[0], ab[1], ab[3] = 300.0, 120.0, 3e4
    sampling = (1.0 / (SHAPE[0] * DK), 1.0 / (SHAPE[1] * DK))
    low = aberrations_to_image_shifts(
        ab, torch.tensor([rot], dtype=F64), sampling, lam, SHAPE
    )
    qy, qx = _q_grid(SHAPE, DK)
    a = math.radians(-rot)
    qy_r = math.sin(a) * qx + math.cos(a) * qy
    qx_r = math.cos(a) * qx - math.sin(a) * qy
    k2 = (qy_r**2 + qx_r**2).clamp_min(1e-30)
    vort = torch.stack([ell * qx_r / k2, -ell * qy_r / k2], -1) / (2 * math.pi)
    field = low + vort
    coords = _disk_coords(r_min=6.0)
    shifts = field[coords[:, 0], coords[:, 1]]
    fit = _fit(shifts, coords, rotation_deg=rot, smoothness=1e-4, huber_delta=None)
    chi_true = lens_wavefront(ab, qy, qx, lambda_a=lam) + ell * torch.atan2(qy, qx)
    m = torch.as_tensor(binary_erosion(fit.fit_mask.numpy(), iterations=4))
    m &= torch.as_tensor(
        ~_interior(SHAPE, 10)
    )  # finite differences of 1/r near the core
    assert _wrapped_err(fit, chi_true, m) < 0.15
    assert abs(float(fit.seam_winding.median()) - ell) < 0.2
    assert "excluded band" not in caplog.text


def test_band_narrower_than_the_rotated_stencil_warns(caplog):
    coords = _disk_coords()
    shifts = torch.zeros(len(coords), 2)
    with caplog.at_level("WARNING"):
        _fit(shifts, coords, rotation_deg=12.0)  # reach 2*40*sin(6 deg)+3 = 11 px > 7
    assert "excluded band half-width" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        _fit(shifts, coords, rotation_deg=12.0, excluded_band_half_width=12.0)
    assert "excluded band" not in caplog.text


# --------------------------------------------------------------------------- #
# API behaviour
# --------------------------------------------------------------------------- #
def test_fit_result_and_operator_cache():
    u, v = _polar_fields()
    chi_true = 2 * math.pi * 3 * v + 4 * u**2
    coords = _disk_coords()
    shifts = _planted_shifts(chi_true, coords).float()
    cache: dict = {}
    fit = _fit(shifts, coords, operator_cache=cache, subtract_mean_shift=True)
    assert isinstance(fit, FreeformChiFit)
    assert fit.chi.shape == SHAPE and fit.chi.dtype == F64
    assert fit.control_points.shape == (12, 24)
    assert fit.predicted_shifts.shape == shifts.shape
    band = fit.excluded_band
    assert band.any() and not (fit.fit_mask & band).any()
    assert int(fit.fit_mask.sum()) == int((~band[coords[:, 0], coords[:, 1]]).sum())
    assert len(cache) == 1
    (entry,) = cache.values()
    again = _fit(shifts, coords, operator_cache=cache, subtract_mean_shift=True)
    assert len(cache) == 1 and next(iter(cache.values())) is entry
    torch.testing.assert_close(again.chi, fit.chi)
    _fit(shifts, coords, operator_cache=cache, rotation_deg=ROT + 1.0)
    assert len(cache) == 2
    # the mean shift is a probe translation: removing it (default) makes the fit
    # invariant to a constant added to every shift
    moved = _fit(shifts + torch.tensor([3.0, -2.0]), coords, subtract_mean_shift=True)
    torch.testing.assert_close(moved.chi, fit.chi, atol=1e-6, rtol=0)


def test_fit_without_an_excluded_band_on_a_continuous_phase():
    dy, dx = _cartesian_fields()
    chi_true = 8 * ((dx / 40) ** 2 - (dy / 40) ** 2)
    coords = _disk_coords()
    fit = _fit(
        _planted_shifts(chi_true, coords),
        coords,
        excluded_band_half_width=None,
        smoothness=1e-4,
        huber_delta=None,
    )
    assert not fit.excluded_band.any()
    err, scale = _chi_err(fit, chi_true)
    assert err < 0.05 * scale


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shifts": torch.zeros(5, 3)}, "shifts"),
        ({"bf_coords": torch.zeros(4, 2, dtype=torch.long)}, "same number"),
        (
            {"bf_coords": torch.tensor([[0, 0], [1, 1], [2, 2], [3, 3], [9, 9]])},
            "outside",
        ),
        (
            {"bf_coords": torch.tensor([[0, 0], [1, 1], [2, 2], [3, 3], [3, 3]])},
            "duplicate",
        ),
        ({"shifts": torch.full((5, 2), float("nan"))}, "finite"),
        ({"dk": 0.0}, "dk"),
        ({"resolution": (2, 8)}, "resolution"),
        ({"huber_delta": -1.0}, "huber_delta"),
        ({"n_irls": -1}, "n_irls"),
        ({"smoothness": -1.0}, "smoothness"),
        (
            {"excluded_band_half_width": 50.0, "seam_deg": 180.0},
            "no bright-field pixel",
        ),
    ],
)
def test_fit_rejects_bad_input(kwargs, match):
    args = {
        "shifts": torch.zeros(5, 2),
        "bf_coords": torch.tensor([[2, 2], [2, 3], [3, 2], [3, 3], [4, 4]]),
        "shape": (8, 8),
        "dk": DK,
        "rotation_deg": 0.0,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        fit_freeform_chi_to_bright_field_shifts(**args)


def test_solve_chi_returns_irls_weights():
    A = torch.eye(4, dtype=F64)
    b = torch.tensor([0.0, 0.0, 0.0, 100.0], dtype=F64)
    P = torch.zeros(1, 4, dtype=F64)
    c, w = _solve_chi(A, b, P, 0.0, huber_delta=1.0, n_irls=3, gauge=0.0)
    torch.testing.assert_close(c, b)  # identity operator: exact fit, residual 0
    torch.testing.assert_close(w, torch.ones(4, dtype=F64))


def _offset_disk_pattern(shape=SHAPE, center=(40, 55), r=30.0):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    rr = np.hypot(yy - center[0], xx - center[1])
    return torch.as_tensor(np.clip(r + 0.5 - rr, 0.0, 1.0) * 5.0 + 0.1)


def test_complex_aperture_from_bright_field_shifts():
    """Aperture assembly: BF mask from the mean pattern, BF centred on the grid by a
    roll, fit in the rolled frame, amplitude from the rolled mean pattern, band zeroed."""
    mean = _offset_disk_pattern()
    mask = mean / mean.max() > 0.3
    coords = torch.argwhere(mask)
    roll = (
        48 - round(float(coords[:, 0].double().mean())),
        48 - round(float(coords[:, 1].double().mean())),
    )
    assert roll == (8, -7)
    u, v = _polar_fields()
    chi_true = 2 * math.pi * 5 * v + 3 * u**2 * torch.cos(2 * math.pi * v)
    rolled = (coords + torch.tensor(roll)) % torch.tensor(SHAPE)
    shifts = _planted_shifts(chi_true, rolled)
    ap = complex_aperture_from_bright_field_shifts(
        mean,
        shifts,
        DK,
        ROT,
        seam_deg=SEAM,
        excluded_band_half_width=BAND,
        smoothness=1e-4,
        huber_delta=None,
        subtract_mean_shift=False,
    )
    assert isinstance(ap, FreeformAperture)
    assert ap.roll == roll
    assert (
        ap.complex_aperture.dtype == torch.complex64
        and ap.complex_aperture.shape == SHAPE
    )
    torch.testing.assert_close(ap.bright_field_mask, mask)
    expected_amp = (
        torch.roll(mean / mean.max(), roll, dims=(0, 1)) * ~ap.fit.excluded_band
    )
    torch.testing.assert_close(ap.amplitude, expected_amp.float())
    assert float(ap.complex_aperture.abs()[ap.fit.excluded_band].max()) == 0.0
    inside = ap.fit.fit_mask
    phase_err = torch.angle(
        ap.complex_aperture.to(torch.complex128) * torch.exp(1j * ap.fit.chi)
    )
    assert float(phase_err[inside].abs().max()) < 1e-5
    assert abs(float(ap.fit.seam_winding.median()) - 5) < 0.1
    err, scale = _chi_err(ap.fit, chi_true)
    assert err < 0.03 * scale


def test_complex_aperture_explicit_mask_and_no_centring():
    mean = _offset_disk_pattern()
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[30:50, 45:65] = True
    coords = torch.argwhere(mask)
    ap = complex_aperture_from_bright_field_shifts(
        mean,
        torch.zeros(len(coords), 2),
        DK,
        0.0,
        bright_field_mask=mask,
        center_bright_field=False,
    )
    assert ap.roll == (0, 0)
    torch.testing.assert_close(ap.bright_field_mask, mask)
    torch.testing.assert_close(ap.fit.fit_mask, mask)
    assert float(ap.fit.chi.abs().max() - ap.fit.chi.abs().min()) < 1e-9  # zero shifts
    with pytest.raises(ValueError, match="bright-field pixels"):
        complex_aperture_from_bright_field_shifts(
            mean, torch.zeros(3, 2), DK, 0.0, bright_field_mask=mask
        )
    with pytest.raises(ValueError, match="mean_pattern"):
        complex_aperture_from_bright_field_shifts(mean[0], torch.zeros(3, 2), DK, 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_fit_on_cuda_matches_cpu():
    u, v = _polar_fields()
    chi_true = 2 * math.pi * 3 * v + 4 * u**2
    coords = _disk_coords()
    shifts = _planted_shifts(chi_true, coords).float()
    cpu = _fit(shifts, coords)
    gpu = _fit(shifts.cuda(), coords.cuda())
    assert gpu.chi.device.type == "cuda" and gpu.fit_mask.device.type == "cuda"
    torch.testing.assert_close(gpu.chi.cpu(), cpu.chi, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        gpu.seam_winding.cpu(), cpu.seam_winding, atol=1e-6, rtol=0
    )

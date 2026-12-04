"""Contracts for ``scatterem.physics.masks``.

Edge profiles, shapes, wedge, soft edge.
"""

import math

import numpy as np
import pytest
import torch

from scatterem.physics.masks import (
    circle,
    cone,
    cuboid,
    edge_profile,
    ellipse,
    ellipsoid,
    missing_wedge,
    rectangle,
    soft_edge,
    sphere,
)

# --- edge_profile -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["hard", "cosine", "logistic", "tanh"])
def test_edge_profile_is_one_deep_inside_and_zero_far_outside(kind):
    d = torch.tensor([-50.0, 50.0], dtype=torch.float64)
    out = edge_profile(d, 2.0, kind)
    torch.testing.assert_close(out, torch.tensor([1.0, 0.0], dtype=torch.float64))


def test_edge_profile_hard_puts_the_boundary_outside():
    d = torch.tensor([-1e-9, 0.0, 1e-9])
    assert edge_profile(d, 0.0, "cosine").tolist() == [1.0, 0.0, 0.0]
    assert edge_profile(d, 3.0, "hard").tolist() == [1.0, 0.0, 0.0]


def test_edge_profile_cosine_is_exactly_one_and_zero_at_its_ends():
    d = torch.tensor([0.0, 1.0, 2.0, 4.0, 5.0], dtype=torch.float64)
    out = edge_profile(d, 4.0, "cosine")
    assert out[0].item() == 1.0
    assert out[-2].item() == 0.0 and out[-1].item() == 0.0
    assert out[2].item() == pytest.approx(0.5, abs=1e-15)
    assert out[1].item() == pytest.approx(0.5 * (1 + math.cos(math.pi / 4)))


@pytest.mark.parametrize("kind", ["logistic", "tanh"])
def test_centred_profiles_are_one_half_on_the_boundary(kind):
    assert edge_profile(torch.tensor([0.0]), 1.5, kind).item() == pytest.approx(0.5)


def test_tanh_and_logistic_differ_only_in_scale():
    # tanh(u) = 2 sigmoid(2u) - 1, so tanh of width w equals logistic of width w/4.
    d = torch.linspace(-3, 3, 61, dtype=torch.float64)
    torch.testing.assert_close(
        edge_profile(d, 2.0, "tanh"), edge_profile(d, 0.5, "logistic")
    )


def test_edge_profile_rejects_bad_arguments():
    with pytest.raises(ValueError, match="kind"):
        edge_profile(torch.zeros(1), 1.0, "gauss")
    with pytest.raises(ValueError, match="width"):
        edge_profile(torch.zeros(1), -1.0)


# --- shapes ------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 7])
def test_centre_origin_is_pixel_n_floordiv_2(n):
    m = circle((n, n), 0.5)
    assert m.sum().item() == 1.0
    assert m[n // 2, n // 2].item() == 1.0


@pytest.mark.parametrize("n", [6, 7])
def test_corner_origin_is_the_fftshift_of_the_centre_origin(n):
    centred = circle((n, n), 2.3, edge="cosine", width=1.5)
    corner = circle((n, n), 2.3, origin="corner", edge="cosine", width=1.5)
    torch.testing.assert_close(torch.fft.ifftshift(centred), corner)


def test_explicit_center_overrides_origin_and_may_be_fractional():
    m = circle((8, 8), 1.0, center=(3.5, 3.5), origin="corner")
    # The four pixels around (3.5, 3.5) are at distance sqrt(0.5) < 1.
    assert m.sum().item() == 4.0
    assert m[3:5, 3:5].sum().item() == 4.0


def test_circle_is_hard_with_boundary_pixels_outside():
    m = circle((9, 9), 2.0)
    yy, xx = torch.meshgrid(torch.arange(9.0) - 4, torch.arange(9.0) - 4, indexing="ij")
    torch.testing.assert_close(m, (torch.sqrt(yy**2 + xx**2) < 2.0).to(m.dtype))


def test_ellipse_has_its_radii_on_the_axes():
    m = ellipse((21, 21), (3.0, 7.0), edge="logistic", width=0.5)
    c = 10
    assert m[c - 3, c].item() == pytest.approx(0.5)
    assert m[c, c + 7].item() == pytest.approx(0.5)
    assert m[c, c].item() > 0.99  # d = -min(radii) = -3 at the centre


def test_sphere_and_ellipsoid_are_3d_and_agree_for_equal_radii():
    torch.testing.assert_close(sphere((9, 9, 9), 3.0), ellipsoid((9, 9, 9), 3.0))
    with pytest.raises(ValueError, match="3-D"):
        sphere((9, 9), 3.0)
    with pytest.raises(ValueError, match="2-D"):
        circle((9, 9, 9), 3.0)


def test_cuboid_inside_is_strictly_within_its_half_widths():
    m = rectangle((7, 9), (1.5, 2.5))
    expected = torch.zeros(7, 9)
    expected[2:5, 2:7] = 1.0
    torch.testing.assert_close(m, expected)
    assert cuboid((5, 5, 5), 1.5).sum().item() == 27.0


def test_cuboid_soft_edge_uses_the_euclidean_corner_distance():
    m = rectangle((11, 11), 2.0, edge="cosine", width=4.0, dtype=torch.float64)
    # pixel (+4, +4) from the centre is sqrt(2**2 + 2**2) from the corner (2, 2).
    expected = 0.5 * (1 + math.cos(math.pi * math.sqrt(8.0) / 4.0))
    assert m[9, 9].item() == pytest.approx(expected)


def test_cone_contains_its_axis_and_apex_and_excludes_the_perpendicular():
    m = cone((9, 9), axis=(1.0, 0.0), half_angle=math.radians(30))
    assert m[:, 4].sum().item() == 9.0  # the axis line, apex included
    assert m[4, :].sum().item() == 1.0  # perpendicular line: only the apex
    single = cone((9, 9), axis=(1.0, 0.0), half_angle=math.radians(30), double=False)
    assert single[:4, 4].sum().item() == 0.0 and single[5:, 4].sum().item() == 4.0


def test_shapes_follow_dtype_and_reject_wrong_lengths():
    assert circle((4, 4), 1.0, dtype=torch.float64).dtype == torch.float64
    with pytest.raises(ValueError, match="radius"):
        ellipse((4, 4), (1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="center"):
        circle((4, 4), 1.0, center=(1.0,))
    with pytest.raises(ValueError, match="origin"):
        circle((4, 4), 1.0, origin="middle")


@pytest.mark.parametrize(
    "scalar",
    [np.float32(1.5), np.float64(1.5), np.int64(2), np.array(1.5), torch.tensor(1.5)],
    ids=["np.float32", "np.float64", "np.int64", "0-d ndarray", "0-d tensor"],
)
@pytest.mark.parametrize("builder", [ellipse, rectangle])
def test_numpy_and_zero_dim_tensor_scalars_are_per_axis_scalars(builder, scalar):
    # Callers migrated onto these builders pass numpy scalars and 0-d tensors.
    torch.testing.assert_close(builder((9, 9), scalar), builder((9, 9), float(scalar)))


# --- missing_wedge -----------------------------------------------------------


def _point_reflection(w):
    # index i -> (-i) mod n on every axis: k -> -k in FFT order.
    return torch.flip(torch.roll(w, (-1, -1, -1), (0, 1, 2)), (0, 1, 2))


def test_missing_wedge_is_point_symmetric_on_odd_grids():
    w = missing_wedge((7, 9, 11), (-1.0, 0.8), tilt_axis=0.3)
    torch.testing.assert_close(w, _point_reflection(w))


def test_missing_wedge_is_point_symmetric_on_even_grids_for_a_symmetric_setup():
    # An even axis's Nyquist plane (fftfreq -1/2) is its own partner; it stays
    # symmetric for a symmetric range about an axis along y or x, as documented.
    w = missing_wedge((8, 10, 12), (-0.9, 0.9), tilt_axis=0.0)
    torch.testing.assert_close(w, _point_reflection(w))


def test_missing_wedge_keeps_the_tilt_axis_line_but_drops_an_unmeasured_zero_tilt():
    w = missing_wedge((8, 8, 8), (0.2, 0.5))  # zero tilt NOT in the range
    assert torch.all(w[0, :, 0] == 1.0)  # k along the tilt axis (y): every plane
    assert w[0, 0, 3].item() == 0.0  # kz = 0, kx != 0 needs tilt 0: not measured


def test_missing_wedge_measures_frequencies_up_to_the_maximum_tilt():
    w = missing_wedge((16, 16, 16), (-math.radians(60), math.radians(60)))
    kz, kx = 3, 2  # tilt needed atan(-3/2) = -56.3 deg: measured
    assert w[kz, 0, kx].item() == 1.0
    kz, kx = 4, 2  # atan(-4/2) = -63.4 deg: missing
    assert w[kz, 0, kx].item() == 0.0


_FLOATS = pytest.mark.parametrize("dtype", [torch.float32, torch.float64])


@_FLOATS
@pytest.mark.parametrize("tilt_axis", [0.0, math.pi / 2, 0.7])
def test_missing_wedge_full_range_measures_every_frequency(dtype, tilt_axis):
    # Tilts -pi/2 and +pi/2 are the same plane, so the closed full range is all of k.
    w = missing_wedge(
        (8, 8, 8), (-math.pi / 2, math.pi / 2), tilt_axis=tilt_axis, dtype=dtype
    )
    assert torch.all(w == 1.0)


@_FLOATS
def test_missing_wedge_single_tilt_is_exactly_its_central_plane(dtype):
    w = missing_wedge((8, 8, 8), (0.0, 0.0), dtype=dtype)
    assert torch.all(w[0] == 1.0)  # k_z = 0: the plane k . z = 0
    assert torch.all(w[1:] == 0.0)


@_FLOATS
def test_missing_wedge_range_endpoints_are_measured(dtype):
    quarter = math.radians(45)
    w = missing_wedge((16, 16, 16), (-quarter, quarter), dtype=dtype)
    assert w[4, 0, 4].item() == 1.0  # k_z = k_x needs exactly -45 deg
    assert w[12, 0, 4].item() == 1.0  # k_z = -k_x needs exactly +45 deg
    assert w[5, 0, 4].item() == 0.0  # atan(-5/4) = -51.3 deg: missing


@_FLOATS
@pytest.mark.parametrize("tilt_range", [(-math.pi / 2, 0.0), (0.0, math.pi / 2)])
def test_missing_wedge_range_ending_at_pi_over_2_keeps_the_perpendicular_plane(
    dtype, tilt_range
):
    # k_b = 0 (here k_x = 0) is sampled by a tilt of +-pi/2, one plane.
    w = missing_wedge((8, 8, 8), tilt_range, dtype=dtype)
    assert torch.all(w[:, :, 0] == 1.0)


@_FLOATS
@pytest.mark.parametrize(
    ("tilt_axis", "step"),
    [
        (0.0, (1, 0)),
        (math.pi / 2, (0, 1)),
        (math.pi / 4, (1, 1)),
        (3 * math.pi / 4, (-1, 1)),
    ],
)
def test_missing_wedge_always_measures_the_tilt_axis_line(dtype, tilt_axis, step):
    # Range (0.2, 0.5) excludes zero tilt, so nothing but the axis rule keeps it.
    # Odd grid: no Nyquist plane, so every axis direction hits 9 grid points.
    w = missing_wedge((9, 9, 9), (0.2, 0.5), tilt_axis=tilt_axis, dtype=dtype)
    for i in range(-4, 5):
        assert w[0, (i * step[0]) % 9, (i * step[1]) % 9].item() == 1.0
    assert w[0].sum().item() == 9.0  # and nothing else in the kz = 0 plane


@_FLOATS
@pytest.mark.parametrize(
    ("tilt_range", "measured"), [((0.2, 0.5), True), ((-0.5, -0.2), False)]
)
def test_missing_wedge_tilt_sign_follows_the_beam_convention(
    dtype, tilt_range, measured
):
    # n = cos(t) z + sin(t) x for tilt_axis 0; k = (-1, 0, 3) / 16 in (z, y, x)
    # satisfies k . n = 0 at tan(t) = 1/3, t = +0.32 rad.
    w = missing_wedge((16, 16, 16), tilt_range, dtype=dtype)
    assert w[-1, 0, 3].item() == (1.0 if measured else 0.0)


def test_missing_wedge_soft_edge_is_continuous_across_the_pi_seam():
    lo, hi, width = -0.3, 1.5, 0.2
    w = missing_wedge(
        (4, 4, 64), (lo, hi), edge="cosine", width=width, dtype=torch.float64
    )
    # k = (1/4, 0, 1/64) needs t = atan(-16) = -1.508, i.e. 1.633 across the seam,
    # 0.133 beyond the maximum tilt (not 1.2 below the minimum).
    seam = math.pi + math.atan2(-0.25, 1 / 64) - hi
    assert 0 < seam < width
    expected = 0.5 * (1 + math.cos(math.pi * seam / width))
    assert w[1, 0, 1].item() == pytest.approx(expected)
    # Brute force: circular (period pi) distance to a fine sampling of the range.
    kz = torch.fft.fftfreq(4, dtype=torch.float64).view(4, 1)
    kx = torch.fft.fftfreq(64, dtype=torch.float64).view(1, 64)
    theta = torch.atan2(-kz, kx).expand(4, 64)
    tilts = torch.linspace(lo, hi, 200001, dtype=torch.float64)
    diff = (theta[..., None] - tilts) % math.pi
    dist = torch.minimum(diff, math.pi - diff).amin(-1)
    off_axis = ~((kz == 0) & (kx == 0))
    brute = edge_profile(dist, width, "cosine")
    torch.testing.assert_close(w[:, 0][off_axis], brute[off_axis], atol=1e-4, rtol=0.0)


def test_missing_wedge_rfft_matches_the_full_mask_below_the_nyquist_column():
    # Only columns 0 .. nx//2 - 1 (k_x in [0, 1/2)); the last rfft column is
    # k_x = +1/2 and is checked separately below.
    full = missing_wedge((6, 8, 10), (-0.9, 0.9), tilt_axis=0.4)
    half = missing_wedge((6, 8, 10), (-0.9, 0.9), tilt_axis=0.4, rfft=True)
    assert half.shape == (6, 8, 6)
    torch.testing.assert_close(half[..., :5], full[..., :5])


def _partners(plane):
    """``plane[(-i) % nz, (-j) % ny]``: the (k_z, k_y) mirror of a 2-D plane."""
    return torch.roll(torch.flip(plane, (0, 1)), (1, 1), (0, 1))


def test_missing_wedge_rfft_nyquist_column_is_plus_one_half():
    # Even nx: the rfft column k_x = +1/2 holds the partners M(-k) of the full
    # layout's column k_x = -1/2 (odd nz, ny so every partner is on the grid).
    # For an asymmetric range that is NOT the full column itself.
    shape, tilts = (7, 9, 10), (-0.3, 0.9)
    full = missing_wedge(shape, tilts, tilt_axis=0.4)
    half = missing_wedge(shape, tilts, tilt_axis=0.4, rfft=True)
    torch.testing.assert_close(half[..., -1], _partners(full[..., 5]))
    assert not torch.equal(half[..., -1], full[..., 5])
    # A symmetric range about the y axis makes the Nyquist plane symmetric, and
    # then the two columns agree.
    full = missing_wedge(shape, (-0.9, 0.9))
    half = missing_wedge(shape, (-0.9, 0.9), rfft=True)
    torch.testing.assert_close(half[..., -1], full[..., 5])


def test_missing_wedge_soft_edge_is_in_radians_of_tilt():
    w = missing_wedge(
        (16, 16, 16), (-0.5, 0.5), edge="cosine", width=0.4, dtype=torch.float64
    )
    # kz = kx = 4/16 needs tilt atan(-1) = -pi/4: pi/4 - 0.5 below the range.
    excess = math.pi / 4 - 0.5
    expected = 0.5 * (1 + math.cos(math.pi * excess / 0.4))
    assert w[4, 0, 4].item() == pytest.approx(expected)


def test_missing_wedge_rejects_bad_geometry():
    with pytest.raises(ValueError, match="3-D"):
        missing_wedge((8, 8), (-1.0, 1.0))
    with pytest.raises(ValueError, match="tilt_range"):
        missing_wedge((8, 8, 8), (1.0, -1.0))


# --- soft_edge ---------------------------------------------------------------


def test_soft_edge_keeps_the_mask_and_falls_off_with_euclidean_distance():
    mask = torch.zeros(15, 15, dtype=torch.bool)
    mask[7, 7] = True
    out = soft_edge(mask, 4.0)
    yy, xx = torch.meshgrid(
        torch.arange(15.0) - 7, torch.arange(15.0) - 7, indexing="ij"
    )
    expected = edge_profile(torch.sqrt(yy**2 + xx**2), 4.0, "cosine")
    torch.testing.assert_close(out, expected)


def test_soft_edge_matches_brute_force_on_a_random_3d_mask():
    g = torch.Generator().manual_seed(0)
    mask = torch.rand(9, 10, 11, generator=g) > 0.97
    out = soft_edge(mask.double(), 2.5)
    pts = torch.nonzero(mask).double()
    grid = torch.stack(
        torch.meshgrid(
            *[torch.arange(n, dtype=torch.float64) for n in mask.shape], indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)
    d = torch.cdist(grid, pts).amin(1).reshape(mask.shape)
    torch.testing.assert_close(out, edge_profile(d, 2.5, "cosine"))


def test_soft_edge_width_zero_is_the_binary_mask_and_dtype_follows():
    mask = torch.tensor([0, 1, 1, 0, 0], dtype=torch.int64)
    assert soft_edge(mask, 0.0).tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert soft_edge(mask.double(), 1.0).dtype == torch.float64
    with pytest.raises(ValueError, match="width"):
        soft_edge(mask, -1.0)
    with pytest.raises(ValueError, match="1- to 3-D"):
        soft_edge(torch.zeros(2, 2, 2, 2), 1.0)


def test_masks_run_on_the_requested_device():
    # "meta" is a real device that is not the default: a builder that ignored
    # ``device`` would return a CPU tensor.
    assert circle((4, 4), 1.0, device="meta").device.type == "meta"
    assert ellipse((4, 4), (1.0, 2.0), device="meta").device.type == "meta"
    assert cuboid((4, 4), 1.0, device="meta").device.type == "meta"
    assert cone((4, 4), (1.0, 0.0), 0.5, device="meta").device.type == "meta"
    wedge = missing_wedge((4, 4, 4), (-1.0, 1.0), device="meta")
    assert wedge.device.type == "meta"
    wedge = missing_wedge((4, 4, 4), (-1.0, 1.0), rfft=True, device="meta")
    assert wedge.device.type == "meta"

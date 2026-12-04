"""Pole figures: equal-area projection, pole sets, m.r.d. normalisation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from scatterem.crystal.pole_figure import (
    _cell_solid_angles,
    pole_density_profile,
    pole_figure,
    pole_vectors,
)
from scatterem.crystal.symmetry import laue_group
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions
from scatterem.rotation.sphere import equal_area

EYE = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]


def _about(axis, deg):
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    h = math.radians(deg) / 2.0
    return torch.cat([torch.tensor([math.cos(h)]), math.sin(h) * a])[None]


def _random(n, seed=0):
    return random_quaternions(n, seed=seed, dtype=torch.float64)


def test_equal_area_radius_and_area():
    chi = torch.deg2rad(torch.tensor([0.0, 30.0, 90.0], dtype=torch.float64))
    v = torch.stack(
        [torch.sin(chi), torch.zeros(3, dtype=torch.float64), torch.cos(chi)], 1
    )
    r = equal_area(v).norm(dim=-1)
    torch.testing.assert_close(r, 2.0 * torch.sin(chi / 2))
    assert float(r[-1]) == pytest.approx(math.sqrt(2.0))
    # numpy in, numpy out
    assert isinstance(equal_area(v.numpy()), np.ndarray)
    # a cap of polar angle a has solid angle 2 pi (1 - cos a) = pi r(a)^2
    a = math.radians(40.0)
    assert math.pi * (2 * math.sin(a / 2)) ** 2 == pytest.approx(
        2 * math.pi * (1 - math.cos(a))
    )


@pytest.mark.parametrize(
    ("group", "direction", "m"),
    [
        ("m-3m", (1, 1, 1), 4),
        ("m-3m", (1, 0, 0), 3),
        ("m-3m", (1, 1, 0), 6),
        ("m-3", (1, 1, 1), 4),
        ("6/mmm", (0, 0, 1), 1),
    ],
)
def test_poles_are_the_members_up_to_sign(group, direction, m):
    v = pole_vectors(_random(5), direction, laue_group(group))
    assert v.shape == (5, m, 3)
    assert bool((v[..., 2] >= 0).all())
    torch.testing.assert_close(v.norm(dim=-1), torch.ones(5, m, dtype=torch.float64))


def test_identity_poles_of_100_are_the_sample_axes():
    v = pole_vectors(EYE, (1, 0, 0), laue_group("m-3m"))[0]
    got = sorted(tuple(round(float(c), 9) for c in row.abs()) for row in v)
    assert got == [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)]


def test_cell_solid_angles_are_exact():
    for n in (1, 2, 7, 64, 181):
        assert float(_cell_solid_angles(n).sum()) == pytest.approx(
            2 * math.pi, rel=1e-12
        )
    # rim cells against a fine sub-grid (its own error ~1e-6 of a cell)
    n = 11
    om = _cell_solid_angles(n)
    w = 2 * math.sqrt(2) / n
    s = (torch.arange(2000, dtype=torch.float64) + 0.5) / 2000
    for i, j in [(0, 5), (1, 1), (2, 0), (5, 10), (0, 3), (3, 9)]:
        yy, xx = (
            -math.sqrt(2) + (i + s[:, None]) * w,
            -math.sqrt(2) + (j + s[None, :]) * w,
        )
        fine = float(((xx**2 + yy**2) <= 2).double().mean()) * w * w
        assert float(om[i, j]) == pytest.approx(fine, abs=1e-5 * w * w)


@pytest.mark.parametrize("device", DEVICES)
def test_random_orientations_give_one_mrd(device):
    q = _random(40_000, seed=3).to(device)
    pf = pole_figure(
        q, (1, 1, 1), laue_group("m-3m").to(device), n_bins=21, sigma_deg=0.0
    )
    assert pf.mrd.device.type == device and pf.multiplicity == 4
    inner = pf.mrd[torch.isfinite(pf.mrd)]
    # 160k poles over ~350 cells: Poisson scatter ~ 5 %
    assert float(inner.mean()) == pytest.approx(1.0, abs=0.03)
    prof = pole_density_profile(
        q, (1, 1, 1), laue_group("m-3m").to(device), torch.linspace(0, 90, 10)
    )
    torch.testing.assert_close(
        prof.cpu(), torch.ones(9, dtype=torch.float64), atol=0.05, rtol=0
    )


def test_smoothing_does_not_dilute_the_rim():
    # uniform poles: the rim stays at 1 m.r.d. with smoothing (a plain
    # Gaussian of the counts would drop it to about one half)
    q = _random(60_000, seed=5)
    pf = pole_figure(q, (1, 1, 1), laue_group("m-3m"), n_bins=61, sigma_deg=3.0)
    c = pf.centers
    r = torch.sqrt(c[None, :] ** 2 + c[:, None] ** 2)
    rim = torch.isfinite(pf.mrd) & (r > 1.3)
    assert float(pf.mrd[rim].mean()) == pytest.approx(1.0, abs=0.03)


def test_sample_x_is_the_column_axis():
    # one pole 30 deg from z toward +x: row = centre, column right of it
    q = _about((0, 1, 0), 30.0)
    n = 91
    pf = pole_figure(q, (0, 0, 1), laue_group("-1"), n_bins=n, sigma_deg=0.0)
    w = 2 * math.sqrt(2) / n
    col = int((2 * math.sin(math.radians(15.0)) + math.sqrt(2)) // w)
    hit = torch.nonzero(pf.mrd.nan_to_num(0.0) > 0).tolist()
    assert hit == [[n // 2, col]]


def test_equatorial_poles_are_kept():
    # identity: <100> poles at z and on the rim at +x and +y (and their
    # antipodes); no pole may fall into a cell of zero solid angle
    for n in (7, 8, 91, 181):
        pf = pole_figure(EYE, (1, 0, 0), laue_group("m-3m"), n_bins=n, sigma_deg=0.0)
        total = float(torch.nansum(pf.mrd * _cell_solid_angles(n)))
        assert total == pytest.approx(2 * math.pi, rel=1e-12)


@pytest.mark.parametrize(
    ("q", "match"),
    [
        (torch.zeros(0, 4, dtype=torch.float64), "non-empty"),
        (torch.tensor([[1.0, 0.0, 0.0, math.nan]]), "non-finite"),
        (torch.zeros(2, 4), "norm"),
        (torch.zeros(3), "non-empty"),
    ],
)
def test_bad_orientations_are_refused(q, match):
    with pytest.raises(ValueError, match=match):
        pole_figure(q, (1, 1, 1), laue_group("m-3m"))
    with pytest.raises(ValueError, match=match):
        pole_density_profile(q, (1, 1, 1), laue_group("m-3m"), [0.0, 90.0])


def test_fibre_peaks_at_zero_and_70_degrees():
    # <111> fibre along z: random rotations about z of a [111]-up crystal
    up = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64) / math.sqrt(3)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    ax = torch.linalg.cross(up, z)
    q0 = _about(ax.tolist(), math.degrees(math.acos(float(up @ z))))
    phis = torch.linspace(0, 360, 721, dtype=torch.float64)[:-1]
    q = quaternion.multiply(
        torch.cat([_about((0, 0, 1), float(p)) for p in phis]), q0.expand(720, 4)
    )
    edges = torch.arange(0, 91, 1.0)
    prof = pole_density_profile(q, (1, 1, 1), laue_group("m-3m"), edges)
    peaks = set(torch.nonzero(prof > 1.0).reshape(-1).tolist())
    assert peaks == {0, 70}
    pf = pole_figure(q, (1, 1, 1), laue_group("m-3m"), n_bins=61, sigma_deg=2.0)
    c = 30
    assert float(pf.mrd[c, c]) == float(pf.mrd.nan_to_num(-1.0).max())


def test_weights_and_validation():
    q = torch.cat([EYE, _about((1, 0, 0), 30.0)])
    ops = laue_group("m-3m")
    a = pole_figure(q, (1, 0, 0), ops, n_bins=31, sigma_deg=0.0, weights=[1.0, 0.0])
    b = pole_figure(q[:1], (1, 0, 0), ops, n_bins=31, sigma_deg=0.0)
    torch.testing.assert_close(a.mrd, b.mrd, equal_nan=True)
    for bad in ([1.0], [1.0, -1.0], [0.0, 0.0], [1.0, math.nan]):
        with pytest.raises(ValueError, match="weights"):
            pole_figure(q, (1, 0, 0), ops, weights=bad)
    with pytest.raises(ValueError, match="n_bins"):
        pole_figure(q, (1, 0, 0), ops, n_bins=0)
    with pytest.raises(ValueError, match="sigma_deg"):
        pole_figure(q, (1, 0, 0), ops, sigma_deg=-1.0)
    with pytest.raises(ValueError, match="direction"):
        pole_figure(q, (0, 0, 0), ops)
    for edges in ([0.0], [10.0, 5.0], [0.0, 95.0]):
        with pytest.raises(ValueError, match="edges_deg"):
            pole_density_profile(q, (1, 0, 0), ops, edges)


def test_profile_counts_a_pole_on_the_last_edge():
    # identity: <100> poles at chi = 0 (z) and 90 (x, y)
    prof = pole_density_profile(EYE, (1, 0, 0), laue_group("m-3m"), [0.0, 45.0, 90.0])
    w0 = 2 * math.pi * (1 - math.cos(math.radians(45.0)))
    w1 = 2 * math.pi * math.cos(math.radians(45.0))
    torch.testing.assert_close(
        prof, torch.tensor([1 / w0, 2 / w1], dtype=torch.float64) * 2 * math.pi / 3
    )

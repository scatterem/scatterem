"""Seed aperture from bright-field shifts (``direct._freeform_seed``).

The registration and the phase fit are tested in ``test_subpixel.py`` and
``test_freeform_chi_fit.py``. These tests cover the coarse-to-fine
registration and the assembly on synthetic scans with planted shifts.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from scatterem.reconstruction.ptychography.direct import (
    FreeformSeedConfig,
    freeform_seed_from_scan,
    pairwise_bright_field_shifts,
    point_invert_detector,
)


def _smooth_object(n: int = 64, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    base = torch.as_tensor(rng.standard_normal((n, n)), dtype=torch.float32)
    k2 = torch.fft.fftfreq(n)[:, None] ** 2 + torch.fft.fftfreq(n)[None] ** 2
    return torch.fft.ifft2(torch.fft.fft2(base) * torch.exp(-k2 * 300)).real


@pytest.mark.parametrize("sync_irls", [0, 3])
def test_pairwise_shifts_recover_planted_shifts(sync_irls: int) -> None:
    """Virtual images = one object shifted by a smooth field over a disk."""
    n = 64
    obj = _smooth_object(n)
    yy, xx = np.mgrid[0:24, 0:24]
    coords = np.argwhere(np.hypot(yy - 11.5, xx - 11.5) < 10)
    true = np.stack(
        [
            0.15 * (coords[:, 0] - 11.5) + 0.02 * (coords[:, 1] - 11.5) ** 2,
            -0.1 * (coords[:, 1] - 11.5),
        ],
        1,
    ).astype(np.float32)
    k = torch.fft.fftfreq(n)
    g0 = torch.fft.fft2(obj)
    spectra = torch.stack(
        [
            g0 * torch.exp(-2j * math.pi * (s[0] * k[:, None] + s[1] * k[None]))
            for s in torch.as_tensor(true)
        ]
    )
    got = pairwise_bright_field_shifts(spectra, coords, (2, 1), 10, sync_irls=sync_irls)
    got = got.numpy()
    ref = true - true.mean(0)
    # The registration measures the shift of image j against image i; the
    # sign convention is the one of ``relative_shifts``.
    err = min(np.abs(got - ref).max(), np.abs(got + ref).max())
    assert err < 0.05
    assert abs(got.mean(0)).max() < 1e-5


def _planted_vortex_scan(branch: float, charge: int = 4) -> tuple[torch.Tensor, float]:
    """Every BF pixel's image = one object shifted by ``grad chi / 2 pi``.

    ``chi`` = vortex of ``charge`` + quadrupole (the geometric shift model).
    """
    h = w = n = 48
    radius = 16.0
    dk = 1.0 / 96  # 1/A; the scan step is 1 A
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - h / 2, xx - w / 2
    sn, cs = math.sin(math.radians(branch)), math.cos(math.radians(branch))
    needle = (np.abs(dy * cs - dx * sn) <= 2.5) & (dy * sn + dx * cs >= 0)
    disk = (np.hypot(dy, dx) < radius) & ~needle
    r2 = np.maximum(dy**2 + dx**2, 1e-9)
    gy = (charge * dx / r2 + 3 * (-2 * dy / radius**2)) / dk
    gx = (-charge * dy / r2 + 3 * (2 * dx / radius**2)) / dk
    sy, sx = gy / (2 * math.pi), gx / (2 * math.pi)
    fo = np.fft.fft2(_smooth_object(n, seed=1).numpy() + 3.0)
    k = np.fft.fftfreq(n)
    cube = np.zeros((n, n, h, w), np.float32)
    for y, x in zip(*np.nonzero(disk), strict=True):
        ph = np.exp(-2j * np.pi * (sy[y, x] * k[:, None] + sx[y, x] * k[None]))
        cube[:, :, y, x] = np.fft.ifft2(fo * ph).real
    return torch.as_tensor(cube), dk


def test_seed_reads_the_planted_winding() -> None:
    """The winding is read off the fitted chi, never modelled."""
    branch = 260.0
    cube, dk = _planted_vortex_scan(branch)
    cfg = FreeformSeedConfig(resolution=(16, 24), band_half_width=4.0, sync_irls=3)
    seed = freeform_seed_from_scan(cube, dk, 1.0, 0.0, branch, cfg)
    assert seed.complex_aperture.shape == (48, 48)
    assert seed.complex_aperture.dtype == torch.complex64
    w = seed.seam_winding.abs().numpy()
    assert np.all(np.abs(w[1:] - 4) < 0.3), seed.seam_winding
    # One shift per bright-field pixel; the fit leaves out the band pixels.
    n_bf = int((cube.mean((0, 1)) / cube.mean((0, 1)).max() > 0.3).sum())
    assert seed.shifts.shape == (n_bf, 2)
    assert 0 < int(seed.fit_mask.sum()) < n_bf
    assert set(seed.timings) == {"vbf_fft", "pairwise_shifts", "chi_fit", "total"}


def test_seed_aperture_scales_the_whole_phase() -> None:
    cube, dk = _planted_vortex_scan(260.0)
    cfg = FreeformSeedConfig(band_half_width=4.0)
    seed = freeform_seed_from_scan(cube, dk, 1.0, 0.0, 260.0, cfg)
    amp, chi = seed.aperture_amplitude, seed.aberration_phase
    a1 = seed.seed_aperture()
    assert a1.dtype == torch.complex64
    torch.testing.assert_close(a1, (amp * torch.exp(1j * chi)).to(torch.complex64))
    torch.testing.assert_close(seed.seed_aperture(0.0).real, amp)
    torch.testing.assert_close(
        seed.seed_aperture(0.5), (amp * torch.exp(0.5j * chi)).to(torch.complex64)
    )
    # complex_aperture carries the opposite sign of chi.
    torch.testing.assert_close(seed.complex_aperture, a1.conj())


def test_scan_crop_uses_the_central_positions() -> None:
    cube, dk = _planted_vortex_scan(260.0)
    cfg = FreeformSeedConfig(band_half_width=4.0, scan_crop=32)
    seed = freeform_seed_from_scan(cube, dk, 1.0, 0.0, 260.0, cfg)
    ref = freeform_seed_from_scan(
        cube[8:40, 8:40].contiguous(),
        dk,
        1.0,
        0.0,
        260.0,
        FreeformSeedConfig(band_half_width=4.0),
    )
    torch.testing.assert_close(seed.shifts, ref.shifts)


def test_seed_refuses_a_cube_that_is_not_4d() -> None:
    with pytest.raises(ValueError, match="4-D"):
        freeform_seed_from_scan(torch.zeros(4, 8, 8), 0.01, 1.0, 0.0, 0.0)


def test_point_inversion_is_k_to_minus_k_and_its_own_inverse() -> None:
    x = torch.arange(2 * 6 * 6, dtype=torch.float32).reshape(2, 6, 6)
    p = point_invert_detector(x)
    for i in range(6):
        for j in range(6):
            assert p[1, i, j] == x[1, (-i) % 6, (-j) % 6]
    torch.testing.assert_close(point_invert_detector(p), x)

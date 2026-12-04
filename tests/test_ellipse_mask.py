"""Tests of the elliptical low-pass mask and the low-pass filter (B and C).

Oracles: masks computed in the test from integer indices, the mirror
symmetry of the mask, the alias-free product on a zero-padded grid
(Kirkland 2010, sec. 6.8), plane waves and an explicit FFT filter.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from scatterem.physics.periodic_sampling import (
    clear_mask_cache,
    ellipse_mask,
    lowpass_ellipse,
    mask_cache_stats,
)

GRIDS = [(8, 8), (9, 9), (8, 13), (16, 10), (12, 12)]
RHOS = [2 / 3, (0.75, 0.45)]


def _indices(n: int) -> np.ndarray:
    return np.array([j if 2 * j < n else j - n for j in range(n)], dtype=np.float64)


def _num_den(shape, rho):
    rho_y, rho_x = (rho, rho) if np.ndim(rho) == 0 else rho
    r_y, r_x = rho_y * shape[0] / 2, rho_x * shape[1] / 2
    jy, jx = np.meshgrid(_indices(shape[0]), _indices(shape[1]), indexing="ij")
    return (jy * r_x) ** 2 + (jx * r_y) ** 2, (r_y * r_x) ** 2


def _oracle(shape, rho, fade_depth=0.0, strict=True):
    num, den = _num_den(shape, rho)
    inside = num < den if strict else num <= den
    if fade_depth == 0.0:
        return inside.astype(np.float64)
    t = 1.0 - np.sqrt(num / den)
    edge = 0.5 * (1.0 - np.cos(np.pi * np.clip(t, 0, fade_depth) / fade_depth))
    return np.where(inside, np.where(t >= fade_depth, 1.0, edge), 0.0)


@pytest.mark.parametrize("shape", GRIDS)
@pytest.mark.parametrize("rho", RHOS)
def test_hard_edge_matches_index_oracle(shape, rho):
    mask = ellipse_mask(shape, rho, half_last_axis=False, dtype=torch.float64)
    assert mask.shape == shape
    assert np.array_equal(mask.numpy(), _oracle(shape, rho))


def test_hard_edge_control_with_closed_ellipse_fails():
    mask = ellipse_mask(
        (12, 12), 2 / 3, half_last_axis=False, dtype=torch.float64
    ).numpy()
    assert not np.array_equal(mask, _oracle((12, 12), 2 / 3, strict=False))


def _is_even(mask: np.ndarray) -> bool:
    ny, nx = mask.shape
    for a in range(ny):
        for b in range(nx):
            ma, mb = (-a) % ny, (-b) % nx
            if (ny % 2 == 0 and a == ny // 2) or (nx % 2 == 0 and b == nx // 2):
                continue
            if mask[a, b] != mask[ma, mb]:
                return False
    return True


@pytest.mark.parametrize("shape", GRIDS)
@pytest.mark.parametrize("fade_depth", [0.0, 0.3])
def test_mask_is_even_in_frequency(shape, fade_depth):
    mask = ellipse_mask(
        shape,
        (0.75, 0.45),
        half_last_axis=False,
        fade_depth=fade_depth,
        dtype=torch.float64,
    )
    assert _is_even(mask.numpy())
    assert not _is_even(np.roll(mask.numpy(), 1, axis=1))


@pytest.mark.parametrize("shape", [(16, 16), (17, 23)])
@pytest.mark.parametrize("fade_depth", [0.1, 0.3])
def test_smooth_edge_values_and_monotone_lines(shape, fade_depth):
    rho = (0.6, 0.8)
    mask = ellipse_mask(
        shape, rho, half_last_axis=False, fade_depth=fade_depth, dtype=torch.float64
    ).numpy()
    num, den = _num_den(shape, rho)
    r = np.sqrt(num / den)
    assert np.all((mask >= 0) & (mask <= 1))
    assert np.all(mask[num >= den] == 0)
    assert np.all(mask[(1 - r >= fade_depth) & (num < den)] == 1)
    assert np.allclose(mask, _oracle(shape, rho, fade_depth), rtol=0, atol=1e-14)
    linear = np.where(num < den, np.clip((1 - r) / fade_depth, 0, 1), 0)
    assert not np.allclose(mask, linear, rtol=0, atol=1e-3)
    for a, b in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (1, 3), (3, 2)]:
        steps = range(max(shape))
        line = [
            mask[m * a % shape[0], m * b % shape[1]]
            for m in steps
            if m * a <= shape[0] // 2 - 1 and m * b <= shape[1] // 2 - 1
        ]
        assert np.all(np.diff(line) <= 0)


def test_edge_outside_cut_control_fails():
    shape, rho, w = (16, 16), 0.6, 0.2
    num, den = _num_den(shape, rho)
    r = np.sqrt(num / den)
    outside_edge = np.clip((1.2 - r) / w, 0, 1)
    assert np.any(outside_edge[num >= den] > 0)


@pytest.mark.parametrize("shape,rho,j", [((12, 12), 2 / 3, 4), ((16, 16), 0.5, 4)])
@pytest.mark.parametrize("fade_depth", [0.0, 0.25])
def test_points_on_cut_are_zero(shape, rho, j, fade_depth):
    mask = ellipse_mask(
        shape, rho, half_last_axis=False, fade_depth=fade_depth, dtype=torch.float64
    )
    for a, b in [(j, 0), (-j, 0), (0, j), (0, -j)]:
        assert mask[a % shape[0], b % shape[1]] == 0
    assert mask[(j - 1), 0] > 0


@pytest.mark.parametrize("fade_depth", [0.0, 0.25])
def test_pythagorean_points_on_cut_are_zero(fade_depth):
    mask = ellipse_mask(
        (20, 20), 0.5, half_last_axis=False, fade_depth=fade_depth, dtype=torch.float64
    )
    for a, b in [(3, 4), (4, 3), (-3, 4), (4, -3), (5, 0), (0, -5)]:
        assert mask[a % 20, b % 20] == 0


def _product_error(rho: float) -> float:
    gen = torch.Generator().manual_seed(7)
    shape = (24, 30)
    a = torch.randn(shape, dtype=torch.complex128, generator=gen)
    b = torch.randn(shape, dtype=torch.complex128, generator=gen)
    a_lim, b_lim = lowpass_ellipse(a, rho), lowpass_ellipse(b, rho)
    on_grid = lowpass_ellipse(a_lim * b_lim, rho)
    big = (2 * shape[0], 2 * shape[1])

    def pad(f):
        spec = np.fft.fftshift(np.fft.fft2(f.numpy()))
        out = np.zeros(big, dtype=complex)
        oy, ox = big[0] // 2 - shape[0] // 2, big[1] // 2 - shape[1] // 2
        out[oy : oy + shape[0], ox : ox + shape[1]] = spec
        return np.fft.ifft2(np.fft.ifftshift(out)) * 4

    prod_spec = np.fft.fftshift(np.fft.fft2(pad(a_lim) * pad(b_lim)))
    oy, ox = big[0] // 2 - shape[0] // 2, big[1] // 2 - shape[1] // 2
    small = np.fft.ifftshift(prod_spec[oy : oy + shape[0], ox : ox + shape[1]]) / 4
    mask = ellipse_mask(shape, rho, half_last_axis=False, dtype=torch.float64).numpy()
    ref = np.fft.ifft2(small * mask)
    return float(np.abs(on_grid.numpy() - ref).max() / np.abs(ref).max())


def test_alias_free_size_gives_exact_product():
    assert _product_error(2 / 3) < 1e-12


def test_larger_ellipse_aliases_control():
    assert _product_error(0.8) > 1e-3


@pytest.mark.parametrize("fade_depth", [0.0, 0.2])
def test_float32_is_rounded_float64(fade_depth):
    m64 = ellipse_mask(
        (31, 40),
        (0.7, 0.55),
        half_last_axis=False,
        fade_depth=fade_depth,
        dtype=torch.float64,
    )
    m32 = ellipse_mask(
        (31, 40),
        (0.7, 0.55),
        half_last_axis=False,
        fade_depth=fade_depth,
        dtype=torch.float32,
    )
    ref = m64.numpy().astype(np.float32)
    diff = np.abs(m32.numpy().astype(np.float64) - m64.numpy())
    assert np.all(diff <= 0.5 * np.spacing(ref).astype(np.float64))


def test_cuda_mask_equals_cpu(require_cuda):
    cpu = ellipse_mask(
        (33, 40), 0.6, half_last_axis=False, fade_depth=0.2, dtype=torch.float32
    )
    gpu = ellipse_mask(
        (33, 40),
        0.6,
        half_last_axis=False,
        fade_depth=0.2,
        device=require_cuda,
        dtype=torch.float32,
    )
    assert gpu.device.type == "cuda"
    assert torch.equal(cpu, gpu.cpu())


def test_store_cost_bound_and_safety():
    clear_mask_cache()
    shape = (256, 256)
    start = time.perf_counter()
    first = ellipse_mask(
        shape, 0.6, half_last_axis=False, fade_depth=0.2, dtype=torch.float64
    )
    t_first = time.perf_counter() - start
    stats = mask_cache_stats()
    assert (stats.misses, stats.hits) == (1, 0)
    times = []
    for _ in range(1000):
        start = time.perf_counter()
        ellipse_mask(
            shape, 0.6, half_last_axis=False, fade_depth=0.2, dtype=torch.float64
        )
        times.append(time.perf_counter() - start)
    stats = mask_cache_stats()
    assert (stats.misses, stats.hits) == (1, 1000)
    assert np.median(times) < t_first / 5
    first.zero_()
    again = ellipse_mask(
        shape, 0.6, half_last_axis=False, fade_depth=0.2, dtype=torch.float64
    ).numpy()
    assert np.allclose(again, _oracle(shape, 0.6, 0.2), rtol=0, atol=1e-14)
    assert not np.allclose(first.numpy(), _oracle(shape, 0.6, 0.2), atol=1e-14)
    for k in range(100):
        ellipse_mask((64, 64 + k), 0.5, half_last_axis=False)
    stats = mask_cache_stats()
    assert stats.entries <= 32 and stats.nbytes <= 256 * 1024**2
    clear_mask_cache()


@pytest.mark.parametrize("nx", [10, 11])
@pytest.mark.parametrize("fade_depth", [0.0, 0.3])
def test_half_spectrum_layout(nx, fade_depth):
    shape = (9, nx)
    full = ellipse_mask(
        shape,
        (0.6, 0.9),
        half_last_axis=False,
        fade_depth=fade_depth,
        dtype=torch.float64,
    )
    half = ellipse_mask(
        shape,
        (0.6, 0.9),
        fade_depth=fade_depth,
        half_last_axis=True,
        dtype=torch.float64,
    )
    assert half.shape == (9, nx // 2 + 1)
    for n in range(nx // 2 + 1):
        assert torch.equal(half[:, n], full[:, n])
        assert torch.equal(half[:, n], full[:, (-n) % nx])
    wrong = ellipse_mask(
        (9, nx // 2 + 1),
        (0.6, 0.9),
        half_last_axis=False,
        fade_depth=fade_depth,
        dtype=torch.float64,
    )
    assert not torch.equal(half, wrong)


def test_invalid_mask_arguments():
    for kwargs in [
        dict(nyquist_fraction=0.0),
        dict(nyquist_fraction=1.2),
        dict(fade_depth=1.0),
        dict(fade_depth=-0.1),
    ]:
        args = dict(nyquist_fraction=2 / 3, half_last_axis=False) | kwargs
        with pytest.raises(ValueError):
            ellipse_mask((8, 8), **args)
    with pytest.raises(TypeError):
        ellipse_mask((8, 8), 2 / 3, half_last_axis=False, dtype=torch.complex64)
    with pytest.raises(TypeError):
        lowpass_ellipse(torch.ones(4, 4), 2 / 3)


def test_omitted_fraction_or_layout_raises():
    with pytest.raises(TypeError):
        ellipse_mask((8, 8), 2 / 3)
    with pytest.raises(TypeError):
        ellipse_mask((8, 8), half_last_axis=False)
    with pytest.raises(TypeError):
        lowpass_ellipse(torch.ones(4, 4, dtype=torch.complex64))


# ---- C. low-pass filter -------------------------------------------------


@pytest.mark.parametrize("fade_depth", [0.0, 0.3])
def test_plane_waves_are_scaled_by_mask(fade_depth):
    shape = (10, 9)
    mask = ellipse_mask(
        shape, 0.8, half_last_axis=False, fade_depth=fade_depth, dtype=torch.float64
    )
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    seen = set()
    for a in range(shape[0]):
        for b in range(shape[1]):
            wave = torch.from_numpy(
                np.exp(2j * np.pi * (a * y / shape[0] + b * x / shape[1]))
            )
            out = lowpass_ellipse(wave, 0.8, fade_depth=fade_depth)
            value = float(mask[a, b])
            seen.add("one" if value == 1 else "zero" if value == 0 else "edge")
            assert torch.allclose(out, value * wave, rtol=0, atol=1e-12)
            assert not torch.allclose(out, (value + 0.1) * wave, rtol=0, atol=1e-12)
    assert seen == ({"one", "zero", "edge"} if fade_depth else {"one", "zero"})


def test_filter_equals_explicit_fft_path():
    gen = torch.Generator().manual_seed(3)
    field = torch.randn(14, 11, dtype=torch.complex128, generator=gen)
    mask = ellipse_mask(
        (14, 11), (0.5, 0.7), half_last_axis=False, fade_depth=0.2, dtype=torch.float64
    )
    ref = torch.fft.ifft2(torch.fft.fft2(field) * mask)
    out = lowpass_ellipse(field, (0.5, 0.7), fade_depth=0.2)
    assert (out - ref).abs().max() <= 1e-14 * ref.abs().max()


def test_hard_filter_is_idempotent_and_smooth_is_not():
    rho = 2 / 3
    gen = torch.Generator().manual_seed(4)
    field = torch.randn(16, 15, dtype=torch.complex128, generator=gen)
    once = lowpass_ellipse(field, rho)
    assert torch.allclose(lowpass_ellipse(once, rho), once, rtol=0, atol=1e-13)
    soft = lowpass_ellipse(field, rho, fade_depth=0.3)
    again = lowpass_ellipse(soft, rho, fade_depth=0.3)
    assert not torch.allclose(again, soft, atol=1e-6)


def test_batch_broadcast_and_input_unchanged():
    gen = torch.Generator().manual_seed(5)
    field = torch.randn(3, 2, 12, 10, dtype=torch.complex64, generator=gen)
    saved = field.clone()
    out = lowpass_ellipse(field, 0.6, fade_depth=0.1)
    assert out.shape == field.shape and out.dtype == field.dtype
    assert torch.equal(field, saved)
    for i in range(3):
        for k in range(2):
            single = lowpass_ellipse(field[i, k], 0.6, fade_depth=0.1)
            assert torch.allclose(out[i, k], single, rtol=0, atol=1e-6)


@pytest.mark.parametrize("fade_depth", [0.0, 0.3])
def test_lowpass_gradcheck(fade_depth):
    gen = torch.Generator().manual_seed(6)
    field = torch.randn(6, 7, dtype=torch.complex128, generator=gen, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda f: lowpass_ellipse(f, 0.7, fade_depth=fade_depth), (field,)
    )

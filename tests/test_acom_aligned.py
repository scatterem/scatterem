import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom.aligned import (
    AlignedPatterns,
    fill_bad_pixels,
    shift_to_center,
)

SIDE = 32


def _spot(cy: float, cx: float, sigma: float = 2.0) -> np.ndarray:
    yy, xx = np.mgrid[:SIDE, :SIDE].astype(np.float64)
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))


def _centroid(img: np.ndarray) -> tuple[float, float]:
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    s = img.sum()
    return float((img * yy).sum() / s), float((img * xx).sum() / s)


def test_shift_to_center_moves_beam_to_reference() -> None:
    centers = [(12.3, 17.8), (19.0, 11.5), (16.0, 16.0)]
    p = torch.as_tensor(np.stack([_spot(*c) for c in centers]), dtype=torch.float32)
    out = shift_to_center(p, torch.tensor(centers), (15.5, 14.25)).numpy()
    for img in out:
        cy, cx = _centroid(img)
        assert cy == pytest.approx(15.5, abs=0.05)
        assert cx == pytest.approx(14.25, abs=0.05)
    # counts are conserved away from the edge
    assert out.sum(axis=(1, 2)) == pytest.approx(p.sum(dim=(1, 2)).numpy(), rel=1e-3)


def test_shift_to_center_rejects_wrong_centres() -> None:
    with pytest.raises(ValueError, match="centers"):
        shift_to_center(torch.zeros(2, SIDE, SIDE), torch.zeros(3, 2), (0.0, 0.0))


def test_fill_bad_pixels_uses_good_neighbours() -> None:
    p = torch.arange(SIDE * SIDE, dtype=torch.float32).reshape(1, SIDE, SIDE)
    bad = torch.zeros(SIDE, SIDE, dtype=torch.bool)
    bad[:, 15:17] = True  # two-pixel-wide gap
    out = fill_bad_pixels(p * (~bad), bad)
    # independent reference: brute-force mean of the good pixels in the 5 x 5 window
    img, good = p[0].numpy(), ~bad.numpy()
    for r in (3, 16, 28):
        for c in (15, 16):
            win = (slice(max(r - 2, 0), r + 3), slice(max(c - 2, 0), c + 3))
            assert float(out[0, r, c]) == pytest.approx(
                img[win][good[win]].mean(), rel=1e-5
            )
    assert torch.equal(out[0][~bad], p[0][~bad])
    all_bad = fill_bad_pixels(
        torch.ones(1, 3, 3), torch.ones(3, 3, dtype=torch.bool), window=1
    )
    assert torch.equal(all_bad, torch.zeros(1, 3, 3))


def test_fill_bad_pixels_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="window"):
        fill_bad_pixels(
            torch.zeros(1, 4, 4), torch.zeros(4, 4, dtype=torch.bool), window=4
        )
    with pytest.raises(ValueError, match="bad must"):
        fill_bad_pixels(torch.zeros(1, 4, 4), torch.zeros(3, 4, dtype=torch.bool))


def _view(cache_rows: int = 8) -> tuple[AlignedPatterns, np.ndarray]:
    ny, nx = 3, 4
    rng = np.random.default_rng(0)
    centers = 14 + rng.uniform(-2, 2, size=(ny, nx, 2))
    raw = np.stack([_spot(*c) for c in centers.reshape(-1, 2)]).astype(np.float32)
    bad = np.zeros((SIDE, SIDE), bool)
    bad[0, 0] = True
    return AlignedPatterns(
        raw, centers, (16.0, 16.0), bad=bad, cache_rows=cache_rows
    ), raw


def test_aligned_view_rows_and_single_patterns_agree() -> None:
    view, raw = _view(cache_rows=1)
    assert view.shape == raw.shape and len(view) == raw.shape[0]
    single = view[5]  # not cached yet
    rows = view[4:8]
    assert rows.shape == (4, SIDE, SIDE)
    np.testing.assert_allclose(single, rows[1], atol=1e-6)
    np.testing.assert_allclose(view[5], rows[1], atol=1e-6)  # served from the cache
    assert _centroid(rows[1]) == pytest.approx((16.0, 16.0), abs=0.05)
    whole = view[:]
    assert whole.shape == raw.shape
    assert view[8:8].shape == (0, SIDE, SIDE)
    assert len(view._cache) == 1  # cache bounded


def test_aligned_view_rejects_bad_indexing() -> None:
    view, raw = _view()
    with pytest.raises(IndexError, match="whole scan rows"):
        view[1:5]
    with pytest.raises(IndexError, match="unsupported"):
        view[[1, 2]]
    with pytest.raises(ValueError, match="centers"):
        AlignedPatterns(raw, np.zeros((3, 4)), (0.0, 0.0))
    with pytest.raises(ValueError, match="does not match"):
        AlignedPatterns(raw, np.zeros((2, 4, 2)), (0.0, 0.0))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_fill_bad_pixels_ignores_non_finite_bad_values(value: float) -> None:
    p = torch.full((1, 7, 7), 3.0)
    p[0, 3, 3] = value
    bad = torch.zeros(7, 7, dtype=torch.bool)
    bad[3, 3] = True
    out = fill_bad_pixels(p, bad)
    assert torch.isfinite(out).all()
    assert float(out[0, 3, 3]) == pytest.approx(3.0)


def test_shift_to_center_under_a_float64_default_dtype() -> None:
    img = torch.as_tensor(_spot(12.0, 18.0), dtype=torch.float32)[None]
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = shift_to_center(img, torch.tensor([[12.0, 18.0]]), (12.0, 18.0))
    finally:
        torch.set_default_dtype(old)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, img, atol=1e-5, rtol=0)


def test_aligned_view_negative_and_out_of_range_indices() -> None:
    view, _ = _view()
    n, nx = view.shape[0], view.nx
    np.testing.assert_array_equal(view[-1], view[n - 1])
    np.testing.assert_array_equal(view[-2 * nx : -nx], view[n - 2 * nx : n - nx])
    np.testing.assert_array_equal(view[-nx:], view[n - nx : n])
    assert view[-nx:nx].shape == (0, SIDE, SIDE)
    with pytest.raises(IndexError, match="outside"):
        view[n]
    with pytest.raises(IndexError, match="outside"):
        view[-n - 1]

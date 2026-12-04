import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom.nlstem import (
    nlstem_average,
    nlstem_blocks,
)

NY = NX = 24
SIDE = 24


def _rate(spots: list[tuple[float, float, float]]) -> np.ndarray:
    yy, xx = np.mgrid[:SIDE, :SIDE].astype(np.float64)
    out = np.full((SIDE, SIDE), 0.2)
    for cy, cx, amp in spots:
        out += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.5**2))
    return out


RATE_A = _rate([(12, 12, 40), (6, 6, 8), (18, 6, 8), (6, 18, 8)])
RATE_B = _rate([(12, 12, 40), (6, 12, 8), (18, 18, 8), (12, 4, 8)])


def _two_grain_scan(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Left half grain A, right half grain B; Poisson counts."""
    truth = np.empty((NY, NX, SIDE, SIDE))
    truth[:, : NX // 2] = RATE_A
    truth[:, NX // 2 :] = RATE_B
    counts = np.random.default_rng(seed).poisson(truth).astype(np.uint16)
    return counts.reshape(NY * NX, SIDE, SIDE), truth.reshape(NY * NX, SIDE, SIDE)


def _mse(a, b) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - b) ** 2))


@pytest.fixture(scope="module")
def scan():
    counts, truth = _two_grain_scan()
    avg, n_avg = nlstem_average(
        counts, (NY, NX), n_components=12, fit_samples=400, bin_factor=1
    )
    return counts, truth, avg.numpy(), n_avg.numpy().reshape(NY, NX)


def test_noise_drops_by_roughly_the_number_averaged(scan) -> None:
    counts, truth, avg, n_avg = scan
    interior = np.zeros((NY, NX), bool)
    interior[3:-3, 3 : NX // 2 - 3] = True
    interior[3:-3, NX // 2 + 3 : -3] = True
    sel = interior.ravel()
    raw_mse, avg_mse = _mse(counts[sel], truth[sel]), _mse(avg[sel], truth[sel])
    assert avg_mse < 0.15 * raw_mse
    assert np.median(n_avg[interior]) >= 20  # nearly the whole 5 x 5 window
    # variance reduction is close to 1 / n_averaged for Poisson noise
    assert avg_mse == pytest.approx(raw_mse / np.mean(n_avg[interior]), rel=0.5)


def test_neighbours_in_the_other_grain_get_no_weight(scan) -> None:
    counts, truth, avg, n_avg = scan
    # the first column of grain B has at most 3 of its 5 window columns in B
    assert n_avg[:, NX // 2].max() <= 15
    assert n_avg[:, NX // 2 - 1].max() <= 15
    # and the averaged pattern there still looks like its own grain, not the other
    for col, own, other in ((NX // 2 - 1, RATE_A, RATE_B), (NX // 2, RATE_B, RATE_A)):
        idx = np.arange(4, NY - 4) * NX + col
        got = avg[idx]
        assert _mse(got, np.broadcast_to(own, got.shape)) < 0.5 * _mse(
            got, np.broadcast_to(other, got.shape)
        )


def test_very_strict_threshold_changes_nothing(scan) -> None:
    counts, *_ = scan
    avg, n_avg = nlstem_average(
        counts,
        (NY, NX),
        n_components=12,
        fit_samples=400,
        bin_factor=1,
        threshold_z=-1e3,
    )
    assert torch.all(n_avg == 1)
    assert np.allclose(avg.numpy(), counts.astype(np.float32))


def test_very_loose_threshold_averages_the_whole_window() -> None:
    counts, _ = _two_grain_scan(1)
    _, n_avg = nlstem_average(
        counts,
        (NY, NX),
        n_components=12,
        fit_samples=400,
        bin_factor=1,
        threshold_z=1e6,
    )
    n_avg = n_avg.numpy().reshape(NY, NX)
    assert (
        n_avg[10, 10] == 25 and n_avg[0, 0] == 9 and n_avg[0, 10] == 15
    )  # corner, edge


def test_result_does_not_depend_on_the_block_size(scan) -> None:
    counts, _, avg, _ = scan
    for rows in (1, 5, 24):
        other, _ = nlstem_average(
            counts,
            (NY, NX),
            n_components=12,
            fit_samples=400,
            bin_factor=1,
            block_rows=rows,
        )
        assert np.allclose(other.numpy(), avg, atol=1e-5)


def test_blocks_cover_the_scan_once_and_out_receives_the_result(scan) -> None:
    counts, _, avg, _ = scan
    seen = []
    for rows, block, cnt in nlstem_blocks(
        counts, (NY, NX), n_components=12, fit_samples=400, bin_factor=1, block_rows=7
    ):
        seen.append((rows.start, rows.stop))
        assert block.shape == (rows.stop - rows.start, SIDE, SIDE) and cnt.shape == (
            rows.stop - rows.start,
        )
    assert seen[0][0] == 0 and seen[-1][1] == NY * NX
    assert all(a[1] == b[0] for a, b in zip(seen, seen[1:], strict=False))
    out = np.zeros((NY * NX, SIDE, SIDE), np.float32)
    res, _ = nlstem_average(
        counts, (NY, NX), out=out, n_components=12, fit_samples=400, bin_factor=1
    )
    assert res is out and np.allclose(out, avg, atol=1e-5)


def test_binning_keeps_the_test_working() -> None:
    counts, truth = _two_grain_scan(3)
    avg, n_avg = nlstem_average(
        counts, (NY, NX), n_components=8, fit_samples=300, bin_factor=2
    )
    assert n_avg.numpy().reshape(NY, NX)[12, 5] >= 15
    assert _mse(avg.numpy(), truth) < 0.4 * _mse(counts, truth)


def test_rejects_bad_input() -> None:
    counts, _ = _two_grain_scan()
    with pytest.raises(ValueError, match="does not match"):
        nlstem_average(counts, (NY, NX + 1))
    with pytest.raises(ValueError, match=r"\(N, H, W\)"):
        nlstem_average(counts[0], (1, 1))
    with pytest.raises(ValueError, match="at least 1"):
        nlstem_average(counts, (NY, NX), radius=0)

    class Huge:
        shape = (100_000, 192, 192)

    with pytest.raises(ValueError, match="exceeds 4 GB"):
        nlstem_average(Huge(), (320, 312 + 8))


def test_matches_a_direct_reference_loop() -> None:
    """The sparse-matrix average equals a plain per-position loop over the same test."""
    import math

    from scatterem.reconstruction.crystallography.acom import nlstem as mod

    counts, _ = _two_grain_scan(5)
    shape = (NY, NX)
    got, n_got = nlstem_average(
        counts, shape, n_components=10, fit_samples=300, bin_factor=1
    )
    mean, basis = mod._fit_basis(counts, shape, 1, 10, 300, 0)
    feat = ((mod._features_raw(mod._as_float(counts), 1) - mean) @ basis).reshape(
        NY, NX, -1
    )
    limit = 2.0 * (basis.shape[1] + 2.0 * math.sqrt(2.0 * basis.shape[1]))
    frames = counts.astype(np.float64).reshape(NY, NX, SIDE, SIDE)
    for y, x in [(0, 0), (5, 11), (12, 12), (12, 13), (23, 23), (7, 23)]:
        members = [
            (yy, xx)
            for yy in range(max(y - 2, 0), min(y + 3, NY))
            for xx in range(max(x - 2, 0), min(x + 3, NX))
            if (yy, xx) == (y, x)
            or float((feat[yy, xx] - feat[y, x]).square().sum()) <= limit
        ]
        ref = np.mean([frames[yy, xx] for yy, xx in members], axis=0)
        assert np.allclose(got[y * NX + x].numpy(), ref, atol=1e-4)
        assert int(n_got[y * NX + x]) == len(members)

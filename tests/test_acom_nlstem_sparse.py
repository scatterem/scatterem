
import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom import nlstem as dense_mod
from scatterem.reconstruction.crystallography.acom import nlstem_sparse as mod
from scatterem.reconstruction.crystallography.acom.nlstem import nlstem_blocks
from scatterem.reconstruction.crystallography.acom.nlstem_sparse import (
    EventFrames,
    nlstem_blocks_sparse,
)

NY, NX = 13, 11


def _scan(side: int = 20, seed: int = 0) -> np.ndarray:
    """Two grains with Poisson counts, a few empty frames, ``(NY * NX, side, side)``."""
    yy, xx = np.mgrid[:side, :side].astype(np.float64)

    def rate(spots):
        out = np.full((side, side), 0.1)
        for cy, cx, amp in spots:
            out += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 4.5)
        return out

    a = rate([(side / 2, side / 2, 30), (4, 4, 6), (side - 5, 4, 6)])
    b = rate([(side / 2, side / 2, 30), (4, side - 5, 6), (side - 5, side / 2, 6)])
    truth = np.empty((NY, NX, side, side))
    truth[:, : NX // 2], truth[:, NX // 2 :] = a, b
    counts = np.random.default_rng(seed).poisson(truth).astype(np.uint16)
    counts = counts.reshape(NY * NX, side, side)
    counts[[0, 7, NX * 6 + 5, NY * NX - 1]] = 0  # empty frames, also at scan corners
    return counts


class _CSR:
    """``block`` interface over dense counts, as an event reader gives it."""

    def __init__(self, counts: np.ndarray) -> None:
        self.counts = counts
        self.sig_shape = counts.shape[1:]
        self.n_frames = counts.shape[0]
        self.calls: list[tuple[int, int]] = []

    def block(self, start: int, stop: int):
        self.calls.append((start, stop))
        flat = self.counts[start:stop].reshape(stop - start, -1)
        frame, pix = np.nonzero(flat)
        off = np.searchsorted(frame, np.arange(stop - start + 1)).astype(np.int64)
        return off, pix.astype(np.uint32), flat[frame, pix].astype(np.uint32)


def _collect(blocks) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(a.cpu().numpy(), c.cpu().numpy()) for _, a, c in blocks]
    avg, cnt = zip(*pairs, strict=True)
    return np.concatenate(avg), np.concatenate(cnt)


KW = {"n_components": 10, "fit_samples": 200, "threshold_z": 2.0}


@pytest.mark.parametrize(
    ("side", "bin_factor", "block_rows", "fit_samples"),
    # 21: bin 2 drops a line; 30 of the 130 pairs: a random subset, read in runs
    [
        (20, 1, 5, 200),
        (20, 2, 4, 200),
        (21, 2, 13, 200),
        (21, 3, 1, 200),
        (20, 2, 4, 30),
    ],
)
def test_sparse_matches_dense(
    side: int, bin_factor: int, block_rows: int, fit_samples: int
) -> None:
    counts = _scan(side)
    kw = dict(KW, bin_factor=bin_factor, block_rows=block_rows, fit_samples=fit_samples)
    want_avg, want_n = _collect(nlstem_blocks(counts, (NY, NX), **kw))
    got_avg, got_n = _collect(
        nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cpu", **kw)
    )
    assert np.array_equal(got_n, want_n)
    assert 1 < want_n.mean() < 25  # the test includes some neighbours, not all
    np.testing.assert_allclose(got_avg, want_avg, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("bin_factor", "fit_samples"), [(1, 200), (2, 200), (2, 30)])
def test_basis_is_the_dense_basis(
    bin_factor: int, fit_samples: int, monkeypatch
) -> None:
    counts = _scan(20, seed=1)
    want = dense_mod._fit_basis(counts, (NY, NX), bin_factor, 10, fit_samples, 3)
    lut = mod._bin_lut((20, 20), bin_factor, torch.device("cpu"))
    src = _CSR(counts)
    monkeypatch.setattr(mod, "_CHUNK_BINS", 7 * 100)  # the fit features in chunks
    got = mod._fit(src, (NY, NX), lut, (20 // bin_factor) ** 2, (10, fit_samples, 3))
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    left = dense_mod._pair_lefts((NY, NX), fit_samples, 3)
    n_frames = len(np.union1d(left, left + 1))
    if fit_samples < NY * (NX - 1):  # a subset: runs with gaps, neighbours merged
        assert 1 < len(src.calls) < n_frames
    assert sum(b - a for a, b in src.calls) == n_frames  # each frame read once


def test_features_are_the_dense_features() -> None:
    counts = _scan(20, seed=2)
    pca = dense_mod._fit_basis(counts, (NY, NX), 2, 10, 200, 0)
    want = (dense_mod._features_raw(dense_mod._as_float(counts), 2) - pca[0]) @ pca[1]
    ev = mod._read(_CSR(counts), 0, NY * NX, torch.device("cpu"))
    got = mod._features(ev, mod._bin_lut((20, 20), 2, torch.device("cpu")), pca)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)


def test_event_lists_give_the_same_result() -> None:
    counts = _scan(20, seed=4)
    flat = counts.reshape(len(counts), -1)
    events = [np.repeat(np.arange(flat.shape[1]), f) for f in flat]
    src = EventFrames(events, (20, 20))
    off, idx, val = src.block(3, 6)
    assert off[0] == 0 and off[-1] == idx.size == val.sum() == counts[3:6].sum()
    kw = dict(KW, block_rows=3)
    want = _collect(nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cpu", **kw))
    got = _collect(nlstem_blocks_sparse(src, (NY, NX), device="cpu", **kw))
    assert np.array_equal(got[1], want[1])
    np.testing.assert_allclose(got[0], want[0], atol=1e-6)


def test_chunked_work_equals_one_pass(monkeypatch) -> None:
    counts = _scan(20, seed=5)
    kw = dict(KW, block_rows=6)
    want = _collect(nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cpu", **kw))
    monkeypatch.setattr(mod, "_CHUNK_EVENTS", 1000)
    monkeypatch.setattr(mod, "_CHUNK_BINS", 7 * 100)  # 7 frames per GEMM
    got = _collect(nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cpu", **kw))
    assert np.array_equal(got[1], want[1]) and np.array_equal(got[0], want[0])


def test_blocks_cover_the_scan_once() -> None:
    counts = _scan(20)
    seen = [
        (rows.start, rows.stop, avg.shape, cnt.shape)
        for rows, avg, cnt in nlstem_blocks_sparse(
            _CSR(counts), (NY, NX), device="cpu", block_rows=4, **KW
        )
    ]
    assert [s[:2] for s in seen] == [
        (r * NX, min(r + 4, NY) * NX) for r in (0, 4, 8, 12)
    ]
    assert all(s[2] == (s[1] - s[0], 20, 20) and s[3] == (s[1] - s[0],) for s in seen)


def test_default_device_is_the_cpu() -> None:
    _, avg, cnt = next(nlstem_blocks_sparse(_CSR(_scan(20)), (NY, NX), **KW))
    assert avg.device.type == "cpu" and cnt.device.type == "cpu"


def test_rejects_bad_input() -> None:
    counts = _scan(20)
    with pytest.raises(ValueError, match="does not match"):
        next(nlstem_blocks_sparse(_CSR(counts), (NY, NX + 1), device="cpu"))
    with pytest.raises(ValueError, match="at least 1"):
        next(nlstem_blocks_sparse(_CSR(counts), (NY, NX), radius=0, device="cpu"))

    class NoShape:
        def block(self, start, stop):
            raise AssertionError("not reached")

    with pytest.raises(ValueError, match="sig_shape"):
        next(nlstem_blocks_sparse(NoShape(), (NY, NX), device="cpu"))






@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu() -> None:
    counts = _scan(20, seed=6)
    kw = dict(KW, bin_factor=2, block_rows=5)
    want = _collect(nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cpu", **kw))
    got = _collect(nlstem_blocks_sparse(_CSR(counts), (NY, NX), device="cuda", **kw))
    assert np.array_equal(got[1], want[1])
    np.testing.assert_allclose(got[0], want[0], atol=1e-6)



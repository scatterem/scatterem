"""Padded, block-bounded peak distances replace the per-pattern loops."""

import pytest
import torch

import scatterem.reconstruction.crystallography.acom._peak_distances as pd
from scatterem.data.sparse_bragg import BraggPeakTable


def _table(counts, dtype=torch.float32, seed=0) -> BraggPeakTable:
    gen = torch.Generator().manual_seed(seed)
    rows = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    qdet = torch.rand(len(rows), 2, generator=gen, dtype=torch.float64)
    table = BraggPeakTable.from_peak_list(
        rows, qdet.float(), torch.ones(len(rows)), scan_shape=(1, len(counts))
    )
    table.qdet = qdet.to(dtype)  # the constructor stores float32
    return table


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_padded_peaks_keep_csr_order_and_dtype(dtype) -> None:
    table = _table([3, 0, 5, 1], dtype)
    qdet, valid = pd.padded_peaks(table)
    assert qdet.dtype == dtype and qdet.shape == (4, 5, 2)
    assert valid.sum(dim=1).tolist() == [3, 0, 5, 1]
    assert torch.equal(qdet[valid], table.qdet)
    assert not qdet[~valid].any()
    if dtype == torch.float32:
        _, _, reference = table.to_padded()
        assert torch.equal(valid, reference)


def test_padded_peaks_of_an_empty_table_have_one_column() -> None:
    qdet, valid = pd.padded_peaks(_table([0, 0]))
    assert qdet.shape == (2, 1, 2) and not valid.any()


@pytest.mark.parametrize("budget", [None, 1])
def test_nearest_both_matches_the_per_pattern_loop(monkeypatch, budget) -> None:
    if budget is not None:
        monkeypatch.setattr(pd, "PEAK_BLOCK_BYTES", budget)
        monkeypatch.setattr(pd.block_size, "__defaults__", (budget,))
    first, second = _table([4, 0, 7, 2], seed=1), _table([3, 5, 0, 6], seed=2)
    a, av = pd.padded_peaks(first)
    b, bv = pd.padded_peaks(second)
    near_a, near_b = pd.nearest_both(a, av, b, bv)
    for pattern in range(4):
        x = first.qdet[first.offsets[pattern] : first.offsets[pattern + 1]]
        y = second.qdet[second.offsets[pattern] : second.offsets[pattern + 1]]
        if len(x) and len(y):
            d = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
            torch.testing.assert_close(near_a[pattern, : len(x)], d.amin(1))
            torch.testing.assert_close(near_b[pattern, : len(y)], d.amin(0))
        else:
            assert torch.isinf(near_a[pattern]).all()
            assert torch.isinf(near_b[pattern]).all()
    assert torch.isinf(near_a[~av]).all() and torch.isinf(near_b[~bv]).all()


def test_block_size_bounds_rows() -> None:
    assert pd.block_size(10, 100, budget=1000) == 10
    assert pd.block_size(100, 100, budget=1000) == 10
    assert pd.block_size(100, 10**9, budget=1000) == 1
    assert pd.block_size(0, 10, budget=1000) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_distance_block_estimate_counts_live_intermediates(dtype) -> None:
    # diff (2), its square (2) and their sum (1) are alive together, plus the
    # one-byte pair mask: a block of `rows` patterns stays within the budget
    item = torch.empty((), dtype=dtype).element_size()
    assert pd.distance_bytes_per_pair(dtype) == 5 * item + 1

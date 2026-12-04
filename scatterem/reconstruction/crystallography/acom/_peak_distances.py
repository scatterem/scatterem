"""Padded, block-bounded detector distances between peak sets of many patterns.

The per-pattern loops of the evidence and support metrics become padded
``(B, Ma, Mb)`` distance blocks over pattern chunks, under a small fixed
working-set budget. Distances are explicit differences
``sqrt((a - b)^2 summed over (qy, qx))``, never the cancellation-prone GEMM
form, so they do not depend on the matmul precision.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable

# Working-set budget of one distance block, in bytes.
PEAK_BLOCK_BYTES = 256_000_000


def padded_peaks(
    table: BraggPeakTable, dtype: torch.dtype | None = None
) -> tuple[Tensor, Tensor]:
    """The table's peaks as ``(N, Mmax, 2)`` coordinates and an ``(N, Mmax)`` mask.

    The layout of :meth:`BraggPeakTable.to_padded` (peak ``j`` of position
    ``b`` in column ``j``, ``Mmax >= 1``, zero padding), but the coordinates
    keep the table's dtype (or take ``dtype``) -- ``to_padded`` writes
    float32, which a float64 table cannot be scattered into. Row-major order
    of the mask's True entries is the table's CSR peak order.
    """
    n, device = len(table), table.qdet.device
    offsets = table.offsets.to(device)
    counts = offsets.diff()
    m_max = max(int(counts.max()), 1) if n else 1
    valid = torch.arange(m_max, device=device)[None, :] < counts[:, None]
    dtype = table.qdet.dtype if dtype is None else dtype
    qdet = torch.zeros(n, m_max, 2, dtype=dtype, device=device)
    qdet[valid] = table.qdet.to(dtype)
    return qdet, valid


def pair_distances(first: Tensor, second: Tensor) -> Tensor:
    """Explicit-difference distances ``(..., Ma, Mb)`` of ``(..., Ma, 2)``, ``(..., Mb, 2)``.

    Elementwise only (no matmul), so the matmul precision cannot touch it.
    """
    diff = first[..., :, None, :] - second[..., None, :, :]
    return diff.square().sum(dim=-1).sqrt()


def distance_bytes_per_pair(dtype: torch.dtype) -> int:
    """Peak working bytes of one (first, second) pair in :func:`nearest_both`.

    :func:`pair_distances` holds the difference and its square (two
    coordinates each) while the sum is formed, ``5`` elements per pair; the
    masking that follows holds the distance, its masked copy and the
    one-byte pair mask, which is less.
    """
    return 5 * torch.empty((), dtype=dtype).element_size() + 1


def block_size(n: int, bytes_per_row: int, budget: int = PEAK_BLOCK_BYTES) -> int:
    """Rows per block so that ``rows * bytes_per_row`` fits ``budget`` (at least 1)."""
    return min(max(budget // max(int(bytes_per_row), 1), 1), max(int(n), 1))


def nearest_both(
    first: Tensor, first_valid: Tensor, second: Tensor, second_valid: Tensor
) -> tuple[Tensor, Tensor]:
    """Per-pattern nearest distance in both directions between two padded sets.

    ``first`` is ``(N, Ma, 2)`` and ``second`` ``(N, Mb, 2)`` with masks.
    Returns ``(N, Ma)``, each first point's distance to the nearest valid
    second point of its pattern, and ``(N, Mb)`` the converse; ``inf`` where
    the other side has no valid point, and on padding.
    """
    n, ma, mb = first.shape[0], first.shape[1], second.shape[1]
    near_first = torch.full((n, ma), torch.inf, dtype=first.dtype, device=first.device)
    near_second = torch.full(
        (n, mb), torch.inf, dtype=second.dtype, device=second.device
    )
    if ma == 0 or mb == 0:
        return near_first, near_second
    rows = block_size(n, ma * mb * distance_bytes_per_pair(first.dtype))
    for i0 in range(0, n, rows):
        block = slice(i0, i0 + rows)
        distance = pair_distances(first[block], second[block])
        pair = first_valid[block][:, :, None] & second_valid[block][:, None, :]
        distance = torch.where(pair, distance, torch.inf)
        near_first[block] = distance.amin(dim=2)
        near_second[block] = distance.amin(dim=1)
    return near_first, near_second

"""Non-local averaging of diffraction patterns over similar neighbouring probe positions.

At high scan speed each nanobeam pattern holds few counts, so disks are weak
and noisy and indexing suffers. Neighbouring probe positions that sit in the
same grain have the same pattern up to noise, so averaging them raises the
signal-to-noise ratio by the number of patterns averaged, without blurring
across a grain boundary: a neighbour is included only if it is statistically
indistinguishable from the pattern being cleaned. This is the pattern-space
counterpart of NLPAR in EBSD. It is **optional**: nothing in ACOM calls it
unless you do.

How it stays cheap
------------------
Comparing full frames pixel by pixel (``(2R+1)**2 - 1`` neighbours of
``H * W`` pixels each, for every position) costs ``~1e11`` operations and
re-reads each frame dozens of times on a 100k-pattern scan. Here

1. every frame is reduced once to a short feature vector: sum-binned,
   variance-stabilised by the Anscombe transform and projected on the first
   ``n_components`` principal components fitted on a random subset; the
   distance between two patterns is then a few dozen operations;
2. under the hypothesis that two patterns share one underlying signal the
   squared distance between the noise-whitened features is
   ``2 * chi2(n_components)``, so the inclusion threshold is a calibrated
   quantile (``threshold_z``) and not a tuned constant; the noise level of
   each feature is measured from differences between adjacent probe positions,
   so it needs no Poisson model and holds at any count rate;
3. the scan is processed in row blocks with a halo of ``radius`` rows, so every
   frame is read from the source about once (an ``h5py`` dataset is fine) and
   the averaged patterns are produced block by block instead of held whole.

Assumptions: most pairs of adjacent positions lie in one grain (true for any
polycrystal with grains larger than a probe step); patterns are already aligned, or
the descan drift between neighbouring probe positions is well below one disk
width (typical drift is a few hundredths of a pixel per step).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from scatterem._full_precision import full_precision

__all__ = ["nlstem_average", "nlstem_blocks"]

_ANSCOMBE_OFFSET = 3.0 / 8.0


def _as_float(frames: Any) -> Tensor:
    """Frames as a float32 tensor, whatever the source dtype."""
    return torch.as_tensor(np.asarray(frames)).float()


def _features_raw(frames: Tensor, bin_factor: int) -> Tensor:
    """Sum-bin and Anscombe-transform ``(B, H, W)`` frames to ``(B, D)``."""
    x = frames.clamp_min(0.0)[:, None]
    if bin_factor > 1:
        x = F.avg_pool2d(x, bin_factor) * float(bin_factor**2)  # sum, stays Poisson
    return (2.0 * torch.sqrt(x + _ANSCOMBE_OFFSET)).flatten(1)


def _randomized_axes(x: Tensor, q: int, seed: int, n_iter: int = 3) -> Tensor:
    """Leading ``q`` right-singular vectors of ``x`` by seeded randomized subspace iteration.

    ``torch.pca_lowrank`` draws from the global generator, so two calls give
    slightly different bases. Using a local ``torch.Generator`` makes a run
    reproducible without touching global random state.
    """
    gen = torch.Generator().manual_seed(seed)
    omega = torch.randn(x.shape[1], min(q + 10, min(x.shape)), generator=gen)
    omega = omega.to(x.device)  # drawn on the CPU, so every device gets one omega
    y = torch.linalg.qr(x @ omega).Q
    for _ in range(n_iter):
        y = torch.linalg.qr(x @ (x.T @ y)).Q
    _, _, vh = torch.linalg.svd(y.T @ x, full_matrices=False)
    return vh[:q].T


def _pair_lefts(scan_shape: tuple[int, int], fit_samples: int, seed: int) -> np.ndarray:
    """Sorted flat indices of random positions that have a right-hand neighbour."""
    ny, nx = scan_shape
    rng = np.random.default_rng(seed)
    k = min(fit_samples, ny * (nx - 1))
    flat = np.sort(rng.choice(ny * (nx - 1), size=k, replace=False))
    return (flat // (nx - 1)) * nx + flat % (nx - 1)


def _basis_from_pairs(
    r0: Tensor, r1: Tensor, n_components: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Mean and noise-whitened principal axes from raw features of adjacent pairs."""
    both = torch.cat([r0, r1])
    mean = both.mean(dim=0)
    centred = both - mean
    m = min(n_components, centred.shape[0] - 1, centred.shape[1])
    v = _randomized_axes(centred, m, seed)
    diff = (r0 - r1) @ v
    scale = 1.4826 * diff.abs().median(dim=0).values / math.sqrt(2.0)
    return mean, v / scale.clamp_min(1e-6)


def _fit_basis(
    patterns: Any,
    scan_shape: tuple[int, int],
    bin_factor: int,
    n_components: int,
    fit_samples: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Mean and noise-whitened principal axes, from random pairs of adjacent positions.

    Principal axes come from a random subset. The noise level of each feature is
    then read off the differences between horizontally adjacent positions: most
    pairs lie in one grain and differ only by noise (variance twice that of one
    pattern), and the median absolute deviation ignores the minority that
    straddle a boundary. Dividing by it whitens the features, so a squared
    distance between two patterns of the same signal is ``2 * chi2(m)`` whatever
    the count rate, and nothing assumes a Poisson model.
    """
    left = _pair_lefts(scan_shape, fit_samples, seed)

    def raw(idx: np.ndarray) -> Tensor:
        return _features_raw(
            _as_float(np.stack([np.asarray(patterns[int(i)]) for i in idx])), bin_factor
        )

    with full_precision():  # the sparse path fits at full precision too
        return _basis_from_pairs(raw(left), raw(left + 1), n_components, seed)


def _check_args(
    patterns: Any, scan_shape: tuple[int, int], radius: int, block_rows: int
) -> int:
    shape = tuple(patterns.shape)
    if len(shape) != 3:
        raise ValueError(f"patterns must be (N, H, W), got shape {shape}")
    _check_scan(scan_shape, shape[0], radius, block_rows)
    return shape[0]


def _check_scan(
    scan_shape: tuple[int, int], n_frames: int, radius: int, block_rows: int
) -> None:
    ny, nx = scan_shape
    if ny * nx != n_frames:
        raise ValueError(f"scan_shape {scan_shape} does not match {n_frames} patterns")
    if radius < 1 or block_rows < 1:
        raise ValueError("radius and block_rows must be at least 1")


def nlstem_blocks(
    patterns: Any,
    scan_shape: tuple[int, int],
    *,
    radius: int = 2,
    n_components: int = 48,
    bin_factor: int = 2,
    threshold_z: float = 2.0,
    fit_samples: int = 3000,
    block_rows: int = 8,
    seed: int = 0,
) -> Iterator[tuple[slice, Tensor, Tensor]]:
    """Average each pattern with its statistically identical neighbours, block by block.

    Parameters
    ----------
    patterns : array_like
        Detector counts of shape ``(ny * nx, H, W)`` in row-major scan order;
        an ``h5py`` dataset or ``numpy.memmap`` is read in row blocks.
    scan_shape : tuple of int
        ``(ny, nx)`` of the raster scan.
    radius : int, optional
        Half-width of the square neighbourhood in probe positions; ``2`` means
        a 5 x 5 window. Default 2.
    n_components : int, optional
        Principal components that carry the similarity test. More resolve
        smaller differences (a few degrees of in-plane rotation); fewer merge
        more. Default 48.
    bin_factor : int, optional
        Sum-binning of the frames before the test. Default 2.
    threshold_z : float, optional
        A neighbour is included when its squared feature distance is below the
        chi-square mean plus ``threshold_z`` standard deviations. Larger
        averages more, at the risk of mixing different grains. Default 2.0.
    fit_samples : int, optional
        Random pairs of adjacent positions used to fit the principal axes and
        the noise level. Default 3000.
    block_rows : int, optional
        Scan rows processed together; memory is about ``(block_rows + 2 * radius)
        * nx * H * W * 12`` bytes (2 GB for 8 rows of a 320 x 192 x 192 scan).
        Default 8.
    seed : int, optional
        Seed of the random subset, so a run is reproducible. Default 0.

    Yields
    ------
    rows : slice
        Flat scan indices of the block.
    averaged : torch.Tensor
        Averaged patterns ``(len(rows), H, W)`` float32.
    n_averaged : torch.Tensor
        How many patterns, the pattern itself included, went into each
        average, ``(len(rows),)`` float32; a map of how much the SNR improved.

    Raises
    ------
    ValueError
        If the shapes disagree or ``radius`` or ``block_rows`` is below 1.
    """
    _check_args(patterns, scan_shape, radius, block_rows)
    ny, nx = scan_shape
    mean, basis = _fit_basis(
        patterns, scan_shape, bin_factor, n_components, fit_samples, seed
    )
    m = basis.shape[1]
    limit = 2.0 * (m + threshold_z * math.sqrt(2.0 * m))
    for r0 in range(0, ny, block_rows):
        r1 = min(r0 + block_rows, ny)
        a, b = max(r0 - radius, 0), min(r1 + radius, ny)
        frames = _as_float(patterns[a * nx : b * nx])
        yield (
            slice(r0 * nx, r1 * nx),
            *_average_block(
                frames,
                (b - a, nx),
                (r0 - a, r1 - a),
                radius,
                bin_factor,
                (mean, basis),
                limit,
            ),
        )


def _average_block(
    frames: Tensor,
    shape: tuple[int, int],
    keep: tuple[int, int],
    radius: int,
    bin_factor: int,
    pca: tuple[Tensor, Tensor],
    limit: float,
) -> tuple[Tensor, Tensor]:
    """Average the rows ``keep`` of a block whose frames include a halo."""
    rows, nx = shape
    h, w = frames.shape[-2:]
    k0, k1 = keep
    with full_precision():  # same features as the sparse path at any setting
        feat = (_features_raw(frames, bin_factor) - pca[0]) @ pca[1]
    feat = feat.reshape(rows, nx, -1)
    src, dst = _neighbour_pairs(feat, keep, radius, limit)
    weights = torch.sparse_coo_tensor(
        torch.stack([src, dst]),
        torch.ones(len(src)),
        size=((k1 - k0) * nx, rows * nx),
        check_invariants=False,
    )  # one row per kept position, a 1 for every pattern it averages
    summed = torch.sparse.mm(weights, frames.reshape(rows * nx, h * w))
    count = torch.bincount(src, minlength=(k1 - k0) * nx).float()
    return (summed / count[:, None]).reshape(-1, h, w), count


def _neighbour_pairs(
    feat: Tensor, keep: tuple[int, int], radius: int, limit: float
) -> tuple[Tensor, Tensor]:
    """``(kept position, included neighbour)`` index pairs of a ``(rows, nx, m)`` block.

    A kept position always includes itself. Kept positions count from the first
    kept row; neighbours count from the first row of the block, halo included.
    """
    rows, nx = feat.shape[:2]
    k0, k1 = keep
    dev = feat.device
    cy, cx = torch.meshgrid(
        torch.arange(k0, k1, device=dev), torch.arange(nx, device=dev), indexing="ij"
    )
    centre = feat[k0:k1]
    centre_id = (cy - k0) * nx + cx
    src, dst = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ny_, nx_ = cy + dy, cx + dx
            ok = (
                (ny_ >= 0) & (ny_ < rows) & (nx_ >= 0) & (nx_ < nx)
            )  # stay inside the scan
            if dy or dx:
                near = feat[ny_.clamp(0, rows - 1), nx_.clamp(0, nx - 1)]
                ok &= (near - centre).square().sum(dim=-1) <= limit
            src.append(centre_id[ok])
            dst.append((ny_ * nx + nx_)[ok])
    return torch.cat(src), torch.cat(dst)


def nlstem_average(
    patterns: Any,
    scan_shape: tuple[int, int],
    *,
    out: Any = None,
    **kwargs: Any,
) -> tuple[Any, Tensor]:
    """Average every pattern with its statistically identical neighbours.

    A convenience over :func:`nlstem_blocks` that collects the blocks. For a
    large scan pass ``out`` (any array that takes slice assignment, such as an
    ``h5py`` dataset or ``numpy.memmap``), or iterate :func:`nlstem_blocks`
    and detect disks block by block, so the averaged scan is never held whole.

    Parameters
    ----------
    patterns : array_like
        Detector counts ``(ny * nx, H, W)``.
    scan_shape : tuple of int
        ``(ny, nx)``.
    out : array_like, optional
        Destination for the averaged patterns, shape ``(ny * nx, H, W)``. If
        omitted a float32 tensor is allocated, refused above 4 GB.
    **kwargs
        Passed to :func:`nlstem_blocks` (``radius``, ``n_components``,
        ``bin_factor``, ``threshold_z``, ``fit_samples``, ``block_rows``,
        ``seed``).

    Returns
    -------
    averaged : torch.Tensor or array_like
        ``out`` if given, else the averaged patterns.
    n_averaged : torch.Tensor
        Patterns averaged at each position, ``(ny * nx,)``.

    Raises
    ------
    ValueError
        If no ``out`` is given and the result would exceed 4 GB.
    """
    if len(tuple(patterns.shape)) != 3:
        raise ValueError(
            f"patterns must be (N, H, W), got shape {tuple(patterns.shape)}"
        )
    n, h, w = tuple(patterns.shape)
    if out is None:
        if n * h * w * 4 > 4_000_000_000:
            raise ValueError(
                "result exceeds 4 GB: pass out=... or iterate nlstem_blocks"
            )
        out = torch.empty(n, h, w, dtype=torch.float32)
    counts = torch.empty(n, dtype=torch.float32)
    for rows, block, cnt in nlstem_blocks(patterns, scan_shape, **kwargs):
        out[rows] = block.numpy() if isinstance(out, np.ndarray) else block
        counts[rows] = cnt
    return out, counts

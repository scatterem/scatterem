"""Pattern features and neighbour similarity for clustering scan positions.

The comparison behind :mod:`.clustering` (Lee et al., arXiv:2601.17262, Sec. 2.2):
every diffraction pattern is blurred, restricted to a detector region, sum-binned,
optionally centred and L2-normalised; the dot product of two such feature vectors is
their cosine (or, centred, Pearson) similarity. :func:`neighbour_similarity` streams
the scan one row at a time and keeps only the similarities to the 8 neighbours;
:func:`pattern_features` keeps the (coarser) feature vectors themselves, which
:func:`~.clustering.grow_clusters` needs to compare candidates with a cluster's
running mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "NEIGHBOUR_OFFSETS",
    "NeighbourSimilarity",
    "neighbour_similarity",
    "pattern_features",
]

#: ``(dy, dx)`` scan offsets of the 8 neighbours, in the order of the last axis of
#: :attr:`NeighbourSimilarity.directional`.
NEIGHBOUR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass(frozen=True)
class NeighbourSimilarity:
    """Cosine similarity of every pattern to its 8 scan neighbours.

    Parameters
    ----------
    directional : torch.Tensor
        ``(ny, nx, 8)`` float32 similarity to the neighbour at
        :data:`NEIGHBOUR_OFFSETS` ``[k]``; ``nan`` where that neighbour is outside
        the scan.
    mean : torch.Tensor
        ``(ny, nx)`` float32 mean over the neighbours inside the scan.
    """

    directional: Tensor
    mean: Tensor


def _check_source(
    patterns: Any, scan_shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    shape = tuple(patterns.shape)
    if len(shape) != 3:
        raise ValueError(f"patterns must be (N, H, W), got shape {shape}")
    ny, nx = scan_shape
    if ny < 1 or nx < 1 or ny * nx != shape[0]:
        raise ValueError(f"scan_shape {scan_shape} does not match {shape[0]} patterns")
    return ny, nx, shape[1], shape[2]


def _as_q_mask(q_mask: Any, shape: tuple[int, int], dev: torch.device) -> Tensor | None:
    if q_mask is None:
        return None
    qm = torch.as_tensor(np.asarray(q_mask), device=dev).float()
    if tuple(qm.shape) != shape:
        raise ValueError(f"q_mask must have shape {shape}, got {tuple(qm.shape)}")
    return qm


def _gaussian_kernel(sigma_px: float, device: torch.device) -> Tensor:
    half = max(1, math.ceil(3.0 * sigma_px))
    x = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma_px) ** 2)
    return k / k.sum()


def _features(
    frames: Tensor,
    sigma_px: float,
    q_mask: Tensor | None,
    bin_factor: int,
    center: bool = False,
) -> Tensor:
    """Blur, mask, sum-bin, optionally centre and L2-normalise ``(B, H, W)`` frames to ``(B, D)``."""
    x = frames.float()[:, None]
    if sigma_px > 0:
        k = _gaussian_kernel(sigma_px, x.device)
        pad = k.numel() // 2
        x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), k.view(1, 1, -1, 1))
    region = torch.ones_like(x[:1]) if q_mask is None else q_mask.expand_as(x[:1])
    x = x * region
    if bin_factor > 1:
        x = F.avg_pool2d(x, bin_factor) * bin_factor**2
        # selected pixels per bin: a bin that the mask cuts holds fewer of them
        region = F.avg_pool2d(region, bin_factor) * bin_factor**2
    flat = x.flatten(1)
    if center:
        # remove the per-pixel mean of the selected pixels: a constant offset C
        # adds C * (selected pixels) to each bin, so subtract mean * weight
        weight = region.flatten(1)
        mean = flat.sum(dim=1, keepdim=True) / weight.sum().clamp_min(1.0)
        flat = flat - mean * weight
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _row_similarity(prev: Tensor | None, cur: Tensor, nxt: Tensor | None) -> Tensor:
    """``(nx, 8)`` similarity of one scan row's features to its 8 neighbours."""
    nx = cur.shape[0]
    out = torch.full((nx, 8), math.nan, dtype=torch.float32, device=cur.device)
    rows = {-1: prev, 0: cur, 1: nxt}
    for k, (dy, dx) in enumerate(NEIGHBOUR_OFFSETS):
        nb = rows[dy]
        if nb is None:
            continue
        c0, c1 = max(0, -dx), nx - max(0, dx)
        if c1 > c0:
            out[c0:c1, k] = (cur[c0:c1] * nb[c0 + dx : c1 + dx]).sum(dim=1)
    return out


def neighbour_similarity(
    patterns: Any,
    scan_shape: tuple[int, int],
    *,
    sigma_px: float = 3.0,
    q_mask: Any = None,
    bin_factor: int = 1,
    center: bool = False,
    device: str | torch.device | None = None,
) -> NeighbourSimilarity:
    """Cosine similarity of every pattern to its 8 scan neighbours.

    Parameters
    ----------
    patterns : array_like
        Patterns ``(ny * nx, H, W)`` in row-major scan order, read one scan row at
        a time (``patterns[r * nx:(r + 1) * nx]``), so an ``h5py`` dataset or a lazy
        view works. Any component every pattern shares (diffuse background, a
        noise floor left by clipping a background subtraction at zero) raises the
        similarity of unrelated patterns towards 1: pass signed,
        background-subtracted patterns, or set ``center``.
    scan_shape : tuple of int
        ``(ny, nx)``.
    sigma_px : float, optional
        Gaussian blur in detector pixels before the comparison; ``0`` disables
        it. Default 3.0, the paper's value.
    q_mask : array_like of bool, optional
        ``(H, W)`` detector region to compare (e.g. excluding the direct beam).
    bin_factor : int, optional
        Sum-binning after blurring, to make the comparison cheaper. Default 1.
    center : bool, optional
        Subtract each pattern's mean over the compared region before normalising,
        which turns the cosine similarity into a Pearson correlation that a common
        offset cannot inflate (the paper's prefilter, Sec. 2.6, does the same).
        With ``bin_factor``, each bin loses that mean times its number of compared
        pixels, so the offset also cancels in bins that ``q_mask`` cuts.
        Default False, the paper's plain cosine similarity (Sec. 2.2).
    device : str or torch.device, optional
        Where to compute; defaults to CUDA when available.

    Returns
    -------
    NeighbourSimilarity
        Directional and mean similarities, on the CPU.

    Raises
    ------
    ValueError
        If the shapes disagree, ``sigma_px`` is negative or ``bin_factor`` does not
        divide the detector size.
    """
    ny, nx, h, w = _check_source(patterns, scan_shape)
    if sigma_px < 0:
        raise ValueError(f"sigma_px must be non-negative, got {sigma_px}")
    if bin_factor < 1 or h % bin_factor or w % bin_factor:
        raise ValueError(
            f"bin_factor {bin_factor} must divide the detector shape {(h, w)}"
        )
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    qm = _as_q_mask(q_mask, (h, w), dev)

    def feats(r: int) -> Tensor:
        frames = torch.as_tensor(
            np.asarray(patterns[r * nx : (r + 1) * nx]), device=dev
        )
        return _features(frames, sigma_px, qm, bin_factor, center)

    directional = torch.empty((ny, nx, 8), dtype=torch.float32)
    prev: Tensor | None = None
    cur = feats(0)
    for r in range(ny):
        nxt = feats(r + 1) if r + 1 < ny else None
        directional[r] = _row_similarity(prev, cur, nxt).cpu()
        if nxt is None:
            break
        prev, cur = cur, nxt
    return NeighbourSimilarity(
        directional=directional, mean=directional.nanmean(dim=-1)
    )


def pattern_features(
    patterns: Any,
    scan_shape: tuple[int, int],
    *,
    sigma_px: float = 3.0,
    q_mask: Any = None,
    bin_factor: int = 8,
    center: bool = True,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device | None = None,
) -> Tensor:
    """Feature vector of every pattern, as compared by :func:`neighbour_similarity`.

    Parameters
    ----------
    patterns : array_like
        ``(ny * nx, H, W)`` in row-major scan order, read one scan row at a time.
    scan_shape : tuple of int
        ``(ny, nx)``.
    sigma_px : float, optional
        Gaussian blur in detector pixels, as for :func:`neighbour_similarity`.
        Default 3.0.
    q_mask : array_like of bool, optional
        ``(H, W)`` detector region to compare, as for :func:`neighbour_similarity`.
    bin_factor : int, optional
        Sum-binning; the features of a whole scan are stored, so bin coarsely: 8
        turns a 512 x 512 pattern into 4096 values (1.3 GB for 160 000 positions in
        float16). Default 8.
    center : bool, optional
        Subtract each pattern's mean before normalising, as for
        :func:`neighbour_similarity`. Default True here.
    dtype : torch.dtype, optional
        Storage dtype. Default ``torch.float16``.
    device : str or torch.device, optional
        Where to compute; defaults to CUDA when available. Results are on the CPU.

    Returns
    -------
    torch.Tensor
        ``(ny * nx, D)`` L2-normalised features; the dot product of two rows is the
        similarity of the two patterns.

    Raises
    ------
    ValueError
        As for :func:`neighbour_similarity`.
    """
    ny, nx, h, w = _check_source(patterns, scan_shape)
    if sigma_px < 0:
        raise ValueError(f"sigma_px must be non-negative, got {sigma_px}")
    if bin_factor < 1 or h % bin_factor or w % bin_factor:
        raise ValueError(
            f"bin_factor {bin_factor} must divide the detector shape {(h, w)}"
        )
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    qm = _as_q_mask(q_mask, (h, w), dev)
    rows = []
    for r in range(ny):
        frames = torch.as_tensor(
            np.asarray(patterns[r * nx : (r + 1) * nx]), device=dev
        )
        rows.append(
            _features(frames, sigma_px, qm, bin_factor, center).to("cpu", dtype)
        )
    return torch.cat(rows)

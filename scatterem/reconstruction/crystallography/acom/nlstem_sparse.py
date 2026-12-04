"""NLSTEM non-local averaging on sparse electron events, on the GPU.

Event-counting detectors (Timepix3 ``raw_csr``, the 4D Camera of stempy) store a
frame as a short list of hit pixels: a 512 x 512 frame with 7000 counts has
2.7 % of its pixels non-zero. :func:`nlstem_blocks_sparse` gives the result of
:func:`~scatterem.reconstruction.crystallography.acom.nlstem_blocks` without a
dense frame in the loop:

1. The feature of a frame is ``(A(x) - mean) @ V`` with ``A(x) = 2 sqrt(x + 3/8)``
   on the binned counts ``x``. One sort and scatter-add bins the events of a
   block; the binned frames (256 x 256 for a 512 x 512 detector and
   ``bin_factor=2``) are made dense on the device in chunks, and one GEMM per
   chunk projects them. The full-size frames are never made dense.
2. The average of a position is the sum of the events of its included
   neighbours, divided by their number. One scatter-add of the gathered events
   builds it, so no halo frame is made dense.
3. The basis fit reads the same random pairs as the dense path and solves on
   the CPU with the same arithmetic, so the two paths share one basis.

The source is any object with ``block(start, stop) -> (offsets, indices,
values)``, such as a reader of LiberTEM ``raw_csr`` files. :class:`EventFrames`
gives this interface to per-frame event lists, such as the stempy dataset
``/electron_events/frames``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from torch import Tensor

from scatterem._full_precision import full_precision
from scatterem.utils._device import resolve_device

from .nlstem import (
    _ANSCOMBE_OFFSET,
    _basis_from_pairs,
    _check_scan,
    _neighbour_pairs,
    _pair_lefts,
)

__all__ = ["EventFrames", "nlstem_blocks_sparse"]

_A0 = 2.0 * math.sqrt(_ANSCOMBE_OFFSET)  # Anscombe transform of an empty bin
_CHUNK_EVENTS = 1 << 25  # events gathered per scatter-add, about 1 GB of indices
_CHUNK_BINS = 1 << 26  # binned pixels made dense per GEMM, 256 MB


class EventFrames:
    """CSR view of per-frame event lists, one entry per counted electron.

    Parameters
    ----------
    frames : sequence of array_like
        One array of flat detector indices per scan position, in scan order; a
        pixel that counted ``n`` electrons appears ``n`` times. An ``h5py``
        variable-length dataset (stempy ``/electron_events/frames``) works.
    sig_shape : tuple of int
        Detector shape ``(H, W)``.

    Attributes
    ----------
    sig_shape : tuple of int
        Detector shape.
    n_frames : int
        Number of scan positions.

    Examples
    --------
    >>> src = EventFrames([[0, 0, 3], [], [2]], (2, 2))
    >>> off, idx, val = src.block(0, 2)
    >>> off.tolist(), idx.tolist(), val.tolist()
    ([0, 3, 3], [0, 0, 3], [1, 1, 1])
    """

    def __init__(self, frames: Sequence[Any], sig_shape: tuple[int, int]) -> None:
        self.frames = frames
        self.sig_shape = (int(sig_shape[0]), int(sig_shape[1]))

    @property
    def n_frames(self) -> int:
        """Number of scan positions."""
        return len(self.frames)

    def block(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read frames ``start:stop`` as CSR arrays.

        Parameters
        ----------
        start, stop : int
            Flat scan index range.

        Returns
        -------
        offsets : numpy.ndarray
            ``(stop - start + 1,)`` int64, starting at 0.
        indices : numpy.ndarray
            Flat detector index of each event.
        values : numpy.ndarray
            ``1`` for each event, int32.
        """
        parts = [np.asarray(f).ravel() for f in self.frames[start:stop]]
        lengths = np.array([p.size for p in parts], dtype=np.int64)
        offsets = np.concatenate([np.zeros(1, np.int64), np.cumsum(lengths)])
        full = [p for p in parts if p.size]  # an empty list reads as float64
        idx = np.concatenate(full) if full else np.empty(0, np.int64)
        return offsets, idx, np.ones(idx.size, np.int32)


@dataclass
class _Events:
    """CSR events of consecutive frames, on one device."""

    offsets: Tensor  # (B + 1,) int64
    idx: Tensor  # flat detector pixel, int64
    val: Tensor  # count, float32

    @property
    def n_frames(self) -> int:
        return self.offsets.numel() - 1


def _host_ints(a: Any) -> np.ndarray:
    """A private copy in a dtype torch reads; the copy does the disk read of a memmap."""
    a = np.asarray(a)
    if a.dtype == np.uint32:
        return a.view(np.int32).copy()  # flat pixels and counts stay below 2**31
    if a.dtype.kind in "ub" or a.dtype == np.uint64:
        return a.astype(np.int64)
    return a.copy()


def _read_host(source: Any, start: int, stop: int) -> tuple[np.ndarray, ...]:
    off, idx, val = source.block(start, stop)
    return np.asarray(off, dtype=np.int64), _host_ints(idx), _host_ints(val)


def _to_device(host: tuple[np.ndarray, ...], device: torch.device) -> _Events:
    off, idx, val = (torch.from_numpy(a).to(device) for a in host)
    return _Events(off, idx.long(), val.float())


def _read(source: Any, start: int, stop: int, device: torch.device) -> _Events:
    return _to_device(_read_host(source, start, stop), device)


def _concat(parts: list[_Events]) -> _Events:
    shift = np.cumsum([0] + [p.idx.numel() for p in parts[:-1]])
    offs = [parts[0].offsets[:1]] + [
        p.offsets[1:] + int(s) for p, s in zip(parts, shift, strict=True)
    ]
    return _Events(
        torch.cat(offs),
        torch.cat([p.idx for p in parts]),
        torch.cat([p.val for p in parts]),
    )


def _read_frames(source: Any, frames: np.ndarray, device: torch.device) -> _Events:
    """Events of the sorted, unique ``frames``, one ``block`` call per contiguous run."""
    runs = np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1)
    return _concat([_read(source, int(r[0]), int(r[-1]) + 1, device) for r in runs])


def _bin_lut(
    sig_shape: tuple[int, int], bin_factor: int, device: torch.device
) -> Tensor:
    """Binned index of each detector pixel; ``-1`` where ``avg_pool2d`` drops it."""
    h, w = sig_shape
    b = bin_factor
    iy, ix = torch.arange(h) // b, torch.arange(w) // b
    lut = iy[:, None] * (w // b) + ix[None, :]
    lut[(iy >= h // b)[:, None] | (ix >= w // b)[None, :]] = -1
    return lut.ravel().to(device)


def _binned(ev: _Events, lut: Tensor, n_bins: int) -> tuple[Tensor, Tensor, Tensor]:
    """Non-zero binned counts as ``(frame, bin, count)``, sorted by frame then bin."""
    lengths = ev.offsets.diff()
    frame = torch.repeat_interleave(
        torch.arange(ev.n_frames, device=lut.device),
        lengths,
        output_size=ev.idx.numel(),
    )
    q = lut[ev.idx]
    ok = q >= 0
    key, inv = torch.unique(frame[ok] * n_bins + q[ok], return_inverse=True)
    x = torch.zeros(key.numel(), device=lut.device)
    x.index_add_(0, inv, ev.val[ok].clamp_min(0.0))
    return key // n_bins, key % n_bins, x


def _dense_bins(
    binned: tuple[Tensor, Tensor, Tensor], f0: int, f1: int, n_bins: int
) -> Tensor:
    """Dense ``(f1 - f0, n_bins)`` Anscombe features of frames ``f0:f1``."""
    row, col, x = binned
    s0, s1 = torch.searchsorted(row, torch.tensor([f0, f1], device=row.device)).tolist()
    out = torch.full((f1 - f0, n_bins), _A0, device=row.device)
    out[row[s0:s1] - f0, col[s0:s1]] = 2.0 * torch.sqrt(x[s0:s1] + _ANSCOMBE_OFFSET)
    return out


def _raw_features(source: Any, frames: np.ndarray, lut: Tensor, n_bins: int) -> Tensor:
    """Dense Anscombe features of the sorted, unique ``frames``, on the CPU.

    The values are those of the dense path. The device reads, bins and makes
    dense ``_CHUNK_BINS // n_bins`` frames at a time and moves each group to the
    CPU, so device memory does not grow with the number of frames.
    """
    step = max(1, _CHUNK_BINS // n_bins)
    parts = []
    for f0 in range(0, len(frames), step):
        ev = _read_frames(source, frames[f0 : f0 + step], lut.device)
        parts.append(
            _dense_bins(_binned(ev, lut, n_bins), 0, ev.n_frames, n_bins).cpu()
        )
    return torch.cat(parts) if parts else torch.zeros(0, n_bins)


def _features(ev: _Events, lut: Tensor, pca: tuple[Tensor, Tensor]) -> Tensor:
    """Projected ``(B, m)`` features, one dense GEMM per chunk of binned frames.

    A dense GEMM is deterministic on the GPU; the CSR product of cuSPARSE is not,
    and its rounding moved one neighbour in a 400 x 400 scan between two runs.
    """
    mean, basis = pca
    n_bins = mean.numel()
    binned = _binned(ev, lut, n_bins)
    step = max(1, _CHUNK_BINS // n_bins)
    parts = []
    with full_precision():  # no TF32, whatever the process-wide setting
        for f0 in range(0, ev.n_frames, step):
            f1 = min(f0 + step, ev.n_frames)
            parts.append((_dense_bins(binned, f0, f1, n_bins) - mean) @ basis)
    return torch.cat(parts) if parts else basis.new_zeros(0, basis.shape[1])


def _fit(
    source: Any,
    scan_shape: tuple[int, int],
    lut: Tensor,
    n_bins: int,
    options: tuple[int, int, int],
) -> tuple[Tensor, Tensor]:
    """The dense path's basis, read from the events of the same random pairs.

    The features are built on the device; the solve runs on the CPU, as in the
    dense path, and gives its basis. A GPU solve moves the scale of the
    trailing axes by about 4e-4 (relative). The solve takes a few seconds.
    """
    n_components, fit_samples, seed = options
    left = _pair_lefts(scan_shape, fit_samples, seed)
    frames = np.union1d(left, left + 1)
    raw = _raw_features(source, frames, lut, n_bins)
    pos = torch.from_numpy(np.searchsorted(frames, left))
    with full_precision():
        mean, basis = _basis_from_pairs(raw[pos], raw[pos + 1], n_components, seed)
    return mean.to(lut.device), basis.to(lut.device)


def _average(
    ev: _Events, pairs: tuple[Tensor, Tensor], n_keep: int, n_pix: int
) -> tuple[Tensor, Tensor]:
    """Sum the events of each kept position's included neighbours, then divide."""
    src, dst = pairs
    lengths = ev.offsets.diff()[dst]
    starts = ev.offsets[:-1][dst]
    out = torch.zeros(n_keep * n_pix, device=ev.idx.device)
    ends = torch.cumsum(lengths, 0)
    total = int(ends[-1]) if ends.numel() else 0
    cuts = torch.searchsorted(
        ends, torch.arange(0, total, _CHUNK_EVENTS, device=ends.device)
    )
    bounds = [*cuts.tolist(), dst.numel()]
    for p0, p1 in pairwise(bounds):
        n = lengths[p0:p1]
        size = int(n.sum())
        pid = torch.repeat_interleave(
            torch.arange(p1 - p0, device=n.device), n, output_size=size
        )
        first = torch.cumsum(n, 0) - n
        pos = starts[p0:p1][pid] + torch.arange(size, device=n.device) - first[pid]
        out.index_add_(0, src[p0:p1][pid] * n_pix + ev.idx[pos], ev.val[pos])
    count = torch.bincount(src, minlength=n_keep).float()
    return out.view(n_keep, n_pix).div_(count[:, None]), count  # in place


def _sig_shape(source: Any, sig_shape: tuple[int, int] | None) -> tuple[int, int]:
    if sig_shape is None:
        sig_shape = getattr(source, "sig_shape", None)
    if sig_shape is None and hasattr(source, "header"):
        sig_shape = source.header.sig_shape
    if sig_shape is None:
        raise ValueError("pass sig_shape: the source has no sig_shape or header")
    return int(sig_shape[0]), int(sig_shape[1])


def nlstem_blocks_sparse(
    source: Any,
    scan_shape: tuple[int, int],
    *,
    sig_shape: tuple[int, int] | None = None,
    radius: int = 2,
    n_components: int = 48,
    bin_factor: int = 2,
    threshold_z: float = 2.0,
    fit_samples: int = 3000,
    block_rows: int = 8,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> Iterator[tuple[slice, Tensor, Tensor]]:
    """Average each pattern with its statistically identical neighbours, from events.

    This is :func:`~scatterem.reconstruction.crystallography.acom.nlstem_blocks`
    for sparse data. With the same arguments it selects the same neighbours and
    gives the same averages, up to float rounding in the features.

    The function averages in detector coordinates. It does not align the
    patterns and does not fill detector gaps. Use it only when the beam moves
    much less than one disk width between neighbouring positions. Otherwise use
    ``nlstem_blocks`` on an
    :class:`~scatterem.reconstruction.crystallography.acom.AlignedPatterns` view.

    The values must be integer counts whose sums over a bin
    (``bin_factor**2`` pixels) and over a neighbourhood (up to
    ``(2 * radius + 1)**2`` frames) stay below ``2**24``. Then the bin sums and
    the neighbourhood sums (the two ``index_add_`` scatter-adds, which add in
    no fixed order on CUDA) are exact, and a CUDA run gives the same result
    each time. The feature projection and the basis are not exact sums; they
    are deterministic on one device, but can differ between devices by float
    rounding (see ``device``).

    Parameters
    ----------
    source : object
        Has ``block(start, stop) -> (offsets, indices, values)``: CSR arrays of
        the frames ``start:stop``, with ``offsets`` relative to the first frame
        and ``indices`` flat detector pixels, such as
        a ``raw_csr`` reader or :class:`EventFrames`. Frames are
        in row-major scan order. The values are integer counts (see above).
    scan_shape : tuple of int
        ``(ny, nx)`` of the raster scan.
    sig_shape : tuple of int, optional
        Detector shape ``(H, W)``. Default ``source.sig_shape``, else
        ``source.header.sig_shape``.
    radius, n_components, bin_factor, threshold_z, fit_samples, block_rows, seed
        As in ``nlstem_blocks``. Device memory is about
        ``block_rows * nx * H * W * 4`` bytes for the averages of a block, plus
        the events of the block. Keep the previous block and the peak doubles.
    device : str or torch.device, optional
        Where the work runs and the results stay. Default the CPU. Pass
        ``"cuda"`` for speed. The neighbour selection can differ between
        devices by float rounding in the features.

    Yields
    ------
    rows : slice
        Flat scan indices of the block.
    averaged : torch.Tensor
        Averaged patterns ``(len(rows), H, W)`` float32, on ``device``.
    n_averaged : torch.Tensor
        Patterns that went into each average, ``(len(rows),)`` float32, on
        ``device``.

    Raises
    ------
    ValueError
        If the shapes disagree, ``radius`` or ``block_rows`` is below 1, or no
        detector shape is known.
    """
    h, w = _sig_shape(source, sig_shape)
    ny, nx = scan_shape
    _check_scan(scan_shape, getattr(source, "n_frames", ny * nx), radius, block_rows)
    dev = torch.device(resolve_device(device))
    lut = _bin_lut((h, w), bin_factor, dev)
    pca = _fit(
        source,
        scan_shape,
        lut,
        (h // bin_factor) * (w // bin_factor),
        (n_components, fit_samples, seed),
    )
    m = pca[1].shape[1]
    limit = 2.0 * (m + threshold_z * math.sqrt(2.0 * m))
    starts = range(0, ny, block_rows)
    halo = [(max(r0 - radius, 0), min(r0 + block_rows + radius, ny)) for r0 in starts]
    with ThreadPoolExecutor(max_workers=1) as pool:  # read block k + 1 during block k
        jobs = {0: pool.submit(_read_host, source, halo[0][0] * nx, halo[0][1] * nx)}
        for k, r0 in enumerate(starts):
            r1, (a, b) = min(r0 + block_rows, ny), halo[k]
            if k + 1 < len(halo):
                c, d = halo[k + 1]
                jobs[k + 1] = pool.submit(_read_host, source, c * nx, d * nx)
            ev = _to_device(jobs.pop(k).result(), dev)
            feat = _features(ev, lut, pca).reshape(b - a, nx, -1)
            pairs = _neighbour_pairs(feat, (r0 - a, r1 - a), radius, limit)
            avg, count = _average(ev, pairs, (r1 - r0) * nx, h * w)
            yield slice(r0 * nx, r1 * nx), avg.reshape(-1, h, w), count

"""Polar cube ``P(sy, sx, r, phi)``: the shared input of every detection method.

Every pattern is transformed around its own direct-beam centre (the descan
moves it). The centre is quantised to ``1/quant`` px, and patterns with equal
centre share one sparse basis. Counts are split linearly onto 1-px radial bins
``r = 0 .. nr-1`` and assigned to the nearest of ``na`` angle bins over 360 deg,
``phi = atan2(row, col)``. Angle bin ``a`` is centred at ``phi_bins(na)[a]`` =
``a * 360/na - 180`` deg. Counts are summed per polar bin, not averaged, so
``P.sum(-1)`` is the radial profile and ``P @ exp(2i phi)`` the two-fold
harmonic up to the bin sinc (0.997 for 5-deg bins).

Size: 250 x 250 x 96 x 72 float32 is 1.7 GB; pass ``out=`` (an ``.npy`` path)
to build the cube as a memory map. Patterns are read in chunks of ``chunk``.

Bad pixels: ``mask`` (True = bad) removes pixels from the basis, so they add
nothing to ``P`` and are not counted in ``npix``, and from the centring.
``invalid_value`` drops, per frame, every pixel at or above that value (ARINA
writes ``2**bitdepth - 1`` to its masked pixels).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

__all__ = ["PolarTransform", "beam_centers", "phi_bins", "polar_cube"]

logger = logging.getLogger(__name__)


def phi_bins(na: int = 72) -> NDArray[np.float64]:
    """Return the centre angle of every angle bin of the polar cube.

    Parameters
    ----------
    na : int, optional
        Number of angle bins over 360 deg. Default is 72.

    Returns
    -------
    numpy.ndarray
        Angles in radians, ``a * 2 pi / na - pi``.
    """
    return np.arange(na) * 2 * np.pi / na - np.pi


def _clean(
    frames: ArrayLike, mask: NDArray | None, invalid_value: float | None
) -> NDArray[np.float32]:
    """Return float32 frames with masked and invalid pixels set to zero.

    ``invalid_value`` is compared on the raw counts, before the cast: float32
    rounds 32-bit counts above 2**24.
    """
    raw = np.asarray(frames)
    f = np.array(raw, dtype=np.float32)
    if invalid_value is not None:
        f[raw >= invalid_value] = 0
    if mask is not None:
        f[..., mask] = 0
    return f


def _check_na(na: int) -> int:
    """Return na if it is a positive even number (Friedel folding needs it)."""
    if int(na) <= 0 or int(na) % 2:
        raise ValueError(f"na must be a positive even number, got {na!r}")
    return int(na)


def _check_mask(mask: ArrayLike | None, shape: tuple[int, int]) -> NDArray | None:
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    if m.shape != shape:
        raise ValueError(f"mask shape {m.shape} != detector shape {shape}")
    return m


def _basis(
    cy: float,
    cx: float,
    shape: tuple[int, int],
    nr: int,
    na: int,
    mask: NDArray | None = None,
):
    """Return the sparse map (det_y * det_x, nr * na) around centre (cy, cx)."""
    qi, qj = np.indices(shape)
    dy, dx = (qi - cy).ravel(), (qj - cx).ravel()
    r = np.hypot(dy, dx)
    a = np.floor((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * na + 0.5).astype(int)
    a %= na
    r0 = np.floor(r).astype(int)
    f = r - r0
    rows, cols, vals = [], [], []
    pix = np.arange(shape[0] * shape[1])
    good = np.ones(r.size, bool) if mask is None else ~mask.ravel()
    for rr, ww in ((r0, 1 - f), (r0 + 1, f)):
        ok = (rr < nr) & good
        rows.append(pix[ok])
        cols.append(rr[ok] * na + a[ok])
        vals.append(ww[ok])
    return sparse.csr_matrix(
        (
            np.concatenate(vals).astype(np.float32),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(shape[0] * shape[1], nr * na),
    )


def _centroids(
    frames: NDArray, window: NDArray, qi: NDArray, qj: NDArray, rel_threshold: float
) -> tuple[NDArray, NDArray]:
    """Return the thresholded centres of mass (rows, cols) of frames (n, H, W)."""
    b = frames * window
    t = rel_threshold * b.reshape(len(b), -1).max(1)[:, None, None]
    b = np.where(b > t, b, 0)
    s = b.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (b * qi).sum(axis=(1, 2)) / s, (b * qj).sum(axis=(1, 2)) / s


def _start_center(mean_pattern: NDArray) -> tuple[float, float]:
    """Return the centre of mass of the pixels above 20 % of the maximum.

    Raises ValueError if the pattern has no positive counts.
    """
    qi, qj = np.indices(mean_pattern.shape)
    w0 = np.where(mean_pattern > 0.2 * mean_pattern.max(), mean_pattern, 0)
    tot = w0.sum()
    if not tot > 0:
        raise ValueError("no counts for the start centre of the direct beam")
    return float((w0 * qi).sum() / tot), float((w0 * qj).sum() / tot)


def _mean_pattern(data: NDArray, m: NDArray | None, iv: float | None) -> NDArray:
    """Return the mean of all patterns, read one scan row at a time."""
    acc = np.zeros(np.shape(data)[2:], np.float64)
    for i in range(np.shape(data)[0]):
        acc += _clean(data[i], m, iv).sum(0)
    return acc / (np.shape(data)[0] * np.shape(data)[1])


def beam_centers(
    data: NDArray,
    *,
    window: float = 20.0,
    rel_threshold: float = 0.25,
    sample_step: int = 10,
    mask: ArrayLike | None = None,
    invalid_value: float | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return the direct-beam centre of every pattern of a 4-D stack.

    The start centre is the centre of mass of the bright pixels of the mean of
    every ``sample_step``-th pattern (of all patterns if those hold no
    counts). Per pattern, the centre of mass of the pixels above
    ``rel_threshold`` of the maximum within ``window`` px of the start
    centre; patterns without counts there get the start centre.

    Parameters
    ----------
    data : array_like
        Counts, shape ``(Sy, Sx, det_y, det_x)`` (array or memory map).
    window : float, optional
        Radius in pixels of the search window. Default is 20.0.
    rel_threshold : float, optional
        Fraction of the per-pattern maximum below which pixels are ignored.
        Default is 0.25.
    sample_step : int, optional
        Scan step of the patterns averaged for the start centre. Default is 10.
    mask : array_like of bool, optional
        Bad detector pixels (True), shape ``(det_y, det_x)``; ignored.
    invalid_value : float, optional
        Pixels at or above this value are ignored in every pattern.

    Returns
    -------
    tuple of numpy.ndarray
        ``(cy, cx)``, the centre rows and columns, each of shape ``(Sy, Sx)``.

    Raises
    ------
    ValueError
        If no pattern has counts outside the masked and invalid pixels.
    """
    sy, sx, qy, qx = np.shape(data)
    m = _check_mask(mask, (qy, qx))
    mean = _clean(data[::sample_step, ::sample_step], m, invalid_value).mean((0, 1))
    if not mean.max() > 0:  # blank subsample: use every pattern
        mean = _mean_pattern(data, m, invalid_value)
    c0 = _start_center(mean)
    qi, qj = np.indices((qy, qx))
    win = np.hypot(qi - c0[0], qj - c0[1]) < window
    cy = np.empty((sy, sx), np.float32)
    cx = np.empty((sy, sx), np.float32)
    for i in range(sy):
        frames = _clean(data[i], m, invalid_value)
        cy[i], cx[i] = _centroids(frames, win, qi, qj, rel_threshold)
    logger.info(
        "beam centres: mean (%.2f, %.2f), std (%.2f, %.2f) px",
        np.nanmean(cy),
        np.nanmean(cx),
        np.nanstd(cy),
        np.nanstd(cx),
    )
    return np.nan_to_num(cy, nan=c0[0]), np.nan_to_num(cx, nan=c0[1])


def _center_groups(cy: NDArray, cx: NDArray, quant: int):
    """Group scan positions by quantised centre; keys are ``(n, 2)`` integers."""
    ky = np.round(cy * quant).astype(np.int64).ravel()
    kx = np.round(cx * quant).astype(np.int64).ravel()
    order = np.lexsort((kx, ky))
    k = np.column_stack([ky[order], kx[order]])
    new = np.r_[True, np.any(k[1:] != k[:-1], axis=1)] if k.size else np.zeros(0, bool)
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], order.size]
    return order, k[starts], starts, ends


def polar_cube(
    data: NDArray,
    cy: ArrayLike,
    cx: ArrayLike,
    *,
    nr: int = 96,
    na: int = 72,
    quant: int = 4,
    out: str | Path | None = None,
    mask: ArrayLike | None = None,
    invalid_value: float | None = None,
    chunk: int = 1024,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return the polar cube of a 4-D stack around per-pattern centres.

    Parameters
    ----------
    data : array_like
        Counts, shape ``(Sy, Sx, det_y, det_x)`` (array or memory map).
    cy, cx : array_like
        Centre rows and columns, shape ``(Sy, Sx)`` (:func:`beam_centers`).
    nr : int, optional
        Number of 1-px radial bins. Default is 96.
    na : int, optional
        Number of angle bins over 360 deg. Default is 72.
    quant : int, optional
        Centres are quantised to ``1/quant`` px. Default is 4.
    out : str or pathlib.Path, optional
        If given, the cube is built as an ``.npy`` memory map at this path.
    mask : array_like of bool, optional
        Bad detector pixels (True), shape ``(det_y, det_x)``; left out of
        ``P`` and ``npix``.
    invalid_value : float, optional
        Pixels at or above this value are dropped from every pattern.
    chunk : int, optional
        Patterns read and converted at a time (memory bound). Default 1024.

    Returns
    -------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``, float32.
    npix : numpy.ndarray
        Detector pixels per ``(r, phi)`` bin around the median centre, shape
        ``(nr, na)``; the unit for arcs given in counts per detector pixel.

    Raises
    ------
    ValueError
        If ``cy`` or ``cx`` is not of shape ``(Sy, Sx)`` or not finite, or
        ``na`` is odd.
    """
    t0 = time.time()
    sy, sx, qy, qx = np.shape(data)
    na = _check_na(na)
    cy, cx = np.asarray(cy), np.asarray(cx)
    if cy.shape != (sy, sx) or cx.shape != (sy, sx):
        raise ValueError(f"cy, cx shapes {cy.shape}, {cx.shape} != scan {(sy, sx)}")
    if not (np.isfinite(cy).all() and np.isfinite(cx).all()):
        raise ValueError("cy, cx must be finite (see beam_centers)")
    m = _check_mask(mask, (qy, qx))
    order, ks, starts, ends = _center_groups(cy, cx, quant)
    if out is None:
        P = np.empty((sy, sx, nr, na), np.float32)
    else:
        P = np.lib.format.open_memmap(
            Path(out), mode="w+", dtype=np.float32, shape=(sy, sx, nr, na)
        )
    pf = P.reshape(sy * sx, nr * na)
    for g, (k, a, b) in enumerate(zip(ks, starts, ends, strict=True)):
        B = _basis(k[0] / quant, k[1] / quant, (qy, qx), nr, na, m)
        group = np.sort(order[a:b])
        for c0 in range(0, group.size, chunk):
            idx = group[c0 : c0 + chunk]
            iy, ix = np.unravel_index(idx, (sy, sx))
            X = _clean(data[iy, ix], None, invalid_value).reshape(len(idx), -1)
            pf[idx] = (B.T @ X.T).T
        if g % 200 == 0:
            logger.info(
                "polar cube: centre group %d/%d, %.0f s", g, len(ks), time.time() - t0
            )
    if isinstance(P, np.memmap):
        P.flush()
    B = _basis(float(np.median(cy)), float(np.median(cx)), (qy, qx), nr, na, m)
    npix = np.asarray(B.sum(0), dtype=np.float32).reshape(nr, na)
    return P, npix


class PolarTransform:
    """Polar transform of single patterns, for data that arrive frame by frame.

    Gives the same rows as :func:`polar_cube` for the same centres. The sparse
    bases of the most recent ``cache_size`` quantised centres are kept.

    Parameters
    ----------
    detector_shape : tuple of int
        ``(det_y, det_x)``.
    nr : int, optional
        Number of 1-px radial bins. Default is 96.
    na : int, optional
        Number of angle bins over 360 deg. Default is 72.
    quant : int, optional
        Centres are quantised to ``1/quant`` px. Default is 4.
    cache_size : int, optional
        Number of bases kept. Default is 256.
    mask : array_like of bool, optional
        Bad detector pixels (True), shape ``detector_shape``; left out.
    invalid_value : float, optional
        Pixels at or above this value are dropped from every frame.
    """

    def __init__(
        self,
        detector_shape: tuple[int, int],
        *,
        nr: int = 96,
        na: int = 72,
        quant: int = 4,
        cache_size: int = 256,
        mask: ArrayLike | None = None,
        invalid_value: float | None = None,
    ) -> None:
        self.detector_shape = (int(detector_shape[0]), int(detector_shape[1]))
        self.mask = _check_mask(mask, self.detector_shape)
        self.invalid_value = invalid_value
        self.nr, self.na, self.quant = int(nr), _check_na(na), int(quant)
        self._lock = threading.Lock()  # the cache may be used by several threads
        self._cache: OrderedDict[tuple[int, int], sparse.csr_matrix] = OrderedDict()
        self._cache_size = int(cache_size)

    def basis(self, cy: float, cx: float) -> sparse.csr_matrix:
        """Return the sparse basis of the quantised centre ``(cy, cx)``.

        Parameters
        ----------
        cy, cx : float
            Centre row and column in pixels.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape ``(det_y * det_x, nr * na)``.
        """
        key = (int(np.round(cy * self.quant)), int(np.round(cx * self.quant)))
        with self._lock:
            B = self._cache.get(key)
            if B is not None:
                self._cache.move_to_end(key)
                return B
        c = (key[0] / self.quant, key[1] / self.quant)
        B = _basis(*c, self.detector_shape, self.nr, self.na, self.mask)
        with self._lock:
            self._cache[key] = B
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return B

    def clean(self, frame: ArrayLike) -> NDArray[np.float32]:
        """Return a frame as float32 with masked and invalid pixels set to 0.

        Parameters
        ----------
        frame : array_like
            Counts, shape ``(det_y, det_x)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(det_y, det_x)``, float32.
        """
        return _clean(frame, self.mask, self.invalid_value)

    def __call__(self, frame: ArrayLike, cy: float, cx: float) -> NDArray[np.float32]:
        """Return the polar pattern of one frame.

        Parameters
        ----------
        frame : array_like
            Counts, shape ``(det_y, det_x)``.
        cy, cx : float
            Centre row and column in pixels.

        Returns
        -------
        numpy.ndarray
            Shape ``(nr, na)``, float32.
        """
        x = _clean(frame, None, self.invalid_value).reshape(-1)
        p = self.basis(cy, cx).T @ x
        return np.asarray(p, dtype=np.float32).reshape(self.nr, self.na)

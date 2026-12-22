"""Friedel-pair detection while a scan is being recorded.

:class:`LivePairDetector` turns every frame into its polar pattern as it
arrives (one sparse product per frame, around the frame's own direct-beam
centre) and keeps the polar cube, ~27 kB per position for 96 x 72 bins. Its
:meth:`~LivePairDetector.on_image` takes ``(image_id, frame)``, the signature
of a typical frame callback of a detector stream receiver, so it can listen
to a live stream directly or be called by any other frame loop; call :meth:`~LivePairDetector.reset` from ``on_start`` when one detector
serves several series (``keep_center=False`` if the beam can move between
them), and :meth:`~LivePairDetector.finish` from ``on_end``.
:meth:`~LivePairDetector.evaluate` scores the finished
rows with :func:`run_methods`; the thresholds come from the control band of
the rows scanned so far, so they need no separate calibration scan.

Dropped frames: a row counts as finished when it is full or a later row has
received a frame, so rows must be the slow scan axis also for a custom
``image_id_to_yx``; after :meth:`~LivePairDetector.finish` every row up to the
last one with a frame is finished. Positions still missing in
finished rows are filled with the mean of their stored neighbours for the
smoothing, scored NaN, and left out of thresholds and fractions; their number
is reported.

Every statistic over the scan (average anisotropy, direct-beam model, scan-mean
reference of the peak finder, vDF median) is taken over the finished rows, so
scores of early rows can change as the scan grows.

Throughput (measured on one core, 256 x 256 uint16 frames, nr = 96):
:meth:`~LivePairDetector.on_image` takes 0.3 ms per frame (~3 kHz) while the
quantised beam centre repeats; a new centre builds one basis (1.8 ms, the last
256 are cached). ``evaluate(methods=("harm",))`` of 1000 positions takes
0.2 s. The receiver queue is unbounded, so for ARINA rates (20-120 kHz) bin
the frames or put a worker pool in front of the callback.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .methods import run_methods
from .polar import PolarTransform, _centroids, _start_center

__all__ = ["LivePairDetector"]

logger = logging.getLogger(__name__)

#: Frames kept at most while the start centre is not yet known.
_MAX_PENDING = 256


def _fill_missing(P: NDArray, missing: NDArray) -> None:
    """Fill missing positions of P in place with the mean of stored neighbours."""
    ok = (~missing).astype(np.float32)
    for iy, ix in zip(*np.nonzero(missing), strict=True):
        ys = slice(max(iy - 1, 0), iy + 2)
        xs = slice(max(ix - 1, 0), ix + 2)
        w = ok[ys, xs]
        if w.sum() > 0:
            P[iy, ix] = np.tensordot(w, P[ys, xs], axes=([0, 1], [0, 1])) / w.sum()
        else:
            P[iy, ix] = P[~missing].mean(0)


class LivePairDetector:
    """Accumulate polar patterns frame by frame and score them on demand.

    Parameters
    ----------
    scan_shape : tuple of int
        ``(Sy, Sx)``; rows are the slow scan axis.
    detector_shape : tuple of int
        ``(det_y, det_x)``.
    nr : int, optional
        Number of 1-px radial bins. Default is 96.
    na : int, optional
        Number of angle bins over 360 deg. Default is 72.
    center : tuple of float, optional
        Start centre ``(cy, cx)`` of the direct beam. If omitted, it is the
        centre of mass of the pixels above 20 % of the maximum of the summed
        first frames, once they hold ``start_counts`` counts (or after 256
        frames); frames that arrive before are kept and transformed then.
    window : float, optional
        Radius in px around the start centre in which the per-frame centre is
        sought (thresholded centre of mass). Default is 20.
    rel_threshold : float, optional
        Fraction of the frame maximum below which pixels are ignored for the
        centre. Default is 0.25.
    quant : int, optional
        Centres are quantised to ``1/quant`` px. Default is 4.
    mask : array_like of bool, optional
        Bad detector pixels (True), shape ``detector_shape``.
    invalid_value : float, optional
        Pixels at or above this value are dropped from every frame, e.g.
        ``2**bitdepth - 1``, which ARINA writes to its masked pixels.
    start_counts : float, optional
        Counts needed for the start centre. Default is 1000.
    image_id_to_yx : callable, optional
        ``(image_id, scan_x) -> (iy, ix)``; raster order if omitted. Rows must
        be the slow axis (see the module docstring).
    out : str or pathlib.Path, optional
        Keep the cube as an ``.npy`` memory map at this path.
    """

    def __init__(
        self,
        scan_shape: tuple[int, int],
        detector_shape: tuple[int, int],
        *,
        nr: int = 96,
        na: int = 72,
        center: tuple[float, float] | None = None,
        window: float = 20.0,
        rel_threshold: float = 0.25,
        quant: int = 4,
        mask: ArrayLike | None = None,
        invalid_value: float | None = None,
        start_counts: float = 1000.0,
        image_id_to_yx: Callable[[int, int], tuple[int, int]] | None = None,
        out: str | Path | None = None,
    ) -> None:
        self.scan_shape = (int(scan_shape[0]), int(scan_shape[1]))
        self.transform = PolarTransform(
            detector_shape,
            nr=nr,
            na=na,
            quant=quant,
            mask=mask,
            invalid_value=invalid_value,
        )
        shape = (*self.scan_shape, nr, na)
        if out is None:
            self.cube = np.zeros(shape, np.float32)
        else:
            self.cube = np.lib.format.open_memmap(
                Path(out), mode="w+", dtype=np.float32, shape=shape
            )
        self._given = None if center is None else (float(center[0]), float(center[1]))
        self._window, self._rel = float(window), float(rel_threshold)
        self._start_counts = float(start_counts)
        self._to_yx = image_id_to_yx or (lambda i, sx: divmod(int(i), sx))
        self._grid = np.indices(self.transform.detector_shape)
        self._lock = threading.Lock()  # cube, filled, counters
        self._start_lock = threading.Lock()  # start centre and pending frames
        self.reset(keep_center=False)

    def reset(self, keep_center: bool = True) -> None:
        """Forget every stored frame, e.g. at the start of a new series.

        Parameters
        ----------
        keep_center : bool, optional
            Keep the start centre of the beam. If False, it is taken again
            from the ``center`` argument or from the first frames. Default is
            True.
        """
        with self._start_lock, self._lock:
            self.cube[...] = 0
            self.cy = np.full(self.scan_shape, np.nan, np.float32)
            self.cx = np.full(self.scan_shape, np.nan, np.float32)
            self.filled = np.zeros(self.scan_shape, bool)
            self.bad_frames = 0
            self.out_of_range = 0
            self.ended = False
            self._pending: list[tuple[int, int, NDArray]] = []
            self._start_sum: NDArray | None = None
            if not keep_center or not hasattr(self, "_start"):
                self._set_center(self._given)

    def _set_center(self, c: tuple[float, float] | None) -> None:
        """Set the start centre and its search window as one snapshot."""
        if c is None:
            self._start = None
            return
        qi, qj = self._grid
        self._start = (c, np.hypot(qi - c[0], qj - c[1]) < self._window)

    @property
    def _center(self) -> tuple[float, float] | None:
        return None if self._start is None else self._start[0]

    def _store(self, iy: int, ix: int, f: NDArray, start) -> None:
        (c0y, c0x), win = start
        qi, qj = self._grid
        cy, cx = _centroids(f[None], win, qi, qj, self._rel)
        cy, cx = (float(cy[0]), float(cx[0]))
        if not (np.isfinite(cy) and np.isfinite(cx)):
            cy, cx = c0y, c0x
        p = self.transform(f, cy, cx)
        with self._lock:
            self.cube[iy, ix] = p
            self.cy[iy, ix], self.cx[iy, ix] = cy, cx
            self.filled[iy, ix] = True

    def _release_pending(self) -> None:
        """Set the start centre from the pending frames and store them.

        Call with ``_start_lock`` held.
        """
        ss = self._start_sum
        if ss is not None and ss.sum() > 0:
            self._set_center(_start_center(ss))
        else:  # no counts at all: geometric centre
            h, w = self.transform.detector_shape
            self._set_center(((h - 1) / 2, (w - 1) / 2))
        logger.info(
            "live start centre %s from %d frames", self._center, len(self._pending)
        )
        pending, self._pending = self._pending, []
        for jy, jx, g in pending:
            self._store(jy, jx, g, self._start)

    def _await_start(self, iy: int, ix: int, f: NDArray):
        """Keep frames until the start centre is known.

        Returns None if the frame was kept, else the ``(centre, window)``
        snapshot to store it with.
        """
        with self._start_lock:
            if self._start is not None:
                return self._start
            self._pending.append((iy, ix, f))
            ss = self._start_sum
            self._start_sum = f.copy() if ss is None else ss + f
            total = self._start_sum.sum()
            if total >= self._start_counts or len(self._pending) >= _MAX_PENDING:
                self._release_pending()
            return None

    def finish(self, msg: object = None) -> None:
        """Mark the series as ended (receiver ``on_end`` callback).

        Frames still waiting for the start centre are stored, and every row up
        to the last one with a frame counts as finished, so the last partial
        row is scored with its missing positions reported.

        Parameters
        ----------
        msg : object, optional
            The ``end`` message of the receiver; ignored.
        """
        with self._start_lock:
            if self._start is None and self._pending:
                self._release_pending()
        with self._lock:
            self.ended = True

    def add(self, iy: int, ix: int, frame: ArrayLike) -> None:
        """Transform one frame and store it at scan position ``(iy, ix)``.

        Parameters
        ----------
        iy, ix : int
            Scan row and column.
        frame : array_like
            Counts, shape ``(det_y, det_x)``.

        Raises
        ------
        ValueError
            If the frame shape differs from ``detector_shape`` or ``(iy, ix)``
            lies outside the scan.
        """
        if np.shape(frame) != self.transform.detector_shape:
            raise ValueError(
                f"frame shape {np.shape(frame)} != detector "
                f"{self.transform.detector_shape}"
            )
        if not (0 <= iy < self.scan_shape[0] and 0 <= ix < self.scan_shape[1]):
            raise ValueError(f"position {(iy, ix)} outside scan {self.scan_shape}")
        f = self.transform.clean(frame)
        start = self._await_start(iy, ix, f)
        if start is not None:
            self._store(iy, ix, f, start)

    def on_image(self, image_id: int, frame: ArrayLike) -> None:
        """Store a frame by its image id (receiver callback); never raises.

        Frames outside the scan are counted in ``out_of_range``; frames
        of the wrong size and frames whose processing fails are counted in
        ``bad_frames`` and logged. Both are skipped, so a bad frame does
        not stop the receiver loop. A flat frame of ``det_y * det_x`` values
        is reshaped to ``(det_y, det_x)``.

        Parameters
        ----------
        image_id : int
            Index of the frame in the series, mapped to the scan position by
            ``image_id_to_yx``.
        frame : array_like
            Counts, shape ``(det_y, det_x)``.
        """
        try:
            iy, ix = self._to_yx(image_id, self.scan_shape[1])
            if not (0 <= iy < self.scan_shape[0] and 0 <= ix < self.scan_shape[1]):
                with self._lock:
                    self.out_of_range += 1
                return
            shape = self.transform.detector_shape
            if np.shape(frame) != shape:
                if np.size(frame) != shape[0] * shape[1]:
                    with self._lock:
                        self.bad_frames += 1
                    return
                frame = np.reshape(frame, shape)
            self.add(iy, ix, frame)
        except Exception:
            with self._lock:
                self.bad_frames += 1
            logger.exception("live detector: frame %s skipped", image_id)

    @property
    def finished_rows(self) -> int:
        """Number of leading rows that are full or followed by a started row.

        After :meth:`finish`, every row up to the last one with a frame.
        """
        with self._lock:
            any_row = self.filled.any(1)
            full = self.filled.all(1)
            ended = self.ended
        if ended:
            return int(np.flatnonzero(any_row)[-1]) + 1 if any_row.any() else 0
        later = np.zeros_like(any_row)
        later[:-1] = np.flip(np.cumsum(np.flip(any_row[1:]))) > 0
        done = full | later
        return int(np.argmin(done)) if not done.all() else self.scan_shape[0]

    def evaluate(
        self,
        q_per_px: float,
        bands: Mapping[str, tuple[float, float]],
        *,
        methods: Sequence[str] = ("harm",),
        rows: int | None = None,
        min_rows: int = 8,
        **kwargs,
    ) -> dict:
        """Score the finished rows with :func:`run_methods`.

        Parameters
        ----------
        q_per_px : float
            Calibration, scattering vector per px (unit of the band limits).
        bands : mapping of str to tuple of float
            Bands ``name -> (lo, hi)``, including the control band.
        methods : sequence of str, optional
            Methods to run. Default is ``("harm",)``, the cheapest.
        rows : int, optional
            Score only the first ``rows`` rows; all finished rows if omitted.
        min_rows : int, optional
            Least number of finished rows required. Default is 8.
        **kwargs
            Passed to :func:`run_methods` (``control``, ``fa``, ``alpha``,
            ``params``, ``exact_var``, ``noise_orders``, ...).

        Returns
        -------
        dict
            The result of :func:`run_methods` on ``cube[:rows]``, scores NaN at
            missing positions, plus ``"rows"``, ``"missing"`` (number of
            missing positions) and ``"missing_mask"``.

        Raises
        ------
        ValueError
            If fewer than ``min_rows`` rows are finished, or they hold no
            frame.
        """
        fin = self.finished_rows
        n = fin if rows is None else min(int(rows), fin)
        if n < min_rows:
            raise ValueError(f"{n} finished rows, at least {min_rows} needed")
        P = np.empty((n, *self.cube.shape[1:]), np.float32)
        missing = np.empty((n, self.scan_shape[1]), bool)
        for i in range(n):  # row by row, so on_image waits one row at most
            with self._lock:  # a late frame can still land in a finished row
                P[i] = self.cube[i]
                missing[i] = ~self.filled[i]
        if missing.all():
            raise ValueError(f"the {n} finished rows hold no frame")
        if missing.any():
            _fill_missing(P, missing)
        out = run_methods(P, q_per_px, bands, methods=methods, valid=~missing, **kwargs)
        for key, (s, a) in out["maps"].items():
            out["maps"][key] = (np.where(missing, np.nan, s), a)
        out.update(rows=n, missing=int(missing.sum()), missing_mask=missing)
        return out

"""Sparse Bragg-peak container: the peak lists of one scan.

:class:`BraggPeakTable` holds the Bragg peaks of one scan, ragged over the scan
positions. It is the input of orientation mapping (ACOM, one table per scan).

Notes
-----
- 3-vectors are Cartesian (x, y, z); reciprocal vectors in 1/Angstrom without
  the 2*pi factor.
- Quaternions are (w, x, y, z) with w >= 0 and rotate crystal-frame vectors
  into the sample frame.
- Detector-plane peak coordinates ``qdet`` have columns (qy, qx) in 1/Angstrom.
"""

from __future__ import annotations


import torch
from torch import Tensor

from scatterem.data._pinned_host import _download_pinned, _download_pinned_batch



class BraggPeakTable:
    """Bragg peaks of ONE scan, CSR-ragged over flattened raster scan positions.

    The peak list of a 4D-STEM scan, the input of ACOM. ``offsets`` has shape (ny*nx + 1,); peaks of
    scan position (iy, ix) are rows ``offsets[i] : offsets[i+1]`` with
    ``i = iy * nx + ix``. CSR (instead of a per-peak scan index) gives O(1)
    beam-column lookup and saves 4 bytes/peak; :meth:`to_padded` gives the
    dense ``(N, Mmax)`` view batched kernels want.

    Device policy: a table may live on any device, and :meth:`to`,
    :meth:`slice_scans`, :meth:`to_padded` and :meth:`with_intensity` keep it
    there. :meth:`from_peak_list` (and :meth:`from_peak_list_series`) with
    CUDA inputs deliberately return a HOST table -- the peak lists are
    downloaded into page-locked storage in one round trip -- so a caller that
    wants the table on the GPU moves it with :meth:`to`.

    Parameters
    ----------
    offsets : torch.Tensor
        CSR row-offsets into the peak arrays, shape (ny*nx + 1,), int64.
    qdet : torch.Tensor
        Detector-plane peak coordinates (qy, qx) in 1/Angstrom, shape (P, 2).
    intensity : torch.Tensor
        Peak intensity, shape (P,).
    scan_shape : tuple of int
        Raster scan shape (ny, nx).
    width : torch.Tensor or None, optional
        Peak width, shape (P,). Default is None.
    """

    def __init__(
        self,
        offsets: Tensor,
        qdet: Tensor,
        intensity: Tensor,
        scan_shape: tuple,
        width: Tensor | None = None,
    ) -> None:
        offsets = torch.as_tensor(offsets, dtype=torch.int64)
        ny, nx = int(scan_shape[0]), int(scan_shape[1])
        if offsets.ndim != 1 or offsets.numel() != ny * nx + 1:
            raise ValueError("offsets must have shape (ny*nx + 1,)")
        if int(offsets[0]) != 0 or int(offsets[-1]) != qdet.shape[0]:
            raise ValueError("offsets must start at 0 and end at n_peaks")
        if (offsets.diff() < 0).any():
            raise ValueError("offsets must be non-decreasing")
        if qdet.ndim != 2 or qdet.shape[1] != 2:
            raise ValueError("qdet must be (P, 2) [(qy, qx) in 1/A]")
        if intensity.shape != (qdet.shape[0],):
            raise ValueError("intensity must be (P,)")
        if width is not None and width.shape != (qdet.shape[0],):
            raise ValueError("width must be (P,)")
        self.offsets = offsets
        self.qdet = qdet.to(torch.float32)
        self.intensity = intensity.to(torch.float32)
        self.width = None if width is None else width.to(torch.float32)
        self.scan_shape = (ny, nx)

    @property
    def n_peaks(self) -> int:
        """Total number of peaks in the table."""
        return int(self.qdet.shape[0])

    def __len__(self) -> int:
        return self.scan_shape[0] * self.scan_shape[1]

    @classmethod
    def from_peak_list(
        cls,
        scan_index: Tensor,
        qdet: Tensor,
        intensity: Tensor,
        scan_shape: tuple,
        width: Tensor | None = None,
    ) -> BraggPeakTable:
        """Build a table from a flat (scan_index, qdet, intensity) peak list.

        Converts the unsorted COO-style peak list into the CSR layout,
        sorting by ``scan_index`` only if it is not already non-decreasing.

        Parameters
        ----------
        scan_index : torch.Tensor
            Flattened scan index of every peak, shape (P,).
        qdet : torch.Tensor
            Detector-plane peak coordinates (qy, qx) in 1/Angstrom, shape (P, 2).
        intensity : torch.Tensor
            Peak intensity, shape (P,).
        scan_shape : tuple of int
            Raster scan shape (ny, nx).
        width : torch.Tensor or None, optional
            Peak width, shape (P,). Default is None.

        Returns
        -------
        BraggPeakTable
            Table with peaks sorted into CSR order by scan index.
        """
        scan_index = torch.as_tensor(scan_index, dtype=torch.int64)
        n_scan = int(scan_shape[0]) * int(scan_shape[1])
        if scan_index.is_cuda:
            return cls._from_peak_list_device(
                scan_index, qdet, intensity, scan_shape, n_scan, width
            )
        counts = torch.bincount(scan_index, minlength=n_scan)
        offsets = torch.zeros(n_scan + 1, dtype=torch.int64)
        torch.cumsum(counts, 0, out=offsets[1:])
        # ``merge_peaks`` emits its groups in lex order, so every peak list the
        # forward hands us is ALREADY non-decreasing in scan_index and the stable
        # argsort below is exactly ``arange`` -- which makes all three gathers
        # identity copies.  Detecting that costs one comparison pass over P; the
        # sort it skips is O(P log P) and measured at 54 % of this function on a
        # medium benchmark (2.127 of 3.910 ms over 6 calls), with the identity
        # gathers a further 0.666.  Bit-exact by construction: ``x[arange] == x``,
        # and the copy is kept (rather than aliasing the caller's tensor) so the
        # returned table owns its storage exactly as it did before.
        if scan_index.numel() < 2 or bool(torch.all(scan_index[1:] >= scan_index[:-1])):
            fmt = torch.contiguous_format
            return cls(
                offsets,
                qdet.clone(memory_format=fmt),
                intensity.clone(memory_format=fmt),
                tuple(scan_shape),
                None if width is None else width.clone(memory_format=fmt),
            )
        order = torch.argsort(scan_index, stable=True)
        return cls(
            offsets,
            qdet[order],
            intensity[order],
            tuple(scan_shape),
            None if width is None else width[order],
        )

    @classmethod
    def _from_peak_list_device(
        cls, scan_index, qdet, intensity, scan_shape, n_scan, width
    ) -> BraggPeakTable:
        """Build the (host) table from peaks that are still on an accelerator.

        The table is a HOST container -- ``offsets`` was always built on the CPU
        -- and it does not store ``scan_index`` at all, so bringing the (P,) key
        column across the bus only to count it is pure traffic: on a medium
        benchmark that is a 2.1 MB pageable D2H per table, followed by a
        host ``bincount`` and a host non-decreasing pass over the same P.  Both
        belong on the device the peaks are already on.  ``offsets`` is then the
        insertion points of ``arange(n_scan + 1)`` into the sorted key column,
        which is exactly ``cumsum(bincount(...))`` on integers and needs no
        atomics (so it is also legal under deterministic algorithms, which
        ``torch.bincount`` on CUDA is not).  Finally the D2H copies ARE the
        clones the host branch makes: ``.cpu()`` off a CUDA tensor always
        allocates fresh contiguous storage, so the table owns it exactly as
        before.
        """
        if scan_index.numel() >= 2 and not bool(
            torch.all(scan_index[1:] >= scan_index[:-1])
        ):
            order = torch.argsort(scan_index, stable=True)
            scan_index = scan_index[order]
            qdet, intensity = qdet[order], intensity[order]
            width = None if width is None else width[order]
        bins = torch.arange(n_scan + 1, device=scan_index.device, dtype=torch.int64)
        offsets = _download_pinned(torch.searchsorted(scan_index, bins))
        if int(offsets[-1]) != scan_index.numel():
            # The host branch raises here too (``cumsum(..., out=offsets[1:])``
            # sees a longer ``bincount``); say why instead.
            raise ValueError(
                "scan_index has entries outside [0, scan_shape[0]*scan_shape[1])"
            )
        return cls(
            offsets,
            _download_pinned(qdet),
            _download_pinned(intensity),
            tuple(scan_shape),
            None if width is None else _download_pinned(width),
        )

    @classmethod
    def from_peak_list_series(
        cls, peaks, scan_shape: tuple, widths=None
    ) -> list[BraggPeakTable]:
        """One table per ``(scan_index, qdet, intensity)`` in ``peaks``.

        Same tables ``from_peak_list`` builds one at a time, but the whole series
        crosses the bus in ONE host round trip.  The per-table call pays FOUR
        drains -- ``bool(all(monotone))``, then a blocking D2H apiece for
        ``offsets``, ``qdet`` and ``intensity`` -- so a series of T tables pays 4T for
        a queue that is issued once; the monotone flag stays on the device and
        rides the same batch, and the copies are page-locked so they may be
        issued asynchronously: the cost is fixed per CALL, not per table.

        Bit-identical to the per-table loop by construction -- the same device
        tensors are transferred, in the same order, into the same kind of fresh
        page-locked storage, and every validation is unchanged.  An entry whose
        key column is NOT already non-decreasing (which the merged forward never
        produces, but a general caller may) needs its payload gathered before it
        is transferred, so it is handed back to ``from_peak_list`` unchanged
        rather than guessed at.

        Parameters
        ----------
        peaks : sequence of tuple of torch.Tensor
            One ``(scan_index, qdet, intensity)`` triple per table, each laid
            out as for ``from_peak_list``.
        scan_shape : tuple of int
            Raster scan shape (ny, nx), shared by every table.
        widths : sequence of torch.Tensor or None, optional
            One peak-width tensor (or None) per entry of ``peaks``. Default is
            None, meaning no widths for any table.

        Returns
        -------
        list of BraggPeakTable
            One table per entry of ``peaks``, in the same order.
        """
        peaks = list(peaks)
        n = len(peaks)
        if widths is None:
            widths = [None] * n
        else:
            widths = list(widths)
        if n == 0:
            return []
        if not all(torch.as_tensor(s).is_cuda for s, _q, _i in peaks):
            return [
                cls.from_peak_list(s, q, i, scan_shape, w)
                for (s, q, i), w in zip(peaks, widths, strict=False)
            ]

        n_scan = int(scan_shape[0]) * int(scan_shape[1])
        dev = peaks[0][0].device
        bins = torch.arange(n_scan + 1, device=dev, dtype=torch.int64)
        keys = [torch.as_tensor(s, dtype=torch.int64) for s, _q, _i in peaks]
        flat = []
        for key, (_s, qdet, intensity), width in zip(keys, peaks, widths, strict=False):
            flat.append(torch.all(key[1:] >= key[:-1]))
            flat.append(torch.searchsorted(key, bins))
            flat.append(qdet)
            flat.append(intensity)
            if width is not None:
                flat.append(width)
        got = _download_pinned_batch(flat)

        tables = []
        k = 0
        for key, (_s, qdet, intensity), width in zip(keys, peaks, widths, strict=False):
            ordered, offsets, qh, ih = got[k], got[k + 1], got[k + 2], got[k + 3]
            k += 4
            wh = None
            if width is not None:
                wh = got[k]
                k += 1
            if not bool(ordered):
                tables.append(
                    cls.from_peak_list(key, qdet, intensity, scan_shape, width)
                )
                continue
            if int(offsets[-1]) != key.numel():
                raise ValueError(
                    "scan_index has entries outside [0, scan_shape[0]*scan_shape[1])"
                )
            tables.append(cls(offsets, qh, ih, tuple(scan_shape), wh))
        return tables

    def peaks_at(self, iy: int, ix: int) -> tuple:
        """Return the peaks of one scan position.

        Parameters
        ----------
        iy : int
            Row index into the scan grid.
        ix : int
            Column index into the scan grid.

        Returns
        -------
        tuple of torch.Tensor
            ``(qdet, intensity)`` restricted to scan position (iy, ix).
        """
        i = iy * self.scan_shape[1] + ix
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.qdet[a:b], self.intensity[a:b]

    def slice_scans(self, i0: int, i1: int) -> BraggPeakTable:
        """Return the sub-table over flattened scan indices [i0, i1).

        Parameters
        ----------
        i0 : int
            Start of the flattened scan-index range (inclusive).
        i1 : int
            End of the flattened scan-index range (exclusive).

        Returns
        -------
        BraggPeakTable
            Table restricted to scan positions [i0, i1), with ``scan_shape``
            set to (1, i1 - i0).
        """
        a, b = int(self.offsets[i0]), int(self.offsets[i1])
        return BraggPeakTable(
            self.offsets[i0 : i1 + 1] - self.offsets[i0],
            self.qdet[a:b],
            self.intensity[a:b],
            (1, i1 - i0),
            None if self.width is None else self.width[a:b],
        )

    def scan_index_per_peak(self) -> Tensor:
        """Expand the CSR offsets back into a per-peak scan index (CSR -> COO).

        Returns
        -------
        torch.Tensor
            Flattened scan index of every peak, shape (P,), int64.
        """
        return torch.repeat_interleave(
            torch.arange(len(self), dtype=torch.int64, device=self.offsets.device),
            self.offsets.diff(),
            output_size=self.n_peaks,
        )

    def to_padded(self) -> tuple[Tensor, Tensor, Tensor]:
        """Pad the ragged peak lists to a dense ``(N, Mmax)`` layout.

        Vectorised: one scatter, no loop over patterns, and the only host
        sync is reading ``Mmax`` for the output shape.

        Returns
        -------
        qdet : torch.Tensor
            Peak coordinates (qy, qx) in 1/Angstrom, shape ``(N, Mmax, 2)``,
            float32, zero where padded.
        intensity : torch.Tensor
            Peak intensities, shape ``(N, Mmax)``, float32, zero where padded.
        valid : torch.Tensor
            True on real peaks, shape ``(N, Mmax)``, bool.

        Notes
        -----
        ``N = len(self)`` scan positions, ``Mmax`` the largest peak count of
        any position (at least 1, so an all-empty table pads to one column).
        Everything is on the table's device; peak ``j`` of position ``b``
        lands in column ``j``.
        """
        n, dev = len(self), self.qdet.device
        offsets = self.offsets.to(dev)
        counts = offsets.diff()
        m_max = max(int(counts.max()), 1) if n else 1
        scan = self.scan_index_per_peak().to(dev)
        position = torch.arange(self.n_peaks, device=dev) - offsets[scan]
        qdet = torch.zeros(n, m_max, 2, dtype=torch.float32, device=dev)
        intensity = torch.zeros(n, m_max, dtype=torch.float32, device=dev)
        valid = torch.zeros(n, m_max, dtype=torch.bool, device=dev)
        qdet[scan, position] = self.qdet
        intensity[scan, position] = self.intensity
        valid[scan, position] = True
        return qdet, intensity, valid

    def with_intensity(self, intensity: Tensor) -> BraggPeakTable:
        """Return the same peaks with new intensities.

        ``offsets``, ``qdet``, ``width`` and ``scan_shape`` are shared with
        this table, unsorted and on the same device.

        Parameters
        ----------
        intensity : torch.Tensor
            New peak intensities, shape ``(P,)``, on the table's device.

        Returns
        -------
        BraggPeakTable
            Table with ``intensity`` (cast to float32) and this table's peaks.

        Raises
        ------
        ValueError
            If ``intensity`` is not ``(P,)`` or not on the table's device.
        """
        if tuple(intensity.shape) != (self.n_peaks,):
            raise ValueError(f"intensity must be ({self.n_peaks},)")
        if intensity.device != self.qdet.device:
            raise ValueError("intensity must be on the table's device")
        return BraggPeakTable(
            self.offsets, self.qdet, intensity, self.scan_shape, self.width
        )

    def to(self, device) -> BraggPeakTable:
        """Move all tensor fields to ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device for every tensor field.

        Returns
        -------
        BraggPeakTable
            A copy of this table with tensors moved to ``device``.
        """
        return BraggPeakTable(
            self.offsets.to(device),
            self.qdet.to(device),
            self.intensity.to(device),
            self.scan_shape,
            None if self.width is None else self.width.to(device),
        )





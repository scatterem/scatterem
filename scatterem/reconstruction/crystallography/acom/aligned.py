"""Beam-centred, bad-pixel-filled views of a diffraction scan.

Pattern averaging (:func:`~scatterem.reconstruction.crystallography.acom.nlstem_blocks`,
:func:`~scatterem.reconstruction.crystallography.acom.cluster_average`, scan-window
means) assumes that the same reflection falls on the same detector pixel in every
pattern. Without descan correction, or when the beam is deflected by the sample
(seen as a sample-correlated beam shift in 4D-STEM in the SEM), the direct beam
wanders by several pixels and the averages blur. :class:`AlignedPatterns` wraps any
pattern source and, on access, fills dead pixels (e.g. Timepix chip gaps) and shifts
each pattern so that its own beam centre lands on one reference position.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["AlignedPatterns", "fill_bad_pixels", "shift_to_center"]


def fill_bad_pixels(patterns: Tensor, bad: Tensor, *, window: int = 5) -> Tensor:
    """Replace bad pixels by the mean of the good pixels in a square window.

    Parameters
    ----------
    patterns : torch.Tensor
        ``(B, H, W)`` patterns.
    bad : torch.Tensor
        ``(H, W)`` bool, ``True`` at pixels to replace (dead, gap or hot pixels).
    window : int, optional
        Odd side of the averaging window; it must reach good pixels from every bad
        one (5 suffices for two-pixel-wide chip gaps). Default 5.

    Returns
    -------
    torch.Tensor
        ``(B, H, W)`` float32 patterns; good pixels unchanged. A bad pixel with no
        good pixel in its window becomes 0. The values at bad pixels are never
        read, so ``nan`` or ``inf`` there does not spread.

    Raises
    ------
    ValueError
        If ``window`` is not a positive odd integer or ``bad`` has the wrong shape.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")
    p = patterns.float()
    if tuple(bad.shape) != tuple(p.shape[-2:]):
        raise ValueError(
            f"bad must have shape {tuple(p.shape[-2:])}, got {tuple(bad.shape)}"
        )
    bad = bad.to(p.device)
    good = (~bad).float()
    pad = window // 2
    # zero bad pixels with where, not by multiplying: nan * 0 and inf * 0 are nan
    num = F.avg_pool2d(torch.where(bad, 0.0, p)[:, None], window, 1, pad)[:, 0]
    den = F.avg_pool2d(good[None, None], window, 1, pad)[0, 0]
    fill = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))
    return torch.where(bad, fill, p)


def shift_to_center(
    patterns: Tensor, centers: Tensor, reference: tuple[float, float]
) -> Tensor:
    """Translate each pattern so that its beam centre lands on ``reference``.

    Bilinear interpolation with zero padding; counts are conserved away from the
    detector edge.

    Parameters
    ----------
    patterns : torch.Tensor
        ``(B, H, W)`` patterns.
    centers : torch.Tensor
        ``(B, 2)`` beam centre ``(row, col)`` of each pattern in pixels.
    reference : tuple of float
        ``(row, col)`` the centres are moved to.

    Returns
    -------
    torch.Tensor
        ``(B, H, W)`` float32 shifted patterns.

    Raises
    ------
    ValueError
        If ``centers`` is not ``(B, 2)``.
    """
    p = patterns.float()
    b, h, w = p.shape
    c = torch.as_tensor(centers, dtype=torch.float32, device=p.device)
    if tuple(c.shape) != (b, 2):
        raise ValueError(f"centers must have shape {(b, 2)}, got {tuple(c.shape)}")
    d = torch.tensor(reference, dtype=torch.float32, device=p.device) - c
    theta = p.new_zeros(b, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -d[:, 1] * 2 / w  # x = column, normalised coordinates
    theta[:, 1, 2] = -d[:, 0] * 2 / h  # y = row
    grid = F.affine_grid(theta, [b, 1, h, w], align_corners=False)
    return F.grid_sample(
        p[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[:, 0]


class AlignedPatterns:
    """Lazy ``(ny * nx, H, W)`` view of a scan, bad-pixel-filled and beam-centred on access.

    Supports ``view[i]`` (one pattern) and ``view[r0 * nx:r1 * nx]`` (whole scan
    rows), which is what :func:`nlstem_blocks`, :func:`neighbour_similarity` and
    :func:`cluster_average` read. Recently used rows are cached.

    Parameters
    ----------
    source : array_like
        Raw patterns ``(ny * nx, H, W)`` with the same indexing (e.g. an ``h5py``
        dataset).
    centers : array_like
        ``(ny, nx, 2)`` beam centre ``(row, col)`` of every pattern in pixels, e.g.
        from :func:`track_direct_beam`.
    reference : tuple of float
        ``(row, col)`` every beam centre is moved to.
    bad : array_like of bool, optional
        ``(H, W)`` pixels to fill before shifting.
    device : str or torch.device, optional
        Where the alignment runs; results are returned as numpy arrays.
    cache_rows : int, optional
        Number of aligned scan rows kept in memory. Default 8.
    """

    def __init__(
        self,
        source: Any,
        centers: Any,
        reference: tuple[float, float],
        *,
        bad: Any = None,
        device: str | torch.device = "cpu",
        cache_rows: int = 8,
    ) -> None:
        cen = np.asarray(centers, dtype=np.float32)
        if cen.ndim != 3 or cen.shape[2] != 2:
            raise ValueError(f"centers must be (ny, nx, 2), got {cen.shape}")
        self.ny, self.nx = cen.shape[:2]
        shape = tuple(source.shape)
        if len(shape) != 3 or shape[0] != self.ny * self.nx:
            raise ValueError(
                f"source shape {shape} does not match centers {cen.shape[:2]}"
            )
        self.shape = shape
        self.source = source
        self.centers = cen
        self.reference = (float(reference[0]), float(reference[1]))
        self.device = torch.device(device)
        self.bad = (
            None
            if bad is None
            else torch.as_tensor(np.asarray(bad, dtype=bool), device=self.device)
        )
        self.cache_rows = int(cache_rows)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return self.shape[0]

    def align(self, frames: Any, centers: Any) -> Tensor:
        """Fill bad pixels and shift raw frames so their beam sits on the reference.

        Parameters
        ----------
        frames : array_like
            ``(B, H, W)`` raw patterns.
        centers : array_like
            ``(B, 2)`` beam centres ``(row, col)`` of ``frames`` in detector pixels.

        Returns
        -------
        torch.Tensor
            ``(B, H, W)`` float32 aligned patterns on ``self.device``, clamped at 0.
        """
        p = torch.as_tensor(np.asarray(frames), device=self.device).float()
        if self.bad is not None:
            p = fill_bad_pixels(p, self.bad)
        c = torch.as_tensor(np.asarray(centers), device=self.device)
        return shift_to_center(p, c, self.reference).clamp_min(0)

    def row(self, r: int) -> np.ndarray:
        """Return the aligned patterns of one scan row, cached.

        Parameters
        ----------
        r : int
            Scan row index.

        Returns
        -------
        numpy.ndarray
            ``(nx, H, W)`` float32 aligned patterns of row ``r``.
        """
        if r in self._cache:
            self._cache.move_to_end(r)
            return self._cache[r]
        out = (
            self.align(self.source[r * self.nx : (r + 1) * self.nx], self.centers[r])
            .cpu()
            .numpy()
        )
        self._cache[r] = out
        if len(self._cache) > self.cache_rows:
            self._cache.popitem(last=False)
        return out

    def __getitem__(self, key: Any) -> np.ndarray:
        n = self.shape[0]
        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            k = int(key)
            if not -n <= k < n:
                raise IndexError(f"pattern {k} outside 0..{n - 1}")
            k %= n
            r, c = divmod(k, self.nx)
            if r in self._cache:
                return self._cache[r][c]
            return (
                self.align(self.source[k][None], self.centers[r, c][None])[0]
                .cpu()
                .numpy()
            )
        if isinstance(key, slice) and key.step in (None, 1):
            start, stop, _ = key.indices(n)  # negative and open bounds as numpy
            stop = max(stop, start)
            if start % self.nx or stop % self.nx:
                raise IndexError("only whole scan rows can be sliced")
            rows = [self.row(r) for r in range(start // self.nx, stop // self.nx)]
            if not rows:
                return np.zeros((0, *self.shape[1:]), np.float32)
            return np.concatenate(rows)
        raise IndexError(f"unsupported index {key!r}")

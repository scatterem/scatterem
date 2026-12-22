"""Bands, Friedel folding and the orientation-angle conventions.

Angles of a pair are the direction of g in the detector frame, in radians in
``[-pi/2, pi/2)``. Angle bin ``a`` of a polar cube with ``na`` bins is centred
at ``a * 360/na - 180`` deg; folded bin ``j`` covers ``j * 360/na`` deg modulo
180.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["angle_error", "angle_of_bin", "band_px", "fold", "separation_deg"]


def band_px(q_per_px: float, lo: float, hi: float) -> tuple[int, int]:
    """Return the radial band ``[r0, r1)`` in pixels of a scattering-vector range.

    Parameters
    ----------
    q_per_px : float
        Calibration, scattering vector per detector pixel (same unit as
        ``lo`` and ``hi``, e.g. 1/nm).
    lo, hi : float
        Band limits.

    Returns
    -------
    tuple of int
        ``(round(lo / q_per_px), round(hi / q_per_px) + 1)``.
    """
    return int(round(lo / q_per_px)), int(round(hi / q_per_px)) + 1


def fold(x: NDArray) -> NDArray:
    """Sum the angle bins phi and phi + 180 deg (Friedel folding).

    Parameters
    ----------
    x : numpy.ndarray
        Array whose last axis holds ``na`` angle bins over 360 deg.

    Returns
    -------
    numpy.ndarray
        Same leading shape, last axis ``na // 2``.
    """
    na = x.shape[-1]
    return x[..., : na // 2] + x[..., na // 2 :]


def angle_of_bin(j: ArrayLike, n_sectors: int, n_folded: int = 36) -> NDArray:
    """Return the centre angle of sector ``j`` of ``n_sectors`` over 180 deg.

    Parameters
    ----------
    j : array_like of int
        Sector index.
    n_sectors : int
        Number of sectors over 180 deg; must divide ``n_folded``.
    n_folded : int, optional
        Number of folded angle bins (bin 0 is centred at phi = -180 deg).
        Default is 36.

    Returns
    -------
    numpy.ndarray
        Angle in radians, in ``[-pi/2, pi/2)``.

    Raises
    ------
    ValueError
        If ``n_sectors`` does not divide ``n_folded``.
    """
    if n_sectors <= 0 or n_folded % n_sectors:
        raise ValueError(f"n_sectors={n_sectors} must divide n_folded={n_folded}")
    w = n_folded // n_sectors
    a = (np.asarray(j) * w + (w - 1) / 2) * np.pi / n_folded
    return np.remainder(a + np.pi / 2, np.pi) - np.pi / 2


def angle_error(a: ArrayLike, b: ArrayLike) -> NDArray:
    """Return the absolute difference of two orientations modulo 180 deg.

    Parameters
    ----------
    a, b : array_like
        Orientations in radians.

    Returns
    -------
    numpy.ndarray
        ``|a - b|`` folded into ``[0, pi/2]``, in radians.
    """
    d = np.asarray(a) - np.asarray(b)
    return np.abs(np.remainder(d + np.pi / 2, np.pi) - np.pi / 2)


def separation_deg(a1: ArrayLike, a2: ArrayLike, grid_deg: float = 5.0) -> NDArray:
    """Return the separation of two grid orientations, rounded to the grid.

    Float degrees of grid angles jitter by ~1e-14 across histogram edges; the
    rounded separations do not.

    Parameters
    ----------
    a1, a2 : array_like
        Orientations in radians.
    grid_deg : float, optional
        Angle grid in degrees; must divide 90. Default is 5.0.

    Returns
    -------
    numpy.ndarray
        Separation in degrees, in ``[0, 90]``.

    Raises
    ------
    ValueError
        If ``grid_deg`` is not positive or does not divide 90.
    """
    if grid_deg <= 0 or abs(90.0 / grid_deg - round(90.0 / grid_deg)) > 1e-9:
        raise ValueError(f"grid_deg must be > 0 and divide 90 deg, got {grid_deg!r}")
    return np.round(np.degrees(angle_error(a1, a2)) / grid_deg) * grid_deg

"""The published reference methods and their matched versions.

* :func:`vdf` -- virtual dark field (Wu et al. 2022): band intensity in six
  Friedel-folded 30-deg sectors, sector fraction, spatial z (median / MAD
  over the scan) after Gaussian smoothing; score = maximum z.
* :func:`vdf_noise` -- the same sectors, normalised by the counting noise of
  the sector fraction instead of the spatial MAD, which counts the signal of
  real crystallites as noise.
* :func:`polar_peaks` -- py4DSTEM-type polar peak finding (Tsarfati et al.
  2024): Friedel-folded polar pattern minus a static direct-beam reference,
  smoothed 1 px x 2 bins, divided by the Poisson noise; score = height of the
  highest local maximum in the band. ``sigma = 0`` is per pattern, as
  published; ``sigma > 0`` pools neighbours like the other methods.

The published and the matched versions differ in normalisation and pooling,
which dominates a comparison with the harmonics or the GLRT; compare methods
only at equal control-band false alarms (:func:`threshold`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, maximum_filter

from ._noise import _smooth2, _wmat, smoothing_sumw2, var_factor
from .angles import angle_of_bin, fold

__all__ = ["polar_peaks", "vdf", "vdf_noise"]


def _sectors(
    P: NDArray, r0: int, r1: int, nsec: int, sigma: float, f64: bool
) -> NDArray:
    """Return the smoothed band counts of nsec Friedel-folded sectors."""
    Y = fold(P[:, :, r0:r1].sum(2)).reshape(*P.shape[:2], nsec, -1).sum(-1)
    if f64:
        Y = Y.astype(np.float64)
    elif not np.issubdtype(Y.dtype, np.floating):  # the filter keeps int dtypes
        Y = Y.astype(np.float32)
    return _smooth2(Y, sigma)


def vdf(
    P: NDArray, r0: int, r1: int, *, nsec: int = 6, sigma: float = 1.0
) -> tuple[NDArray, NDArray]:
    """Return the virtual-dark-field score and sector angle of a band.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    nsec : int, optional
        Sectors over 180 deg. Default is 6.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.

    Returns
    -------
    score : numpy.ndarray
        Largest sector z (median / MAD over the scan), shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Centre angle of that sector, radians.
    """
    Y = _sectors(P, r0, r1, nsec, sigma, f64=False)  # as published
    v = Y / np.maximum(Y.sum(-1, keepdims=True), 1e-9)
    med = np.median(v.reshape(-1, nsec), 0)
    mad = 1.4826 * np.median(np.abs(v.reshape(-1, nsec) - med), 0)
    z = (v - med) / np.maximum(mad, 1e-12)
    return z.max(-1), angle_of_bin(z.argmax(-1), nsec, P.shape[-1] // 2)


def vdf_noise(
    P: NDArray,
    r0: int,
    r1: int,
    *,
    alpha: float = 1.0,
    nsec: int = 6,
    sigma: float = 1.0,
    exact_var: bool = True,
) -> tuple[NDArray, NDArray]:
    """Return the vDF sectors normalised by their counting noise.

    The variance of the sector fraction is
    ``alpha * var_factor * v0 (1 - v0) / T`` with ``v0`` the scan-mean
    fraction and ``T`` the smoothed band counts. Sectors without counts in the
    whole scan and positions without counts carry no information and are left
    out of the maximum; a position without a usable sector scores 0.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    alpha : float, optional
        Noise factor of the band (> 0). Default is 1.0.
    nsec : int, optional
        Sectors over 180 deg. Default is 6.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions; False reproduces the
        published analysis. Default is True.

    Returns
    -------
    score : numpy.ndarray
        Largest sector z, shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Centre angle of that sector, radians.

    Raises
    ------
    ValueError
        If ``alpha`` is not positive.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha!r}")
    Y = _sectors(P, r0, r1, nsec, sigma, f64=True)
    Ts = Y.sum(-1, keepdims=True)
    T = np.maximum(Ts, 1e-9)
    tot = Y.sum()
    v0 = Y.reshape(-1, nsec).sum(0) / tot if tot > 0 else np.zeros(nsec)
    vf = np.asarray(var_factor(P.shape[:2], sigma, exact_var))[..., None]
    var = alpha * vf * v0 * (1 - v0) / T
    ok = (Ts > 0) & (var > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(ok, (Y / T - v0) / np.sqrt(np.where(ok, var, 1.0)), -np.inf)
    score = np.where(ok.any(-1), z.max(-1), 0.0)
    return score, angle_of_bin(z.argmax(-1), nsec, P.shape[-1] // 2)


def _pooled_kk(kk: NDArray, sigma: float, exact_var: bool) -> NDArray:
    """Return the variance factor of the pooled residual per position."""
    if sigma and exact_var:
        my2, mx2 = _wmat(kk.shape[0], sigma) ** 2, _wmat(kk.shape[1], sigma) ** 2
        return my2 @ kk @ mx2.T  # sum_n g_n^2 kk_n
    return kk * (smoothing_sumw2(sigma) if sigma else 1.0)


def polar_peaks(
    P: NDArray,
    r0: int,
    r1: int,
    *,
    core: tuple[int, int] = (2, 8),
    sigma: float = 0.0,
    exact_var: bool = True,
) -> tuple[NDArray, NDArray]:
    """Return the height and angle of the highest polar peak in a band.

    With pooling (``sigma > 0``) the residual of every neighbour has the
    Poisson variance ``kk_n ref``, so the pooled variance is
    ``ref sum_n g_n^2 kk_n`` with the effective weights at the edges.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px; ``r1 + 2`` must not exceed ``nr``.
    core : tuple of int, optional
        Direct-beam core radii ``[a, b)``; their counts scale the static
        reference. Default is ``(2, 8)``.
    sigma : float, optional
        Real-space pooling in probe pitches; 0 (default) is per pattern, as
        published.
    exact_var : bool, optional
        With pooling, use the neighbours' core counts and the edge weights.
        False uses the centre pattern's counts times the interior
        ``sum(g^2)``, which scores low-count patterns and the scan edges too
        high. Default is True.

    Returns
    -------
    score : numpy.ndarray
        Height of the highest local maximum, shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Its orientation, radians.

    Raises
    ------
    ValueError
        If the band plus 2 px reaches beyond the cube, or the core holds no
        counts.
    """
    if r1 + 2 > P.shape[2]:
        raise ValueError(f"r1 + 2 = {r1 + 2} exceeds nr = {P.shape[2]}")
    nf = P.shape[-1] // 2
    lo = max(r0 - 2, 0)
    pf = fold(P[:, :, lo : r1 + 2]).astype(np.float64)
    corec = P[:, :, core[0] : core[1]].sum((2, 3))
    if not corec.mean() > 0:
        raise ValueError(f"direct-beam core radii {core} hold no counts")
    kk = corec / corec.mean()
    ref = pf.reshape(-1, *pf.shape[2:]).mean(0)
    res = pf - kk[..., None, None] * ref
    modes = ["nearest", "nearest", "nearest", "wrap"]
    # per-axis modes are documented scipy; its stubs type mode as str only
    res = gaussian_filter(res, (sigma, sigma, 1.0, 2.0), mode=modes)  # pyright: ignore[reportArgumentType]
    kv = _pooled_kk(kk, sigma, exact_var)
    zz = res / np.sqrt(np.maximum(kv[..., None, None] * ref, 1e-6))
    if (ref <= 0).any():  # folded bins without counts in the scan: no peak there
        zz = np.where(ref > 0, zz, -np.inf)
    loc = zz == maximum_filter(zz, size=(1, 1, 3, 3), mode=modes)  # pyright: ignore[reportArgumentType]
    inb = np.zeros(zz.shape[2], bool)
    inb[r0 - lo : r0 - lo + (r1 - r0)] = True
    zz = np.where(loc & inb[None, None, :, None], zz, -np.inf)
    flat = zz.reshape(*zz.shape[:2], -1)
    i = flat.argmax(-1)
    return flat.max(-1), angle_of_bin(i % nf, nf, nf)

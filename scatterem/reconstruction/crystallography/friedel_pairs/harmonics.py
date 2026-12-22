"""Radial-harmonics detector and the noise factor alpha from odd harmonics.

For every scan position and radius the m-fold harmonic ``C_m = sum P exp(i m
phi)`` is formed. A Friedel pair at angle theta gives ``C_2 ~ exp(2i theta)``;
odd orders carry no centrosymmetric (kinematic) signal and measure the noise.

* anisotropy ``C' = C - S <C>/<S>`` removes the dataset-average anisotropy
  (static direct-beam ellipticity, detector). A genuine *global* texture of the
  scanned field is removed with it.
* optional direct-beam-core model: ``C' -= ridge(C'_core, S_core)``, the
  anisotropy that follows the direct-beam core (radii ``core``).
* real-space Gaussian smoothing (``sigma`` probe pitches) of ``C'`` and ``S``;
  ``Var(Re C_s) = sum(w^2) S_s / 2``.
* ``z = |C_2| / sqrt(alpha sum(w^2) S / 2)``. The noise factor alpha is
  ``<|z_m|^2> / 2`` of odd orders ``m`` in the same band; on noise ``z`` is
  Rayleigh, ``<z^2> = 2``.

Choice of the odd orders: the three-fold harmonic is the published reference
(``noise_orders=(3,)``). In one zero-loss filtered scan it carried a three-fold
component of the direct-beam spike star that the five- and seven-fold
harmonics did not (alpha 3.2 against 1.9 in the (100) band of annealed
P3HT:PC71BM), so ``(3,)`` is a conservative and ``(5, 7)`` a liberal noise
reference there. Compare both when the three-fold alpha of a band stands out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ._noise import _smooth2, var_factor
from .polar import phi_bins

__all__ = [
    "HarmonicParams",
    "HarmonicPrep",
    "anisotropy",
    "band_z",
    "harmonic_prep",
    "harmonics",
    "noise_factor",
]


@dataclass(frozen=True)
class HarmonicParams:
    """Settings shared by the harmonics and the GLRT.

    Parameters
    ----------
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    core : tuple of int, optional
        Radii ``[a, b)`` in px of the direct-beam core, the regressors of the
        core model. Default is ``(2, 8)``.
    ridge : float, optional
        Relative ridge regularisation of the core model. Default is 1e-3.
    """

    sigma: float = 1.0
    core: tuple[int, int] = (2, 8)
    ridge: float = 1e-3


@dataclass
class HarmonicPrep:
    """Smoothed anisotropies per order and the smoothed radial profile.

    Parameters
    ----------
    anis : dict of int to numpy.ndarray
        Smoothed anisotropy ``C'_m``, shape ``(Sy, Sx, nr)``, per order ``m``.
    profile : numpy.ndarray
        Smoothed radial profile ``S``, shape ``(Sy, Sx, nr)``.
    """

    anis: dict[int, NDArray[np.complex128]] = field(default_factory=dict)
    profile: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 0, 0)))


def anisotropy(
    S: NDArray, C: NDArray, zb_model: bool, params: HarmonicParams
) -> NDArray[np.complex128]:
    """Return the smoothed, average-removed anisotropy of one harmonic order.

    Parameters
    ----------
    S : numpy.ndarray
        Radial profile, shape ``(Sy, Sx, nr)``.
    C : numpy.ndarray
        Complex harmonic of the same shape.
    zb_model : bool
        Subtract the ridge-regression prediction from the direct-beam core.
    params : HarmonicParams
        Smoothing, core radii and ridge.

    Returns
    -------
    numpy.ndarray
        Complex, shape ``(Sy, Sx, nr)``.

    Raises
    ------
    ValueError
        If ``zb_model`` is set and the core radii hold no counts.
    """
    sy, sx, nr = S.shape
    tot = S.sum((0, 1))
    has = tot > 0  # a radius without counts in the scan has no average
    Cp = C - S * (C.sum((0, 1)) / np.where(has, tot, 1.0) * has)
    if zb_model:
        core = np.arange(*params.core)
        if not tot[core].sum() > 0:
            raise ValueError(f"direct-beam core radii {params.core} hold no counts")
        Sc = S[..., core] - S[..., core].mean((0, 1))
        X = np.concatenate([Cp[..., core].real, Cp[..., core].imag, Sc], -1)
        X = X.reshape(-1, 3 * core.size)
        sd = X.std(0)
        X = X / np.where(sd > 0, sd, 1.0)  # a constant column is all zero
        A = X.T @ X + params.ridge * X.shape[0] * np.eye(X.shape[1])
        Y = Cp.reshape(-1, nr)
        beta = np.linalg.solve(A, X.T @ Y)
        Cp = (Y - X @ beta).reshape(sy, sx, nr)
    return _smooth2(Cp.real, params.sigma) + 1j * _smooth2(Cp.imag, params.sigma)


def band_z(
    Cs: NDArray, Ss: NDArray, r0: int, r1: int, sumw2: NDArray | float
) -> tuple[NDArray, NDArray]:
    """Return the Poisson z and the angle of a band sum.

    Inside a band the linear pixel split cancels, so ``Var = S / 2``.

    Parameters
    ----------
    Cs, Ss : numpy.ndarray
        Smoothed anisotropy and profile, shape ``(Sy, Sx, nr)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    sumw2 : numpy.ndarray or float
        Variance factor of the smoothing (:func:`var_factor`).

    Returns
    -------
    z : numpy.ndarray
        ``|C| / sqrt(sumw2 S / 2)``, shape ``(Sy, Sx)``; NaN where the band
        has no counts.
    angle : numpy.ndarray
        ``arg(C) / 2`` in radians, in ``[-pi/2, pi/2)`` (meaningful for the
        two-fold order).
    """
    c = Cs[..., r0:r1].sum(-1)
    s = Ss[..., r0:r1].sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s > 0, np.abs(c) / np.sqrt(sumw2 * s / 2), np.nan)
    ang = 0.5 * np.angle(c)  # (-pi/2, pi/2]
    return z, np.where(ang >= np.pi / 2, ang - np.pi, ang)


def harmonic_prep(
    P: NDArray,
    params: HarmonicParams | None = None,
    *,
    orders: Sequence[int] = (2, 3),
    zb_model: bool = True,
) -> HarmonicPrep:
    """Return the smoothed anisotropies of a polar cube, reusable for many bands.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    params : HarmonicParams, optional
        Defaults to ``HarmonicParams()``.
    orders : sequence of int, optional
        Harmonic orders to prepare. Default is ``(2, 3)``.
    zb_model : bool, optional
        Apply the direct-beam-core model. Default is True.

    Returns
    -------
    HarmonicPrep
        Anisotropy per order and smoothed profile.
    """
    p = params or HarmonicParams()
    phi = phi_bins(P.shape[-1])
    S = P.sum(-1).astype(np.float64)
    anis = {}
    for m in orders:
        e = np.exp(1j * m * phi)
        # one scan row at a time: P @ e would cast the whole cube (or memory
        # map) to complex128 first, 4x its float32 size
        C = np.empty(P.shape[:-1], np.complex128)
        for i in range(P.shape[0]):
            C[i] = P[i] @ e
        anis[int(m)] = anisotropy(S, C, zb_model, p)
    return HarmonicPrep(anis=anis, profile=_smooth2(S, p.sigma))


def noise_factor(
    prep: HarmonicPrep, r0: int, r1: int, sumw2: NDArray | float, orders: Sequence[int]
) -> float:
    """Return the noise factor alpha of a band from odd harmonic orders.

    Parameters
    ----------
    prep : HarmonicPrep
        Must contain every order in ``orders``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    sumw2 : numpy.ndarray or float
        Variance factor of the smoothing (:func:`var_factor`).
    orders : sequence of int
        Odd orders averaged, e.g. ``(3,)`` or ``(5, 7)``.

    Returns
    -------
    float
        Mean over ``orders`` of ``<|z_m|^2> / 2``; 1 for pure Poisson counts.
        Positions without counts in the band are left out.

    Raises
    ------
    ValueError
        If ``orders`` is empty or holds an even order.
    """
    orders = tuple(int(m) for m in orders)
    if not orders or any(m % 2 == 0 for m in orders):
        raise ValueError(f"noise orders must be odd and non-empty, got {orders!r}")
    al = [
        float(np.nanmean(band_z(prep.anis[m], prep.profile, r0, r1, sumw2)[0] ** 2) / 2)
        for m in orders
    ]
    return float(np.mean(al))


def harmonics(
    P: NDArray,
    r0: int,
    r1: int,
    params: HarmonicParams | None = None,
    *,
    prep: HarmonicPrep | None = None,
    exact_var: bool = True,
    noise_orders: Sequence[int] = (3,),
) -> tuple[NDArray, NDArray, float]:
    """Return the radial-harmonics z of a band, its angle and alpha.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    params : HarmonicParams, optional
        Defaults to ``HarmonicParams()``.
    prep : HarmonicPrep, optional
        From :func:`harmonic_prep` with order 2 and ``noise_orders``; computed
        if omitted.
    exact_var : bool, optional
        Smoothing variance with the edge positions (:func:`var_factor`).
        False reproduces the published analysis. Default is True.
    noise_orders : sequence of int, optional
        Odd orders that set alpha (see the module docstring). Default is
        ``(3,)``, as published.

    Returns
    -------
    z : numpy.ndarray
        ``z / sqrt(alpha)``, shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Pair orientation in radians, in ``[-pi/2, pi/2)``.
    alpha : float
        Noise factor of the band.
    """
    p = params or HarmonicParams()
    if prep is None:
        prep = harmonic_prep(P, p, orders=(2, *noise_orders))
    sw = var_factor(P.shape[:2], p.sigma, exact_var)
    z, ang = band_z(prep.anis[2], prep.profile, r0, r1, sw)
    alpha = noise_factor(prep, r0, r1, sw, noise_orders)
    return z / np.sqrt(alpha), ang, alpha

"""Generalised likelihood ratio test (GLRT) for one or two Friedel pairs.

Weighted least squares (variance ``alpha x lambda``) of the smoothed band
against a free isotropic profile, a direct-beam nuisance (8 PCA modes of the
direct-beam core plus the core counts) and one Friedel-pair template (radial
Gaussian x two Gaussian arcs, amplitude >= 0) on the angle grid; the score is
``sqrt(2 log LR)``, maximised over ``na / 2`` orientations by FFT
correlation.

The in-band null check with an antisymmetric template is in :mod:`.null`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ._noise import _smooth2, var_factor
from .angles import angle_of_bin
from .polar import phi_bins

__all__ = [
    "ALPHA_DEFAULT",
    "ARC_DEG",
    "MW",
    "SQ",
    "glrt",
    "glrt2",
    "glrt_multi",
    "zb_features",
]

#: Arc sigma (deg) of the pair template and of injected pairs.
ARC_DEG = 12.0
#: Radial sigma of the pair template, in the unit of ``q_per_px`` (1/nm).
SQ = 0.07
#: Arc widths (deg) of the free-width GLRT.
MW = (8.0, 12.0, 20.0, 30.0)
#: Noise factor used when no harmonic alpha is available.
ALPHA_DEFAULT = 1.85


def zb_features(
    P: NDArray, core: tuple[int, int] = (2, 8), n_modes: int = 8, n_sectors: int = 12
) -> NDArray[np.float64]:
    """Return the direct-beam nuisance regressors of every pattern.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    core : tuple of int, optional
        Core radii ``[a, b)`` in px. Default is ``(2, 8)``.
    n_modes : int, optional
        Number of PCA modes of the core. Default is 8.
    n_sectors : int, optional
        Angular sectors per core radius; must divide ``na``. Default is 12.

    Returns
    -------
    numpy.ndarray
        ``[1, core counts / mean, n_modes PCA scores]``, shape
        ``(Sy * Sx, 2 + n_modes)``. Reuse across bands of one scan.

    Raises
    ------
    ValueError
        If ``n_sectors`` does not divide the number of angle bins, ``n_modes``
        is not in ``[0, n_sectors * (b - a)]``, or the core holds no counts.
    """
    if P.shape[-1] % n_sectors:
        raise ValueError(f"n_sectors={n_sectors} must divide na={P.shape[-1]}")
    nc = core[1] - core[0]
    if not 0 <= n_modes <= nc * n_sectors:
        raise ValueError(f"n_modes must be in [0, {nc * n_sectors}], got {n_modes!r}")
    c = P[:, :, core[0] : core[1]].reshape(*P.shape[:2], nc, n_sectors, -1).sum(-1)
    c = c.reshape(-1, nc * n_sectors).astype(np.float64)
    corec = c.sum(1)
    if not corec.mean() > 0:
        raise ValueError(f"direct-beam core radii {core} hold no counts")
    mu = c.mean(0)
    Zs = (c - mu) / np.sqrt(np.maximum(mu, 1e-6))
    _, U = np.linalg.eigh(Zs.T @ Zs / len(Zs))
    T = Zs @ U[:, U.shape[1] - n_modes :]
    sd = T.std(0)
    T /= np.where(sd > 0, sd, 1.0)  # a constant mode is all zero
    return np.column_stack([np.ones(len(c)), corec / corec.mean(), T])


def _arc(na: int, arc_deg: float) -> NDArray[np.float64]:
    """Return the zero-mean pair template, centred at bin 0 (phi = -180 deg)."""
    if not arc_deg > 0:
        raise ValueError(f"arc_deg must be > 0, got {arc_deg!r}")
    phi = phi_bins(na)
    s = np.radians(arc_deg)
    a = np.exp(-0.5 * (np.angle(np.exp(1j * (phi + np.pi))) / s) ** 2)
    a = a + np.exp(-0.5 * (np.angle(np.exp(1j * phi)) / s) ** 2)
    return a - a.mean()


def _corr(x: NDArray, a0: NDArray) -> NDArray:
    """Correlate the last axis of x with template a0 at the first na/2 shifts."""
    na = x.shape[-1]
    Fx = np.fft.rfft(x, axis=-1) * np.conj(np.fft.rfft(a0))
    return np.fft.irfft(Fx, n=na, axis=-1)[..., : na // 2]


def _residual(
    P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the nuisance residual e, the weights w and the radial profile g.

    Polar bins without counts in the whole scan (masked pixels, beyond the
    detector edge) carry no data and get weight 0.
    """
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha!r}")
    sy, sx = P.shape[:2]
    Y = _smooth2(P[:, :, r0:r1].astype(np.float64), sigma)
    iso = Y.mean(-1, keepdims=True)
    an = (Y - iso).reshape(sy * sx, -1)
    beta = np.linalg.lstsq(X, an, rcond=None)[0]
    zbm = (X @ beta).reshape(Y.shape)
    lam = np.maximum(iso + zbm, 1e-3)
    e = Y - iso - zbm
    vf = np.asarray(var_factor((sy, sx), sigma, exact_var))[..., None, None]
    w = 1.0 / (alpha * vf * lam)
    empty = ~(P[:, :, r0:r1] != 0).any((0, 1))
    if empty.any():
        w = np.where(empty, 0.0, w)
    r = np.arange(r0, r1)
    g = np.exp(-0.5 * ((r - 0.5 * (r0 + r1 - 1)) / (sq / q_per_px)) ** 2)
    return e, w, g[None, None, :, None]


def _scan(we: NDArray, wg2: NDArray, a0: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return projections u, norms G and the likelihood ratio L per orientation."""
    u = _corr(we, a0).sum(2)
    G = _corr(wg2, a0**2).sum(2)
    L = np.where(u > 0, u**2 / np.maximum(G, 1e-12), 0.0)
    return u, G, L


def _setup(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var, core=(2, 8)):
    X = zb_features(P, core) if X is None else X
    e, w, g = _residual(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var)
    return e, w, g, w * e * g, w * g**2


def glrt(
    P: NDArray,
    r0: int,
    r1: int,
    q_per_px: float,
    *,
    alpha: float = ALPHA_DEFAULT,
    arc_deg: float = ARC_DEG,
    sq: float = SQ,
    X: NDArray | None = None,
    sigma: float = 1.0,
    exact_var: bool = True,
) -> tuple[NDArray, NDArray]:
    """Return the one-pair GLRT score and angle of a band.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    q_per_px : float
        Calibration, scattering vector per px (unit of ``sq``).
    alpha : float, optional
        Noise factor, usually the harmonic alpha of the same band.
    arc_deg : float, optional
        Arc sigma of the template in degrees. Default is 12.
    sq : float, optional
        Radial sigma of the template. Default is 0.07 (1/nm).
    X : numpy.ndarray, optional
        :func:`zb_features` of ``P``; computed if omitted.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions; False reproduces the
        published analysis. Default is True.

    Returns
    -------
    score : numpy.ndarray
        ``sqrt(2 log LR)``, shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Pair orientation in radians, in ``[-pi/2, pi/2)``.
    """
    *_, we, wg2 = _setup(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var)
    _, _, L = _scan(we, wg2, _arc(P.shape[-1], arc_deg))
    nf = L.shape[-1]
    return np.sqrt(L.max(-1)), angle_of_bin(L.argmax(-1), nf, nf)


def glrt_multi(
    P: NDArray,
    r0: int,
    r1: int,
    q_per_px: float,
    *,
    alpha: float = ALPHA_DEFAULT,
    widths: Sequence[float] = MW,
    sq: float = SQ,
    X: NDArray | None = None,
    sigma: float = 1.0,
    exact_var: bool = True,
) -> tuple[NDArray, NDArray]:
    """Return the GLRT for several arc widths that share one nuisance fit.

    ``sqrt`` of the maximum over widths is the free-width GLRT;
    ``widths=(ARC_DEG,)`` reproduces :func:`glrt`. The width of the maximum is
    a coarse estimate of the arc width; read it only well above the
    threshold, since on noise the narrowest width wins most often.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    q_per_px : float
        Calibration, scattering vector per px (unit of ``sq``).
    alpha : float, optional
        Noise factor, as for :func:`glrt`.
    widths : sequence of float, optional
        Arc widths in degrees, each in ``(0, 60]``. Default is ``MW``.
    sq : float, optional
        Radial sigma. Default is 0.07 (1/nm).
    X : numpy.ndarray, optional
        :func:`zb_features` of ``P``; computed if omitted.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions. Default is True.

    Returns
    -------
    L : numpy.ndarray
        ``2 log LR`` maximised over the orientation, shape
        ``(Sy, Sx, n_widths)``.
    J : numpy.ndarray
        Best folded-bin index per width, same shape.

    Raises
    ------
    ValueError
        If ``widths`` is empty or a width lies outside ``(0, 60]`` deg (the
        template is two unwrapped Gaussians).
    """
    widths = tuple(float(wd) for wd in widths)
    if not widths or any(not 0 < wd <= 60 for wd in widths):
        raise ValueError(
            f"widths must be a non-empty sequence of arc widths in (0, 60] deg, "
            f"got {widths!r}"
        )
    *_, we, wg2 = _setup(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var)
    Ls, Js = [], []
    for wd in widths:
        _, _, L = _scan(we, wg2, _arc(P.shape[-1], wd))
        Ls.append(L.max(-1))
        Js.append(L.argmax(-1))
    return np.stack(Ls, -1), np.stack(Js, -1)


def glrt2(
    P: NDArray,
    r0: int,
    r1: int,
    q_per_px: float,
    *,
    alpha: float = ALPHA_DEFAULT,
    dmin_deg: float = 30.0,
    arc_deg: float = ARC_DEG,
    sq: float = SQ,
    X: NDArray | None = None,
    sigma: float = 1.0,
    exact_var: bool = True,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Return the best pair and the best second pair after subtracting it.

    A second pair counts when its score exceeds the same control-band
    threshold as the first; the rate of second pairs in the control band is
    the chance level.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    q_per_px : float
        Calibration, scattering vector per px (unit of ``sq``).
    alpha : float, optional
        Noise factor, as for :func:`glrt`.
    dmin_deg : float, optional
        Least separation of the second pair from the first, degrees.
        Default is 30.
    arc_deg : float, optional
        Arc sigma in degrees. Default is 12.
    sq : float, optional
        Radial sigma. Default is 0.07 (1/nm).
    X : numpy.ndarray, optional
        :func:`zb_features` of ``P``; computed if omitted.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions. Default is True.

    Returns
    -------
    s1, a1 : numpy.ndarray
        Score and angle of the first pair, shape ``(Sy, Sx)``.
    s2, a2 : numpy.ndarray
        Score and angle of the second pair.
    """
    e, w, g, we, wg2 = _setup(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var)
    a0 = _arc(P.shape[-1], arc_deg)
    u, G, L = _scan(we, wg2, a0)
    nf = u.shape[-1]
    j1 = L.argmax(-1)
    s1 = np.sqrt(L.max(-1))
    u1 = np.take_along_axis(u, j1[..., None], -1)[..., 0]
    A1 = np.maximum(u1 / np.take_along_axis(G, j1[..., None], -1)[..., 0], 0)
    T = np.stack([np.roll(a0, j) for j in range(nf)])  # template of shift j
    e2 = e - A1[..., None, None] * g * T[j1][:, :, None, :]
    _, _, L2 = _scan(w * e2 * g, wg2, a0)
    jj = np.arange(nf)
    sep = np.abs(np.remainder((jj - j1[..., None]) * (180.0 / nf) + 90, 180) - 90)
    L2 = np.where(sep >= dmin_deg, L2, 0.0)
    return (
        s1,
        angle_of_bin(j1, nf, nf),
        np.sqrt(L2.max(-1)),
        angle_of_bin(L2.argmax(-1), nf, nf),
    )

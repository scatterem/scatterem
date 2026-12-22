"""In-band null check: a GLRT with an antisymmetric Friedel template.

The template is ``arc(phi) - arc(phi + 180 deg)`` without its harmonics below
``min_order``. It has only odd harmonics, so centrosymmetric diffraction, which
has only even ones, does not project onto it. Searched with the same residual,
weights, radial profile and ``na / 2`` one-sided orientations as
:func:`~scatterem.reconstruction.crystallography.friedel_pairs.glrt`,
its null distribution on Poisson noise is close to, but not the same as,
that of the pair GLRT: the template has only odd harmonics, so its
correlation length over the orientations, and with it the number of
effective looks of the maximum, differ. Its exceedances of the pair
threshold estimate the false-alarm rate *inside* a band that holds real
reflections. Ratio of the estimate to the true pair rate, measured on
Poisson noise (6 cubes of 60 x 60 positions, 12-deg arcs; mean +- s.e.):

==========  ===============  ===============
threshold   ``min_order=3``  ``min_order=5``
==========  ===============  ===============
5 %         1.00 +- 0.05     1.21 +- 0.05
1 %         0.83 +- 0.04     0.95 +- 0.09
==========  ===============  ===============

With ``control=(c0, c1)``, :func:`antisymmetric_false_alarm` removes this
factor: it scales the estimate by the ratio of the pair and antisymmetric
exceedances in a reflection-free control band, where the true pair rate is
known.

What it does not separate:

* odd-order artefacts. The pair template has no odd harmonics, so a
  three-fold artefact (the direct-beam spike star of a filtered scan) leaves
  the pair score alone but raises this one; with ``min_order=3`` (as in the
  paper) the estimate is then an upper bound. ``min_order=5`` drops the
  three-fold harmonic (about half of the template power for a 12-deg arc);
  use it with the five/seven-fold noise reference, calibrated on the
  control band (``control=``), since its uncalibrated estimate is the
  one with the larger bias (table above).
* direction. One sign of the template covers half of the directions of a
  single arc; a 180-deg rotation of the data swaps the signs.
  :func:`antisymmetric_false_alarm` averages the exceedances of both signs,
  which is invariant.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .angles import angle_of_bin
from .glrt import ALPHA_DEFAULT, ARC_DEG, SQ, _setup, glrt
from .polar import phi_bins

__all__ = ["antisymmetric_false_alarm", "glrt_antisymmetric"]


def _anti(na: int, arc_deg: float, min_order: int) -> NDArray[np.float64]:
    """Return the antisymmetric template without harmonics below min_order."""
    if not 2 <= min_order < na // 2:
        raise ValueError(f"min_order must be in [2, {na // 2}), got {min_order!r}")
    if not arc_deg > 0:
        raise ValueError(f"arc_deg must be > 0, got {arc_deg!r}")
    phi = phi_bins(na)
    s = np.radians(arc_deg)
    a1 = np.exp(-0.5 * (np.angle(np.exp(1j * (phi + np.pi))) / s) ** 2)
    a2 = np.exp(-0.5 * (np.angle(np.exp(1j * phi)) / s) ** 2)
    F = np.fft.rfft(a1 - a2)
    F[:min_order] = 0
    return np.fft.irfft(F, n=na)


def _projections(P, r0, r1, q_per_px, alpha, arc_deg, sq, X, sigma, exact_var, mo):
    """Return the projections u and norms G of the antisymmetric template."""
    *_, we, wg2 = _setup(P, r0, r1, q_per_px, alpha, sq, X, sigma, exact_var)
    a0 = _anti(P.shape[-1], arc_deg, mo)
    na = P.shape[-1]
    Fa, Fa2 = np.conj(np.fft.rfft(a0)), np.conj(np.fft.rfft(a0**2))
    u = np.fft.irfft(np.fft.rfft(we, axis=-1) * Fa, n=na, axis=-1)[..., : na // 2]
    G = np.fft.irfft(np.fft.rfft(wg2, axis=-1) * Fa2, n=na, axis=-1)[..., : na // 2]
    return u.sum(2), G.sum(2)


def glrt_antisymmetric(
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
    min_order: int = 3,
    sign: int = 1,
) -> tuple[NDArray, NDArray]:
    """Return the GLRT score of one sign of the antisymmetric template.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    q_per_px : float
        Calibration, scattering vector per px (unit of ``sq``).
    alpha : float, optional
        Noise factor, as for
        :func:`~scatterem.reconstruction.crystallography.friedel_pairs.glrt`.
    arc_deg : float, optional
        Arc sigma in degrees. Default is 12.
    sq : float, optional
        Radial sigma. Default is 0.07 (1/nm).
    X : numpy.ndarray, optional
        :func:`~scatterem.reconstruction.crystallography.friedel_pairs.zb_features`
        of ``P``; computed if omitted.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions. Default is True.
    min_order : int, optional
        Lowest harmonic kept in the template: 3 (default) as in the paper,
        5 to leave out three-fold artefacts (see the module docstring).
    sign : {1, -1}, optional
        Sign of the template; 1 (default) as in the paper.

    Returns
    -------
    score : numpy.ndarray
        Shape ``(Sy, Sx)``.
    angle : numpy.ndarray
        Orientation of the best template, radians in ``[-pi/2, pi/2)``.

    Raises
    ------
    ValueError
        If ``sign`` is not 1 or -1, or ``min_order`` is out of range.
    """
    if sign not in (1, -1):
        raise ValueError(f"sign must be 1 or -1, got {sign!r}")
    u, G = _projections(
        P, r0, r1, q_per_px, alpha, arc_deg, sq, X, sigma, exact_var, min_order
    )
    L = np.where(sign * u > 0, u**2 / np.maximum(G, 1e-12), 0.0)
    nf = L.shape[-1]
    return np.sqrt(L.max(-1)), angle_of_bin(L.argmax(-1), nf, nf)


def antisymmetric_false_alarm(
    P: NDArray,
    r0: int,
    r1: int,
    q_per_px: float,
    t: float,
    *,
    alpha: float = ALPHA_DEFAULT,
    arc_deg: float = ARC_DEG,
    sq: float = SQ,
    X: NDArray | None = None,
    sigma: float = 1.0,
    exact_var: bool = True,
    min_order: int = 3,
    valid: NDArray | None = None,
    control: tuple[int, int] | None = None,
) -> float:
    """Return the in-band false-alarm estimate of the pair threshold ``t``.

    The fraction of positions whose antisymmetric score exceeds ``t``,
    averaged over both signs of the template, so a 180-deg rotation of the
    data does not change it.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    r0, r1 : int
        Band ``[r0, r1)`` in px.
    q_per_px : float
        Calibration, scattering vector per px (unit of ``sq``).
    t : float
        Threshold of the pair GLRT with the same ``alpha``, e.g. from the
        control band (:func:`~._noise.threshold`).
    alpha : float, optional
        Noise factor, the same as for the pair GLRT.
    arc_deg : float, optional
        Arc sigma in degrees. Default is 12.
    sq : float, optional
        Radial sigma. Default is 0.07 (1/nm).
    X : numpy.ndarray, optional
        :func:`~scatterem.reconstruction.crystallography.friedel_pairs.zb_features`
        of ``P``; computed if omitted.
    sigma : float, optional
        Real-space smoothing in probe pitches. Default is 1.0.
    exact_var : bool, optional
        Smoothing variance with the edge positions. Default is True.
    min_order : int, optional
        Lowest harmonic of the template, see :func:`glrt_antisymmetric`.
    valid : numpy.ndarray of bool, optional
        Positions counted; all if omitted.
    control : tuple of int, optional
        Reflection-free band ``(c0, c1)`` in px. If given, the estimate is
        multiplied by (pair exceedances of ``t``) / (antisymmetric
        exceedances of ``t``) in that band, which calibrates the ratio of
        the two null distributions (module docstring). Default: none, as in
        the paper.

    Returns
    -------
    float
        Estimated false-alarm rate of ``t`` in the band.

    Raises
    ------
    ValueError
        If ``control`` is given and no antisymmetric score exceeds ``t`` in
        it, so the ratio is undefined.
    """
    kw = {
        "alpha": alpha, "arc_deg": arc_deg, "sq": sq, "X": X, "sigma": sigma,
        "exact_var": exact_var,
    }  # fmt: skip
    ok = np.ones(P.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    est = _anti_rate(P, r0, r1, q_per_px, t, ok, min_order, kw)
    if control is None:
        return est
    c0, c1 = control
    ac = _anti_rate(P, c0, c1, q_per_px, t, ok, min_order, kw)
    if ac == 0:
        raise ValueError(f"no antisymmetric exceedance of t={t!r} in the control band")
    pc = float((glrt(P, c0, c1, q_per_px, **kw)[0][ok] > t).mean())
    return est * pc / ac


def _anti_rate(P, r0, r1, q_per_px, t, ok, min_order, kw) -> float:
    """Return the both-sign mean exceedance of t by the antisymmetric score."""
    u, G = _projections(
        P, r0, r1, q_per_px, kw["alpha"], kw["arc_deg"], kw["sq"], kw["X"],
        kw["sigma"], kw["exact_var"], min_order,
    )  # fmt: skip
    L = u**2 / np.maximum(G, 1e-12)
    rates = []
    for sgn in (1, -1):
        s = np.sqrt(np.where(sgn * u > 0, L, 0.0).max(-1))
        rates.append(float((s[ok] > t).mean()))
    return float(np.mean(rates))

"""Every method on one polar cube, with one false-alarm rule for all.

Thresholds: the ``1 - fa`` quantile of the same score in a reflection-free
control band of the same dataset (:func:`threshold`). A fixed z cut (3.5) is
calibrated only for the harmonics; the other scores have no common null
distribution, so compare methods only at equal control-band false alarms.
Check a second control band (e.g. nearer the direct beam): a false-alarm
rate there far above ``fa`` means the score's noise depends on radius or
count level and the control band does not calibrate it. Inside a band with
real reflections, :func:`glrt_antisymmetric` estimates the false-alarm rate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._noise import threshold
from .angles import angle_error, angle_of_bin, band_px
from .glrt import ALPHA_DEFAULT, MW, glrt, glrt_multi, zb_features
from .harmonics import HarmonicParams, HarmonicPrep, harmonic_prep, harmonics
from .reference import polar_peaks, vdf, vdf_noise

__all__ = ["ALL_METHODS", "MATCHED", "METHODS", "agreement", "run_methods"]

#: The four methods as published.
METHODS = ("vdf", "peaks", "harm", "glrt")
#: Matched references: noise-normalised vDF, pooled peaks, free-width GLRT.
MATCHED = ("vdf_n", "peaks_s1", "glrt_mw")
#: All methods: the published four and the matched references.
ALL_METHODS = METHODS + MATCHED
_NEED_ALPHA = ("glrt", "glrt_mw", "vdf_n")


@dataclass
class _Context:
    P: NDArray
    q_per_px: float
    params: HarmonicParams
    exact_var: bool
    widths: tuple[float, ...]
    X: NDArray | None
    prep: HarmonicPrep | None
    noise_orders: tuple[int, ...]


def _score(m: str, ctx: _Context, r0: int, r1: int, al: float):
    P, p, ev = ctx.P, ctx.params, ctx.exact_var
    if m == "vdf":
        return vdf(P, r0, r1, sigma=p.sigma)
    if m == "peaks":
        return polar_peaks(P, r0, r1, core=p.core)
    if m == "harm":
        z, a, _ = harmonics(
            P, r0, r1, p, prep=ctx.prep, exact_var=ev, noise_orders=ctx.noise_orders
        )
        return z, a
    if m == "glrt":
        return glrt(
            P, r0, r1, ctx.q_per_px, alpha=al, X=ctx.X, sigma=p.sigma, exact_var=ev
        )
    if m == "vdf_n":
        return vdf_noise(P, r0, r1, alpha=al, sigma=p.sigma, exact_var=ev)
    if m == "peaks_s1":
        return polar_peaks(P, r0, r1, core=p.core, sigma=p.sigma, exact_var=ev)
    if m == "glrt_mw":
        L, J = glrt_multi(
            P, r0, r1, ctx.q_per_px, alpha=al, widths=ctx.widths, X=ctx.X,
            sigma=p.sigma, exact_var=ev,
        )  # fmt: skip
        iw = L.argmax(-1)
        nf = P.shape[-1] // 2
        j = np.take_along_axis(J, iw[..., None], -1)[..., 0]
        return np.sqrt(L.max(-1)), angle_of_bin(j, nf, nf)
    raise ValueError(f"unknown method {m!r}; known: {', '.join(ALL_METHODS)}")


def _check_bands(px: dict, nr: int, methods: tuple[str, ...]) -> None:
    """Raise if a band is empty or reaches beyond the polar cube."""
    pad = 2 if any(m in methods for m in ("peaks", "peaks_s1")) else 0
    for bn, (r0, r1) in px.items():
        if not 0 <= r0 < r1 or r1 + pad > nr:
            raise ValueError(
                f"band {bn!r} = px [{r0}, {r1}) must be non-empty and end at or "
                f"below nr - {pad} = {nr - pad} (the peak methods read 2 px "
                f"beyond the band); build the cube with a larger nr"
            )


def run_methods(
    P: NDArray,
    q_per_px: float,
    bands: Mapping[str, tuple[float, float]],
    *,
    control: str = "control",
    fa: float = 0.01,
    alpha: float | None = None,
    methods: Sequence[str] = METHODS,
    params: HarmonicParams | None = None,
    widths: Sequence[float] = MW,
    exact_var: bool = True,
    noise_orders: Sequence[int] = (3,),
    valid: NDArray | None = None,
) -> dict:
    """Return scores, angles, thresholds and detection fractions of every method.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    q_per_px : float
        Calibration, scattering vector per px (unit of the band limits).
    bands : mapping of str to tuple of float
        Bands ``name -> (lo, hi)`` to score; must contain ``control``.
    control : str, optional
        Name of the reflection-free control band that sets every threshold.
        Default is ``"control"``.
    fa : float, optional
        False-alarm rate. Default is 0.01.
    alpha : float, optional
        Noise factor of GLRT, free-width GLRT and noise-normalised vDF for
        every band. If omitted, the harmonic alpha of the same band is used.
    methods : sequence of str, optional
        Any of ``ALL_METHODS``. Default is ``METHODS``.
    params : HarmonicParams, optional
        Smoothing, core radii and ridge. Defaults to ``HarmonicParams()``.
    widths : sequence of float, optional
        Arc widths in degrees of ``"glrt_mw"``. Default is ``MW``.
    exact_var : bool, optional
        Smoothing variance with the edge positions (and, for ``"peaks_s1"``,
        the neighbours' counts); False reproduces the published numbers.
        Default is True.
    noise_orders : sequence of int, optional
        Odd harmonic orders that set alpha. Default is ``(3,)``, as
        published; ``(5, 7)`` is the liberal reference (see
        :mod:`.harmonics`).
    valid : numpy.ndarray of bool, optional
        Scan positions, shape ``(Sy, Sx)``, that enter the thresholds and the
        detection fractions (e.g. without filled-in dropped frames). All if
        omitted.

    Returns
    -------
    dict
        ``{"maps": {(method, band): (score, angle)}, "thr": {method: t},
        "frac": {method: {band: f}}, "alpha": {band: alpha},
        "valid": mask}``; ``mask`` (shape ``(Sy, Sx)``) marks the positions
        that entered ``thr`` and ``frac``.

    Raises
    ------
    ValueError
        If ``control`` is not in ``bands``, a band is empty or reaches
        beyond the cube, ``valid`` selects no position, or a method is
        unknown.
    """
    if control not in bands:
        raise ValueError(f"control band {control!r} not in bands {list(bands)}")
    methods, p = tuple(methods), params or HarmonicParams()
    px = {bn: band_px(q_per_px, *lim) for bn, lim in bands.items()}
    _check_bands(px, P.shape[2], methods)
    ok = np.ones(P.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    if not ok.any():
        raise ValueError("valid selects no scan position")
    need_alpha = alpha is None and any(m in methods for m in _NEED_ALPHA)
    orders = (2, *tuple(noise_orders))
    prep = (
        harmonic_prep(P, p, orders=orders) if "harm" in methods or need_alpha else None
    )
    use_x = any(m in methods for m in ("glrt", "glrt_mw"))
    ctx = _Context(
        P, q_per_px, p, exact_var, tuple(widths),
        zb_features(P, p.core) if use_x else None, prep, tuple(noise_orders),
    )  # fmt: skip
    out: dict = {"maps": {}, "thr": {}, "frac": {}, "alpha": {}, "valid": ok}
    if prep is not None:
        for bn, (r0, r1) in px.items():
            out["alpha"][bn] = harmonics(
                P, r0, r1, p, prep=prep, exact_var=exact_var,
                noise_orders=ctx.noise_orders,
            )[2]  # fmt: skip
    for m in methods:
        for bn, (r0, r1) in px.items():
            al = alpha if alpha is not None else out["alpha"].get(bn, ALPHA_DEFAULT)
            out["maps"][(m, bn)] = _score(m, ctx, r0, r1, al)
        out["thr"][m] = t = threshold(out["maps"][(m, control)][0][ok], fa)
        out["frac"][m] = {
            bn: float((out["maps"][(m, bn)][0][ok] > t).mean()) for bn in px
        }
    return out


def agreement(out: dict, band: str, tol_deg: float = 15.0) -> dict:
    """Return the pairwise agreement of the methods in one band.

    Parameters
    ----------
    out : dict
        Result of :func:`run_methods`.
    band : str
        Band name.
    tol_deg : float, optional
        Angle tolerance in degrees. Default is 15.

    Returns
    -------
    dict
        ``{"band:m1-m2": [fraction detected by both, fraction of those within
        tol_deg or None]}``, counted over the valid positions of
        :func:`run_methods`, the same population as its ``frac``.
    """
    ms = list(out["thr"])
    s0 = out["maps"][(ms[0], band)][0]
    ok = np.asarray(out.get("valid", np.ones(s0.shape, bool)), bool)
    res = {}
    for i, m1 in enumerate(ms):
        for m2 in ms[i + 1 :]:
            (s1, a1), (s2, a2) = out["maps"][(m1, band)], out["maps"][(m2, band)]
            both = (s1 > out["thr"][m1]) & (s2 > out["thr"][m2]) & ok
            near = angle_error(a1, a2)[both] <= np.radians(tol_deg)
            res[f"{band}:{m1}-{m2}"] = [
                float(both[ok].mean()),
                float(near.mean()) if both.any() else None,
            ]
    return res

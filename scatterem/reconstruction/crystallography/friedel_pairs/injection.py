"""Injection benchmark: recovery of synthetic Friedel pairs added to real data.

Identical pairs (peak ``A`` counts per detector pixel, radial sigma ``sq``,
arc sigma ``arc_deg``) at ``q0`` and random angles are added as Poisson
counts in 3 x 3 blocks of scan positions on a 7-pitch grid. Recovery is the
fraction of block centres detected (above the control-band threshold of the
injected cube) within ``tol_deg`` of the injected angle, minus the same rate
on the uninjected cube.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .angles import angle_error
from .glrt import ARC_DEG, MW, SQ
from .harmonics import HarmonicParams
from .methods import METHODS, run_methods
from .polar import phi_bins

__all__ = [
    "inject",
    "injection_benchmark",
    "injection_grid",
    "isotropic_level",
    "recovery",
]

logger = logging.getLogger(__name__)


def injection_grid(
    shape: tuple[int, ...], spacing: int = 7, margin: int = 3, seed: int = 1
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return block centres on a regular grid and random pair angles.

    Parameters
    ----------
    shape : tuple of int
        Scan shape; only the first two entries are used.
    spacing : int, optional
        Grid spacing in probe pitches. Default is 7.
    margin : int, optional
        Distance of the first centre from the scan edge. Default is 3.
    seed : int, optional
        Seed of the angles. Default is 1.

    Returns
    -------
    centers : numpy.ndarray
        Shape ``(n, 2)``, scan indices ``(iy, ix)``.
    theta : numpy.ndarray
        Angles in ``[-pi/2, pi/2)``, shape ``(n,)``.
    """
    H, W = shape[:2]
    cen = np.array(
        [
            (i, j)
            for i in range(margin, H - margin, spacing)
            for j in range(margin, W - margin, spacing)
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    theta = np.random.default_rng(seed).uniform(-np.pi / 2, np.pi / 2, len(cen))
    return cen, theta


def isotropic_level(P: NDArray, npix: NDArray, q_per_px: float, q0: float) -> float:
    """Return the mean isotropic counts per detector pixel at ``q0``.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    npix : numpy.ndarray
        Detector pixels per polar bin, shape ``(nr, na)``.
    q_per_px : float
        Calibration, scattering vector per px.
    q0 : float
        Scattering vector.

    Returns
    -------
    float
        The natural amplitude unit ``A0`` of the injected pairs.

    Raises
    ------
    ValueError
        If ``q0`` lies outside the cube.
    """
    r = int(round(q0 / q_per_px))
    if not 0 <= r < P.shape[2]:
        raise ValueError(f"q0 = {q0} is radius {r} px, outside nr = {P.shape[2]}")
    return float(P[:, :, r].sum(-1).mean() / npix[r].sum())


def inject(
    P: NDArray,
    npix: NDArray,
    q_per_px: float,
    q0: float,
    A: float,
    theta: NDArray,
    centers: NDArray,
    *,
    half: int = 1,
    rng: np.random.Generator | None = None,
    arc_deg: float = ARC_DEG,
    sq: float = SQ,
) -> NDArray:
    """Return a copy of ``P`` with Poisson counts of Friedel pairs added.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    npix : numpy.ndarray
        Detector pixels per polar bin, shape ``(nr, na)``.
    q_per_px : float
        Calibration, scattering vector per px.
    q0 : float
        Scattering vector of the pairs.
    A : float
        Peak counts per detector pixel.
    theta : numpy.ndarray
        Pair angle per block, radians.
    centers : numpy.ndarray
        Block centres ``(n, 2)``.
    half : int, optional
        Blocks are ``(2 half + 1)^2`` positions. Default is 1.
    rng : numpy.random.Generator, optional
        Defaults to ``default_rng(0)``.
    arc_deg : float, optional
        Arc sigma in degrees. Default is 12.
    sq : float, optional
        Radial sigma. Default is 0.07.

    Returns
    -------
    numpy.ndarray
        The injected cube; floating point (float32 for an integer cube).

    Raises
    ------
    ValueError
        If the pairs have no radial support inside the cube.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    Q = np.array(P, dtype=np.result_type(P.dtype, np.float32), copy=True)
    nr, na = P.shape[2:]
    phi = phi_bins(na)
    g = np.exp(-0.5 * ((np.arange(nr) - q0 / q_per_px) / (sq / q_per_px)) ** 2)
    rr = np.flatnonzero(g > 1e-3)
    if rr.size == 0:
        raise ValueError(f"pairs at q0 = {q0} have no radial support in the cube")
    s = np.radians(arc_deg)
    for (cy, cx), th in zip(centers, theta, strict=True):
        d1 = np.angle(np.exp(1j * (phi - th)))
        d2 = np.angle(np.exp(1j * (phi - th - np.pi)))
        a = np.exp(-0.5 * (d1 / s) ** 2) + np.exp(-0.5 * (d2 / s) ** 2)
        lam = A * g[rr, None] * a[None, :] * npix[rr]
        sy = slice(max(cy - half, 0), cy + half + 1)
        sx = slice(max(cx - half, 0), cx + half + 1)
        blk = Q[sy, sx][:, :, rr]
        Q[sy, sx, rr[0] : rr[-1] + 1] = blk + rng.poisson(
            np.broadcast_to(lam, blk.shape)
        )
    return Q


def recovery(
    out: dict, band: str, centers: NDArray, theta: NDArray, tol_deg: float = 15.0
) -> tuple[dict, dict]:
    """Return the recovery and the rms angle error of every method.

    Parameters
    ----------
    out : dict
        Result of :func:`run_methods`.
    band : str
        Band name.
    centers : numpy.ndarray
        Block centres ``(n, 2)``.
    theta : numpy.ndarray
        Injected angles, radians.
    tol_deg : float, optional
        Angle tolerance in degrees. Default is 15.

    Returns
    -------
    rec : dict
        Fraction of centres detected within ``tol_deg`` per method.
    rms : dict
        Root-mean-square angle error in degrees of the detected centres
        (None if none was detected).
    """
    ci = np.asarray(centers)
    rec, aerr = {}, {}
    for m, thr in out["thr"].items():
        s, a = out["maps"][(m, band)]
        s, a = s[ci[:, 0], ci[:, 1]], a[ci[:, 0], ci[:, 1]]
        ok = s > thr
        err = angle_error(a, theta)
        rec[m] = float((ok & (err <= np.radians(tol_deg))).mean())
        aerr[m] = (
            float(np.degrees(np.sqrt(np.mean(err[ok] ** 2)))) if ok.any() else None
        )
    return rec, aerr


def injection_benchmark(
    P: NDArray,
    npix: NDArray,
    q_per_px: float,
    bands: Mapping[str, tuple[float, float]],
    *,
    band: str,
    levels: Sequence[float] = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5),
    A0: float | None = None,
    control: str = "control",
    methods: Sequence[str] = METHODS,
    fa: float = 0.01,
    params: HarmonicParams | None = None,
    tol_deg: float = 15.0,
    grid: tuple[NDArray, NDArray] | None = None,
    alpha: float | None = None,
    widths: Sequence[float] = MW,
    exact_var: bool = True,
    noise_orders: Sequence[int] = (3,),
) -> dict:
    """Return the recovery of injected pairs against their amplitude.

    Seeds: grid seed 1, Poisson seed ``int(c * 1000)`` per level.

    Parameters
    ----------
    P : numpy.ndarray
        Polar cube, shape ``(Sy, Sx, nr, na)``.
    npix : numpy.ndarray
        Detector pixels per polar bin, shape ``(nr, na)``.
    q_per_px : float
        Calibration, scattering vector per px.
    bands : mapping of str to tuple of float
        Band limits; must contain ``band`` and ``control``.
    band : str
        Band the pairs are injected into, at its centre.
    levels : sequence of float, optional
        Amplitudes in units of ``A0``.
    A0 : float, optional
        Amplitude unit; :func:`isotropic_level` at the band centre if
        omitted. Pass the same value to compare datasets at equal elastic
        signal (e.g. filtered against unfiltered).
    control : str, optional
        Control band. Default is ``"control"``.
    methods : sequence of str, optional
        Methods to benchmark. Default is ``METHODS``.
    fa : float, optional
        False-alarm rate. Default is 0.01.
    params : HarmonicParams, optional
        Defaults to ``HarmonicParams()``.
    tol_deg : float, optional
        Angle tolerance in degrees. Default is 15.
    grid : tuple of numpy.ndarray, optional
        ``(centers, theta)``; :func:`injection_grid` if omitted.
    alpha, widths, exact_var, noise_orders : optional
        Passed to :func:`run_methods`; ``exact_var=False`` reproduces the
        published recovery curves, ``noise_orders=(5, 7)`` benchmarks the
        five/seven-fold noise reference.

    Returns
    -------
    dict
        ``{"A0_counts_per_px", "levels", "n_blocks", "baseline",
        str(c): {"recovery", "rms_angle_deg"}}``, recovery minus the baseline
        of the uninjected cube.
    """
    q0 = 0.5 * sum(bands[band])
    A0 = isotropic_level(P, npix, q_per_px, q0) if A0 is None else float(A0)
    cen, th = injection_grid(P.shape) if grid is None else grid
    sub = {band: bands[band], control: bands[control]}

    def scored(cube):
        return run_methods(
            cube, q_per_px, sub, control=control, fa=fa, methods=methods,
            params=params, alpha=alpha, widths=widths, exact_var=exact_var,
            noise_orders=noise_orders,
        )  # fmt: skip

    base, _ = recovery(scored(P), band, cen, th, tol_deg)
    res = {"A0_counts_per_px": A0, "levels": list(levels), "n_blocks": len(cen)}
    res["baseline"] = base
    for c in levels:
        rng = np.random.default_rng(int(c * 1000))
        Q = inject(P, npix, q_per_px, q0, c * A0, th, cen, rng=rng)
        rec, aerr = recovery(scored(Q), band, cen, th, tol_deg)
        del Q
        res[str(c)] = {
            "recovery": {m: rec[m] - base[m] for m in rec},
            "rms_angle_deg": aerr,
        }
        logger.info("injection %s x A0: %s", c, res[str(c)]["recovery"])
    return res

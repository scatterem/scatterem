"""Fundamental regions of crystal directions under a Laue group.

Two region definitions live here, side by side, and they are not the same
region for the same group:

- :func:`fundamental_directions` samples zone axes for ACOM. It keeps the
  orbit member with the largest lexicographic ``(z, x, y)`` key under the
  operators and their antipodes, for any operator stack in any setting.
- :func:`reduce_to_sector` maps directions into the IPF sector: the
  ``[001]-[011]-[111]`` triangle for ``m-3`` and ``m-3m``, and an azimuth
  sector of the upper hemisphere (standard setting ``c || z``, ``a || x``)
  for the other nine Laue groups. :func:`sector_corners` and
  :func:`sector_boundary` describe that sector.

Each keeps its own definition, so the zone sets and the IPF colours stay
bit-identical.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from scatterem.crystal.symmetry import laue_group
from scatterem.rotation.sampling import octahedral_sphere_grid

__all__ = [
    "fundamental_directions",
    "reduce_to_sector",
    "sector_boundary",
    "sector_corners",
    "sector_key",
]

# Azimuth range (degrees) of the fundamental sector, c || z and a || x. -3m is
# [30, 90], not [0, 60]: its mirrors (the 2-fold along a, times the inversion)
# sit at 30 + 60 k degrees, and a sector may not straddle one.
_SECTORS: dict[str, tuple[float, float]] = {
    "-1": (0.0, 360.0),
    "2/m": (0.0, 180.0),
    "mmm": (0.0, 90.0),
    "4/m": (0.0, 90.0),
    "4/mmm": (0.0, 45.0),
    "-3": (0.0, 120.0),
    "-3m": (30.0, 90.0),
    "6/m": (0.0, 60.0),
    "6/mmm": (0.0, 30.0),
}
_CUBIC = ("m-3", "m-3m")
_HEXAGONAL = ("-3", "-3m", "6/m", "6/mmm")
_ALIASES = {"1": "-1"}
_EPS = 1e-9


def _lex_key(v: Tensor) -> Tensor:
    """Integer key ordering unit vectors lexicographically by (z, x, y)."""
    q = ((v + 1.0) * 1e4).round().long()  # each component in [0, 2e4]
    base = 20001
    return (q[..., 2] * base + q[..., 0]) * base + q[..., 1]


def fundamental_directions(ops: Tensor, step_deg: float) -> Tensor:
    """Sample zone axes over the fundamental domain of a Laue group.

    The whole sphere is gridded at ``step_deg`` and each direction is kept
    only if it is the canonical member of its orbit under ``ops`` and their
    antipodes (Friedel's law identifies a zone axis with its negative). The
    kept set is a fundamental domain of the Laue group for any setting of the
    operators, with no hand-drawn wedge; the matcher's antipode branch covers
    the improper half.

    Parameters
    ----------
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(M, 3, 3)``, e.g. from
        :func:`~scatterem.crystal.symmetry.laue_group`.
    step_deg : float
        Angular spacing of the underlying sphere grid in degrees.

    Returns
    -------
    torch.Tensor
        Unit zone axes of shape ``(Z, 3)``, float64, ordered by descending
        ``z`` then azimuth (so ``[001]`` comes first whenever it is kept).
    """
    pts = octahedral_sphere_grid(step_deg)
    ops = ops.to(dtype=torch.float64, device=pts.device)
    orbit = torch.einsum("mij,zj->zmi", ops, pts)
    orbit = torch.cat([orbit, -orbit], dim=1)  # (Z, 2M, 3)
    keep = _lex_key(pts) >= _lex_key(orbit).amax(dim=1)
    zones = pts[keep]
    phi = torch.atan2(zones[:, 1], zones[:, 0])
    order = torch.argsort(phi, stable=True)
    zones, phi = zones[order], phi[order]
    order = torch.argsort(-zones[:, 2].round(decimals=6), stable=True)
    return _drop_symmetry_duplicates(zones[order], ops, 0.5 * step_deg)


def _drop_symmetry_duplicates(zones: Tensor, ops: Tensor, tol_deg: float) -> Tensor:
    """Keep the first of every group of near-equivalent zones.

    The sphere grid is not symmetry-adapted, so a rotation carries a grid
    point NEAR another grid point rather than onto it. Around the domain
    boundary both can come out as their orbit's canonical member under
    :func:`_lex_key`, leaving two zones that sample almost the same template.
    Measured before this pass, at a 2 deg grid: 20 of 717 zones for ``6/m``,
    12 of 1325 for ``-3``, 2 of 390 for ``m-3``, and none for any
    mirror-containing class.

    Identity-only groups are returned untouched: with no rotation to carry one
    grid point onto another, ``_lex_key`` on the antipode pair is already
    exact, and the pairwise pass would be the most expensive case for nothing.
    """
    if len(ops) < 2 or len(zones) < 2:
        return zones
    cos_tol = math.cos(math.radians(tol_deg))
    first = torch.arange(len(zones), device=zones.device)
    chunk = 256
    for start in range(0, len(zones), chunk):
        block = zones[start : start + chunk]
        # max over the orbit, accumulated one operator at a time so the
        # intermediate stays (chunk, Z) rather than (chunk, Z, len(ops))
        best = torch.full(
            (len(block), len(zones)), -1.0, dtype=zones.dtype, device=zones.device
        )
        for op in ops:
            best = torch.maximum(best, (block @ op.T @ zones.T).abs())
        equivalent = best > cos_tol
        equivalent[:, start : start + len(block)] |= torch.eye(
            len(block), dtype=torch.bool, device=zones.device
        )
        first[start : start + len(block)] = equivalent.float().argmax(dim=1)
    return zones[first == torch.arange(len(zones), device=zones.device)]


def sector_key(point_group: str) -> str:
    """Return the Laue-group key, resolving aliases and rejecting unknowns.

    Parameters
    ----------
    point_group : str
        Laue group symbol as for :func:`~scatterem.crystal.symmetry.laue_group`
        (``"1"`` is an alias of ``"-1"``).

    Returns
    -------
    str
        The canonical key that :func:`reduce_to_sector`,
        :func:`sector_corners` and :func:`sector_boundary` take.

    Raises
    ------
    ValueError
        If `point_group` is not one of the 11 Laue group symbols.
    """
    key = _ALIASES.get(point_group, point_group)
    if key not in _SECTORS and key not in _CUBIC:
        known = ", ".join([*_SECTORS, *_CUBIC])
        raise ValueError(f"unknown Laue group {point_group!r}; known: {known}")
    return key


def _az_deg(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Azimuth of ``v[..., :2]`` in degrees, in ``[0, 360)``."""
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0


def _in_sector(v: NDArray[np.float64], az0: float, az1: float) -> NDArray[np.bool_]:
    """Whether directions ``v`` lie in the upper-hemisphere sector ``[az0, az1]``."""
    rel = (_az_deg(v) - az0) % 360.0
    in_az = (rel <= (az1 - az0) + _EPS) | (rel >= 360.0 - _EPS)
    # on the pole the azimuth is undefined and the point belongs to every sector
    on_pole = np.hypot(v[..., 0], v[..., 1]) < _EPS
    return (v[..., 2] >= -_EPS) & (in_az | on_pole)


def reduce_to_sector(v: NDArray[np.float64], key: str) -> NDArray[np.float64]:
    """Map crystal directions ``v`` of shape ``(N, 3)`` into the IPF sector.

    Cubic keys use ``sort(|v|)`` (``z >= y >= x >= 0``). The other keys take
    the first member of the orbit under the operators of
    :func:`~scatterem.crystal.symmetry.laue_group` and their antipodes that
    lies in the azimuth sector, and fall back to `v` itself (the identity)
    when none does.

    Parameters
    ----------
    v : numpy.ndarray
        Unit crystal-frame directions, ``(N, 3)``.
    key : str
        Canonical Laue-group key from :func:`sector_key`.

    Returns
    -------
    numpy.ndarray
        The symmetry-equivalent direction inside the region, ``(N, 3)``.
    """
    if key in _CUBIC:
        return np.sort(np.abs(v), axis=-1)  # z >= y >= x >= 0
    ops = laue_group(key).numpy()
    orbit = np.einsum("mij,nj->nmi", ops, v)
    orbit = np.concatenate([orbit, -orbit], axis=1)  # (N, 2M, 3)
    az0, az1 = _SECTORS[key]
    ok = _in_sector(orbit, az0, az1)
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), 0)  # fall back to identity
    return orbit[np.arange(len(v)), first]


def sector_corners(key: str) -> NDArray[np.float64] | None:
    """Return the three unit corner vectors of the IPF sector, or ``None``.

    Parameters
    ----------
    key : str
        Canonical Laue-group key from :func:`sector_key`.

    Returns
    -------
    numpy.ndarray or None
        ``(3, 3)`` corners (rows ``[001]`` first), or ``None`` for a sector
        of 180 degrees or more (``-1``, ``2/m``), which has no corners.
    """
    if key in _CUBIC:
        c = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.float64)
        return c / np.linalg.norm(c, axis=1, keepdims=True)
    az0, az1 = _SECTORS[key]
    if az1 - az0 >= 180.0:
        return None
    a0, a1 = math.radians(az0), math.radians(az1)
    return np.array(
        [[0, 0, 1], [math.cos(a0), math.sin(a0), 0], [math.cos(a1), math.sin(a1), 0]]
    )


def sector_boundary(key: str, n: int = 90) -> list[NDArray[np.float64]]:
    """Return polylines tracing the edge of the IPF sector.

    Parameters
    ----------
    key : str
        Canonical Laue-group key from :func:`sector_key`.
    n : int, optional
        Points per arc (the equator arc has ``4 n``). Default 90.

    Returns
    -------
    list of numpy.ndarray
        Polylines of unit vectors, each of shape ``(n, 3)`` or ``(4 n, 3)``.
    """
    t = np.linspace(0.0, 1.0, n)
    if key in _CUBIC:
        c = sector_corners(key)
        assert c is not None
        arcs = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            om = math.acos(float(np.clip(c[a] @ c[b], -1, 1)))
            arcs.append(
                (np.sin((1 - t) * om)[:, None] * c[a] + np.sin(t * om)[:, None] * c[b])
                / math.sin(om)
            )
        return arcs
    az0, az1 = _SECTORS[key]
    polar = np.linspace(0.0, math.pi / 2, n)
    out = []
    for az in (az0, az1) if az1 - az0 < 360.0 else (az0,):
        a = math.radians(az)
        out.append(
            np.stack(
                [
                    np.sin(polar) * math.cos(a),
                    np.sin(polar) * math.sin(a),
                    np.cos(polar),
                ],
                axis=1,
            )
        )
    a = np.radians(np.linspace(az0, az1, 4 * n))
    out.append(np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1))
    return out

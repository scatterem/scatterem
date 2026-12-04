"""Inverse-pole-figure (IPF) colours of orientations, and the colour key as an array.

For a chosen sample direction ``d`` (default the beam, lab ``z``) the colour of
an orientation is a function of the crystal direction ``R^T d``, where ``R`` is
the crystal-to-lab rotation. That direction is first reduced into the IPF
sector of the Laue group (all proper operators and their antipodes, since
Friedel's law and the Laue inversion make ``d`` and ``-d`` the same
direction), then coloured by its position in that sector. Two orientations
related by a symmetry operator therefore get the same colour.

Regions (:mod:`scatterem.crystal.fundamental`): cubic ``m-3m`` uses the
standard ``[001]-[011]-[111]`` triangle; every other group uses the sector
``az0 <= azimuth <= az1`` of the upper hemisphere in the crystal frame of
:func:`~scatterem.crystal.symmetry.laue_group` (``c || z``, ``a || x``).
Groups whose sector is a spherical triangle (everything with a sector
narrower than 180 degrees) are coloured red/green/blue at its three corners;
the two groups whose sector is a half or whole hemisphere (``-1`` and
``2/m``) have no corner to anchor three colours, so they use hue for azimuth
and saturation for the polar angle.

``m-3`` is coloured with the ``m-3m`` key: its true region is twice as large,
and folding it into the ``m-3m`` triangle gives colours that are still
symmetry-invariant but cannot tell the two mirror halves apart.

This module computes colours only; the drawing of the key and of orientation
maps is ``plot_ipf_key`` and ``plot_orientation_map`` in
``scatterem.reconstruction.crystallography.acom.ipf``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from scatterem.crystal.fundamental import (
    _CUBIC,
    _EPS,
    _HEXAGONAL,
    _SECTORS,
    _az_deg,
    reduce_to_sector,
    sector_boundary,
    sector_corners,
    sector_key,
)
from scatterem.rotation import quaternion
from scatterem.rotation.sphere import stereographic

__all__ = ["corner_labels", "ipf_colors", "ipf_key"]


def _colour_region(
    v: NDArray[np.float64], key: str, gamma: float
) -> NDArray[np.float64]:
    """Colour directions already inside the region, ``(N, 3)`` -> ``(N, 3)`` RGB."""
    corners = sector_corners(key)
    if corners is not None:
        w = np.linalg.solve(corners.T, v.T).T  # cone coordinates of v
        w = np.clip(w, 0.0, None)
        return (w / np.maximum(w.max(axis=1, keepdims=True), _EPS)) ** gamma
    az0, az1 = _SECTORS[key]
    hue = ((_az_deg(v) - az0) % 360.0) / (az1 - az0)
    polar = np.arccos(np.clip(v[:, 2], -1.0, 1.0)) / (math.pi / 2)
    return _hsv_to_rgb(hue % 1.0, np.clip(polar, 0.0, 1.0))


def _hsv_to_rgb(h: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Vectorised HSV -> RGB at full value, ``(N,)`` hue and saturation -> ``(N, 3)``."""
    k = (np.array([5.0, 3.0, 1.0]) + 6.0 * h[:, None]) % 6.0
    return 1.0 - s[:, None] * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)


def _sample_crystal_directions(
    quats: Any, direction: tuple[float, float, float]
) -> NDArray[np.float64]:
    """Crystal-frame image ``R^T d`` of the lab direction, ``(N, 3)`` unit vectors."""
    q = torch.as_tensor(quats).detach().cpu().reshape(-1, 4).to(torch.float64)
    rot = quaternion.to_matrix(q).numpy()  # crystal -> lab
    d = np.asarray(direction, dtype=np.float64)
    if d.shape != (3,) or not np.linalg.norm(d) > 0:
        raise ValueError("direction must be a non-zero 3-vector")
    return np.einsum("nji,j->ni", rot, d / np.linalg.norm(d))


def ipf_colors(
    quats: Any,
    point_group: str,
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    *,
    gamma: float = 1.0,
) -> NDArray[np.float64]:
    """IPF colour of each orientation for one sample direction.

    Parameters
    ----------
    quats : array_like
        Crystal-to-lab quaternions ``(w, x, y, z)`` of shape ``(..., 4)``, for
        example ``OrientationResult.quats[:, 0]``.
    point_group : str
        Laue group of the phase, as for
        :func:`~scatterem.crystal.symmetry.laue_group`.
    direction : tuple of float, optional
        Sample (lab-frame) direction to colour by. Default ``(0, 0, 1)``, the
        beam.
    gamma : float, optional
        Exponent on the corner weights; below 1 brightens the middle of the
        key. Default 1.0.

    Returns
    -------
    numpy.ndarray
        RGB in ``[0, 1]`` of shape ``(..., 3)``.
    """
    key = sector_key(point_group)
    lead = tuple(torch.as_tensor(quats).shape[:-1])
    v = _sample_crystal_directions(quats, direction)
    rgb = _colour_region(reduce_to_sector(v, key), key, gamma)
    return np.clip(rgb, 0.0, 1.0).reshape(*lead, 3)


def _bravais_label(az_deg: float) -> str:
    """Miller-Bravais label ``[UVTW]`` of the in-plane direction at ``az_deg``."""
    x, y = math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg))
    v = 2.0 * y / math.sqrt(3.0)
    u = x + v / 2.0
    scale = max(abs(u), abs(v))  # only the ratio matters, not the unit length
    u, v = u / scale, v / scale
    for k in range(1, 7):
        uu, vv = round(u * k), round(v * k)
        if abs(u * k - uu) < 1e-6 and abs(v * k - vv) < 1e-6:
            break
    else:
        return f"{az_deg:g}\N{DEGREE SIGN}"
    big_u, big_v = (2 * uu - vv), (2 * vv - uu)  # 3x the 4-index U, V
    g = math.gcd(math.gcd(abs(big_u), abs(big_v)), abs(big_u + big_v)) or 1
    idx = (big_u // g, big_v // g, -(big_u + big_v) // g, 0)
    return "[" + "".join(str(i) for i in idx) + "]"


def corner_labels(key: str) -> list[str]:
    """Return the Miller labels of the three sector corners.

    Parameters
    ----------
    key : str
        Canonical Laue-group key from
        :func:`~scatterem.crystal.fundamental.sector_key`.

    Returns
    -------
    list of str
        Three labels in the order of
        :func:`~scatterem.crystal.fundamental.sector_corners`: Miller indices
        ``[uvw]``, Miller-Bravais ``[UVTW]`` for the hexagonal and trigonal
        groups, or the azimuth in degrees where no small index fits.
    """
    if key in _CUBIC:
        return ["[001]", "[011]", "[111]"]
    az0, az1 = _SECTORS[key]
    if key in _HEXAGONAL:
        return ["[0001]", _bravais_label(az0), _bravais_label(az1)]
    cart = {0.0: "[100]", 45.0: "[110]", 90.0: "[010]", 180.0: "[-100]"}
    return ["[001]", cart.get(az0, f"{az0:g}\N{DEGREE SIGN}"), cart.get(az1, "")]


def ipf_key(
    point_group: str, n: int = 400, *, gamma: float = 1.0
) -> tuple[NDArray[np.float64], tuple[float, float, float, float]]:
    """Render the IPF colour key as an RGBA image on a stereographic grid.

    Parameters
    ----------
    point_group : str
        Laue group, as for :func:`ipf_colors`.
    n : int, optional
        Pixels along the longer side of the key. Default 400.
    gamma : float, optional
        Same exponent as :func:`ipf_colors`; the key must use the value the map
        used. Default 1.0.

    Returns
    -------
    image : numpy.ndarray
        ``(h, w, 4)`` RGBA, transparent outside the fundamental region.
    extent : tuple of float
        ``(xmin, xmax, ymin, ymax)`` of the image in stereographic coordinates,
        for ``imshow(..., extent=extent, origin="lower")``.
    """
    key = sector_key(point_group)
    pts = np.concatenate(sector_boundary(key), axis=0)
    xy = stereographic(pts)
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    pad = 0.02 * max(x1 - x0, y1 - y0, 1e-3)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    scale = n / max(x1 - x0, y1 - y0)
    w, h = max(int(round((x1 - x0) * scale)), 2), max(int(round((y1 - y0) * scale)), 2)
    gx, gy = np.meshgrid(np.linspace(x0, x1, w), np.linspace(y0, y1, h), indexing="xy")
    r2 = gx**2 + gy**2
    v = np.stack([2 * gx, 2 * gy, 1 - r2], axis=-1) / (1 + r2)[..., None]
    flat = v.reshape(-1, 3)
    # a direction is in the region exactly when reduction leaves it where it is
    fixed = (np.abs(reduce_to_sector(flat, key) - flat) <= 1e-7).all(axis=1)
    inside = (r2 <= 1.0).reshape(-1) & fixed
    img = np.zeros((h * w, 4))
    if inside.any():
        img[inside, :3] = _colour_region(flat[inside], key, gamma)
        img[inside, 3] = 1.0
    return img.reshape(h, w, 4), (x0, x1, y0, y1)

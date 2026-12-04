"""Pole figures: the sample-frame density of a crystal direction family.

For orientations ``q`` (``(w, x, y, z)``, crystal to sample,
:mod:`scatterem.rotation.quaternion`), the proper rotations ``ops`` of a Laue
group (:func:`scatterem.crystal.symmetry.laue_group`) and one member of a
family, Cartesian in the crystal frame, every member of the family is turned
into the sample frame. For a plane family ``{hkl}`` pass the plane normal
``hkl @ lat_inv`` (:func:`scatterem.crystal.lattice.reciprocal_basis`); in a
cubic crystal it is parallel to ``[hkl]``.

Diffraction does not tell a pole ``n`` from ``-n``, so the members are taken
up to sign (the *poles*: 4 for ``<111>`` and 3 for ``<100>`` in ``m-3m``) and
each one is folded onto the upper hemisphere (sample ``z >= 0``).

- :func:`pole_vectors`: the folded sample-frame poles of each orientation;
- :func:`pole_figure`: their density on a square grid of the Lambert
  azimuthal equal-area projection
  (:func:`scatterem.rotation.sphere.equal_area`);
- :func:`pole_density_profile`: their density against the polar angle from
  sample ``z``, averaged over the azimuth.

Densities are in multiples of a random distribution (m.r.d.): orientations
drawn uniformly give 1 everywhere. Angles are in degrees. The work is done in
float64 on the device of ``q``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from scatterem.crystal.fibre import _as_direction, _members, _tol
from scatterem.rotation import quaternion
from scatterem.rotation.sphere import equal_area

__all__ = ["PoleFigure", "pole_density_profile", "pole_figure", "pole_vectors"]

_R = math.sqrt(2.0)  # radius of the projected hemisphere


class PoleFigure(NamedTuple):
    """Pole density on a square grid of the equal-area projection.

    Parameters
    ----------
    mrd : torch.Tensor
        Density in m.r.d., shape ``(n_bins, n_bins)``, rows along sample
        ``y`` and columns along sample ``x``, both increasing. Cells outside
        the projected hemisphere are NaN.
    centers : torch.Tensor
        Cell centres on both axes, shape ``(n_bins,)``. The projected
        hemisphere is the disk of radius ``sqrt(2)``; the polar angle ``chi``
        lies at radius ``2 sin(chi / 2)``.
    multiplicity : int
        Number of poles per orientation.
    """

    mrd: Tensor
    centers: Tensor
    multiplicity: int


def _poles(direction, ops: Tensor) -> Tensor:
    """The members of the family up to sign, shape ``(M, 3)``."""
    fam = _members(_as_direction(direction, ops), ops.to(torch.float64))
    tol = _tol(ops)
    keep: list[Tensor] = []
    for v in fam:
        if all(abs(float(v @ k)) < 1.0 - tol for k in keep):
            keep.append(v)
    return torch.stack(keep)


def pole_vectors(q: Tensor, direction, ops: Tensor) -> Tensor:
    """Sample-frame poles of a family, folded onto the upper hemisphere.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member of the family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.

    Returns
    -------
    torch.Tensor
        Unit vectors with ``z >= 0``, shape ``(N, M, 3)``, float64; ``M`` is
        the number of members up to sign.

    Raises
    ------
    ValueError
        If ``direction`` is not three finite numbers, not all zero, or ``q``
        is empty, not of shape ``(N, 4)``, not finite or has a row of norm
        near 0 (a zero quaternion is a common "no data" fill).
    """
    _check_quats(q)
    r = quaternion.to_matrix(q.to(torch.float64))
    poles = _poles(direction, ops.to(r.device))
    v = torch.einsum("nij,mj->nmi", r, poles)
    return v * torch.where(v[..., 2:3] < 0, -1.0, 1.0).to(v)


def _check_quats(q: Tensor) -> None:
    """Refuse input that would give a silently wrong density."""
    if q.ndim != 2 or q.shape[-1] != 4 or q.shape[0] == 0:
        raise ValueError(f"q must be a non-empty (N, 4) array, got {tuple(q.shape)}")
    if not bool(torch.isfinite(q).all()):
        raise ValueError("q has non-finite rows; select the valid orientations first")
    if bool((torch.linalg.vector_norm(q.to(torch.float64), dim=-1) < 1e-6).any()):
        raise ValueError("q has rows of norm ~0; select the valid orientations first")


def _weights(weights, n: int, like: Tensor) -> Tensor:
    """Per-orientation weights, checked; ones when omitted."""
    if weights is None:
        return torch.ones(n, dtype=torch.float64, device=like.device)
    w = torch.as_tensor(weights, dtype=torch.float64, device=like.device)
    w = w.reshape(-1)
    if w.shape != (n,):
        raise ValueError(
            f"weights must have one value per orientation ({n}), got {w.shape[0]}"
        )
    if not torch.isfinite(w).all() or bool((w < 0).any()) or float(w.sum()) <= 0.0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return w


def _below_left(x: Tensor, y: Tensor) -> Tensor:
    """Exact area of the disk of radius ``sqrt(2)`` with ``u < x`` and ``v < y``."""
    r2 = _R * _R
    x = x.clamp(-_R, _R)
    y = y.clamp(-_R, _R)

    def g(u: Tensor) -> Tensor:  # integral of sqrt(r2 - t^2) dt from -R to u
        return (
            0.5 * (u * (r2 - u * u).clamp_min(0).sqrt() + r2 * torch.asin(u / _R))
            + 0.25 * math.pi * r2
        )

    a = (r2 - y * y).clamp_min(0).sqrt()  # the half chord at height y
    # y >= 0: lower half chord everywhere, plus min(y, s(u)) above the axis
    pos = (
        g(x)
        + g(torch.minimum(x, -a))
        + y * (torch.minimum(torch.maximum(x, -a), a) + a)
        + (g(x) - g(a)).clamp_min(0)
    )
    # y < 0: only |u| < a, between -s(u) and y
    neg = (y * (torch.minimum(x, a) + a) + g(torch.minimum(x, a)) - g(-a)) * (x > -a)
    return torch.where(y >= 0, pos, neg)


@lru_cache(maxsize=8)
def _cell_solid_angles(n_bins: int) -> Tensor:
    """Solid angle [sr] of each grid cell: its exact area inside the disk (CPU)."""
    e = torch.linspace(-_R, _R, n_bins + 1, dtype=torch.float64)
    x0, x1 = e[None, :-1], e[None, 1:]  # columns: x
    y0, y1 = e[:-1, None], e[1:, None]  # rows: y
    area = (
        _below_left(x1, y1)
        - _below_left(x0, y1)
        - _below_left(x1, y0)
        + _below_left(x0, y0)
    )
    return area.clamp_min(0.0)


def _smooth(img: Tensor, sigma_px: float) -> Tensor:
    """Separable Gaussian, zero outside the grid."""
    if sigma_px <= 0.0:
        return img
    r = max(1, math.ceil(4.0 * sigma_px))
    x = torch.arange(-r, r + 1, dtype=img.dtype, device=img.device)
    k = torch.exp(-0.5 * (x / sigma_px) ** 2)
    k = k / k.sum()
    t = F.conv2d(img[None, None], k.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(t, k.view(1, 1, -1, 1), padding=(r, 0))[0, 0]


def pole_figure(
    q: Tensor,
    direction,
    ops: Tensor,
    *,
    n_bins: int = 181,
    sigma_deg: float = 1.0,
    weights=None,
) -> PoleFigure:
    """Pole density of a family on the equal-area projection of sample ``z``.

    The poles are counted in square cells of the projection plane. Each cell
    holds the solid angle of its part inside the projected hemisphere (the
    projection keeps areas), so the density needs no correction for the
    projection. With ``sigma_deg > 0`` the counts and the solid angles are
    both smoothed by the same Gaussian and divided (normalised convolution),
    so the cells at the rim are not diluted by the empty plane outside.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member of the family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    n_bins : int, optional
        Cells along each axis of the square ``[-sqrt(2), sqrt(2)]^2``.
        Default 181.
    sigma_deg : float, optional
        Width of the Gaussian smoothing, in degrees at the centre of the
        projection; toward the rim the kernel spans up to ``sqrt(2)`` times
        more polar angle and less azimuth. The rim is not wrapped to the
        antipode. 0 gives the plain histogram. Default 1.0.
    weights : array_like, optional
        Non-negative weight per orientation, shape ``(N,)``, for example the
        area of each scan position. Default: equal weights.

    Returns
    -------
    PoleFigure
        Density in m.r.d., cell centres and the number of poles per
        orientation.

    Raises
    ------
    ValueError
        If ``direction`` is not a non-zero 3-vector, ``q`` is invalid (see
        :func:`pole_vectors`), ``n_bins < 1``, ``sigma_deg`` is negative or not
        finite, or ``weights`` is invalid.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if not (math.isfinite(sigma_deg) and sigma_deg >= 0.0):
        raise ValueError(f"sigma_deg must be finite and >= 0, got {sigma_deg}")
    v = pole_vectors(q, direction, ops)
    n, m = v.shape[0], v.shape[1]
    w = _weights(weights, n, v)
    # pull poles on the equator a hair inside, so each lands in a cell of
    # positive area even where the rim only touches a cell corner
    xy = equal_area(v.reshape(-1, 3)) * (1.0 - 1e-12)
    cell = 2.0 * _R / n_bins
    ij = ((xy + _R) / cell).floor().long().clamp_(0, n_bins - 1)
    flat = ij[:, 1] * n_bins + ij[:, 0]  # row = y, column = x
    counts = torch.bincount(flat, weights=w.repeat_interleave(m), minlength=n_bins**2)
    counts = counts.reshape(n_bins, n_bins)
    omega = _cell_solid_angles(n_bins).to(counts.device)
    sigma_px = math.radians(sigma_deg) / cell
    num, den = _smooth(counts, sigma_px), _smooth(omega, sigma_px)
    density = torch.where(omega > 0, num / den.clamp_min(1e-300), torch.nan)
    mrd = density * (2.0 * math.pi) / (m * float(w.sum()))
    centers = (torch.arange(n_bins, dtype=torch.float64) + 0.5) * cell - _R
    return PoleFigure(mrd, centers.to(counts.device), m)


def pole_density_profile(
    q: Tensor, direction, ops: Tensor, edges_deg, *, weights=None
) -> Tensor:
    """Pole density against the polar angle from sample ``z``, in m.r.d.

    Each bin ``[a, b)`` of the polar angle ``chi`` holds the weighted number
    of poles divided by its solid angle ``2 pi (cos a - cos b)``, averaged
    over the azimuth. A fibre texture about sample ``z`` is fully described
    by this profile.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member of the family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    edges_deg : array_like
        Increasing bin edges of ``chi`` in ``[0, 90]`` degrees, shape
        ``(B + 1,)``. Poles outside the edges are not counted, but the
        normalisation is over the whole hemisphere.
    weights : array_like, optional
        Non-negative weight per orientation, shape ``(N,)``. Default: equal
        weights.

    Returns
    -------
    torch.Tensor
        Density per bin in m.r.d., shape ``(B,)``, float64 on the device of
        ``q``.

    Raises
    ------
    ValueError
        If ``direction`` is not a non-zero 3-vector, ``q`` is invalid (see
        :func:`pole_vectors`), the edges are not increasing within ``[0, 90]``,
        or ``weights`` is invalid.
    """
    v = pole_vectors(q, direction, ops)
    e = torch.as_tensor(edges_deg, dtype=torch.float64, device=v.device).reshape(-1)
    if e.numel() < 2 or not bool((e[1:] > e[:-1]).all()):
        raise ValueError("edges_deg must hold at least two increasing values")
    if float(e[0]) < 0.0 or float(e[-1]) > 90.0:
        raise ValueError("edges_deg must lie within [0, 90]")
    n, m = v.shape[0], v.shape[1]
    w = _weights(weights, n, v).repeat_interleave(m)
    chi = torch.rad2deg(
        torch.atan2(torch.linalg.vector_norm(v[..., :2], dim=-1), v[..., 2])
    )
    chi = chi.reshape(-1)
    k = torch.bucketize(chi, e, right=True) - 1
    inside = (k >= 0) & (k < len(e) - 1) | (chi == e[-1])
    k = k.clamp(0, len(e) - 2)
    counts = torch.zeros(len(e) - 1, dtype=torch.float64, device=v.device)
    counts.index_add_(0, k[inside], w[inside])
    t = torch.deg2rad(e)
    omega = 2.0 * math.pi * (torch.cos(t[:-1]) - torch.cos(t[1:]))
    return counts / omega * (2.0 * math.pi) / float(w.sum())

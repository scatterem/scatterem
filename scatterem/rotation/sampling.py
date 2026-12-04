"""Sampling of rotations and of unit directions.

- :func:`random_quaternions` draws uniform rotations from normalized 4D
  Gaussians on a seeded CPU generator, so a seed gives the same rotations on
  every device.
- :func:`spherical_triangle_grid` fills a spherical triangle with a SLERP
  grid; :func:`octahedral_sphere_grid` covers the whole sphere with eight
  octant grids.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.rotation.sphere import slerp

__all__ = ["octahedral_sphere_grid", "random_quaternions", "spherical_triangle_grid"]


def random_quaternions(
    n: int, *, seed: int | None = None, dtype=torch.float32, device="cpu"
) -> torch.Tensor:
    """Sample uniform random rotations as quaternions.

    Draws from normalized 4D Gaussians, which is uniform over SO(3).

    Parameters
    ----------
    n : int
        Number of quaternions to sample.
    seed : int or None, optional
        Seed for the CPU random generator used to sample. If None, a new
        ``torch.Generator`` is used with torch's fixed default seed
        (67280421310721), so the output is the same on every call; pass a
        seed to get different rotations.
    dtype : torch.dtype, optional
        Output dtype. Default is ``torch.float32``.
    device : str or torch.device, optional
        Output device. Default is ``"cpu"``.

    Returns
    -------
    torch.Tensor
        Unit quaternions ``(w, x, y, z)`` with shape ``(n, 4)``, with
        ``w >= 0``.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    q = torch.randn(n, 4, generator=gen, dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q = q * torch.where(
        q[:, :1] < 0, -torch.ones_like(q[:, :1]), torch.ones_like(q[:, :1])
    )
    return q.to(device=device, dtype=dtype)


def spherical_triangle_grid(
    v0: Tensor, v1: Tensor, v2: Tensor, step_deg: float
) -> Tensor:
    """Sample unit vectors on a SLERP triangular grid over a spherical triangle.

    Row ``i`` of the grid interpolates between the points at fraction ``i/N``
    along the great-circle arcs ``v0 -> v1`` and ``v0 -> v2`` and holds
    ``i + 1`` points, so the grid has ``Z = (N + 1)(N + 2) / 2`` points with
    ``N = round(max(angle(v0, v1), angle(v0, v2)) / step_deg)``.

    Parameters
    ----------
    v0 : torch.Tensor
        First corner, unit vector of shape ``(3,)``.
    v1 : torch.Tensor
        Second corner, unit vector of shape ``(3,)``.
    v2 : torch.Tensor
        Third corner, unit vector of shape ``(3,)``.
    step_deg : float
        Target angular spacing between neighbouring points in degrees.

    Returns
    -------
    torch.Tensor
        Unit vectors of shape ``(Z, 3)``, float64; the three corners are
        included.
    """
    ang01 = torch.rad2deg(torch.arccos((v0 @ v1).clamp(-1, 1)))
    ang02 = torch.rad2deg(torch.arccos((v0 @ v2).clamp(-1, 1)))
    n = max(int(torch.round(torch.max(ang01, ang02) / step_deg).item()), 1)
    frac = torch.arange(n + 1, dtype=torch.float64) / n
    p_left = slerp(v0, v1, frac)
    p_right = slerp(v0, v2, frac)
    rows = [v0[None, :]]
    for i in range(1, n + 1):
        t = torch.arange(i + 1, dtype=torch.float64) / i
        rows.append(slerp(p_left[i], p_right[i], t))
    zones = torch.cat(rows, dim=0)
    return zones / zones.norm(dim=1, keepdim=True)


def octahedral_sphere_grid(step_deg: float) -> Tensor:
    """Quasi-uniform unit vectors over the whole sphere: eight octant grids.

    Each octant is a :func:`spherical_triangle_grid` between the signed
    coordinate axes; points shared by two octants (equal to 6 decimals) are
    kept once.

    Parameters
    ----------
    step_deg : float
        Target angular spacing in degrees.

    Returns
    -------
    torch.Tensor
        Unit vectors of shape ``(P, 3)``, float64, in the sorted order of
        :func:`torch.unique` on the rounded points.
    """
    ex, ey, ez = torch.eye(3, dtype=torch.float64)
    tris = [
        spherical_triangle_grid(sz * ez, sx * ex, sy * ey, step_deg)
        for sx in (1.0, -1.0)
        for sy in (1.0, -1.0)
        for sz in (1.0, -1.0)
    ]
    pts = torch.unique(torch.cat(tris, dim=0).round(decimals=6), dim=0)
    return pts / pts.norm(dim=1, keepdim=True)

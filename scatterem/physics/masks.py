"""Real- and Fourier-space masks with a shared soft-edge profile.

Written for scatterem from the definitions below (signed distance fields, a
raised-cosine / logistic / tanh step, the projection-slice geometry of a tilt
series); it comes from no other implementation. Conventions:

* **Array order.** A shape is ``(ny, nx)`` or ``(nz, ny, nx)``; centres, radii,
  half-widths and axis vectors are given in the same order, in pixels.
* **Origin.** ``origin="center"`` puts the centre at pixel ``n // 2`` per axis:
  the DFT centre of an ``fftshift``-ed array, an integer pixel for odd and even
  ``n``. ``origin="corner"`` is FFT order: the centre is index 0 and pixel
  ``j`` sits at ``j - n`` for ``j >= ceil(n / 2)`` (``torch.fft.fftfreq(n) * n``),
  so no ``fftshift`` is needed against an ``fftn``. An explicit ``center``
  (pixels, array order) overrides both and implies the centred, unwrapped
  coordinates ``arange(n) - center``.
* **Edges.** Every shape computes a signed distance ``d`` (negative inside, in
  pixels) and returns :func:`edge_profile` of it, so all shapes share one set of
  edge kinds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from scatterem.physics._mask_profile import _coordinates, _per_axis, _tensor_sum
from scatterem.physics._mask_profile import edge_profile as edge_profile
from scatterem.physics._mask_wedge import missing_wedge as missing_wedge
from scatterem.physics._mask_wedge import soft_edge as soft_edge

__all__ = [
    "circle",
    "cone",
    "cuboid",
    "edge_profile",
    "ellipse",
    "ellipsoid",
    "missing_wedge",
    "rectangle",
    "soft_edge",
    "sphere",
]


def ellipse(
    shape: Sequence[int],
    radius: float | Sequence[float],
    *,
    center: Sequence[float] | None = None,
    origin: str = "center",
    edge: str = "hard",
    width: float = 0.0,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """N-D ellipse (ellipsoid) mask, 1 inside.

    The signed distance is measured along the ray from the centre: ``|p| - R``
    for equal radii (exact), ``|p| (1 - 1 / rho)`` otherwise, with
    ``rho = sqrt(sum((p_i / r_i)**2))`` (exact on the axes, and an edge of
    uniform width in pixels in every direction).

    Parameters
    ----------
    shape : sequence of int
        Mask shape, array order.
    radius : float or sequence of float
        Radius per axis in pixels; a scalar gives a circle / sphere.
    center : sequence of float, optional
        Centre in pixels, array order; overrides ``origin``.
    origin : {"center", "corner"}, optional
        Where the centre is when ``center`` is not given; see the module
        docstring. Default ``"center"``.
    edge : {"hard", "cosine", "logistic", "tanh"}, optional
        Edge kind, see :func:`edge_profile`. Default ``"hard"``.
    width : float, optional
        Edge width in pixels. Default 0.
    dtype : torch.dtype, optional
        Floating dtype of the coordinates and the result; default torch's.
    device : str or torch.device, optional
        Device of the result.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    coords = _coordinates(shape, origin, center, dtype, device)
    radii = _per_axis(radius, len(shape), "radius")
    dist = torch.sqrt(_tensor_sum(x * x for x in coords))
    if len(set(radii)) == 1:
        d = dist - radii[0]
    else:
        rho = torch.sqrt(
            _tensor_sum((x / r) ** 2 for x, r in zip(coords, radii, strict=True))
        )
        safe = torch.where(rho > 0, rho, torch.ones_like(rho))
        inner = torch.full_like(dist, -min(radii))
        d = torch.where(rho > 0, dist * (1.0 - 1.0 / safe), inner)
    return edge_profile(d, width, edge)


def circle(shape, radius: float, **kwargs) -> Tensor:
    """2-D disk; :func:`ellipse` with one radius. Keyword arguments as there.

    Parameters
    ----------
    shape : (int, int)
        Mask shape ``(ny, nx)``.
    radius : float
        Radius in pixels.
    **kwargs
        ``center``, ``origin``, ``edge``, ``width``, ``dtype``, ``device``.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    if len(shape) != 2:
        raise ValueError(f"circle needs a 2-D shape, got {tuple(shape)}")
    return ellipse(shape, float(radius), **kwargs)


def ellipsoid(shape, radius: float | Sequence[float], **kwargs) -> Tensor:
    """3-D ellipsoid; :func:`ellipse` on a 3-D shape. Keyword arguments as there.

    Parameters
    ----------
    shape : (int, int, int)
        Mask shape ``(nz, ny, nx)``.
    radius : float or (float, float, float)
        Radius per axis in pixels.
    **kwargs
        ``center``, ``origin``, ``edge``, ``width``, ``dtype``, ``device``.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    if len(shape) != 3:
        raise ValueError(f"ellipsoid needs a 3-D shape, got {tuple(shape)}")
    return ellipse(shape, radius, **kwargs)


def sphere(shape, radius: float, **kwargs) -> Tensor:
    """3-D ball; :func:`ellipse` with one radius. Keyword arguments as there.

    Parameters
    ----------
    shape : (int, int, int)
        Mask shape ``(nz, ny, nx)``.
    radius : float
        Radius in pixels.
    **kwargs
        ``center``, ``origin``, ``edge``, ``width``, ``dtype``, ``device``.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    if len(shape) != 3:
        raise ValueError(f"sphere needs a 3-D shape, got {tuple(shape)}")
    return ellipse(shape, float(radius), **kwargs)


def cuboid(
    shape: Sequence[int],
    half_widths: float | Sequence[float],
    *,
    center: Sequence[float] | None = None,
    origin: str = "center",
    edge: str = "hard",
    width: float = 0.0,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """N-D axis-aligned box mask, 1 inside, with an exact Euclidean edge.

    The box is ``|p_i| < half_widths[i]`` (a pixel on the boundary is outside
    for a hard edge, as in :func:`edge_profile`); the signed distance is the
    exact box distance ``|max(q, 0)| + min(max_i q_i, 0)`` with ``q = |p| - h``.

    Parameters
    ----------
    shape : sequence of int
        Mask shape, array order.
    half_widths : float or sequence of float
        Half side length per axis in pixels.
    center, origin, edge, width, dtype, device
        As in :func:`ellipse`.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    coords = _coordinates(shape, origin, center, dtype, device)
    halves = _per_axis(half_widths, len(shape), "half_widths")
    q = torch.broadcast_tensors(
        *[x.abs() - h for x, h in zip(coords, halves, strict=True)]
    )
    q = torch.stack(q)
    outside = torch.sqrt((q.clamp_min(0) ** 2).sum(0))
    d = outside + q.amax(0).clamp_max(0)
    return edge_profile(d, width, edge)


def rectangle(shape, half_widths: float | Sequence[float], **kwargs) -> Tensor:
    """2-D rectangle; :func:`cuboid` on a 2-D shape. Keyword arguments as there.

    Parameters
    ----------
    shape : (int, int)
        Mask shape ``(ny, nx)``.
    half_widths : float or (float, float)
        Half side length per axis in pixels.
    **kwargs
        ``center``, ``origin``, ``edge``, ``width``, ``dtype``, ``device``.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    if len(shape) != 2:
        raise ValueError(f"rectangle needs a 2-D shape, got {tuple(shape)}")
    return cuboid(shape, half_widths, **kwargs)


def cone(
    shape: Sequence[int],
    axis: Sequence[float],
    half_angle: float,
    *,
    double: bool = True,
    center: Sequence[float] | None = None,
    origin: str = "center",
    edge: str = "hard",
    width: float = 0.0,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """Infinite cone with its apex at the centre, 1 inside.

    A point at angle ``phi`` from ``axis`` is inside when ``phi < half_angle``
    (for ``double=True`` the angle to the nearer of ``+axis`` and ``-axis``).
    The signed distance is the perpendicular distance to the cone surface,
    ``|p| sin(clamp(phi - half_angle, -pi/2, pi/2))``; the apex counts as
    inside.

    Parameters
    ----------
    shape : sequence of int
        Mask shape, array order (2-D gives a wedge between two lines).
    axis : sequence of float
        Cone axis direction, array order; need not be unit.
    half_angle : float
        Half opening angle in radians, in ``(0, pi/2]``.
    double : bool, optional
        Both nappes (symmetric under ``p -> -p``, as a Fourier-space mask must
        be). Default True.
    center, origin, edge, width, dtype, device
        As in :func:`ellipse`.

    Returns
    -------
    Tensor
        Mask of shape ``shape``.
    """
    coords = _coordinates(shape, origin, center, dtype, device)
    a = _per_axis(axis, len(shape), "axis")
    norm = math.sqrt(sum(v * v for v in a))
    if norm == 0:
        raise ValueError("axis must be non-zero")
    dist = torch.sqrt(_tensor_sum(x * x for x in coords))
    along = _tensor_sum(x * (v / norm) for x, v in zip(coords, a, strict=True))
    if double:
        along = along.abs()
    cos_phi = torch.where(
        dist > 0, along / dist.clamp_min(1e-30), torch.ones_like(dist)
    )
    phi = torch.arccos(cos_phi.clamp(-1.0, 1.0))
    excess = (phi - float(half_angle)).clamp(-math.pi / 2, math.pi / 2)
    # The apex is on the surface (d = 0); count it as inside so a hard cone
    # keeps it.
    d = torch.where(dist > 0, dist * torch.sin(excess), -torch.ones_like(dist))
    return edge_profile(d, width, edge)

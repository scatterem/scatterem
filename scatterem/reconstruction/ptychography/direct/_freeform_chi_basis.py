"""Polar cubic B-spline basis for the free-form aberration phase.

The phase ``chi`` of the free-form fit in :mod:`._freeform_chi` is a uniform
cubic B-spline on a polar control grid ``(n_r, n_t)`` over coordinates
``u = r / r_max`` and ``v = (azimuth - seam) / 2 pi``, both in ``[0, 1]``. Every
map here is linear in the control points, so each is returned as a dense
matrix.

Spline convention (that of ``CubicBSplineGrid2d`` of torch-cubic-spline-grids,
which the research code used): control point ``i`` of an axis sits at
``i / (n - 1)``, the control sequence is padded by linear extrapolation
(``p[-1] = 2 p[0] - p[1]``, ``p[n] = 2 p[n-1] - p[n-2]``) and queries are
clamped to ``[0, 1]``. Consequences used by the fit: the spline interpolates
its end control points, and a control grid that is linear in ``(u, v)``
reproduces that linear field exactly -- in particular a vortex ramp
``2 pi l v``.
"""

import math

import torch
from torch import Tensor

__all__: list[str] = []


def _polar_uv(
    shape: tuple[int, int],
    center: tuple[float, float],
    seam_deg: float,
    device: str | torch.device,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, float]:
    """Polar spline coordinates of every detector pixel, seam on ``seam_deg``.

    Parameters
    ----------
    shape : tuple of int
        Detector grid ``(H, W)``.
    center : tuple of float
        Polar origin ``(row, col)`` in pixels.
    seam_deg : float
        Azimuth of ``v = 0``, in degrees, measured as ``atan2(dy, dx)`` with
        ``dy`` along the rows (pointing down) and ``dx`` along the columns.
    device : str or torch.device
        Device of the result.
    dtype : torch.dtype, optional
        Floating dtype of the result. Default is float64.

    Returns
    -------
    uv : Tensor
        Shape ``(H * W, 2)``, row-major over the grid: ``u = r / r_max`` and
        ``v`` in ``[0, 1)``, increasing with the azimuth.
    r_max : float
        Distance from ``center`` to the farthest grid corner, in pixels.
    """
    cy, cx = center
    yy, xx = torch.meshgrid(
        torch.arange(shape[0], device=device, dtype=dtype),
        torch.arange(shape[1], device=device, dtype=dtype),
        indexing="ij",
    )
    dy, dx = yy - cy, xx - cx
    r_max = max(
        math.hypot(y - cy, x - cx)
        for y in (0.0, shape[0] - 1.0)
        for x in (0.0, shape[1] - 1.0)
    )
    u = torch.sqrt(dy**2 + dx**2) / r_max
    two_pi = 2.0 * math.pi
    v = torch.remainder(torch.atan2(dy, dx) - math.radians(seam_deg), two_pi) / two_pi
    return torch.stack([u.reshape(-1), v.reshape(-1)], 1), r_max


def _excluded_half_ray_band(
    shape: tuple[int, int],
    center: tuple[float, float],
    azimuth_deg: float,
    half_width: float,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Pixels within ``half_width`` of the half-ray from ``center`` at ``azimuth_deg``.

    Parameters
    ----------
    shape : tuple of int
        Detector grid ``(H, W)``.
    center : tuple of float
        Start of the ray ``(row, col)``, in pixels.
    azimuth_deg : float
        Ray direction in degrees, same convention as :func:`_polar_uv`.
    half_width : float
        Perpendicular half-width of the band, in pixels (inclusive).
    device : str or torch.device, optional
        Device of the result. Default is ``"cpu"``.

    Returns
    -------
    Tensor
        Boolean mask, shape ``(H, W)``.
    """
    yy, xx = torch.meshgrid(
        torch.arange(shape[0], device=device, dtype=torch.float64),
        torch.arange(shape[1], device=device, dtype=torch.float64),
        indexing="ij",
    )
    dy, dx = yy - center[0], xx - center[1]
    s, c = math.sin(math.radians(azimuth_deg)), math.cos(math.radians(azimuth_deg))
    perpendicular = dy * c - dx * s
    along = dy * s + dx * c
    return (perpendicular.abs() <= half_width) & (along >= 0)


def _cubic_bspline_basis_1d(x: Tensor, n: int) -> Tensor:
    """Uniform cubic B-spline basis on ``n`` control points over ``[0, 1]``.

    Parameters
    ----------
    x : Tensor
        Query coordinates, shape ``(P,)``; clamped to ``[0, 1]``.
    n : int
        Number of control points (>= 2), at ``linspace(0, 1, n)``.

    Returns
    -------
    Tensor
        Shape ``(P, n)``, dtype of ``x``: row ``p`` holds the weights of the
        control points at ``x[p]``, with the linear-extrapolation end padding
        folded in. Every row sums to one.
    """
    s = x.clamp(0.0, 1.0) * (n - 1)
    k = torch.floor(s).clamp(0, n - 2)
    t = s - k
    t2, t3 = t * t, t * t * t
    weights = torch.stack(
        [
            (1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ],
        1,
    )  # on control points k - 1, k, k + 1, k + 2
    idx = k.long()[:, None] + torch.arange(-1, 3, device=x.device)
    # fold the padded points: p[-1] = 2 p[0] - p[1],  p[n] = 2 p[n-1] - p[n-2]
    lo, hi = idx < 0, idx > n - 1
    fold_idx = torch.where(lo, 1, torch.where(hi, n - 2, idx))
    fold_w = torch.where(lo | hi, -weights, torch.zeros_like(weights))
    weights = torch.where(lo | hi, 2.0 * weights, weights)
    idx = idx.clamp(0, n - 1)
    out = torch.zeros((x.shape[0], n), device=x.device, dtype=x.dtype)
    out.scatter_add_(1, idx, weights)
    out.scatter_add_(1, fold_idx, fold_w)
    return out


def _polar_spline_basis(resolution: tuple[int, int], uv: Tensor) -> Tensor:
    """Tensor-product basis: ``chi(uv) = B @ control_points.reshape(-1)``.

    Parameters
    ----------
    resolution : tuple of int
        Control grid ``(n_r, n_t)``; axis 0 follows ``u``, axis 1 ``v``.
    uv : Tensor
        Query coordinates, shape ``(P, 2)``.

    Returns
    -------
    Tensor
        Shape ``(P, n_r * n_t)``, columns row-major over the control grid.
    """
    bu = _cubic_bspline_basis_1d(uv[:, 0], resolution[0])
    bv = _cubic_bspline_basis_1d(uv[:, 1], resolution[1])
    return (bu[:, :, None] * bv[:, None, :]).reshape(uv.shape[0], -1)


def _curvature_prior(
    resolution: tuple[int, int],
    device: str | torch.device,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Second differences of the control grid along ``v`` and along ``u``.

    Not across the seam: the ``v`` differences stop at the grid ends. The
    null space is therefore every control grid linear in ``u`` and in ``v``
    separately (``a + b u + c v + d u v``), which contains a vortex ramp
    ``2 pi l v`` of any charge ``l`` -- and one whose charge varies linearly
    with radius -- so no winding is imposed or penalized.

    Parameters
    ----------
    resolution : tuple of int
        Control grid ``(n_r, n_t)``.
    device : str or torch.device
        Device of the result.
    dtype : torch.dtype, optional
        Floating dtype. Default is float64.

    Returns
    -------
    Tensor
        Shape ``(n_r * (n_t - 2) + (n_r - 2) * n_t, n_r * n_t)``.
    """
    n_r, n_t = resolution
    idx = torch.arange(n_r * n_t, device=device).reshape(n_r, n_t)
    triples = torch.cat(
        [
            torch.stack([idx[:, :-2], idx[:, 1:-1], idx[:, 2:]], -1).reshape(-1, 3),
            torch.stack([idx[:-2], idx[1:-1], idx[2:]], -1).reshape(-1, 3),
        ]
    )
    prior = torch.zeros((len(triples), n_r * n_t), device=device, dtype=dtype)
    rows = torch.arange(len(triples), device=device)
    for col, weight in enumerate((1.0, -2.0, 1.0)):
        prior[rows, triples[:, col]] = weight
    return prior


def _seam_winding(
    control_points: Tensor,
    resolution: tuple[int, int],
    r_data: float | None = None,
    r_max: float | None = None,
) -> Tensor:
    """Phase jump across the seam per radial control row, in units of ``2 pi``.

    ``(chi(v=1) - chi(v=0)) / 2 pi`` read off the control points (the spline
    interpolates its end control points). A pure vortex gives its charge on
    every row. A diagnostic only: nothing in the fit depends on it.

    Parameters
    ----------
    control_points : Tensor
        ``n_r * n_t`` control values, any shape that reshapes to
        ``resolution``.
    resolution : tuple of int
        Control grid ``(n_r, n_t)``.
    r_data : float, optional
        Outermost data radius, in pixels. With ``r_max``, only rows whose knot
        radius ``r`` satisfies ``0 < r <= r_data`` are returned; the others are
        set by the prior alone. Default is None, which returns every row.
    r_max : float, optional
        Radius of ``u = 1``, in pixels. Default is None.

    Returns
    -------
    Tensor
        Shape ``(n_rows,)``.
    """
    c = control_points.detach().reshape(resolution)
    winding = (c[:, -1] - c[:, 0]) / (2.0 * math.pi)
    if r_data is not None and r_max is not None:
        r = (
            torch.linspace(0.0, 1.0, resolution[0], device=c.device, dtype=c.dtype)
            * r_max
        )
        winding = winding[(r > 0) & (r <= r_data)]
    return winding

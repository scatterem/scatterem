"""Monte Carlo tilt densities and the fibre-spread fit of :mod:`scatterem.crystal.fibre`.

The public names are re-exported by :mod:`scatterem.crystal.fibre`; import
them from there. The densities and the fit work on the CPU.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions

__all__ = [
    "FibreSpreadFit",
    "fit_fibre_spread",
    "gaussian_fibre_tilt_pdf",
    "random_tilt_pdf",
]


class FibreSpreadFit(NamedTuple):
    """Gaussian fibre plus random fraction fitted to a tilt histogram.

    Parameters
    ----------
    sigma_deg : float
        Standard deviation of the Gaussian fibre (per tangent-plane axis).
    random_fraction : float
        Fraction of randomly oriented crystals, in ``[0, 1]``.
    residual : float
        Sum of squared residuals of the histogram density at the optimum.
    model : torch.Tensor
        Fitted tilt density per degree at the bin centres, shape ``(B,)``.
    """

    sigma_deg: float
    random_fraction: float
    residual: float
    model: Tensor


# orientations per batch in _tilt_deg: one (batch, G) float64 array each
_BATCH = 1 << 18


def _tilt_deg(q: Tensor, direction, ops: Tensor) -> Tensor:
    """Tilt from sample ``z`` as :func:`~scatterem.crystal.fibre.fibre_tilt`.

    Only the angle: no tie-break, so one ``(batch, G)`` array per batch.
    """
    # imported here: scatterem.crystal.fibre imports this module at load
    from scatterem.crystal.fibre import _angle_deg, _members

    d = _as_direction(direction).to(q.device)
    fam = _members(d, ops.to(q.device, torch.float64))
    out = [q.new_zeros(0, dtype=torch.float64)]
    for qb in q.to(torch.float64).split(_BATCH):
        a_c = quaternion.to_matrix(qb)[:, 2, :]  # sample z in the crystal frame
        c = a_c @ fam.T
        k = c.abs().argmax(1)
        sign = torch.where(c.gather(1, k[:, None])[:, 0] < 0, -1.0, 1.0)
        out.append(_angle_deg(a_c, fam[k] * sign.to(fam)[:, None]))
    return torch.cat(out)


def _as_direction(v) -> Tensor:
    from scatterem.crystal.fibre import _as_direction as as_direction

    return as_direction(v, torch.empty(0, dtype=torch.float64))


def _density_per_degree(beta: Tensor, edges: Tensor) -> Tensor:
    h = torch.histc(
        beta, bins=len(edges) - 1, min=float(edges[0]), max=float(edges[-1])
    )
    widths = edges[1:] - edges[:-1]
    return h / (len(beta) * widths)


def _check_edges(edges) -> Tensor:
    e = torch.as_tensor(edges, dtype=torch.float64).detach().cpu()
    if e.ndim != 1 or len(e) < 2 or not bool((e[1:] > e[:-1]).all()):
        raise ValueError("edges must be a 1-D increasing sequence of at least 2 values")
    w = e[1:] - e[:-1]
    if not torch.allclose(w, w[0].expand_as(w)):
        raise ValueError("edges must be equally spaced")
    return e


def random_tilt_pdf(
    edges, direction, ops: Tensor, *, n: int = 1_000_000, seed: int = 0
) -> Tensor:
    """Tilt density for uniformly random orientations (Monte Carlo).

    Parameters
    ----------
    edges : sequence of float
        Equally spaced bin edges in degrees, shape ``(B + 1,)``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    n : int, optional
        Number of random orientations. Default is ``1_000_000``.
    seed : int, optional
        Random seed. Default is 0.

    Returns
    -------
    torch.Tensor
        Probability density per degree for each bin, shape ``(B,)``, float64.
    """
    e = _check_edges(edges)
    q = random_quaternions(n, seed=seed, dtype=torch.float64)
    return _density_per_degree(_tilt_deg(q, direction, ops), e)


def _gaussian_fibre_quaternions(
    sigma_deg: float, direction: Tensor, n: int, gen: torch.Generator
) -> Tensor:
    """Orientations whose ``direction`` is spread about ``z`` with free twist."""
    z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    bx, by = torch.randn(2, n, generator=gen, dtype=torch.float64) * math.radians(
        sigma_deg
    )
    tilt = torch.hypot(bx, by)
    target = torch.stack(
        [torch.sin(tilt) * torch.cos(torch.atan2(by, bx)),
         torch.sin(tilt) * torch.sin(torch.atan2(by, bx)), torch.cos(tilt)], 1
    )  # fmt: skip
    twist = torch.rand(n, generator=gen, dtype=torch.float64) * (2 * math.pi)
    q_align = _shortest_rotation(direction.expand(n, 3), z.expand(n, 3))
    q_twist = quaternion.from_axis_angle(z.expand(n, 3), twist)
    q_tilt = _shortest_rotation(z.expand(n, 3), target)
    return quaternion.multiply(q_tilt, quaternion.multiply(q_twist, q_align))


def _shortest_rotation(src: Tensor, dst: Tensor) -> Tensor:
    """Quaternions of the shortest rotations taking unit ``src`` onto ``dst``."""
    k = torch.cross(src, dst, dim=-1)
    sn = torch.linalg.vector_norm(k, dim=-1)
    ang = torch.atan2(sn, (src * dst).sum(-1))
    fallback = torch.tensor([1.0, 0.0, 0.0], dtype=src.dtype, device=src.device)
    k = torch.where(sn[:, None] > 1e-12, k / sn.clamp(min=1e-300)[:, None], fallback)
    return quaternion.from_axis_angle(k, ang)


def gaussian_fibre_tilt_pdf(
    edges, sigma_deg: float, direction, ops: Tensor, *, n: int = 400_000, seed: int = 0
) -> Tensor:
    """Tilt density of a Gaussian fibre about sample ``z`` (Monte Carlo).

    One member of the family is spread about ``z`` by an isotropic Gaussian
    on the tangent plane (standard deviation ``sigma_deg`` per axis), with a
    uniformly random twist. The tilt is then measured to the nearest member,
    so wide fibres fold back as they would in a measurement.

    Parameters
    ----------
    edges : sequence of float
        Equally spaced bin edges in degrees, shape ``(B + 1,)``.
    sigma_deg : float
        Fibre spread in degrees, ``> 0``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    n : int, optional
        Number of sampled orientations. Default is ``400_000``.
    seed : int, optional
        Random seed. Default is 0.

    Returns
    -------
    torch.Tensor
        Probability density per degree for each bin, shape ``(B,)``, float64.

    Raises
    ------
    ValueError
        If ``sigma_deg`` is not positive.
    """
    if not sigma_deg > 0:
        raise ValueError(f"sigma_deg must be > 0, got {sigma_deg!r}")
    e = _check_edges(edges)
    d = _as_direction(direction)
    gen = torch.Generator().manual_seed(seed)
    q = _gaussian_fibre_quaternions(float(sigma_deg), d, n, gen)
    return _density_per_degree(_tilt_deg(q, d, ops), e)


def fit_fibre_spread(
    beta_deg: Tensor, direction, ops: Tensor, edges, sigmas_deg, *, n: int = 400_000
) -> FibreSpreadFit:
    """Fit a Gaussian fibre plus a random fraction to measured tilts.

    The histogram density ``h`` of ``beta_deg`` is modelled as
    ``(1 - r) * f_sigma + r * f_random`` (both from Monte Carlo). For each
    ``sigma`` on the grid the fraction ``r`` has a closed-form least-squares
    solution, clipped to ``[0, 1]``; the ``sigma`` with the smallest residual
    is returned.

    Parameters
    ----------
    beta_deg : torch.Tensor
        Measured tilts in degrees, shape ``(M,)``, e.g. from
        :func:`~scatterem.crystal.fibre.fibre_tilt`.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    edges : sequence of float
        Equally spaced bin edges in degrees, shape ``(B + 1,)``.
    sigmas_deg : sequence of float
        Candidate fibre spreads in degrees.
    n : int, optional
        Monte Carlo samples per model density. Default is ``400_000``.

    Returns
    -------
    FibreSpreadFit
        Best spread, random fraction, residual and the fitted density. The
        fit runs on the CPU; ``model`` is a CPU tensor for any input device.

    Raises
    ------
    ValueError
        If ``beta_deg`` or ``sigmas_deg`` is empty, or ``beta_deg`` has
        values that are not finite.
    """
    beta = torch.as_tensor(beta_deg, dtype=torch.float64).detach().cpu().reshape(-1)
    if beta.numel() == 0 or len(sigmas_deg) == 0:
        raise ValueError("beta_deg and sigmas_deg must not be empty")
    if not bool(torch.isfinite(beta).all()):
        raise ValueError("beta_deg must be finite; remove NaN and inf first")
    e = _check_edges(edges)
    h = _density_per_degree(beta, e)
    g = random_tilt_pdf(e, direction, ops, n=n, seed=1)
    fits = [_fit_one(h, g, e, float(s), direction, ops, n) for s in sigmas_deg]
    return min(fits, key=lambda fit: fit.residual)


def _fit_one(
    h: Tensor, g: Tensor, e: Tensor, sigma: float, direction, ops: Tensor, n: int
) -> FibreSpreadFit:
    """Closed-form random fraction at one fibre spread."""
    f = gaussian_fibre_tilt_pdf(e, sigma, direction, ops, n=n, seed=2)
    diff = g - f
    denom = float(diff @ diff)
    r = 0.0 if denom == 0.0 else min(max(float((h - f) @ diff) / denom, 0.0), 1.0)
    model = f + r * diff
    return FibreSpreadFit(sigma, r, float(((model - h) ** 2).sum()), model)

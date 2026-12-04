"""Fibre texture: tilt from and twist about a crystal direction along a sample axis.

In a fibre texture one family of crystal directions ``<uvw>`` lies along a
sample axis (for a thin film usually the normal, sample ``z``), and the
rotation about that axis is free. For orientations ``q`` (``(w, x, y, z)``,
crystal to sample, :mod:`scatterem.rotation.quaternion`) and the proper
rotations ``ops`` of a Laue group
(:func:`scatterem.crystal.symmetry.laue_group`):

- :func:`fibre_tilt`: the angle ``beta`` between the sample axis and the
  nearest member of ``<uvw>``;
- :func:`twist_angles`, :func:`fibre_twist`, :func:`twist_difference`: the
  rotation about the fibre axis, measured with a reference direction
  perpendicular to ``<uvw>`` after the shortest rotation that brings the
  nearest member onto the sample axis;
- :func:`random_tilt_pdf`, :func:`gaussian_fibre_tilt_pdf`: the
  distribution of ``beta`` for random orientations and for a Gaussian fibre;
- :func:`fit_fibre_spread`: the width of a Gaussian fibre plus a random
  fraction, fitted to measured ``beta``.

For the tilt, ``[uvw]`` and ``[-u-v-w]`` along the axis are both on the
fibre. Where no operator maps one onto the other (``[111]`` in ``m-3``) they
are two polarities, and twists are compared only within one. The twist is
modulo the rotations of ``ops`` that keep the signed member (120 deg for
``[111]`` in ``m-3`` or ``m-3m``); ``beam_flip=True`` adds a 180 deg rotation
about the sample axis, the ambiguity of zero-order Laue zone patterns.
If two or more members are equally near the axis (within the precision of
``ops``), the nearest member is the one whose sample-frame azimuth is the
smallest. This choice does not depend on the symmetry-equivalent ``q``.
Angles are in degrees, computed in float64 on the device of ``q``. The
Monte Carlo densities and :func:`fit_fibre_spread` work on the CPU.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from scatterem.crystal._fibre_spread import (
    FibreSpreadFit,
    fit_fibre_spread,
    gaussian_fibre_tilt_pdf,
    random_tilt_pdf,
)
from scatterem.rotation import quaternion

__all__ = [
    "FibreSpreadFit",
    "FibreTilt",
    "fibre_tilt",
    "fibre_twist",
    "fit_fibre_spread",
    "gaussian_fibre_tilt_pdf",
    "random_tilt_pdf",
    "twist_angles",
    "twist_difference",
]


def _tol(ops: Tensor) -> float:
    """Tolerance for equal cosines, from the precision of ``ops``."""
    eps = torch.finfo(ops.dtype).eps if ops.is_floating_point() else 0.0
    return max(1e-9, 100.0 * eps)


class FibreTilt(NamedTuple):
    """Tilt of the nearest fibre-family member from the sample axis.

    Parameters
    ----------
    beta_deg : torch.Tensor
        Tilt angle in degrees, shape ``(N,)``, in ``[0, 90]``.
    crystal : torch.Tensor
        That member as a unit vector in the crystal frame, signed so that it
        points to the sample-axis hemisphere, shape ``(N, 3)``.
    sample : torch.Tensor
        The same member in the sample frame, shape ``(N, 3)``.
    """

    beta_deg: Tensor
    crystal: Tensor
    sample: Tensor


def _unit(v: Tensor) -> Tensor:
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def _as_direction(v, like: Tensor) -> Tensor:
    t = torch.as_tensor(v, dtype=torch.float64, device=like.device)
    if t.shape != (3,) or not torch.isfinite(t).all() or float(t.norm()) == 0.0:
        raise ValueError(
            f"a direction must be three finite numbers, not all 0; got {v!r}"
        )
    return t / t.norm()


def _members(direction: Tensor, ops: Tensor) -> Tensor:
    """Unit ``ops @ direction``: one member per operator, duplicates kept."""
    return _unit(torch.einsum("gij,j->gi", ops, direction))


def _angle_deg(u: Tensor, v: Tensor) -> Tensor:
    """Angle between paired vectors (N, 3), well conditioned near 0 deg."""
    s = torch.linalg.vector_norm(torch.linalg.cross(u, v, dim=-1), dim=-1)
    return torch.rad2deg(torch.atan2(s, (u * v).sum(-1)))


def _rotate_onto(v: Tensor, src: Tensor, dst: Tensor) -> Tensor:
    """Rotate ``v`` (N, ..., 3) by the shortest rotation taking ``src`` onto ``dst``."""
    k = torch.cross(src, dst.expand_as(src), dim=-1)
    sn = torch.linalg.vector_norm(k, dim=-1)
    cs = (src * dst).sum(-1)
    k = k / torch.where(sn > 1e-12, sn, torch.ones_like(sn))[..., None]
    k, sn, cs = k[:, None], sn[:, None, None], cs[:, None, None]
    kxv = torch.cross(k.expand_as(v), v, dim=-1)
    return v * cs + kxv * sn + k * (k * v).sum(-1, keepdim=True) * (1 - cs)


def _plane_frame(axis: Tensor) -> tuple[Tensor, Tensor]:
    """Two unit vectors spanning the plane normal to ``axis`` (right-handed)."""
    trial = torch.tensor([1.0, 0.0, 0.0], dtype=axis.dtype, device=axis.device)
    if abs(float(axis @ trial)) > 0.9:
        trial = torch.tensor([0.0, 1.0, 0.0], dtype=axis.dtype, device=axis.device)
    e1 = _unit(trial - (trial @ axis) * axis)
    return e1, torch.linalg.cross(axis, e1)


def fibre_tilt(q: Tensor, direction, ops: Tensor, axis=(0.0, 0.0, 1.0)) -> FibreTilt:
    """Tilt of the nearest member of a direction family from a sample axis.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    axis : sequence of float, optional
        Sample axis of the fibre. Default is sample ``z``.

    Returns
    -------
    FibreTilt
        Tilt angle and the nearest member in the crystal and sample frames.

    Raises
    ------
    ValueError
        If ``direction`` or ``axis`` is not a non-zero 3-vector.
    """
    r = quaternion.to_matrix(q.to(torch.float64))
    d, a = _as_direction(direction, r), _as_direction(axis, r)
    fam = _members(d, ops.to(r))
    a_c = torch.einsum("nji,j->ni", r, a)  # sample axis in the crystal frame
    dots = a_c @ fam.T
    best = dots.abs().max(1, keepdim=True).values
    # members signed to the axis hemisphere, and their sample-frame images
    signed = fam * torch.where(dots < 0, -1.0, 1.0).to(fam)[..., None]
    img = torch.einsum("nij,ngj->ngi", r, signed)
    # ties: take the smallest azimuth, which is the same for every
    # symmetry-equivalent q (the images do not change). An image at azimuth
    # 0 can come out as 2*pi - ulp for one equivalent q and 0 for another,
    # so azimuths within the tolerance of 2*pi count as 0.
    e1, e2 = _plane_frame(a)
    tol = _tol(ops)
    az = torch.atan2(img @ e2, img @ e1) % (2 * math.pi)
    az = torch.where(az > 2 * math.pi - tol, torch.zeros_like(az), az)
    az = torch.where(dots.abs() >= best - tol, az, torch.full_like(az, math.inf))
    k = az.argmin(1)
    member = signed[torch.arange(len(k), device=k.device), k]
    beta = _angle_deg(a_c, member)
    return FibreTilt(beta, member, torch.einsum("nij,nj->ni", r, member))


def twist_angles(
    q: Tensor,
    direction,
    reference,
    ops: Tensor,
    axis=(0.0, 0.0, 1.0),
    *,
    beam_flip=False,
) -> Tensor:
    """All symmetry-equivalent twist angles about the fibre axis.

    For each orientation, every operator that maps ``direction`` onto the
    nearest fibre member ``m`` (:attr:`FibreTilt.crystal`) maps ``reference``
    to a direction perpendicular to ``m``. If no operator gives ``m``
    (opposite polarity), the operators that give ``-m`` are used. After the
    shortest rotation that brings ``m`` onto ``axis``, the azimuth of each
    such direction is one twist angle. These operators are one coset of the
    stabiliser of ``m``, so the angles are one cyclic orbit for any
    ``reference``.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    reference : sequence of float or torch.Tensor
        A crystal direction perpendicular to ``direction``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    axis : sequence of float, optional
        Sample axis of the fibre. Default is sample ``z``.
    beam_flip : bool, optional
        Also count the 180 deg rotation about ``axis`` as equivalent.

    Returns
    -------
    torch.Tensor
        Twist angles in degrees in ``[0, 360)``, shape ``(N, G)`` or
        ``(N, 2G)`` with ``beam_flip``; ``inf`` where an operator does not map
        ``direction`` onto the nearest member (or onto its negative, for
        opposite polarity).

    Raises
    ------
    ValueError
        If ``reference`` is not perpendicular to ``direction``.
    """
    return _twist(q, direction, reference, ops, axis, beam_flip)[0]


def _twist(
    q: Tensor, direction, reference, ops: Tensor, axis, beam_flip: bool
) -> tuple[Tensor, Tensor]:
    """Twist angles as :func:`twist_angles`, and the polarity (+1 or -1)."""
    r = quaternion.to_matrix(q.to(torch.float64))
    d, a = _as_direction(direction, r), _as_direction(axis, r)
    ref = _as_direction(reference, r)
    if abs(float(d @ ref)) > 1e-6:
        raise ValueError("reference must be perpendicular to direction")
    tol = _tol(ops)
    tilt = fibre_tilt(q, d, ops, a)  # before the cast: the tolerance needs ops.dtype
    ops = ops.to(r)
    c = tilt.crystal @ _members(d, ops).T  # cosine to the nearest member
    plus = c > 1.0 - tol
    has_plus = plus.any(1)
    hit = torch.where(has_plus[:, None], plus, c < tol - 1.0)
    v = torch.einsum("nij,gjk,k->ngi", r, ops, ref)  # equivalents in the sample frame
    v = _rotate_onto(v, tilt.sample, a)
    e1, e2 = _plane_frame(a)
    phi = torch.rad2deg(torch.atan2(v @ e2, v @ e1)) % 360.0
    if beam_flip:
        phi, hit = torch.cat([phi, (phi + 180.0) % 360.0], 1), torch.cat([hit, hit], 1)
    phi = torch.where(hit, phi, torch.full_like(phi, math.inf))
    return phi, torch.where(has_plus, 1, -1)


def fibre_twist(
    q: Tensor,
    direction,
    reference,
    ops: Tensor,
    axis=(0.0, 0.0, 1.0),
    *,
    beam_flip=False,
) -> Tensor:
    """Canonical twist about the fibre axis: the smallest equivalent angle.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    reference : sequence of float or torch.Tensor
        A crystal direction perpendicular to ``direction``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    axis : sequence of float, optional
        Sample axis of the fibre. Default is sample ``z``.
    beam_flip : bool, optional
        Also count the 180 deg rotation about ``axis`` as equivalent.

    Returns
    -------
    torch.Tensor
        Twist in degrees, shape ``(N,)``. For a cyclic set of equivalents of
        period ``p`` (e.g. 120 deg for ``[111]`` in ``m-3``, 60 deg with
        ``beam_flip``) this is the twist modulo ``p``.
    """
    phi = twist_angles(q, direction, reference, ops, axis, beam_flip=beam_flip)
    return phi.min(1).values


def twist_difference(
    q1: Tensor,
    q2: Tensor,
    direction,
    reference,
    ops: Tensor,
    axis=(0.0, 0.0, 1.0),
    *,
    beam_flip=False,
) -> Tensor:
    """Smallest rotation about the fibre axis between paired orientations.

    Parameters
    ----------
    q1, q2 : torch.Tensor
        Paired orientations ``(w, x, y, z)``, crystal to sample, ``(N, 4)``.
    direction : sequence of float or torch.Tensor
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    reference : sequence of float or torch.Tensor
        A crystal direction perpendicular to ``direction``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    axis : sequence of float, optional
        Sample axis of the fibre. Default is sample ``z``.
    beam_flip : bool, optional
        Also count the 180 deg rotation about ``axis`` as equivalent.

    Returns
    -------
    torch.Tensor
        Twist difference in degrees in ``[0, 180]``, shape ``(N,)``. It
        ignores the tilts; combine with :func:`fibre_tilt` for near-fibre
        crystals. ``inf`` for opposite polarity: one nearest member is
        ``[uvw]``, the other ``[-u-v-w]``, and no operator relates them
        (e.g. ``[111]`` in ``m-3``).
    """
    p1, pol1 = _twist(q1, direction, reference, ops, axis, beam_flip)
    p2, pol2 = _twist(q2, direction, reference, ops, axis, beam_flip)
    p2 = p2.min(1).values
    dd = (p1 - p2[:, None]).abs() % 360.0
    dd = torch.minimum(dd, 360.0 - dd)
    dd = torch.where(torch.isfinite(p1), dd, torch.full_like(dd, math.inf)).min(1)
    return torch.where(pol1 == pol2, dd.values, torch.full_like(dd.values, math.inf))

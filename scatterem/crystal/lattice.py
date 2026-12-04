"""Lattice geometry: bases, reciprocal bases, zone-axis frames and d-spacings.

Conventions (spec C9):

* Lengths are in Angstrom. Reciprocal vectors are crystallographic,
  ``|g| = 1/d_hkl`` [1/Angstrom], with **no** 2*pi (the 2*pi lives only in
  phase factors ``exp(2*pi*i g.r)``).
* A basis (``cell``) is a (3, 3) tensor whose **rows** are the real-space
  lattice vectors a, b, c. The rows of the reciprocal basis ``lat_inv``
  satisfy ``a_i . b_j = delta_ij``.
* Row vectors throughout: ``r = frac @ cell`` and ``g = hkl @ lat_inv``.
* Lattice geometry is computed in float64 where the caller passes float64.
  The torch functions keep the dtype and device of their input; the
  exception is :func:`as_basis`, which always returns a CPU float64 tensor.

Functions:

- :func:`as_basis`: a (3, 3) basis from three lengths, a matrix, or an object
  with a ``.cell`` (a ``Phase``) or ``.sides`` (an ``AtomSet``).
- :func:`metric_tensor`, :func:`reciprocal_basis`, :func:`reciprocal_vectors`.
- :func:`direction_to_cartesian` and :func:`zone_axis_frame`: the beam frame
  of a zone axis.
- :func:`angle_between_planes` and :func:`angle_between_directions`: angles
  in a general cell.
- :func:`cubic_d_spacings`: the allowed reflection families of a cubic lattice.
- :func:`reduce_indices`: divide integer indices by their common factor.


References
----------
- [1] U. Shmueli (ed.), *International Tables for Crystallography*, Vol. B,
  ch. 1.1 "Reciprocal space in crystallography", 3rd ed., 2008.
- [2] M. De Graef, *Introduction to Conventional Transmission Electron
  Microscopy*, Cambridge University Press, 2003, ch. 1.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from scatterem._full_precision import full_precision_matmul

__all__ = [
    "angle_between_directions",
    "angle_between_planes",
    "as_basis",
    "cubic_d_spacings",
    "direction_to_cartesian",
    "metric_tensor",
    "reciprocal_basis",
    "reciprocal_vectors",
    "reduce_indices",
    "zone_axis_frame",
]

_CENTERING_RULES = {
    "P": lambda h, k, m: True,
    "I": lambda h, k, m: (h + k + m) % 2 == 0,
    "F": lambda h, k, m: len({h % 2, k % 2, m % 2}) == 1,
}


def metric_tensor(cell: Tensor) -> Tensor:
    """Metric tensor ``G = cell @ cell^T`` of a basis.

    Parameters
    ----------
    cell : Tensor
        Shape ``(3, 3)``. Real-space basis; **rows** are the lattice vectors
        [Angstrom].

    Returns
    -------
    Tensor
        Shape ``(3, 3)``. ``G[i, j] = a_i . a_j`` [Angstrom^2].
    """
    return cell @ cell.transpose(-1, -2)


def reciprocal_basis(cell: Tensor) -> tuple[Tensor, Tensor]:
    """Reciprocal basis and cell volume from a real-space cell.

    Parameters
    ----------
    cell : Tensor
        Shape ``(3, 3)``.
        Real-space lattice; **rows** are the cell edge vectors [Angstrom].

    Returns
    -------
    lat_inv : Tensor
        Shape ``(3, 3)``.
        Reciprocal lattice; rows are the reciprocal basis vectors [1/Angstrom]
        in the crystallographic (no-2*pi) convention, ``cell @ lat_inv.T = I``.
    volume : Tensor, scalar
        Unit-cell volume ``|det(cell)|`` [Angstrom^3].
    """
    metric = metric_tensor(cell)
    lat_inv = torch.linalg.solve(metric, cell)  # = inv(cell cell^T) @ cell
    volume = torch.det(cell).abs()
    return lat_inv, volume


def reciprocal_vectors(hkl: Tensor, lat_inv: Tensor, *, full_precision: bool) -> Tensor:
    """Cartesian reciprocal vectors ``g = hkl @ lat_inv`` [1/Angstrom].

    Parameters
    ----------
    hkl : Tensor
        Shape ``(N, 3)``. Miller indices, already cast to the dtype of
        `lat_inv` (the caller chooses the cast).
    lat_inv : Tensor
        Shape ``(3, 3)``. Reciprocal basis rows, from :func:`reciprocal_basis`.
    full_precision : bool
        Keyword only, no default: each call site states its choice. If True,
        compute the product with
        :func:`~scatterem._full_precision.full_precision_matmul`, which keeps
        float32 products exact under a reduced float32 matmul precision. If
        False, use a plain ``@``. For float32 input, a plain ``@`` depends on
        ``torch.get_float32_matmul_precision()``; for float64 the two
        choices give the same bits.

    Returns
    -------
    Tensor
        Shape ``(N, 3)``. The reciprocal vectors, no 2*pi.
    """
    if full_precision:
        return full_precision_matmul(hkl, lat_inv)
    return hkl @ lat_inv


def as_basis(cell: Any) -> Tensor:
    """Real-space basis (3, 3) [Angstrom], float64, from a cell description.

    Parameters
    ----------
    cell : array_like or object
        One of

        * three edge **lengths**: the rectangular box of
          :class:`~scatterem.physics.atom_set.AtomSet`, expanded to a
          diagonal basis;
        * a full ``(3, 3)`` matrix whose **rows** are the cell edge vectors:
          the general-cell path used by CIF-derived phases;
        * a :class:`~scatterem.crystal.phase.Phase` (its ``cell``) or an
          ``AtomSet`` (its ``sides``).

    Returns
    -------
    Tensor
        Shape ``(3, 3)``, float64, on the CPU. Rows are the lattice vectors.

    Raises
    ------
    ValueError
        If the cell is neither three lengths nor a (3, 3) matrix.

    Notes
    -----
    The cell goes through ``numpy.asarray``, so a tensor cell must be on the
    CPU and must not require grad. A CUDA tensor raises ``TypeError`` and a
    tensor with ``requires_grad=True`` raises ``RuntimeError`` (numpy
    conversion). Move or detach the cell first.
    """
    from scatterem.crystal.phase import Phase

    if isinstance(cell, Phase):
        held = cell.cell
    else:
        held = getattr(cell, "sides", cell)
    uc = np.asarray(held, dtype=np.float64).copy()
    if uc.shape == (3, 3):
        return torch.as_tensor(uc, dtype=torch.float64)
    flat = uc.reshape(-1)
    if flat.size != 3:
        raise ValueError(
            "cell must be 3 edge lengths or a (3, 3) matrix of edge "
            f"vectors, got shape {tuple(uc.shape)}."
        )
    return torch.diag(torch.as_tensor(flat, dtype=torch.float64))


def direction_to_cartesian(
    cell: Tensor, vec: Tensor | Sequence[float], lattice: bool = True
) -> Tensor:
    """Map a (..., 3) direction to Cartesian coordinates.

    Parameters
    ----------
    cell : Tensor
        Shape ``(3, 3)``. Real-space basis (rows = edge vectors).
    vec : Tensor or sequence of float
        Shape ``(..., 3)``. The direction.
    lattice : bool, optional
        If True (default), `vec` holds lattice coordinates and the result is
        ``cell^T @ v`` (``v @ cell`` for row vectors). If False, `vec` is
        already Cartesian and is returned as a tensor.

    Returns
    -------
    Tensor
        Shape ``(..., 3)``. The Cartesian direction, in the dtype and on the
        device of `cell`.
    """
    vec = torch.as_tensor(vec, dtype=cell.dtype, device=cell.device)
    if lattice:
        return vec @ cell  # (cell^T @ v)^T for row vectors == v @ cell
    return vec


def _normalize(v: Tensor, dim: int = -1, eps: float = 1e-30) -> Tensor:
    return v / v.norm(dim=dim, keepdim=True).clamp_min(eps)


def zone_axis_frame(
    cell: Tensor,
    zone_axis: Sequence[float],
    *,
    proj_x: Sequence[float] | None = None,
    foil_normal: Sequence[float] | None = None,
    lattice: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build the orientation triad from a zone axis (+ optional in-plane x, foil normal).

    Parameters
    ----------
    cell : Tensor
        Shape ``(3, 3)``.
        Real-space cell (rows = edge vectors).
    zone_axis : array_like
        Beam direction as a 3-vector. Lattice (Miller) indices if ``lattice`` else Cartesian.
    proj_x : array_like, optional
        3-vector direction placed along the detector x-axis. If omitted a stable default
        orthogonal to the zone axis is chosen.
    foil_normal : array_like, optional
        Specimen foil normal (a 3-vector). Defaults to the zone axis.
    lattice : bool
        Whether ``zone_axis`` / ``proj_x`` / ``foil_normal`` are given in lattice
        (Miller) coordinates (True) or Cartesian (False).

    Returns
    -------
    R : Tensor
        Shape ``(3, 3)``.
        Orientation matrix, columns ``[x_hat | y_hat | z_hat]`` (right-handed).
    z_hat : Tensor
        Shape ``(3,)``.
        Beam direction unit vector (== ``R[:, 2]``), Cartesian.
    n_hat : Tensor
        Shape ``(3,)``.
        Foil-normal unit vector, Cartesian.
    """
    z = _normalize(direction_to_cartesian(cell, zone_axis, lattice))

    if proj_x is not None:
        x = direction_to_cartesian(cell, proj_x, lattice)
    else:
        # Stable fallback: pick an axis not parallel to z.
        if float(z[2].detach().abs()) > 1.0 - 1e-6:
            x = torch.tensor([0.0, 1.0, 0.0], dtype=cell.dtype, device=cell.device)
        else:
            x = torch.tensor([0.0, 0.0, -1.0], dtype=cell.dtype, device=cell.device)

    y = torch.linalg.cross(z, x)
    x = torch.linalg.cross(y, z)
    x, y = _normalize(x), _normalize(y)
    R = torch.stack([x, y, z], dim=1)  # columns

    if foil_normal is not None:
        n_hat = _normalize(direction_to_cartesian(cell, foil_normal, lattice))
    else:
        n_hat = z
    return R, z, n_hat


def _float64_inputs(
    a: Tensor | Sequence[Any], b: Tensor | Sequence[Any] | None, cell: Tensor
) -> tuple[Tensor, Tensor, Tensor, torch.dtype]:
    """Cast the index arrays and the cell to float64 on the cell's device.

    Returns ``(a, b, cell)`` in float64 and the output dtype (the cell dtype
    promoted to at least float32, convention C6). ``b`` may be None; then
    the second output is ``a``.
    """
    cell = torch.as_tensor(cell)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {tuple(cell.shape)}")
    out_dtype = torch.promote_types(cell.dtype, torch.float32)
    work = cell.to(torch.float64)
    ta = torch.as_tensor(a, device=cell.device).to(torch.float64)
    tb = ta if b is None else torch.as_tensor(b, device=cell.device).to(torch.float64)
    if ta.shape[-1:] != (3,) or tb.shape[-1:] != (3,):
        raise ValueError(
            "indices need a last axis of length 3, got shapes "
            f"{tuple(ta.shape)} and {tuple(tb.shape)}"
        )
    return ta, tb, work, out_dtype


def _vector_angle(u: Tensor, v: Tensor, antipodal: bool) -> Tensor:
    """Angle between Cartesian vectors ``(..., 3)`` by the atan2 form."""
    u, v = torch.broadcast_tensors(u, v)
    sin = torch.linalg.vector_norm(torch.linalg.cross(u, v), dim=-1)
    cos = (u * v).sum(-1)
    angle = torch.atan2(sin, cos)
    if antipodal:
        angle = torch.minimum(angle, math.pi - angle)
    return angle


def angle_between_planes(
    hkl1: Tensor | Sequence[Any],
    hkl2: Tensor | Sequence[Any],
    cell: Tensor,
    *,
    antipodal: bool = False,
) -> Tensor:
    """Angle between the normals of two lattice planes, in radians.

    The normals are the reciprocal vectors ``g = hkl @ lat_inv``. The result
    equals the metric-tensor form ``cos = h1 G* h2 / (|g1| |g2|)`` with the
    reciprocal metric ``G*`` ([1]), but uses ``atan2(|g1 x g2|, g1 . g2)``,
    which stays accurate for small angles (convention C6).

    Parameters
    ----------
    hkl1, hkl2 : Tensor or array_like
        Shape ``(..., 3)``. Miller indices; integer or real. The two shapes
        broadcast.
    cell : Tensor
        Shape ``(3, 3)``. Real-space basis; rows are the lattice vectors
        [Angstrom].
    antipodal : bool, optional
        If True, treat a plane and its opposite normal as the same
        (``min(angle, pi - angle)``, range ``[0, pi/2]``). Default False:
        the angle between the two normals, range ``[0, pi]``.

    Returns
    -------
    Tensor
        Shape: the broadcast shape without the last axis. Radians. The arithmetic
        is float64; the dtype is the cell dtype promoted to at least float32,
        on the cell's device. Differentiable in the cell and in real indices.
        A zero index vector gives the angle 0.

    Raises
    ------
    ValueError
        If the cell is not ``(3, 3)`` or an index array has no last axis of
        length 3.
    """
    h1, h2, work, out_dtype = _float64_inputs(hkl1, hkl2, cell)
    lat_inv, _ = reciprocal_basis(work)
    return _vector_angle(h1 @ lat_inv, h2 @ lat_inv, antipodal).to(out_dtype)


def angle_between_directions(
    uvw1: Tensor | Sequence[Any],
    uvw2: Tensor | Sequence[Any],
    cell: Tensor,
    *,
    antipodal: bool = False,
) -> Tensor:
    """Angle between two lattice directions [uvw], in radians.

    The directions are the real-space vectors ``r = uvw @ cell``. The result
    equals the metric-tensor form ``cos = u1 G u2 / (|r1| |r2|)`` ([1]), by
    the atan2 form (convention C6).

    Parameters
    ----------
    uvw1, uvw2 : Tensor or array_like
        Shape ``(..., 3)``. Direction indices; integer or real. The two
        shapes broadcast.
    cell : Tensor
        Shape ``(3, 3)``. Real-space basis; rows are the lattice vectors
        [Angstrom].
    antipodal : bool, optional
        If True, treat a direction and its opposite as the same (range
        ``[0, pi/2]``). Default False (range ``[0, pi]``).

    Returns
    -------
    Tensor
        Shape: the broadcast shape without the last axis. Radians, with the
        dtype and device rules of :func:`angle_between_planes`.

    Raises
    ------
    ValueError
        If the cell is not ``(3, 3)`` or an index array has no last axis of
        length 3.
    """
    u1, u2, work, out_dtype = _float64_inputs(uvw1, uvw2, cell)
    return _vector_angle(u1 @ work, u2 @ work, antipodal).to(out_dtype)


def cubic_d_spacings(
    a: float, *, centering: str = "F", d_min: float = 1.0, max_index: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """The allowed reflection families of a cubic lattice and their d-spacings.

    Parameters
    ----------
    a : float
        Lattice constant, in angstroms.
    centering : {"F", "I", "P"}, optional
        Face-centred (all indices even or all odd), body-centred
        (``h + k + l`` even) or primitive. Default ``"F"``.
    d_min : float, optional
        Smallest d-spacing kept, in angstroms. Default 1.0.
    max_index : int, optional
        Largest Miller index searched. Default 12.

    Returns
    -------
    hkl : numpy.ndarray
        ``(n, 3)`` integer family representatives ``h >= k >= l >= 0``.
    d : numpy.ndarray
        ``(n,)`` d-spacings in angstroms, in descending order.

    Raises
    ------
    ValueError
        If ``centering`` is not one of ``"F"``, ``"I"``, ``"P"``.
    """
    if centering not in _CENTERING_RULES:
        raise ValueError(f"centering must be 'F', 'I' or 'P', got {centering!r}")
    allowed = _CENTERING_RULES[centering]
    # (h, k, m) is the Miller triple (h, k, l); l reads as 1
    families = [
        (h, k, m)
        for h, k, m in itertools.product(range(max_index + 1), repeat=3)
        if h >= k >= m and h > 0 and allowed(h, k, m)
    ]
    d = a / np.sqrt([h * h + k * k + m * m for h, k, m in families])
    keep = d >= d_min
    order = np.lexsort((np.arange(keep.sum()), -d[keep]))
    return np.asarray(families)[keep][order], d[keep][order]


def reduce_indices(nums: list[int] | NDArray[np.integer]) -> NDArray[np.int64]:
    """Divide a sequence of integers by their greatest common divisor.

    Parameters
    ----------
    nums : sequence of int
        The integers; at least one must be non-zero.

    Returns
    -------
    numpy.ndarray
        ``nums // gcd(nums)``, as int64.
    """
    values = np.asarray(nums, dtype=np.int64)
    divisor = math.gcd(*(int(v) for v in values))
    return values // max(divisor, 1)

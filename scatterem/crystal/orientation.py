"""Orientations with crystal symmetry: misorientations, disorientations, means.

Symmetry acts on the crystal side: an orientation ``g`` (crystal -> sample)
and ``g @ s`` for a symmetry operator ``s`` are the same orientation.

- :func:`misorientation_deg_sym` reduces the misorientation by any operator
  stack (for example a Laue group from
  :func:`scatterem.crystal.symmetry.laue_group`).
- The functions named ``*_cubic*`` and :func:`disorientation_axis_angle` use
  the 24 proper rotations of the cubic group, which
  :func:`cubic_symmetry_ops` returns: :func:`misorientation_cubic_deg`,
  :func:`nearest_neighbour_cubic_deg`, :func:`mean_cubic`.

The two misorientations differ in their formula (``atan2`` against
``arccos``) and output dtype, so they differ in the last bits. They stay
separate.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import Tensor

from scatterem.rotation import quaternion
from scatterem.rotation.quaternion import to_matrix

__all__ = [
    "cubic_symmetry_ops",
    "disorientation_axis_angle",
    "mean_cubic",
    "misorientation_cubic_deg",
    "misorientation_deg_sym",
    "nearest_neighbour_cubic_deg",
]


_CUBIC_OPS_CACHE: dict = {}


def cubic_symmetry_ops(
    dtype=torch.float64, device: torch.device | str = "cpu", *, proper_only: bool = True
) -> torch.Tensor:
    """Return the 24 proper rotations of the cubic point group (m-3m).

    With ``proper_only=False`` returns all 48 signed permutation matrices,
    including the improper ones — useful only for testing whether a
    misindexing is a mirror, since a reflection is not a rotation.

    Parameters
    ----------
    dtype : torch.dtype, optional
        Output dtype. Default is ``torch.float64``.
    device : torch.device or str, optional
        Output device. Default is ``"cpu"``.
    proper_only : bool, optional
        If True (the default), return only the 24 matrices with
        ``det = +1``. If False, return all 48 signed permutation matrices.

    Returns
    -------
    torch.Tensor
        Signed permutation matrices with shape ``(24, 3, 3)``, or
        ``(48, 3, 3)`` with ``proper_only=False``.
    """
    key = (proper_only,)
    if key not in _CUBIC_OPS_CACHE:
        ops = []
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                m = torch.zeros(3, 3, dtype=torch.float64)
                for row, col in enumerate(perm):
                    m[row, col] = signs[row]
                if proper_only and torch.det(m) <= 0:
                    continue
                ops.append(m)
        with torch.inference_mode(False):  # never cache an inference tensor
            _CUBIC_OPS_CACHE[key] = torch.stack(ops)
    return _CUBIC_OPS_CACHE[key].to(dtype=dtype, device=device)


def misorientation_cubic_deg(
    q1: torch.Tensor,
    q2: torch.Tensor,
    *,
    chunk: int = 8192,
    proper_only: bool = True,
) -> torch.Tensor:
    """Return the cubic (m-3m) symmetry-reduced misorientation angle in degrees.

    Symmetry is applied in the **crystal** frame — ``min_O angle(R1^T R2 O)`` —
    which is the correct reduction; applying it in the lab frame inflates every
    angle and is a mistake this project has made before.

    Computed in float64 internally and reduced with the well-conditioned
    ``atan2`` form, so the result does not depend on
    ``torch.get_float32_matmul_precision()``. Accuracy is ~1e-6 deg; the naive
    ``arccos(max_O (tr - 1) / 2)`` in float32 is unusable below ~1 deg and
    returns exactly 0 there. Returns the input floating dtype.

    Parameters
    ----------
    q1 : torch.Tensor
        Quaternions ``(w, x, y, z)`` with shape ``(..., 4)``.
    q2 : torch.Tensor
        Quaternions ``(w, x, y, z)`` with shape ``(..., 4)``, broadcastable
        with `q1`.
    chunk : int, optional
        Number of quaternion pairs reduced at once. Default is 8192.
    proper_only : bool, optional
        If True (the default), reduce over the 24 proper rotations. If False,
        reduce over all 48 signed permutation matrices.

    Returns
    -------
    torch.Tensor
        Misorientation angle in degrees, broadcast shape of `q1` and `q2`
        without the trailing quaternion axis, in the input floating dtype
        (at least float32).
    """
    q1, q2 = torch.broadcast_tensors(q1, q2)
    out_dtype = torch.promote_types(q1.dtype, torch.float32)
    shape = q1.shape[:-1]
    a = q1.reshape(-1, 4).to(torch.float64)
    b = q2.reshape(-1, 4).to(torch.float64)
    ops = cubic_symmetry_ops(torch.float64, a.device, proper_only=proper_only)
    n = a.shape[0]
    out = torch.empty(n, dtype=torch.float64, device=a.device)
    root2 = math.sqrt(2.0)
    for i in range(0, n, chunk):
        r1 = to_matrix(a[i : i + chunk])
        r2 = to_matrix(b[i : i + chunk])
        d = torch.einsum("nji,njk->nik", r1, r2)  # R1^T R2
        d = torch.einsum("nij,ojk->noik", d, ops)  # (n, |ops|, 3, 3)
        tr = d.diagonal(dim1=-2, dim2=-1).sum(-1)
        sin = (d - d.transpose(-1, -2)).flatten(-2).norm(dim=-1) / (2 * root2)
        out[i : i + chunk] = torch.atan2(sin, (tr - 1) * 0.5).min(dim=1).values
    return torch.rad2deg(out).reshape(shape).to(out_dtype)


def misorientation_deg_sym(q1: Tensor, q2: Tensor, ops: Tensor) -> Tensor:
    """Compute the symmetry-reduced misorientation between quaternion batches.

    Only ``q2``'s crystal-frame equivalents are searched (candidates
    ``r1^T @ r2 @ op``), which is the complete equivalence when comparing two
    orientations of the SAME crystal (a match against its ground truth). It
    is NOT the two-sided double-coset search needed for the grain-boundary
    disorientation between two symmetric grains.

    Parameters
    ----------
    q1 : torch.Tensor
        Quaternions ``(w, x, y, z)`` of shape ``(N, 4)``, crystal to frame.
    q2 : torch.Tensor
        Quaternions ``(w, x, y, z)`` of shape ``(N, 4)``, crystal to frame.
    ops : torch.Tensor
        Crystal-side proper rotations of shape ``(M, 3, 3)``, e.g. from
        :func:`~scatterem.crystal.symmetry.laue_group`.

    Returns
    -------
    torch.Tensor
        Misorientation angles in degrees, shape ``(N,)``, float32.
    """
    r1 = quaternion.to_matrix(q1).to(torch.float64)
    r2 = quaternion.to_matrix(q2).to(torch.float64)
    # laue_group builds on the CPU whatever device the quaternions are on
    ops = ops.to(dtype=r1.dtype, device=r1.device)
    # candidate misorientation matrices: r1^T @ r2 @ op for every op
    m = torch.einsum("nji,njk,mkl->nmil", r1, r2, ops)
    tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosang = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cosang)).min(dim=1).values.float()


def nearest_neighbour_cubic_deg(
    q: Tensor, device: str | torch.device = "cpu"
) -> Tensor:
    """Return the cubic misorientation of each orientation to its nearest neighbour.

    Parameters
    ----------
    q : torch.Tensor
        Quaternions ``(w, x, y, z)`` of shape ``(n, 4)``.
    device : str or torch.device, optional
        Where the pairwise misorientations are computed. Default ``"cpu"``.

    Returns
    -------
    torch.Tensor
        ``(n,)`` angles in degrees on the CPU, in the default float dtype:
        for each row, the smallest :func:`misorientation_cubic_deg` to any
        other row. The pairs are computed in blocks of 500 rows.
    """
    n = len(q)
    mins = torch.empty(n)
    qd = q.to(device)
    for a in range(0, n, 500):
        b = min(a + 500, n)
        dd = misorientation_cubic_deg(
            qd[a:b, None, :].expand(b - a, n, 4).reshape(-1, 4),
            qd[None, :, :].expand(b - a, n, 4).reshape(-1, 4),
        ).reshape(b - a, n)
        dd[torch.arange(b - a), torch.arange(a, b)] = 1e9
        mins[a:b] = dd.min(1).values.cpu()
    return mins


def _sym_quats() -> Tensor:
    return quaternion.from_matrix(cubic_symmetry_ops(torch.float32, "cpu")).float()


def _nearest_equiv(q: Tensor, ref: Tensor) -> Tensor:
    """Each quaternion's cubic equivalent nearest to ``ref``, sign-aligned."""
    e = quaternion.multiply(q[:, None, :], _sym_quats()[None].to(q.device))
    d = (e * ref[None, None, :]).sum(-1)
    k = d.abs().argmax(1)
    ar = torch.arange(len(q))
    s = torch.sign(d[ar, k])
    s[s == 0] = 1
    return e[ar, k] * s[:, None]


def mean_cubic(q: Tensor, ref: Tensor | None = None, passes: int = 2) -> Tensor:
    """Return the cubic-symmetry-aware mean of quaternions within a few tens of degrees.

    Each pass replaces every quaternion by its cubic equivalent nearest to the
    current mean (``q @ s``, sign-aligned), averages and normalises. The
    equivalents use the 24 operators of :func:`cubic_symmetry_ops` as float32
    quaternions; at an exact tie the first operator in that order wins.

    Parameters
    ----------
    q : torch.Tensor
        ``(n, 4)`` quaternions ``(w, x, y, z)``.
    ref : torch.Tensor, optional
        Starting reference ``(4,)``; ``q[0]`` by default.
    passes : int, optional
        Re-reference passes. Default 2.

    Returns
    -------
    torch.Tensor
        ``(4,)`` unit quaternion.
    """
    m = q[0] if ref is None else ref
    for _ in range(passes):
        m = _nearest_equiv(q, m).mean(0)
        m = m / torch.linalg.vector_norm(m)
    return m


def disorientation_axis_angle(qa: Tensor, qb: Tensor) -> tuple[Tensor, Tensor]:
    """Return the minimal-angle cubic disorientation between quaternion rows.

    The angle is the one-sided minimum over the 24 cubic operators of
    ``angle(Ra^T Rb O)`` (``arccos`` form, float64). The axis is that of the
    minimising ``Ra^T Rb O`` in the crystal frame of `qa`, not reduced into a
    fundamental sector; at an exact tie the first operator in
    :func:`cubic_symmetry_ops` order wins.

    Parameters
    ----------
    qa : torch.Tensor
        ``(n, 4)`` quaternions ``(w, x, y, z)``.
    qb : torch.Tensor
        ``(n, 4)`` quaternions ``(w, x, y, z)``.

    Returns
    -------
    tuple of torch.Tensor
        Angle ``(n,)`` in degrees and unit axis ``(n, 3)`` in ``qa``'s frame,
        both float32.
    """
    ra = quaternion.to_matrix(qa.double())
    rb = quaternion.to_matrix(qb.double())
    ops = cubic_symmetry_ops(torch.float64, qa.device)
    mo = torch.einsum("nik,okl->noil", torch.einsum("nji,njk->nik", ra, rb), ops)
    tr = mo.diagonal(dim1=-2, dim2=-1).sum(-1)
    ang = torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1)))
    k = ang.argmin(1)
    ar = torch.arange(len(qa))
    mk = mo[ar, k]
    ax = torch.stack(
        [
            mk[:, 2, 1] - mk[:, 1, 2],
            mk[:, 0, 2] - mk[:, 2, 0],
            mk[:, 1, 0] - mk[:, 0, 1],
        ],
        1,
    )
    ax = ax / torch.linalg.vector_norm(ax, dim=1, keepdim=True).clamp_min(1e-12)
    return ang[ar, k].float(), ax.float()

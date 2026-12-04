"""Convert orientations between py4DSTEM's convention and scatterem's.

py4DSTEM's ``orientation.matrix`` must be **transposed** to be read as
scatterem's crystal-to-lab rotation. Both head-to-head comparisons
established this the hard way, by an absolute test that does not assume
either library is right: take a rotation, predict which reflections it
excites, and ask what fraction of predicted spots have a measured peak
nearby. On the AuAgPd nanowire that gave

===========================  ==========
orientations                 recall
===========================  ==========
scatterem                    23.8%
py4DSTEM, transposed         22.9%
py4DSTEM, as-is              5.5%
random rotations (control)   3.2%
===========================  ==========

Read as-is, py4DSTEM barely beats a random rotation; transposed, the two
libraries explain the data equally well. That evidence lived only in
internal validation notes and had to be rediscovered by anyone comparing
the two.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.rotation import quaternion
from scatterem.rotation.matrix import check_rotation

__all__ = ["py4dstem_matrix_to_quaternion", "quaternion_to_py4dstem_matrix"]


def _as_rotation_batch(matrix) -> tuple[Tensor, bool]:
    """Validate a rotation matrix (or batch) and report whether it was single."""
    m = torch.as_tensor(matrix, dtype=torch.float64)
    single = m.ndim == 2
    if single:
        m = m[None]
    if m.ndim != 3 or m.shape[-2:] != (3, 3):
        raise ValueError(
            f"expected a 3x3 matrix or a (N, 3, 3) batch, got {tuple(m.shape)}"
        )
    # torch.allclose(m @ m.T, I, atol=1e-6) and the same on det (rtol 1e-5)
    check_rotation(m.mT, tol=1e-6, rtol=1e-5)
    return m, single


def py4dstem_matrix_to_quaternion(matrix) -> Tensor:
    """Read a py4DSTEM ``orientation.matrix`` as a scatterem quaternion.

    Parameters
    ----------
    matrix : array-like
        Orientation matrix from py4DSTEM, ``(3, 3)`` or a ``(N, 3, 3)``
        batch.
        NumPy arrays are accepted, which is how py4DSTEM hands them over.

    Returns
    -------
    torch.Tensor
        Crystal-to-lab quaternions ``(w, x, y, z)``, shape ``(4,)`` or
        ``(N, 4)``, float32 -- what :func:`match_orientations` returns and
        :func:`refine_orientations` and
        :func:`~scatterem.crystal.orientation.misorientation_deg_sym` expect.

    Raises
    ------
    ValueError
        If the input is not shaped like a rotation, or is not a proper
        orthonormal rotation.

    Examples
    --------
    >>> import torch
    >>> q = py4dstem_matrix_to_quaternion(torch.eye(3))
    >>> q.shape
    torch.Size([4])
    """
    m, single = _as_rotation_batch(matrix)
    quats = quaternion.from_matrix(m.transpose(-2, -1)).float()
    return quats[0] if single else quats


def quaternion_to_py4dstem_matrix(quats: Tensor) -> Tensor:
    """Write a scatterem quaternion in py4DSTEM's matrix convention.

    The inverse of :func:`py4dstem_matrix_to_quaternion`; use it to hand our
    orientations to py4DSTEM code, or to build a py4DSTEM-convention fixture
    from a known orientation.

    Parameters
    ----------
    quats : torch.Tensor
        Crystal-to-lab quaternions ``(w, x, y, z)``, shape ``(4,)`` or
        ``(N, 4)``.

    Returns
    -------
    torch.Tensor
        Orientation matrices in py4DSTEM's convention, shape ``(3, 3)`` or
        ``(N, 3, 3)``, float64.

    Examples
    --------
    >>> import torch
    >>> m = quaternion_to_py4dstem_matrix(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    >>> bool(torch.allclose(m, torch.eye(3, dtype=m.dtype)))
    True
    """
    q = torch.as_tensor(quats, dtype=torch.float64)
    single = q.ndim == 1
    if single:
        q = q[None]
    if q.ndim != 2 or q.shape[-1] != 4:
        raise ValueError(
            f"expected a (4,) quaternion or a (N, 4) batch, got {tuple(q.shape)}"
        )
    matrices = quaternion.to_matrix(q).transpose(-2, -1)
    return matrices[0] if single else matrices

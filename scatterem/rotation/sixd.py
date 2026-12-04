"""The continuous 6D rotation representation (Zhou et al., CVPR 2019).

The 6D vector is the first two COLUMNS of the rotation matrix, as
``[c0; c1]``. It is continuous, so it is the parameterization of choice for
gradient-based orientation refinement. :func:`to_matrix` rebuilds the third
column by Gram-Schmidt and a cross product.
"""

from __future__ import annotations

import torch

from scatterem.rotation import quaternion

__all__ = ["from_matrix", "to_matrix", "to_quaternion"]


def to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert a continuous 6D rotation representation to a rotation matrix.

    Uses the Gram-Schmidt procedure of Zhou et al. (CVPR 2019) to build an
    orthonormal frame from the two (not-necessarily-orthogonal) input vectors.

    Parameters
    ----------
    d6 : torch.Tensor
        6D rotation representation with shape ``(..., 6)``.

    Returns
    -------
    torch.Tensor
        Rotation matrices with shape ``(..., 3, 3)``.
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(
        a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1
    )
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def from_matrix(m: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix to the continuous 6D representation.

    Takes the first two columns of the matrix, column-major (Zhou et al.,
    CVPR 2019).

    Parameters
    ----------
    m : torch.Tensor
        Rotation matrices with shape ``(..., 3, 3)``.

    Returns
    -------
    torch.Tensor
        6D rotation representation with shape ``(..., 6)``.
    """
    return m[..., :, :2].transpose(-1, -2).reshape(*m.shape[:-2], 6)


def to_quaternion(d6: torch.Tensor) -> torch.Tensor:
    """Convert a continuous 6D rotation representation to quaternions.

    This is ``quaternion.from_matrix(to_matrix(d6))``, the same two calls in
    the same order, so its bits equal that composition.

    Parameters
    ----------
    d6 : torch.Tensor
        6D rotation representation with shape ``(..., 6)``.

    Returns
    -------
    torch.Tensor
        Unit quaternions ``(w, x, y, z)`` with shape ``(..., 4)``, with
        ``w >= 0``.
    """
    return quaternion.from_matrix(to_matrix(d6))

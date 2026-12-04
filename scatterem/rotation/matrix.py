"""Rotation matrices: elementary rotations, validation and projection to SO(3).

:func:`check_rotation` validates rotations for most of the library; each
caller passes its own tolerance.

Rotations are active and act on column vectors (``R @ v``). Matrices have the
shape ``(..., 3, 3)``, batch first.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem._full_precision import full_precision_matmul

__all__ = ["check_rotation", "elementary", "orthonormality_error", "project_to_so3"]

_AXES = ("x", "y", "z")


def elementary(axis: str, angle: Tensor) -> Tensor:
    """Return the active, counter-clockwise rotation about a coordinate axis.

    Parameters
    ----------
    axis : str
        ``"x"``, ``"y"`` or ``"z"``.
    angle : Tensor
        Rotation angles in radians, any shape ``[...]``.

    Returns
    -------
    Tensor
        Matrices with shape ``[..., 3, 3]`` and the dtype of `angle`. For
        ``"z"`` the matrix is ``[[c, -s, 0], [s, c, 0], [0, 0, 1]]``, so
        ``R @ (1, 0, 0)`` turns from ``+x`` towards ``+y``.

    Raises
    ------
    ValueError
        If `axis` is not one of ``"x"``, ``"y"``, ``"z"``.
    """
    if axis not in _AXES:
        raise ValueError(f"axis must be one of {_AXES}, got {axis!r}")
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(c), torch.zeros_like(c)
    if axis == "x":
        rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    elif axis == "y":
        rows = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
    else:
        rows = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def orthonormality_error(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the orthonormality error and determinant of each matrix.

    Shared by every caller that must decide whether a user-supplied matrix is "close
    enough" to a rotation to accept (see ``project_to_so3`` below for what to do with
    one that fails): both quantities are needed because each catches a failure mode the
    other misses -- a reflection is orthonormal (``R^T R = I``) but has ``det = -1``,
    while a shear or non-uniform scale has ``det`` near 1 but is not orthonormal.

    Parameters
    ----------
    R : torch.Tensor
        Candidate matrices with shape ``(..., 3, 3)``.

    Returns
    -------
    tuple of torch.Tensor
        ``(ortho, det)``: `ortho` is ``max|R^T R - I|`` per matrix with shape
        ``(...,)``; `det` is ``det(R)`` per matrix with shape ``(...,)``.
    """
    eye = torch.eye(3, dtype=R.dtype, device=R.device).expand_as(R)
    ortho = (full_precision_matmul(R.mT, R) - eye).abs().amax(dim=(-2, -1))
    det = torch.linalg.det(R)
    return ortho, det


def check_rotation(
    R: Tensor,
    *,
    tol: float,
    rtol: float = 0.0,
    det_tol: float | None = None,
    name: str = "matrix",
) -> None:
    """Refuse a matrix that is not a proper rotation within a tolerance.

    With ``rtol = 0`` the check is :func:`orthonormality_error`: every matrix
    must have ``max|R^T R - I| <= tol`` and ``|det R - 1| <= tol``. A nonzero
    `rtol` gives the ``torch.allclose`` form against the identity:
    ``|R^T R - I| <= tol + rtol * I`` per entry (so ``tol + rtol`` on the
    diagonal) and ``|det R - 1| <= tol + rtol``. `det_tol`, when given,
    replaces ``tol + rtol`` in the determinant test. Each caller passes its
    own tolerances; a caller that tests ``R R^T`` passes ``R.mT``. The function computes in the dtype of `R`, so a caller that
    wants float64 arithmetic converts first.

    Parameters
    ----------
    R : Tensor
        Candidate matrices with shape ``(..., 3, 3)``. An empty batch passes.
    tol : float
        Absolute tolerance of the orthonormality and determinant errors.
    rtol : float, optional
        Relative tolerance in the ``torch.allclose`` sense. Default 0.
    det_tol : float or None, optional
        Tolerance of ``|det R - 1|``. Default None, which is ``tol + rtol``.
    name : str, optional
        What the error message calls `R`. Default ``"matrix"``.

    Raises
    ------
    ValueError
        If `R` does not have the shape ``(..., 3, 3)``, holds a value that is
        not finite, is not orthogonal, or has a determinant other than +1 (a
        reflection has -1), each to the tolerances. The message says which,
        and gives the number of failing matrices and the largest error.
    """
    if R.ndim < 2 or tuple(R.shape[-2:]) != (3, 3):
        raise ValueError(f"{name} must have shape (..., 3, 3), got {tuple(R.shape)}")
    if not bool(torch.isfinite(R).all()):
        raise ValueError(f"{name} must be finite")
    ortho, det = orthonormality_error(R)
    excess = ortho
    if rtol != 0.0:
        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        error = (full_precision_matmul(R.mT, R) - eye).abs() - rtol * eye
        excess = error.amax(dim=(-2, -1))
    total = excess.numel()
    bad = ~(excess <= tol)
    if bool(bad.any()):
        raise ValueError(
            f"{name} is not a rotation: {int(bad.sum())} of {total} matrices are "
            f"not orthogonal (max |R^T R - I| = {float(ortho.max()):.3e}; "
            f"tolerance {tol:g}, plus {rtol:g} on the diagonal)"
        )
    det_err = (det - 1.0).abs()
    det_bar = tol + rtol if det_tol is None else det_tol
    bad = ~(det_err <= det_bar)
    if bool(bad.any()):
        raise ValueError(
            f"{name} is not a proper rotation: {int(bad.sum())} of {total} "
            "matrices have a determinant other than +1 (max |det R - 1| = "
            f"{float(det_err.max()):.3e} > {det_bar:g}; -1 is a reflection)"
        )


def project_to_so3(R: torch.Tensor) -> torch.Tensor:
    """Project each matrix to the nearest proper rotation via SVD.

    ``R = U @ diag(S) @ Vh``; the nearest *orthogonal* matrix is ``U @ Vh``, but that
    alone can return a reflection (``det = -1``) when ``R`` already is one (SVD gives no
    reason to move it). Flipping the sign of the column of ``U`` paired with the
    smallest singular value whenever ``det(U @ Vh) < 0`` is the standard Kabsch/Umeyama
    correction that instead lands on the nearest matrix with ``det = +1`` -- a rotation.

    Parameters
    ----------
    R : torch.Tensor
        Candidate matrices with shape ``(..., 3, 3)``.

    Returns
    -------
    torch.Tensor
        Nearest proper rotation matrices with shape ``(..., 3, 3)``.

    Raises
    ------
    ValueError
        If `R` does not have the shape ``(..., 3, 3)``. The sign fix acts on
        the third column, so a 2x2 input would come back as a reflection.
    """
    if R.ndim < 2 or tuple(R.shape[-2:]) != (3, 3):
        raise ValueError(f"R must have shape (..., 3, 3), got {tuple(R.shape)}")
    U, _, Vh = torch.linalg.svd(R)
    d = torch.linalg.det(full_precision_matmul(U, Vh))
    U = torch.cat([U[..., :2], U[..., 2:] * d[..., None, None]], dim=-1)
    return full_precision_matmul(U, Vh)

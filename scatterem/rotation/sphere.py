"""Unit vectors on the sphere S^2: interpolation and projection.

- :func:`slerp`: spherical linear interpolation between two unit vectors
  (torch).
- :func:`stereographic`: the stereographic projection from the south pole of
  upper-hemisphere directions (any array with NumPy-style slicing).
- :func:`equal_area`: the Lambert azimuthal equal-area projection of
  upper-hemisphere directions, used for pole figures.
"""

from __future__ import annotations

import numpy as np
import torch
from typing import TypeVar

from numpy.typing import NDArray
from torch import Tensor

_A = TypeVar("_A", NDArray[np.float64], Tensor)

__all__ = ["equal_area", "slerp", "stereographic"]


def slerp(a: Tensor, b: Tensor, t: Tensor) -> Tensor:
    """Spherical linear interpolation between unit vectors a, b at fractions t.

    Parameters
    ----------
    a : torch.Tensor
        Start unit vector of shape ``(3,)``.
    b : torch.Tensor
        End unit vector of shape ``(3,)``.
    t : torch.Tensor
        Fractions of shape ``(T,)``; 0 gives `a` and 1 gives `b`.

    Returns
    -------
    torch.Tensor
        Points of shape ``(T, 3)`` on the great-circle arc from `a` to `b`.
        When `a` and `b` are closer than 1e-9 rad, ``T`` copies of `a`.
    """
    omega = torch.arccos((a @ b).clamp(-1.0, 1.0))
    if omega < 1e-9:
        return a.expand(len(t), 3).clone()
    so = torch.sin(omega)
    return (
        torch.sin((1.0 - t)[:, None] * omega) * a[None, :]
        + torch.sin(t[:, None] * omega) * b[None, :]
    ) / so


def stereographic(v: _A) -> _A:
    """Stereographic projection (from the south pole) of upper-hemisphere ``v``.

    Parameters
    ----------
    v : numpy.ndarray or torch.Tensor
        Unit vectors of shape ``(..., 3)`` with ``z > -1``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Plane coordinates ``(x, y) / (1 + z)`` of shape ``(..., 2)``; the
        upper hemisphere maps into the unit disk.
    """
    return v[..., :2] / (1.0 + v[..., 2:3])


def equal_area(v: _A) -> _A:
    """Lambert azimuthal equal-area projection of upper-hemisphere ``v``.

    The projection keeps areas: a region of solid angle ``Omega`` [sr] maps
    to a region of area ``Omega`` in the plane, so densities need no
    correction. The polar angle ``chi`` from ``+z`` maps to the radius
    ``2 sin(chi / 2)``.

    Parameters
    ----------
    v : numpy.ndarray or torch.Tensor
        Unit vectors of shape ``(..., 3)`` with ``z > -1``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Plane coordinates ``(x, y) sqrt(2 / (1 + z))`` of shape ``(..., 2)``;
        the upper hemisphere maps onto the disk of radius ``sqrt(2)``.
    """
    return v[..., :2] * (2.0 / (1.0 + v[..., 2:3])) ** 0.5

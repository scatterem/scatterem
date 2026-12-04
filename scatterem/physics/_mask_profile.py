"""Signed-distance edge profile and pixel coordinates for the mask modules.

Kept in its own module so the shape builders (``masks.py``) and the Fourier-space
masks (``_mask_wedge.py``) share it without an import cycle. Import the public
names from :mod:`scatterem.physics.masks`.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Sequence
from typing import TypeGuard, cast

import torch
from torch import Tensor

__all__ = ["edge_profile"]

_EDGE_KINDS = ("hard", "cosine", "logistic", "tanh")


def edge_profile(d: Tensor, width: float, kind: str = "cosine") -> Tensor:
    """Map a signed distance to a mask value in ``[0, 1]``.

    Parameters
    ----------
    d : Tensor
        Signed distance to the shape boundary, negative inside, in pixels (or in
        whatever unit ``width`` is given in).
    width : float
        Edge width. ``0`` gives a hard edge for every ``kind``.
    kind : {"hard", "cosine", "logistic", "tanh"}, optional
        ``"hard"``: 1 where ``d < 0`` (a pixel on the boundary is outside).
        ``"cosine"``: 1 for ``d <= 0``, a raised cosine to exactly 0 at
        ``d = width``, 0 beyond. ``"logistic"``: ``sigmoid(-d / width)``, 1/2
        on the boundary. ``"tanh"``: ``(1 - tanh(d / (width / 2))) / 2``, 1/2
        on the boundary. Default ``"cosine"``.

    Returns
    -------
    Tensor
        Mask, same shape and floating dtype as ``d``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or ``width`` is negative.
    """
    if kind not in _EDGE_KINDS:
        raise ValueError(f"kind must be one of {_EDGE_KINDS}, got {kind!r}")
    if width < 0:
        raise ValueError(f"width must be >= 0, got {width}")
    if kind == "hard" or width == 0:
        return (d < 0).to(d.dtype)
    if kind == "cosine":
        ramp = 0.5 * (1.0 + torch.cos(math.pi * (d / width)))
        ramp = torch.where(d <= 0, torch.ones_like(d), ramp)
        return torch.where(d >= width, torch.zeros_like(d), ramp)
    if kind == "logistic":
        return torch.sigmoid(-d / width)
    return 0.5 * (1.0 - torch.tanh(d / (width / 2.0)))


def _axis_coordinates(
    n: int, origin: str, center: float | None, dtype: torch.dtype, device
) -> Tensor:
    """Pixel coordinates of one axis relative to the mask centre."""
    if center is not None:
        return torch.arange(n, dtype=dtype, device=device) - float(center)
    if origin == "center":
        return torch.arange(n, dtype=dtype, device=device) - float(n // 2)
    if origin == "corner":
        return (torch.arange(n, device=device) + n // 2) % n - n // 2
    raise ValueError(f"origin must be 'center' or 'corner', got {origin!r}")


def _coordinates(
    shape: Sequence[int],
    origin: str,
    center: Sequence[float] | None,
    dtype: torch.dtype | None,
    device,
) -> list[Tensor]:
    """Broadcastable per-axis coordinates ``[(n0, 1, ...), (1, n1, ...), ...]``."""
    dtype = torch.get_default_dtype() if dtype is None else dtype
    ndim = len(shape)
    if center is not None and len(center) != ndim:
        raise ValueError(f"center has {len(center)} entries for a {ndim}-D shape")
    coords = []
    for axis, n in enumerate(shape):
        c = None if center is None else center[axis]
        x = _axis_coordinates(int(n), origin, c, dtype, device).to(dtype)
        view = [1] * ndim
        view[axis] = int(n)
        coords.append(x.view(view))
    return coords


def _is_scalar(value: object) -> TypeGuard[float]:
    """Python or numpy real number, or any 0-d array-like (numpy array, tensor)."""
    return isinstance(value, numbers.Real) or getattr(value, "ndim", None) == 0


def _per_axis(value: float | Sequence[float], ndim: int, name: str) -> list[float]:
    """Broadcast a scalar to ``ndim`` floats, or check a sequence's length.

    A scalar is a Python or numpy real number or any 0-d array-like (a 0-d numpy
    array or tensor); everything else is read as one value per axis.
    """
    if _is_scalar(value):
        return [float(value)] * ndim
    values = [float(v) for v in cast("Sequence[float]", value)]
    if len(values) != ndim:
        raise ValueError(f"{name} has {len(values)} entries for {ndim} axes")
    return values


def _tensor_sum(terms: Iterable[Tensor]) -> Tensor:
    """Sum of a non-empty iterable of tensors (``sum`` would start from ``0``)."""
    it = iter(terms)
    total = next(it)
    for term in it:
        total = total + term
    return total

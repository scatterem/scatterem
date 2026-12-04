"""Finite rotation groups: closure of generators and the named groups.

:func:`rotation_group` builds the proper rotations of a group by closure of
its generators (:func:`closure`). The settings are:

* ``C<n>``: the ``n``-fold axis is along ``z``.
* ``D<n>``: the ``n``-fold axis is along ``z``, a two-fold axis along ``x``.
* ``O``: the four-fold axes are along ``x``, ``y``, ``z`` (the 24 signed
  permutation matrices with determinant +1).
* ``T``: the "222" setting. The two-fold axes are along ``x``, ``y``, ``z``,
  and the three-fold axes are along ``(+-1, +-1, +-1)``; no three-fold axis
  is along ``z``. Other programs can use a T setting with a three-fold axis
  along ``z``; this module does not give that setting, so turn such a map
  into this frame before use.
* ``I``: two-fold axes along ``x``, ``y``, ``z``, three-fold axes along
  ``(+-1, +-1, +-1)``, five-fold axes through the icosahedron vertices
  ``(0, +-1, +-phi)`` and their cyclic permutations. This is one of the two
  "222" settings; the other one is this frame turned 90 degrees about ``z``.
  This module does not state which RELION label (``I1`` / ``I2``) it has; use
  ``"I@90"`` to change to the other setting.

A suffix ``"@<deg>"`` turns the setting about ``z`` by ``deg`` degrees: the
group becomes ``Rz G Rz^T``. For example, ``"D7@90"`` puts the two-fold axes
of the group D7 at 90 degrees from ``x``.
"""

from __future__ import annotations

import math
import re

import torch
from torch import Tensor

from scatterem.rotation import axis_angle
from scatterem.rotation.matrix import elementary

__all__ = ["closure", "rotation_group"]

# Tolerance of closure when it compares two group elements.
_CLOSURE_ATOL = 1e-6

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_X, _Z, _DIAG = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0)
_FIXED_GENERATORS: dict[str, tuple[tuple[tuple[float, float, float], float], ...]] = {
    "T": ((_Z, 180.0), (_X, 180.0), (_DIAG, 120.0)),
    "O": ((_Z, 90.0), (_DIAG, 120.0)),
    "I": ((_Z, 180.0), (_DIAG, 120.0), ((0.0, 1.0, _PHI), 72.0)),
}


def closure(generators: Tensor) -> Tensor:
    """Close a set of rotation matrices under multiplication.

    The function starts from the identity. It adds every product ``g @ a`` of
    a generator ``g`` with a known element ``a`` that is not yet in the set
    (to ``atol=1e-6``). It stops when no new element appears. The generators
    must generate a finite group, otherwise the loop does not stop.

    Parameters
    ----------
    generators : Tensor
        Rotation matrices with shape ``(G, 3, 3)``, float64. ``G`` can be 0.

    Returns
    -------
    Tensor
        The group elements with shape ``(N, 3, 3)``, float64, identity
        first, in breadth-first order of word length in the generators.
    """
    ops = [torch.eye(3, dtype=torch.float64)]
    frontier = list(ops)
    while frontier:
        fresh = []
        for a in frontier:
            for g in generators:
                c = g @ a
                if not any(torch.allclose(c, o, atol=_CLOSURE_ATOL) for o in ops):
                    ops.append(c)
                    fresh.append(c)
        frontier = fresh
    return torch.stack(ops, dim=0)


def _generators(key: str, name: str) -> list[tuple[tuple[float, float, float], float]]:
    match = re.fullmatch(r"([CD])(\d+)", key)
    if match and int(match.group(2)) >= 1:
        gens = [(_Z, 360.0 / int(match.group(2)))]
        if match.group(1) == "D":
            gens.append((_X, 180.0))
        return gens
    if key in _FIXED_GENERATORS:
        return list(_FIXED_GENERATORS[key])
    raise ValueError(
        f"unknown point group {name!r}; use C<n>, D<n>, T, O or I, "
        "optionally with @<deg> (a turn of the setting about z)"
    )


def rotation_group(name: str) -> Tensor:
    """Return the proper rotations of a finite rotation group.

    Parameters
    ----------
    name : str
        ``"C<n>"``, ``"D<n>"`` (``n >= 1``), ``"T"``, ``"O"`` or ``"I"`` in the
        settings of the module docstring, case-insensitive. An optional
        suffix ``"@<deg>"`` turns the setting about ``z`` by ``deg`` degrees
        (``Rz G Rz^T``), for example ``"D7@90"``.

    Returns
    -------
    Tensor
        Rotations with shape ``(|G|, 3, 3)``, float64, identity first.
        ``|G|`` is ``n``, ``2 n``, 12, 24 and 60.

    Raises
    ------
    ValueError
        If `name` does not have one of the forms above.
    """
    base, _, turn = name.partition("@")
    key = base.strip().upper()
    gens = _generators(key, name)
    axes = torch.tensor([a for a, _ in gens], dtype=torch.float64)
    angles = torch.tensor([math.radians(d) for _, d in gens], dtype=torch.float64)
    group = closure(axis_angle.to_matrix(axes, angles))
    if turn.strip():
        try:
            deg = float(turn)
        except ValueError:
            raise ValueError(
                f"point group {name!r}: the part after '@' must be an angle in degrees"
            ) from None
        angle = torch.as_tensor(deg, dtype=torch.float64) * (math.pi / 180.0)
        rz = elementary("z", angle)
        group = rz[None] @ group @ rz.T[None]
    return group

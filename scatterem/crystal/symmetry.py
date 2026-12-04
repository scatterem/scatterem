"""Laue groups of a crystal: their rotation operators and their detection.

The operators are the PROPER rotations of each Laue group in the standard
Cartesian crystal setting (``c || z``, ``a || x``). Friedel's law makes a
kinematic pattern blind to the inversion, so the proper subgroup is all a
pattern can tell apart. :func:`detect_laue_group` finds the group that a
reflection table obeys; :class:`~scatterem.simulation.kinematic.phases.PhaseTable`
stores it as ``laue_group``. :func:`validate_operators` checks operator stacks
that a caller passes in.

:func:`laue_group` keeps the generator route of the former
``simulation.crystal.symmetry.laue_rotations`` (Rodrigues matrices from
``(axis, degrees)`` generators, closed by :func:`scatterem.rotation.groups.closure`),
so its matrices stay bit-identical to that route.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import torch
from torch import Tensor

from scatterem.rotation import groups
from scatterem.rotation.matrix import check_rotation

__all__ = ["detect_laue_group", "laue_group", "validate_operators"]


# Rodrigues twin of rotation.axis_angle.to_matrix (quaternion route), kept so
# the Laue tables stay bit-identical; the unify PR of crystal (P6) removes it.
def _axis_angle_matrices(axes: Tensor, angles_deg: Tensor) -> Tensor:
    """Rodrigues rotation matrices for unit axes (N,3) and angles (N,)."""
    a = torch.deg2rad(angles_deg)
    c, s = torch.cos(a), torch.sin(a)
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=1).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=axes.dtype).expand(len(axes), 3, 3)
    return eye + s[:, None, None] * k + (1 - c)[:, None, None] * (k @ k)


# Generators of the PROPER rotation subgroup of each Laue group, as (axis,
# angle_deg) pairs in the Cartesian crystal frame: c || z, a || x, b || y for
# the orthogonal systems, the hexagonal a || x, monoclinic unique axis b || y,
# and the 2-fold of -3m along a (the -3m1 setting). Friedel's law makes the
# kinematic pattern blind to the inversion, so the proper subgroup is all a
# matcher can tell apart; the antipode (mirror) branch of the correlogram
# covers the improper half. Closure is computed, not tabulated.
_LAUE_GENERATORS: dict[str, tuple[tuple[tuple[float, float, float], float], ...]] = {
    "-1": (),
    "2/m": (((0.0, 1.0, 0.0), 180.0),),
    "mmm": (((1.0, 0.0, 0.0), 180.0), ((0.0, 1.0, 0.0), 180.0)),
    "4/m": (((0.0, 0.0, 1.0), 90.0),),
    "4/mmm": (((0.0, 0.0, 1.0), 90.0), ((1.0, 0.0, 0.0), 180.0)),
    "-3": (((0.0, 0.0, 1.0), 120.0),),
    "-3m": (((0.0, 0.0, 1.0), 120.0), ((1.0, 0.0, 0.0), 180.0)),
    "6/m": (((0.0, 0.0, 1.0), 60.0),),
    "6/mmm": (((0.0, 0.0, 1.0), 60.0), ((1.0, 0.0, 0.0), 180.0)),
    "m-3": (
        ((0.0, 0.0, 1.0), 180.0),
        ((1.0, 0.0, 0.0), 180.0),
        ((1.0, 1.0, 1.0), 120.0),
    ),
    "m-3m": (((0.0, 0.0, 1.0), 90.0), ((1.0, 1.0, 1.0), 120.0)),
}
_LAUE_ALIASES = {"1": "-1"}

#: Laue groups in the order :func:`detect_laue_group` tries them: decreasing
#: number of proper operators (24, 12, 12, 8, 6, 6, 4, 4, 3, 2, 1).
_DETECTION_ORDER = (
    "m-3m",
    "6/mmm",
    "m-3",
    "4/mmm",
    "6/m",
    "-3m",
    "4/m",
    "mmm",
    "-3",
    "2/m",
    "-1",
)


@cache
def _laue_group_cached(key: str) -> Tensor:
    gens = _LAUE_GENERATORS[key]
    if not gens:
        return torch.eye(3, dtype=torch.float64)[None]
    axes = torch.tensor([g[0] for g in gens], dtype=torch.float64)
    axes = axes / axes.norm(dim=1, keepdim=True)
    angles = torch.tensor([g[1] for g in gens], dtype=torch.float64)
    return groups.closure(_axis_angle_matrices(axes, angles))


def laue_group(point_group: str) -> Tensor:
    """Return the proper rotation operators of a Laue group.

    Parameters
    ----------
    point_group : str
        Laue group symbol, one of ``"-1"`` (alias ``"1"``), ``"2/m"``,
        ``"mmm"``, ``"4/m"``, ``"4/mmm"``, ``"-3"``, ``"-3m"``, ``"6/m"``,
        ``"6/mmm"``, ``"m-3"``, ``"m-3m"``, in the standard Cartesian setting
        (``c || z``, ``a || x``; monoclinic unique axis ``b || y``; the 2-fold
        of ``-3m`` along ``a``).

    Returns
    -------
    torch.Tensor
        Rotation matrices of shape ``(N, 3, 3)``, float64, on the CPU, with
        the identity first; ``N`` is half the order of the Laue group. A fresh
        tensor on every call.

    Raises
    ------
    ValueError
        If ``point_group`` is not a Laue group symbol listed above.
    """
    key = _LAUE_ALIASES.get(point_group, point_group)
    if key not in _LAUE_GENERATORS:
        known = ", ".join(_LAUE_GENERATORS)
        raise ValueError(f"unknown Laue group {point_group!r}; known: {known}")
    return _laue_group_cached(key).clone()


def _hkl_key(hkl: Tensor, half: int) -> Tensor:
    """One int64 per Miller triple with every index in ``[-half, half]``."""
    width = 2 * half + 1
    shifted = hkl + half
    return (shifted[:, 0] * width + shifted[:, 1]) * width + shifted[:, 2]


def _is_symmetry(
    op: Tensor,
    g: Tensor,
    u: Tensor,
    basis_inv: Tensor,
    table: tuple[Tensor, Tensor, int],
) -> bool:
    """Whether ``op`` maps every source reflection onto a reflection of equal |U|.

    ``g``/``u`` are the source reflections (crystal-frame Cartesian, |U|);
    ``basis_inv`` inverts the table's reciprocal basis ``B`` (``g = hkl @ B``);
    ``table`` is the whole reflection set as sorted Miller keys, the |U| in
    that order, and the key half-width.
    """
    keys, u_sorted, half = table
    # Miller indices of R g in the frame of the table's own g: g = hkl @ B
    hkl = (g @ op.T) @ basis_inv
    rounded = hkl.round()
    if bool(((hkl - rounded).abs() > 1e-3).any()):
        return False
    hkl_int = rounded.to(torch.int64)
    if bool((hkl_int.abs() > half).any()):
        return False
    wanted = _hkl_key(hkl_int, half)
    pos = torch.searchsorted(keys, wanted).clamp(max=len(keys) - 1)
    if not bool((keys[pos] == wanted).all()):
        return False
    return bool(torch.isclose(u_sorted[pos], u, rtol=1e-3, atol=0.0).all())


def detect_laue_group(
    hkl: Tensor,
    g: Tensor,
    amplitude: Tensor,
    q_max: float,
    *,
    name: str = "",
) -> str:
    """Detect the Laue group that a reflection table obeys.

    Returns the highest-order Laue group (from :func:`laue_group`, in the
    standard Cartesian setting ``c || z``, ``a || x``) all of whose proper
    operators map the reflections onto reflections of the same table with
    equal ``|amplitude|``. The check is exact set membership on Miller
    indices: each rotated reflection must have integral indices (to ``1e-3``)
    and be present with ``|amplitude|`` equal to a relative ``1e-3``. Only
    reflections with ``|g| <= q_max (1 - 1e-6)`` are rotated, so the cut-off
    sphere cannot cause a spurious failure. Groups are tried by decreasing
    order: ``m-3m``; ``6/mmm``, ``m-3``; ``4/mmm``; ``6/m``, ``-3m``;
    ``4/m``, ``mmm``; ``-3``; ``2/m``; ``-1``.

    The result is always a SUBGROUP of the crystal's true Laue group: every
    returned operator really is a symmetry of the table. A crystal described
    in a non-standard setting (rotated cell, or a ``-31m`` trigonal crystal,
    whose 2-fold is not along ``a``) gets a lower group. That only enlarges
    the zone domain an orientation plan samples, never makes it wrong.

    The operators are tested in the frame of ``g`` -- the frame an
    orientation plan applies them in -- not that of a real-space cell: the
    reciprocal basis ``B`` is fitted from the table itself
    (``g = hkl @ B``, least squares).

    Parameters
    ----------
    hkl : torch.Tensor
        Integer Miller indices of shape ``(M, 3)``.
    g : torch.Tensor
        Crystal-frame Cartesian reciprocal vectors of shape ``(M, 3)``
        [1/Angstrom], in the same row order as `hkl`.
    amplitude : torch.Tensor
        Structure factors (complex or real) of shape ``(M,)``; only their
        magnitude is compared.
    q_max : float
        Largest ``|g|`` [1/Angstrom] the table holds.
    name : str, optional
        Phase name for the error message. Default ``""``.

    Returns
    -------
    str
        Laue group symbol accepted by :func:`laue_group`. ``"-1"`` for a
        table with no reflection inside the test sphere, or whose reflections
        do not span three dimensions. The arrays are read on the CPU in
        float64, whatever device they are on.

    Raises
    ------
    ValueError
        If ``hkl`` and ``g`` are not related by a single linear map.
    """
    hkl = hkl.detach().to("cpu", torch.int64)
    g = g.detach().to("cpu", torch.float64)
    u = amplitude.detach().to("cpu").abs().to(torch.float64)
    inside = g.norm(dim=1) <= float(q_max) * (1.0 - 1e-6)
    if not bool(inside.any()):
        return "-1"
    hkl_f = hkl.to(torch.float64)
    if int(torch.linalg.matrix_rank(hkl_f)) < 3:
        return "-1"
    basis = torch.linalg.lstsq(hkl_f, g).solution  # (3, 3), g = hkl @ B
    residual = float((hkl_f @ basis - g).abs().max())
    if residual > 1e-5 * float(g.abs().max()):
        raise ValueError(
            f"phase {name!r}: hkl and g are not related by one linear map "
            f"(max residual {residual:.3g} 1/A), so its Laue group is undefined"
        )
    half = int(hkl.abs().max())
    keys = _hkl_key(hkl, half)
    order = torch.argsort(keys)
    table = (keys[order], u[order], half)
    g_src, u_src = g[inside], u[inside]
    basis_inv = torch.linalg.inv(basis)
    for group in _DETECTION_ORDER:
        ops = laue_group(group)
        if all(_is_symmetry(op, g_src, u_src, basis_inv, table) for op in ops[1:]):
            return group
    return "-1"


def validate_operators(
    symmetry_ops: Sequence[Tensor], device: torch.device
) -> tuple[Tensor, ...]:
    """Validate per-phase proper rotation operators and promote them to float64.

    Parameters
    ----------
    symmetry_ops : sequence of torch.Tensor
        One operator stack of shape ``(G, 3, 3)`` per phase, float32 or
        float64, for example from :func:`laue_group`.
    device : torch.device
        The device every stack must be on.

    Returns
    -------
    tuple of torch.Tensor
        The stacks in float64, in the input order.

    Raises
    ------
    ValueError
        If `symmetry_ops` is empty, a stack has the wrong shape or device, or
        a stack holds a non-finite, non-orthogonal or improper matrix (each to
        ``1e-5``).
    TypeError
        If a stack is neither float32 nor float64.
    """
    if not isinstance(symmetry_ops, Sequence) or len(symmetry_ops) < 1:
        raise ValueError("symmetry_ops must contain at least one phase")
    result = []
    for operators in symmetry_ops:
        if (
            not isinstance(operators, Tensor)
            or operators.ndim != 3
            or operators.shape[1:] != (3, 3)
            or len(operators) < 1
        ):
            raise ValueError("each symmetry_ops entry must have shape (G, 3, 3)")
        if operators.device != device:
            raise ValueError("symmetry_ops and candidates must share one device")
        if operators.dtype not in (torch.float32, torch.float64):
            raise TypeError("symmetry_ops must use float32 or float64")
        converted = operators.to(torch.float64)
        check_rotation(converted, tol=1e-5, rtol=1e-5, name="symmetry_ops")
        result.append(converted)
    return tuple(result)


def _operators_per_group(
    symmetry_ops: Tensor | Sequence[Tensor] | None, groups: Tensor | None
) -> list[Tensor] | None:
    """Check operator stacks against group ids; return one stack per group id.

    Without `groups`, `symmetry_ops` must be one ``(M, 3, 3)`` tensor. With
    `groups`, it must be a sequence of ``(M, 3, 3)`` tensors or a 4-D tensor,
    with a stack for every id in `groups`. ``None`` stays ``None``.
    """
    if symmetry_ops is None:
        return None
    stacks: Sequence[object]
    if groups is None:
        stacks, what = [symmetry_ops], "symmetry_ops without groups"
    elif isinstance(symmetry_ops, Tensor) and symmetry_ops.ndim != 4:
        raise ValueError(
            "with groups, symmetry_ops needs one (M, 3, 3) stack per group id, "
            f"got a tensor of shape {tuple(symmetry_ops.shape)}"
        )
    else:
        stacks, what = list(symmetry_ops), "each stack of symmetry_ops"
    checked: list[Tensor] = []
    for ops in stacks:
        if not isinstance(ops, Tensor):
            raise TypeError(f"{what} must be a (M, 3, 3) tensor, got {type(ops)}")
        if ops.ndim != 3 or ops.shape[1:] != (3, 3):
            raise ValueError(f"{what} must be (M, 3, 3), got {tuple(ops.shape)}")
        checked.append(ops)
    if groups is not None and groups.numel():
        lo, hi = int(groups.min()), int(groups.max())
        if lo < 0 or hi >= len(checked):
            raise ValueError(
                f"groups holds ids {lo}..{hi}, but symmetry_ops has "
                f"{len(checked)} stacks"
            )
    return checked

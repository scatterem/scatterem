"""Missing-wedge mask and soft edges of arbitrary binary masks.

Re-exported by :mod:`scatterem.physics.masks`; import the names from there.
Written for scatterem from the projection-slice theorem (a projection along the
beam direction ``n`` samples the central plane ``k . n = 0``) and the separable
squared Euclidean distance transform; it comes from no other implementation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from scatterem.physics._mask_profile import edge_profile

__all__ = ["missing_wedge", "soft_edge"]


_ULPS = 16  # rounding allowance, in units of the working precision's epsilon


def _tilt_needed(
    shape: Sequence[int], tilt_axis: float, rfft: bool, dtype: torch.dtype, device
) -> Tensor:
    """Tilt angle whose central plane contains each frequency, in (-pi/2, pi/2].

    Frequencies on the tilt-axis line (no component perpendicular to the axis)
    lie in every plane; they get ``nan``, which the caller maps to "inside". On
    the line means ``k_z == 0`` and ``|k_b| <= _ULPS * eps * |k_yx|``: the
    direction of the axis is only known to rounding (``cos(pi/2)`` is
    ``6e-17``, ``sin(pi/4) != cos(pi/4)``), so an exact-zero test would drop it.
    """
    nz, ny, nx = (int(n) for n in shape)
    kz = torch.fft.fftfreq(nz, dtype=dtype, device=device).view(nz, 1, 1)
    ky = torch.fft.fftfreq(ny, dtype=dtype, device=device).view(1, ny, 1)
    if rfft:
        kx = torch.fft.rfftfreq(nx, dtype=dtype, device=device)
    else:
        kx = torch.fft.fftfreq(nx, dtype=dtype, device=device)
    kx = kx.view(1, 1, -1)
    # In-plane direction perpendicular to the tilt axis a = (cos t, sin t) in (y, x).
    kb = -ky * math.sin(tilt_axis) + kx * math.cos(tilt_axis)
    kz, kb, k_plane = torch.broadcast_tensors(kz, kb, torch.hypot(ky, kx))
    theta = torch.atan2(-kz, kb)
    theta = torch.where(theta > math.pi / 2, theta - math.pi, theta)
    theta = torch.where(theta <= -math.pi / 2, theta + math.pi, theta)
    on_axis = (kz == 0) & (kb.abs() <= _ULPS * torch.finfo(dtype).eps * k_plane)
    return torch.where(on_axis, torch.full_like(theta, math.nan), theta)


def _tilt_outside(theta: Tensor, lo: float, hi: float) -> Tensor:
    """Signed angular distance from tilt ``theta`` to ``[lo, hi]``, period ``pi``.

    Tilts ``theta`` and ``theta +- pi`` are the same plane (and ``-pi/2`` is
    ``+pi/2``), so the distance is the smallest over those three
    representatives; negative inside the range, 0 on its ends.
    """
    d = torch.maximum(lo - theta, theta - hi)
    for shift in (math.pi, -math.pi):
        shifted = theta + shift
        d = torch.minimum(d, torch.maximum(lo - shifted, shifted - hi))
    return d


def missing_wedge(
    shape: Sequence[int],
    tilt_range: tuple[float, float],
    tilt_axis: float = 0.0,
    *,
    rfft: bool = False,
    edge: str = "hard",
    width: float = 0.0,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """Fourier-space support of a single-axis tilt series, 1 where measured.

    Geometry: ``shape = (nz, ny, nx)`` is the real-space volume, the beam is
    along +z at zero tilt, and the tilt axis lies in the y-x plane at angle
    ``tilt_axis`` from +y towards +x, direction ``a = (cos, sin)`` in ``(y, x)``.
    At tilt ``theta`` the beam is ``n = cos(theta) z + sin(theta) b`` with
    ``b = (-sin, cos)`` the in-plane direction perpendicular to ``a``, and the
    projection samples the central plane ``k . n = 0``. A frequency is measured
    when the tilt that samples it, ``atan(-k_z / k_b)``, lies in ``tilt_range``,
    a closed interval: a frequency sampled by exactly the minimum or maximum
    tilt is measured, and so is one sampled by ``+-pi/2`` when that is an end
    (the two are the same plane). Frequencies on the tilt-axis line are in every
    plane and always measured.
    The mask is symmetric, ``M(k) == M(-k)``, as the transform of a real volume
    requires -- exactly so on odd axes. An even axis's Nyquist plane
    (``fftfreq`` gives it ``-1/2``) is its own partner and stays symmetric only
    for a symmetric ``tilt_range`` about an axis along y or x. Frequencies are
    in cycles per pixel, so the geometry is that of cubic voxels.

    Parameters
    ----------
    shape : (int, int, int)
        Real-space shape ``(nz, ny, nx)``.
    tilt_range : (float, float)
        ``(min, max)`` tilt in radians, within ``[-pi/2, pi/2]``; both ends are
        measured. ``(t, t)`` is a single tilt, the plane through the origin.
    tilt_axis : float, optional
        In-plane angle of the tilt axis in radians from +y. Default 0 (axis
        along y).
    rfft : bool, optional
        Return the ``rfftn`` half spectrum, last axis ``nx // 2 + 1``. Default
        False. Columns ``0 .. nx // 2 - 1`` are the full mask's (to rounding).
        On an even ``nx`` the last column is ``k_x = +1/2`` (``rfftfreq``)
        where the full layout's column ``nx // 2`` is ``-1/2`` (``fftfreq``):
        it holds that column's partners ``M(-k)``, which equal it only when
        the Nyquist plane is symmetric (see above), so for an asymmetric
        ``tilt_range`` ``half[..., -1] != full[..., nx // 2]``.
    edge : {"hard", "cosine", "logistic", "tanh"}, optional
        Edge kind, see :func:`edge_profile`. Default ``"hard"``.
    width : float, optional
        Edge width in radians of tilt, measured as the angular distance (period
        ``pi``) outside ``tilt_range``. Default 0.
    dtype : torch.dtype, optional
        Floating dtype; default torch's. The geometry is evaluated in at least
        float32, and an end of the range is measured up to ``16 * eps`` of it.
    device : str or torch.device, optional
        Device of the result.

    Returns
    -------
    Tensor
        Mask, corner origin (FFT order), shape ``shape`` or
        ``(nz, ny, nx // 2 + 1)``.

    Raises
    ------
    ValueError
        If ``shape`` is not 3-D or ``tilt_range`` is not ordered within
        ``[-pi/2, pi/2]``.
    """
    if len(shape) != 3:
        raise ValueError(f"missing_wedge needs a 3-D shape, got {tuple(shape)}")
    lo, hi = float(tilt_range[0]), float(tilt_range[1])
    if not -math.pi / 2 <= lo <= hi <= math.pi / 2:
        raise ValueError(
            f"tilt_range must satisfy -pi/2 <= min <= max <= pi/2, got {tilt_range}"
        )
    dtype = torch.get_default_dtype() if dtype is None else dtype
    work = dtype if torch.finfo(dtype).bits >= 32 else torch.float32
    theta = _tilt_needed(shape, float(tilt_axis), rfft, work, device)
    d = _tilt_outside(theta, lo, hi)
    d = torch.where(torch.isnan(theta), torch.full_like(d, -math.pi), d)
    # edge_profile puts d == 0 outside (a pixel on a spatial boundary); a tilt on
    # an end of the range is measured, so shift by the rounding allowance.
    d = d - _ULPS * torch.finfo(work).eps
    return edge_profile(d, width, edge).to(dtype)


def _squared_distance_to_mask(inside: Tensor, reach: int, dtype: torch.dtype) -> Tensor:
    """Squared Euclidean distance to the nearest ``inside`` pixel, up to ``reach``.

    Separable: one windowed lower envelope ``g(i) = min_s (f(i + s) + s**2)`` per
    axis, ``|s| <= reach``. Distances beyond ``reach`` are over-estimated or
    ``inf``, which is all a soft edge of width ``<= reach`` needs.
    """
    f = torch.where(
        inside,
        torch.zeros((), dtype=dtype, device=inside.device),
        torch.full((), math.inf, dtype=dtype, device=inside.device),
    )
    for axis in range(f.ndim):
        g = f.clone()
        n = f.shape[axis]
        for s in range(1, min(reach, n - 1) + 1):
            g.narrow(axis, s, n - s).copy_(
                torch.minimum(
                    g.narrow(axis, s, n - s), f.narrow(axis, 0, n - s) + s * s
                )
            )
            g.narrow(axis, 0, n - s).copy_(
                torch.minimum(
                    g.narrow(axis, 0, n - s), f.narrow(axis, s, n - s) + s * s
                )
            )
        f = g
    return f


def soft_edge(mask: Tensor, width: float) -> Tensor:
    """Extend a binary mask by a raised-cosine fall-off over ``width`` pixels.

    Pixels of ``mask`` stay 1; a pixel at Euclidean distance ``d`` from the
    nearest mask pixel becomes ``(1 + cos(pi d / width)) / 2`` for
    ``d < width`` and 0 beyond. The distance is exact (no chamfer
    approximation): a separable squared distance transform windowed to
    ``ceil(width)``, in torch.

    Parameters
    ----------
    mask : Tensor
        1-, 2- or 3-D mask; non-zero (or True) is inside.
    width : float
        Fall-off width in pixels, ``>= 0``. ``0`` returns the binary mask.

    Returns
    -------
    Tensor
        Soft mask, same shape as ``mask``; ``mask``'s dtype when it is floating,
        torch's default floating dtype otherwise.

    Raises
    ------
    ValueError
        If ``mask`` is not 1- to 3-D or ``width`` is negative.
    """
    if not 1 <= mask.ndim <= 3:
        raise ValueError(f"soft_edge needs a 1- to 3-D mask, got {mask.ndim}-D")
    if width < 0:
        raise ValueError(f"width must be >= 0, got {width}")
    dtype = mask.dtype if mask.is_floating_point() else torch.get_default_dtype()
    inside = mask != 0
    if width == 0:
        return inside.to(dtype)
    d = torch.sqrt(_squared_distance_to_mask(inside, math.ceil(width), dtype))
    return edge_profile(d, width, "cosine")

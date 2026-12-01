"""Closed-form free-form aberration phase from bright-field shifts.

The bright-field shift of detector pixel ``k`` is ``s(k) = (1 / 2 pi) grad chi``
evaluated at the scan-rotated position (the convention of
:func:`scatterem.utils.transfer.aberrations_to_image_shifts`). With ``chi`` a
polar cubic B-spline (:mod:`._freeform_chi_basis`), ``s`` is linear in the
control points: spline evaluation, the finite-difference gradient, the rotation
resample and the masking are all linear. The fit is therefore one regularized
linear least-squares solve instead of an iterative optimization, optionally
reweighted (Huber IRLS) against registration outliers.

Nothing here models a vortex. ``chi`` is regularized only by a curvature
(second-difference) prior on the control grid whose null space contains every
field linear in ``(u, v)`` -- any vortex ramp ``2 pi l v`` -- so no charge is
imposed, and a phase with no winding is not forced onto one. If the data has a
phase singularity, place the polar origin on it and exclude a band of data
along the seam (``excluded_band_half_width``): the fitted domain is then simply
connected and a winding is just the jump of a smooth ``chi`` across the seam,
read back as :attr:`FreeformChiFit.seam_winding`.

The operator depends only on the geometry, so repeated fits on one geometry can
share it through ``operator_cache`` and cost one small solve each.
"""

import logging
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ._freeform_chi_basis import (
    _curvature_prior,
    _excluded_half_ray_band,
    _polar_spline_basis,
    _polar_uv,
    _seam_winding,
)
from ._freeform_chi_operator import (
    _chi_to_bright_field_shifts,
    _shift_operator,
    _solve_chi,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FreeformChiFit",
    "fit_freeform_chi_to_bright_field_shifts",
]


@dataclass(frozen=True)
class FreeformChiFit:
    """Result of :func:`fit_freeform_chi_to_bright_field_shifts`.

    Parameters
    ----------
    chi : Tensor
        Fitted aberration phase in radians, shape ``(H, W)``, float64, defined
        up to a constant. Outside the fitted pixels it is the spline's
        extrapolation, constrained only by the prior.
    control_points : Tensor
        Spline control values, shape ``resolution``, float64.
    fit_mask : Tensor
        Boolean ``(H, W)``: bright-field pixels whose shifts were fitted.
    excluded_band : Tensor
        Boolean ``(H, W)``: the excluded half-ray band (all False if none).
    predicted_shifts : Tensor
        Model shifts at the input ``bf_coords``, shape ``(N, 2)`` ``[y, x]``
        in Angstrom, float64.
    fit_rms : float
        RMS shift residual over the fitted components, in Angstrom.
    inlier_fraction : float
        Fraction of fitted shift components within ``huber_delta`` of the
        model (1.0 without Huber).
    seam_winding : Tensor
        Phase jump across the seam per radial control row inside the data, in
        units of ``2 pi``; a diagnostic only.
    polar_center : tuple of float
        Polar origin ``(row, col)`` in pixels.
    seam_deg : float
        Seam azimuth in degrees.
    r_max : float
        Radius of the spline coordinate ``u = 1``, in pixels.
    resolution : tuple of int
        Control grid ``(n_r, n_t)``.
    """

    chi: Tensor
    control_points: Tensor
    fit_mask: Tensor
    excluded_band: Tensor
    predicted_shifts: Tensor
    fit_rms: float
    inlier_fraction: float
    seam_winding: Tensor
    polar_center: tuple[float, float]
    seam_deg: float
    r_max: float
    resolution: tuple[int, int]


def _validate_fit_input(
    shifts: Tensor,
    bf_coords: Tensor,
    shape: tuple[int, int],
    dk: float,
    resolution: tuple[int, int],
    smoothness: float,
    huber_delta: float | None,
    n_irls: int,
) -> None:
    if shifts.ndim != 2 or shifts.shape[1] != 2:
        raise ValueError(f"shifts must have shape (N, 2), got {tuple(shifts.shape)}")
    if bf_coords.ndim != 2 or bf_coords.shape[1] != 2 or len(bf_coords) != len(shifts):
        raise ValueError(
            "bf_coords must have shape (N, 2) with the same number of rows as "
            f"shifts, got {tuple(bf_coords.shape)} and {tuple(shifts.shape)}"
        )
    if not bool(torch.isfinite(shifts).all()):
        raise ValueError("shifts must be finite")
    h, w = shape
    inside = (bf_coords[:, 0] >= 0) & (bf_coords[:, 0] < h)
    inside &= (bf_coords[:, 1] >= 0) & (bf_coords[:, 1] < w)
    if not bool(inside.all()):
        raise ValueError(f"bf_coords contains pixels outside the grid {shape}")
    flat = bf_coords[:, 0] * w + bf_coords[:, 1]
    if len(torch.unique(flat)) != len(flat):
        raise ValueError("bf_coords contains duplicate pixels")
    if not dk > 0:
        raise ValueError(f"dk must be positive, got {dk}")
    if len(resolution) != 2 or min(resolution) < 3:
        raise ValueError(
            f"resolution needs >= 3 control points per axis, got {resolution}"
        )
    if smoothness < 0:
        raise ValueError(f"smoothness must be non-negative, got {smoothness}")
    if huber_delta is not None and not huber_delta > 0:
        raise ValueError(f"huber_delta must be positive or None, got {huber_delta}")
    if n_irls < 0:
        raise ValueError(f"n_irls must be non-negative, got {n_irls}")


def _warn_if_band_is_crossed(
    half_width: float | None, r_data: float, rotation_deg: float
) -> None:
    """Warn when the forward's stencil can reach across the band into the seam.

    A fitted pixel reads the gradient at its position rotated by up to the
    chord ``2 r sin(|rotation| / 2)``, through a 1 px central difference and a
    2 px bicubic kernel. If that reach exceeds the band half-width, pixels next
    to the band see chi's jump across the seam (a vortex's winding) as a huge
    spurious gradient.
    """
    if half_width is None:
        return
    reach = 2.0 * r_data * abs(math.sin(math.radians(rotation_deg) / 2.0)) + 3.0
    if half_width < reach:
        logger.warning(
            "excluded band half-width %.3g px is below the forward's reach %.3g px "
            "(rotation %.3g deg at data radius %.3g px); a phase jump across the "
            "seam will leak into the fit -- widen the band",
            half_width,
            reach,
            rotation_deg,
            r_data,
        )


def _fit_target(
    shifts: Tensor,
    bf_coords: Tensor,
    shape: tuple[int, int],
    center: tuple[float, float],
    seam_deg: float,
    excluded_band_half_width: float | None,
    subtract_mean_shift: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Excluded band, fit mask and the ``[s_y[mask]; s_x[mask]]`` target (float64)."""
    device = shifts.device
    s = shifts.to(torch.float64)
    if subtract_mean_shift:
        s = s - s.mean(0)
    bf_mask = torch.zeros(shape, dtype=torch.bool, device=device)
    bf_mask[bf_coords[:, 0], bf_coords[:, 1]] = True
    if excluded_band_half_width is None:
        band = torch.zeros_like(bf_mask)
    else:
        band = _excluded_half_ray_band(
            shape, center, seam_deg, float(excluded_band_half_width), device
        )
    fit_mask = bf_mask & ~band
    if not bool(fit_mask.any()):
        raise ValueError("no bright-field pixel is left outside the excluded band")
    gy = torch.zeros(shape, dtype=torch.float64, device=device)
    gx = torch.zeros_like(gy)
    gy[bf_coords[:, 0], bf_coords[:, 1]] = s[:, 0]
    gx[bf_coords[:, 0], bf_coords[:, 1]] = s[:, 1]
    return band, fit_mask, torch.cat([gy[fit_mask], gx[fit_mask]])


def _operator_for(
    shape: tuple[int, int],
    center: tuple[float, float],
    seam_deg: float,
    resolution: tuple[int, int],
    dk: float,
    rotation_deg: float,
    fit_mask: Tensor,
    cache: dict | None,
) -> tuple[Tensor, Tensor, float]:
    """Basis, shift operator and ``r_max`` for one geometry, from ``cache`` if present."""
    key = (
        shape,
        center,
        float(seam_deg),
        resolution,
        fit_mask.cpu().numpy().tobytes(),
        float(dk),
        float(rotation_deg),
        str(fit_mask.device),
    )
    if cache is not None and key in cache:
        return cache[key]
    uv, r_max = _polar_uv(shape, center, seam_deg, fit_mask.device, torch.float64)
    basis = _polar_spline_basis(resolution, uv)
    operator = _shift_operator(basis, shape, dk, rotation_deg, fit_mask)
    if cache is not None:
        cache[key] = (basis, operator, r_max)
    return basis, operator, r_max


def _fit_statistics(residual: Tensor, huber_delta: float | None) -> tuple[float, float]:
    """RMS of the shift residual and the fraction of components within ``huber_delta``."""
    fit_rms = float(residual.square().mean().sqrt())
    if huber_delta is None:
        return fit_rms, 1.0
    return fit_rms, float((residual.abs() <= huber_delta).double().mean())


def fit_freeform_chi_to_bright_field_shifts(
    shifts: Tensor,
    bf_coords: Tensor,
    shape: tuple[int, int],
    dk: float,
    rotation_deg: float,
    *,
    polar_center: tuple[float, float] | None = None,
    seam_deg: float = 0.0,
    excluded_band_half_width: float | None = None,
    resolution: tuple[int, int] = (12, 24),
    smoothness: float = 1e-2,
    huber_delta: float | None = 5.0,
    n_irls: int = 5,
    gauge: float = 1e-6,
    subtract_mean_shift: bool = True,
    operator_cache: dict | None = None,
) -> FreeformChiFit:
    """Fit a free-form aberration phase to bright-field shifts, in closed form.

    ``chi`` is a polar cubic B-spline (control grid ``resolution`` over
    ``u = r / r_max`` and the azimuth measured from ``seam_deg``). The
    predicted shift ``(1 / 2 pi) grad chi``, sampled at the scan-rotated
    detector position, is linear in the control points; the fit minimizes the
    shift residual plus a curvature prior (second differences of the control
    grid along ``u`` and ``v``, not across the seam) by one float64 linear
    solve, then optionally Huber-reweights it. The prior's null space contains
    every vortex ramp, so no winding is assumed. The rotation is an input and
    is not fitted.

    Parameters
    ----------
    shifts : Tensor
        Bright-field shifts ``[y, x]`` in Angstrom, shape ``(N, 2)``, in the
        convention of ``aberrations_to_image_shifts``.
    bf_coords : Tensor
        Integer detector pixels ``[row, col]`` of the shifts, shape ``(N, 2)``,
        unique and inside ``shape``.
    shape : tuple of int
        Detector grid ``(H, W)``; the optical axis (zero frequency, and the
        centre of the scan rotation) is pixel ``(H // 2, W // 2)``.
    dk : float
        Detector pixel size in 1/Angstrom (square pixels).
    rotation_deg : float
        Scan rotation in degrees, as for ``aberrations_to_image_shifts``.
    polar_center : tuple of float, optional
        Polar origin ``(row, col)`` in pixels; put it on a phase singularity
        if there is one. Default is None, which uses ``(H // 2, W // 2)``.
    seam_deg : float, optional
        Azimuth of the polar seam in degrees, ``atan2(dy, dx)`` with ``dy``
        down the rows. Default is 0.0.
    excluded_band_half_width : float, optional
        If given, shifts within this many pixels of the half-ray from
        ``polar_center`` along ``seam_deg`` are left out of the fit (e.g. a
        shadowing structure, or to make the domain simply connected around a
        singularity). To hide a seam jump from the forward it must exceed
        ``2 r sin(|rotation| / 2) + 3`` px at the data radius ``r``; a warning
        is logged otherwise. Default is None, which excludes nothing.
    resolution : tuple of int, optional
        Control grid ``(n_r, n_t)``, at least 3 each. Default is ``(12, 24)``.
    smoothness : float, optional
        Curvature-prior weight relative to the mean operator column energy.
        Default is 1e-2.
    huber_delta : float, optional
        Huber threshold on a shift-component residual, in Angstrom. Default is
        5.0; None fits plain least squares.
    n_irls : int, optional
        Number of Huber reweightings after the first solve. Default is 5.
    gauge : float, optional
        Relative ridge that pins the free constant of ``chi``. Default is 1e-6.
    subtract_mean_shift : bool, optional
        Remove the mean of ``shifts`` first. Relative registration does not
        measure it; it is a probe translation (a phase tilt). Default is True.
    operator_cache : dict, optional
        Cache of operators keyed by geometry (grid, polar origin, seam,
        resolution, fit mask, ``dk``, rotation, device). Pass the same dict to
        repeated fits on one geometry. Default is None, no caching.

    Returns
    -------
    FreeformChiFit
        The fitted phase and diagnostics, on the device of ``shifts``.

    Raises
    ------
    ValueError
        On malformed shapes, non-finite shifts, out-of-grid or duplicate
        coordinates, non-positive ``dk``, fewer than 3 control points per axis,
        a negative weight, or when no pixel is left to fit.
    """
    device = shifts.device
    bf_coords = torch.as_tensor(bf_coords, device=device).long()
    shape = (int(shape[0]), int(shape[1]))
    resolution = (int(resolution[0]), int(resolution[1]))
    _validate_fit_input(
        shifts, bf_coords, shape, dk, resolution, smoothness, huber_delta, n_irls
    )
    center = (
        (float(shape[0] // 2), float(shape[1] // 2))
        if polar_center is None
        else (float(polar_center[0]), float(polar_center[1]))
    )
    band, fit_mask, target = _fit_target(
        shifts,
        bf_coords,
        shape,
        center,
        seam_deg,
        excluded_band_half_width,
        subtract_mean_shift,
    )

    basis, operator, r_max = _operator_for(
        shape, center, seam_deg, resolution, dk, rotation_deg, fit_mask, operator_cache
    )
    prior = _curvature_prior(resolution, device)
    c, weights = _solve_chi(
        operator, target, prior, smoothness, huber_delta, n_irls, gauge
    )
    fit_rms, inlier_fraction = _fit_statistics(operator @ c - target, huber_delta)
    chi = (basis @ c).reshape(shape)
    predicted = _chi_to_bright_field_shifts(chi, dk, rotation_deg)
    predicted = predicted[:, bf_coords[:, 0], bf_coords[:, 1]].T

    yy, xx = torch.nonzero(fit_mask, as_tuple=True)
    r_data = float(torch.hypot(yy - center[0], xx - center[1]).max())
    _warn_if_band_is_crossed(excluded_band_half_width, r_data, rotation_deg)
    logger.debug(
        "free-form chi fit: %d pixels, rms %.3g A, inliers %.3f, min weight %.3g",
        int(fit_mask.sum()),
        fit_rms,
        inlier_fraction,
        float(weights.min()),
    )
    return FreeformChiFit(
        chi=chi,
        control_points=c.reshape(resolution),
        fit_mask=fit_mask,
        excluded_band=band,
        predicted_shifts=predicted,
        fit_rms=fit_rms,
        inlier_fraction=inlier_fraction,
        seam_winding=_seam_winding(c, resolution, r_data, r_max),
        polar_center=center,
        seam_deg=float(seam_deg),
        r_max=r_max,
        resolution=resolution,
    )

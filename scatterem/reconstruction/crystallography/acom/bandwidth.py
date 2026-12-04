"""Detector-position bandwidth for harmonic ACOM, derived from the measurement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["PositionBandwidthEstimate", "estimate_position_bandwidth"]


@dataclass(frozen=True)
class PositionBandwidthEstimate:
    """Robust isotropic detector-position scale from paired calibration peaks.

    Parameters
    ----------
    sigma_q : float
        Isotropic one-coordinate Gaussian standard deviation in 1/Angstrom.
    bias_q : tuple of float
        Component-wise median residual ``(qy, qx)`` in 1/Angstrom.
    n_samples : int
        Number of paired peak positions used.
    quantile : float
        Radial residual quantile converted to ``sigma_q``.
    """

    sigma_q: float
    bias_q: tuple[float, float]
    n_samples: int
    quantile: float


def estimate_position_bandwidth(
    observed_q: Tensor,
    reference_q: Tensor,
    *,
    quantile: float = 0.5,
    min_samples: int = 16,
    floor_q: float = 0.0,
) -> PositionBandwidthEstimate:
    """Estimate an isotropic reciprocal-space position width from paired peaks.

    The two inputs contain corresponding detector coordinates in ``(qy, qx)``
    order and 1/Angstrom, each with shape ``(P, 2)``. The component-wise median
    residual is removed before measuring a radial quantile. For an isotropic
    two-dimensional Gaussian, radial residuals are Rayleigh distributed, so
    ``r_quantile / sqrt(-2 log(1 - quantile))`` estimates the per-coordinate
    standard deviation.

    This is an offline robust scale estimate, not a differentiable operation.
    The residual calculation is promoted to float64 so half-precision inputs
    are supported and reductions do not depend on the input dtype. Returning
    Python values synchronizes accelerator inputs with the host. The reported
    bias is diagnostic and is not applied to either input.

    Parameters
    ----------
    observed_q : Tensor
        Observed detector coordinates, shape ``(P, 2)``, in 1/Angstrom.
    reference_q : Tensor
        Corresponding reference coordinates, shape ``(P, 2)``, in 1/Angstrom.
    quantile : float, optional
        Open-interval radial quantile used for the robust scale. Default 0.5.
    min_samples : int, optional
        Minimum number of coordinate pairs. Default 16.
    floor_q : float, optional
        Nonnegative lower bound on the returned width, in 1/Angstrom.

    Returns
    -------
    PositionBandwidthEstimate
        Estimated scale, residual bias, sample count, and quantile.

    Raises
    ------
    ValueError
        If shapes, dtypes, devices, values, or scalar settings are invalid.
    """
    if observed_q.ndim != 2 or observed_q.shape[-1:] != (2,):
        raise ValueError("observed_q shape must be (P, 2)")
    if reference_q.shape != observed_q.shape:
        raise ValueError("reference_q shape must match observed_q")
    if (
        not observed_q.dtype.is_floating_point
        or not reference_q.dtype.is_floating_point
    ):
        raise ValueError("observed_q and reference_q must have floating dtypes")
    if observed_q.device != reference_q.device:
        raise ValueError("observed_q and reference_q must be on the same device")
    if not bool(torch.isfinite(observed_q).all()) or not bool(
        torch.isfinite(reference_q).all()
    ):
        raise ValueError("observed_q and reference_q must contain finite values")
    if not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if observed_q.shape[0] < min_samples:
        raise ValueError(
            f"paired coordinates contain fewer than min_samples={min_samples} rows"
        )
    quantile = float(quantile)
    if not math.isfinite(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be finite and strictly between 0 and 1")
    floor_q = float(floor_q)
    if not math.isfinite(floor_q) or floor_q < 0.0:
        raise ValueError("floor_q must be finite and nonnegative")

    # Calibration is offline and returns Python values, so promote before the
    # reductions: torch.quantile has no half/bfloat16 implementation, and the
    # wider arithmetic avoids making the estimate depend on reduction dtype.
    residual = observed_q.to(torch.float64) - reference_q.to(torch.float64)
    bias = residual.median(dim=0).values
    radius = torch.linalg.vector_norm(residual - bias, dim=1)
    radial_quantile = torch.quantile(radius, quantile)
    rayleigh_factor = math.sqrt(-2.0 * math.log1p(-quantile))
    sigma_q = max(float(radial_quantile) / rayleigh_factor, floor_q)
    return PositionBandwidthEstimate(
        sigma_q=sigma_q,
        bias_q=(float(bias[0]), float(bias[1])),
        n_samples=observed_q.shape[0],
        quantile=quantile,
    )

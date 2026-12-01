"""Complex probe aperture from bright-field shifts and the mean diffraction pattern.

Assembles the free-form phase fit of :mod:`._freeform_chi` into an aperture:
bright-field mask from the mean pattern, the bright-field disc rolled onto the
grid centre, the phase fitted there, amplitude from the rolled mean pattern.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.data.datasets import _normalized_mean_pattern

from ._freeform_chi import FreeformChiFit, fit_freeform_chi_to_bright_field_shifts

__all__ = ["FreeformAperture", "complex_aperture_from_bright_field_shifts"]


@dataclass(frozen=True)
class FreeformAperture:
    """Result of :func:`complex_aperture_from_bright_field_shifts`.

    Parameters
    ----------
    complex_aperture : Tensor
        ``amplitude * exp(-1j * chi)``, shape ``(H, W)``, complex64, on the
        bright-field-centred grid.
    amplitude : Tensor
        Rolled mean pattern over its maximum, zero in the excluded band,
        shape ``(H, W)``, float32.
    bright_field_mask : Tensor
        Boolean ``(H, W)`` bright-field mask in the input (unrolled) frame.
    roll : tuple of int
        ``(dy, dx)`` roll that moved the bright-field centroid to
        ``(H // 2, W // 2)``; ``(0, 0)`` without centring.
    fit : FreeformChiFit
        The phase fit, in the rolled frame.
    """

    complex_aperture: Tensor
    amplitude: Tensor
    bright_field_mask: Tensor
    roll: tuple[int, int]
    fit: FreeformChiFit


def complex_aperture_from_bright_field_shifts(
    mean_pattern: Tensor,
    shifts: Tensor,
    dk: float,
    rotation_deg: float,
    *,
    bright_field_mask: Tensor | None = None,
    bf_threshold: float = 0.3,
    center_bright_field: bool = True,
    **fit_kwargs,
) -> FreeformAperture:
    """Assemble a complex probe aperture from bright-field shifts and the mean pattern.

    The bright-field mask is ``mean_pattern / max > bf_threshold`` unless
    given; its pixels, in ``torch.argwhere`` (row-major) order, are the pixels
    of ``shifts``. With ``center_bright_field`` the grid is rolled so the
    bright-field centroid lands on ``(H // 2, W // 2)``; the phase is then fitted
    with :func:`fit_freeform_chi_to_bright_field_shifts` on the rolled grid and
    the amplitude is the rolled, max-normalized mean pattern, zeroed in the
    excluded band.

    Parameters
    ----------
    mean_pattern : Tensor
        Mean diffraction pattern, shape ``(H, W)``, real, non-negative.
    shifts : Tensor
        Bright-field shifts ``[y, x]`` in Angstrom, shape ``(N, 2)`` with
        ``N`` the number of bright-field pixels.
    dk : float
        Detector pixel size in 1/Angstrom.
    rotation_deg : float
        Scan rotation in degrees.
    bright_field_mask : Tensor, optional
        Boolean ``(H, W)`` mask overriding the threshold. Default is None.
    bf_threshold : float, optional
        Threshold on the max-normalized mean pattern. Default is 0.3.
    center_bright_field : bool, optional
        Roll the bright-field centroid onto the grid centre. Default is True.
    **fit_kwargs
        Forwarded to :func:`fit_freeform_chi_to_bright_field_shifts`
        (``polar_center``, ``seam_deg`` and ``excluded_band_half_width`` refer
        to the rolled grid).

    Returns
    -------
    FreeformAperture
        The aperture, its amplitude, the mask, the roll and the phase fit.

    Raises
    ------
    ValueError
        If ``mean_pattern`` is not 2-D, or the number of shifts differs from
        the number of bright-field pixels (and as the fit raises).
    """
    if mean_pattern.ndim != 2:
        raise ValueError(
            f"mean_pattern must be 2-D, got shape {tuple(mean_pattern.shape)}"
        )
    shape = (int(mean_pattern.shape[0]), int(mean_pattern.shape[1]))
    normalized = _normalized_mean_pattern(mean_pattern)
    mask = (
        normalized > bf_threshold
        if bright_field_mask is None
        else bright_field_mask.bool()
    )
    coords = torch.argwhere(mask.to(mean_pattern.device))
    if len(coords) != len(shifts):
        raise ValueError(
            f"got {len(shifts)} shifts for {len(coords)} bright-field pixels"
        )
    roll = (0, 0)
    if center_bright_field:
        centroid = coords.double().mean(0)
        roll = (
            shape[0] // 2 - round(float(centroid[0])),
            shape[1] // 2 - round(float(centroid[1])),
        )
    rolled = (coords + torch.tensor(roll, device=coords.device)) % torch.tensor(
        shape, device=coords.device
    )
    fit = fit_freeform_chi_to_bright_field_shifts(
        shifts, rolled.to(shifts.device), shape, dk, rotation_deg, **fit_kwargs
    )
    amplitude = torch.roll(normalized, roll, dims=(0, 1)).to(fit.chi.device)
    amplitude = (amplitude * ~fit.excluded_band).float()
    # chi has the sign of ``lens_wavefront``; probes apply exp(-1j * chi).
    aperture = (amplitude * torch.exp(-1j * fit.chi)).to(torch.complex64)
    return FreeformAperture(
        complex_aperture=aperture,
        amplitude=amplitude,
        bright_field_mask=mask,
        roll=roll,
        fit=fit,
    )

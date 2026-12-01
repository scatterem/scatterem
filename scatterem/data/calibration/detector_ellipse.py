"""Fit the bright-field disk as an ellipse, for the detector warp.

Ported, with his agreement, from Sebastian Kruber's ``el4dstem``
(``el4dstem/detector.py``: ``fit_detector``, ``_fit_disk_edge``). The method
and its validation are in his ``doc/theory/theory_distortions.md`` §2, which
also derives the model-side use of the warp
(:mod:`scatterem.data.detector_warp`; eqs 2.1 and 2.5).

Two passes over a low-noise mean pattern:

1. **Seed**: the centre and covariance of the pixels above a threshold (second
   moments). Robust, but its ``2 sigma`` contour is the disk edge only for a
   uniform, sharp disk.
2. **Edge refinement**: per azimuth, the steepest falling edge of a radial
   profile of the lightly smoothed pattern (parabolic sub-sample refinement),
   a median / MAD filter of the edge radii, then a least-squares conic through
   the edge points. The seed is kept when too few edge points survive (a disk
   cut by the detector edge) or the conic is not an ellipse.

:meth:`DetectorEllipse.warp` is the detector warp ``W`` of
:mod:`scatterem.data.detector_warp`; :meth:`DetectorEllipse.apply` writes it
into ``meta.detector_warp``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from scatterem.data.detector_warp import as_detector_warp, detector_warp_matrix

logger = logging.getLogger(__name__)

__all__ = ["DetectorEllipse", "fit_detector_ellipse"]

#: Curvature below which the sub-pixel parabola reports no shift.
_PARABOLA_FLOOR = 1e-12


@dataclass(frozen=True)
class DetectorEllipse:
    """The bright-field disk on the detector, as an ellipse.

    Attributes
    ----------
    center_yx_px : tuple of float
        Disk centre ``(row, col)``, absolute pixel coordinates.
    semi_major_px, semi_minor_px : float
        Semi-axes, pixels.
    tilt_deg : float
        Major-axis angle from the row axis toward the column axis, in
        ``(-90, 90]`` degrees.
    refined : bool
        Whether the edge refinement was used (else the moment seed).
    """

    center_yx_px: tuple[float, float]
    semi_major_px: float
    semi_minor_px: float
    tilt_deg: float
    refined: bool

    @property
    def ellipticity(self) -> float:
        """``1 - b / a``, minor over major semi-axis; 0 for a round disk."""
        return 1.0 - self.semi_minor_px / self.semi_major_px

    @property
    def radius_px(self) -> float:
        """Mean radius ``sqrt(a b)``, which the warp keeps."""
        return math.sqrt(self.semi_major_px * self.semi_minor_px)

    def warp(self) -> np.ndarray:
        """The detector warp ``W`` that maps this ellipse to a round disk.

        Returns
        -------
        numpy.ndarray
            ``(2, 2)`` float64 (:func:`~scatterem.data.detector_warp.detector_warp_matrix`).
        """
        return detector_warp_matrix(self.ellipticity, self.tilt_deg)

    def apply(self, meta: Any) -> None:
        """Set ``meta.detector_warp`` to :meth:`warp` and its centre.

        Parameters
        ----------
        meta : AcquisitionMetadata
            The metadata of the dataset the mean pattern came from. A virtual
            bright field built after this call reads the warp.
            ``meta.detector_warp_centre`` becomes :attr:`center_yx_px`, the
            pivot of the warp in the iterative forward model, so the mean
            pattern must be in the stored detector frame of that dataset.
        """
        meta.detector_warp = as_detector_warp(self.warp())
        meta.detector_warp_centre = tuple(float(v) for v in self.center_yx_px)


def fit_detector_ellipse(
    mean_pattern: Any,
    *,
    mask: Any = None,
    threshold_fraction: float = 0.5,
    refine_edge: bool = True,
) -> DetectorEllipse:
    """Fit the bright-field disk of a mean diffraction pattern as an ellipse.

    Parameters
    ----------
    mean_pattern : array_like
        ``(H, W)`` mean pattern, centred layout as stored in the dataset
        (``dataset.array.mean((0, 1))``), in the frame the reconstruction
        uses (after any detector transpose).
    mask : array_like of bool, optional
        ``(H, W)``, True on bad pixels. They are left out of the seed and
        inpainted before the edge refinement.
    threshold_fraction : float, optional
        Seed threshold, as a fraction from the pattern's minimum to its
        maximum. Default 0.5.
    refine_edge : bool, optional
        Refine the seed by the edge conic fit. Default True.

    Returns
    -------
    DetectorEllipse
        The fitted disk.

    Raises
    ------
    ValueError
        If the pattern is not 2-D, or no pixel is above the threshold.
    """
    frame = np.asarray(mean_pattern, dtype=np.float64)
    if frame.ndim != 2:
        raise ValueError(f"mean_pattern must be 2-D, got shape {frame.shape}")
    bad = np.zeros(frame.shape, bool) if mask is None else np.asarray(mask, bool)
    center, major, minor, tilt = _moment_seed(frame, bad, threshold_fraction)
    refined = None
    if refine_edge:
        refined = _fit_disk_edge(_inpaint(frame, bad), center, math.sqrt(major * minor))
    if refined is not None:
        center, major, minor, tilt = refined
    else:
        logger.info("detector ellipse: edge refinement failed, keeping the seed")
    fit = DetectorEllipse(
        center_yx_px=(float(center[0]), float(center[1])),
        semi_major_px=float(major),
        semi_minor_px=float(minor),
        tilt_deg=_normalize_tilt(tilt),
        refined=refined is not None,
    )
    logger.info(
        "detector ellipse: centre %s px, e = %.4f, tilt %.2f deg, radius %.2f px",
        fit.center_yx_px,
        fit.ellipticity,
        fit.tilt_deg,
        fit.radius_px,
    )
    return fit


def _moment_seed(frame: np.ndarray, bad: np.ndarray, threshold_fraction: float):
    """``(centre, semi_major, semi_minor, tilt_deg)`` from second moments."""
    good = frame[~bad]
    threshold = good.min() + threshold_fraction * (good.max() - good.min())
    ys, xs = np.nonzero((frame >= threshold) & ~bad)
    if ys.size == 0:
        raise ValueError("no pixel of the mean pattern is above the seed threshold")
    cy, cx = ys.mean(), xs.mean()
    dy, dx = ys - cy, xs - cx
    cov = np.array(
        [[(dy * dy).mean(), (dy * dx).mean()], [(dy * dx).mean(), (dx * dx).mean()]]
    )
    evals, evecs = np.linalg.eigh(cov)  # ascending: minor, major
    minor, major = 2.0 * np.sqrt(np.maximum(evals, 0.0))
    tilt = math.degrees(math.atan2(evecs[1, 1], evecs[0, 1]))
    return (cy, cx), float(major), float(minor), tilt


def _edge_radii(frame, center, radius, n_azimuth):
    """Per-azimuth radii of the steepest falling edge, and which ones to keep."""
    ny, nx = frame.shape
    cy, cx = center
    smooth = gaussian_filter(frame, 1.5, mode="nearest")
    r_hi = min(1.5 * radius, cy - 1.0, cx - 1.0, ny - 2.0 - cy, nx - 2.0 - cx)
    r_lo = 0.5 * radius
    if r_hi <= r_lo + 4.0:
        return None
    n_r = max(64, int(2.0 * (r_hi - r_lo)))
    radii = np.linspace(r_lo, r_hi, n_r)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    rows = cy + radii[None, :] * np.cos(theta)[:, None]
    cols = cx + radii[None, :] * np.sin(theta)[:, None]
    coords = np.stack([rows.ravel(), cols.ravel()])
    profiles = map_coordinates(smooth, coords, order=1, mode="nearest")
    grad = np.asarray(np.gradient(profiles.reshape(n_azimuth, n_r), radii, axis=1))
    idx = np.argmin(grad, axis=1)
    rows_a = np.arange(n_azimuth)
    depth = grad[rows_a, idx]
    keep = (idx > 0) & (idx < n_r - 1) & (depth < 0.1 * depth.min())
    i = np.clip(idx, 1, n_r - 2)
    g0, g1, g2 = (grad[rows_a, i + d] for d in (-1, 0, 1))
    denom = g0 - 2.0 * g1 + g2
    safe = np.where(denom == 0, 1.0, denom)
    shift = np.where(np.abs(denom) > _PARABOLA_FLOOR, 0.5 * (g0 - g2) / safe, 0.0)
    r_edge = radii[i] + np.clip(shift, -1.0, 1.0) * (radii[1] - radii[0])
    return theta, r_edge, keep


def _robust_keep(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``keep`` AND within ``max(3 * 1.4826 * MAD, 2 px)`` of the kept median.

    The disk-edge outlier filter: a beam-stop arm, an inpainted column or a
    Bragg-disk edge moves a few azimuths far from the edge.
    """
    # With no edge point, the median is 0 and no point survives the filter.
    median = float(np.median(values[keep])) if keep.any() else 0.0
    mad = float(np.median(np.abs(values[keep] - median))) if keep.any() else 0.0
    return keep & (np.abs(values - median) <= max(3.0 * 1.4826 * mad, 2.0))


def _fit_disk_edge(frame, center, radius, *, n_azimuth=360, min_points=60):
    """Edge-refined ``(centre, semi_major, semi_minor, tilt_deg)``, or None."""
    edges = _edge_radii(frame, center, radius, n_azimuth)
    if edges is None:
        return None
    theta, r_edge, keep = edges
    keep = _robust_keep(r_edge, keep)
    if keep.sum() < min_points:
        return None
    conic = _conic_ellipse(
        r_edge[keep] * np.cos(theta[keep]) / radius,
        r_edge[keep] * np.sin(theta[keep]) / radius,
    )
    return None if conic is None else _scaled(conic, center, radius)


def _scaled(conic, center, radius: float):
    """A conic of radius-scaled, seed-centred coordinates back in pixels."""
    (oy, ox), major, minor, tilt = conic
    centre = (center[0] + oy * radius, center[1] + ox * radius)
    return centre, major * radius, minor * radius, tilt


def _conic_ellipse(py: np.ndarray, px: np.ndarray):
    """Least-squares conic through ``(py, px)``: centre, semi-axes, tilt; or None."""
    design = np.stack([py**2, py * px, px**2, py, px, np.ones_like(py)], axis=1)
    a, b, c, d, e, f = np.linalg.svd(design, full_matrices=False)[2][-1]
    m = np.array([[a, b / 2.0], [b / 2.0, c]])
    if np.linalg.det(m) <= 0:  # a hyperbola or parabola, not an ellipse
        return None
    lin = np.array([d, e])
    ctr = np.linalg.solve(2.0 * m, -lin)
    f0 = float(ctr @ m @ ctr + lin @ ctr + f)
    evals, evecs = np.linalg.eigh(m / -f0)  # ascending: major axis first
    real = bool(evals[0] > 0)  # False: an "imaginary" ellipse, no real points
    axes = 1.0 / np.sqrt(np.abs(evals))
    tilt = math.degrees(math.atan2(evecs[1, 0], evecs[0, 0]))
    fit = (float(ctr[0]), float(ctr[1])), float(axes[0]), float(axes[1]), tilt
    return fit if real else None


def _inpaint(frame: np.ndarray, bad: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Fill ``bad`` pixels by normalised convolution of their good neighbours."""
    if not bad.any():
        return frame
    num = gaussian_filter(np.where(bad, 0.0, frame), sigma, mode="nearest")
    den = gaussian_filter((~bad).astype(np.float64), sigma, mode="nearest")
    out = frame.copy()
    out[bad] = (num / np.maximum(den, 1e-8))[bad]
    return out


def _normalize_tilt(tilt_deg: float) -> float:
    """Fold an axis angle into ``(-90, 90]``: an axis has no direction."""
    return float(-((-tilt_deg + 90.0) % 180.0 - 90.0))

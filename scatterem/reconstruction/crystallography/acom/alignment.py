"""Per-pattern beam alignment and elliptical correction of Bragg-disk positions.

ACOM compares measured and predicted disk positions to within a kernel width
``delta`` of a few hundredths of an inverse Angstrom. Two properties of a
real scan move disks by more than that:

* **Descan drift.** As the probe is scanned the whole diffraction pattern can
  slide on the detector, by a few pixels over a small field and by tens of
  pixels over a large one. The direct beam moves with it, so its position in
  each pattern is the reference to measure disk positions from.
  :func:`track_direct_beam` finds it, provided it is not saturated.
* **Elliptical distortion.** Post-specimen lenses and the projector stretch the
  pattern along one axis. It is small when well tuned (a fraction of a percent
  for the AlN scan this was written for) but it is systematic, so it shifts
  every ring the same way. :func:`fit_ellipticity` measures it from the radii
  of disks on known rings, and :func:`correct_ellipticity` removes it.

:func:`fit_pixel_size` finds the reciprocal pixel size from the radii of the
  measured disks. It uses only the shells the data actually populate: in a
  strongly textured film many kinematic rings are absent (a [0001] fibre shows
  only the hk.0 rings), and a fit that expects them is biased.

:func:`pixels_to_q` chains both into the ``(qy, qx)`` array that
:meth:`~scatterem.data.sparse_bragg.BraggPeakTable.from_peak_list` takes.

Conventions: positions are ``(row, col)`` = ``(qy, qx)`` as everywhere in
ACOM, the azimuth is ``phi = atan2(qy, qx)``, and the ellipticity model is
``r(phi) = r0 * (1 + a cos 2 phi + b sin 2 phi)``, first order in the distortion
(the error against an exact ellipse is of order ``eps**2``, below ``1e-4`` for
``eps < 0.01``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "EllipseFit",
    "PixelSizeFit",
    "correct_ellipticity",
    "fit_ellipticity",
    "fit_pixel_size",
    "pixels_to_q",
    "track_direct_beam",
]


def track_direct_beam(
    patterns: Any,
    nominal_center: tuple[float, float] | None = None,
    *,
    half_window: int = 14,
    threshold_rel: float = 0.5,
    chunk_size: int = 1024,
) -> tuple[Tensor, Tensor]:
    """Locate the direct beam in every pattern by a thresholded centroid.

    The centroid is taken over a ``(2 * half_window + 1)`` square around
    ``nominal_center``, using only the part of each pattern above
    ``threshold_rel`` of its brightest pixel in that window, so the halo and
    the noise floor do not pull it. The beam must be the brightest feature in
    the window and must fit inside it for every pattern.

    Parameters
    ----------
    patterns : array_like
        Diffraction patterns of shape ``(B, H, W)``; any numeric dtype. An
        ``h5py`` dataset works: it is read ``chunk_size`` patterns at a time.
    nominal_center : tuple of float, optional
        Approximate beam position ``(row, col)`` in pixels. ``None`` uses the
        brightest pixel of the mean of the first ``chunk_size`` patterns.
    half_window : int, optional
        Half-width of the search window in pixels; it must exceed the largest
        drift. Default 14.
    threshold_rel : float, optional
        Fraction of the window maximum below which pixels get no weight, in
        ``[0, 1)``. Default 0.5.
    chunk_size : int, optional
        Patterns converted to float at once. Default 1024.

    Returns
    -------
    centers : torch.Tensor
        Beam position ``(row, col)`` of every pattern in pixels, ``(B, 2)``
        float32. A pattern with no signal in the window gets the nominal
        centre.
    peak : torch.Tensor
        Brightest value in the window, ``(B,)`` float32. Compare it with the
        detector's saturation value: a saturated beam has a flat top and its
        centroid is a poor reference.

    Raises
    ------
    ValueError
        If ``patterns`` is not three-dimensional, or ``threshold_rel`` or
        ``half_window`` is out of range.
    """
    shape = tuple(patterns.shape)
    if len(shape) != 3:
        raise ValueError(f"patterns must be (B, H, W), got shape {shape}")
    if not 0.0 <= threshold_rel < 1.0:
        raise ValueError("threshold_rel must be in [0, 1)")
    if half_window < 1:
        raise ValueError("half_window must be at least 1")
    n, h, w = shape
    if nominal_center is None:
        first = torch.as_tensor(np.asarray(patterns[: min(n, chunk_size)]))
        mean = first.float().mean(dim=0)
        flat = int(mean.argmax())
        nominal_center = (float(flat // w), float(flat % w))
    r0, c0 = round(nominal_center[0]), round(nominal_center[1])
    ra, rb = max(r0 - half_window, 0), min(r0 + half_window + 1, h)
    ca, cb = max(c0 - half_window, 0), min(c0 + half_window + 1, w)
    if ra >= rb or ca >= cb:
        raise ValueError("the search window lies outside the patterns")
    yy = torch.arange(ra, rb, dtype=torch.float32)[:, None]
    xx = torch.arange(ca, cb, dtype=torch.float32)[None, :]
    centers = torch.empty(n, 2, dtype=torch.float32)
    peak = torch.empty(n, dtype=torch.float32)
    for b0 in range(0, n, chunk_size):
        win = torch.as_tensor(np.asarray(patterns[b0 : b0 + chunk_size, ra:rb, ca:cb]))
        win = win.float()
        top = win.amax(dim=(1, 2))
        weight = (win - threshold_rel * top[:, None, None]).clamp_min(0.0)
        total = weight.sum(dim=(1, 2))
        ok = total > 0
        safe = total.clamp_min(1e-12)
        cy = (weight * yy).sum(dim=(1, 2)) / safe
        cx = (weight * xx).sum(dim=(1, 2)) / safe
        cy = torch.where(ok, cy, torch.full_like(cy, nominal_center[0]))
        cx = torch.where(ok, cx, torch.full_like(cx, nominal_center[1]))
        centers[b0 : b0 + len(win)] = torch.stack([cy, cx], dim=1)
        peak[b0 : b0 + len(win)] = top
    return centers, peak


@dataclass(frozen=True)
class EllipseFit:
    """Elliptical distortion of a diffraction pattern.

    The radius of a disk on a ring of nominal radius ``r0`` at azimuth ``phi``
    is ``r0 * (1 + a cos 2 phi + b sin 2 phi)``.

    Parameters
    ----------
    a, b : float
        The two strain components (dimensionless).
    n_disks : int
        Number of disks the fit used.
    """

    a: float
    b: float
    n_disks: int = 0

    @property
    def eps(self) -> float:
        """Strain amplitude ``sqrt(a**2 + b**2)``: the half-difference of the axes."""
        return math.hypot(self.a, self.b)

    @property
    def angle_deg(self) -> float:
        """Direction of the long axis in degrees, from ``+qx`` towards ``+qy``."""
        return 0.5 * math.degrees(math.atan2(self.b, self.a))

    @property
    def axis_ratio(self) -> float:
        """Ratio of the long to the short axis, ``(1 + eps) / (1 - eps)``."""
        return (1.0 + self.eps) / (1.0 - self.eps)


def fit_ellipticity(
    qdet: Any,
    ring_radii: Sequence[float],
    *,
    window: float,
    min_disks: int = 50,
) -> EllipseFit:
    """Fit the elliptical distortion from disks lying on known rings.

    Each disk within ``window`` of a nominal ring radius is assigned to the
    nearest ring. The model ``r = r_ring * (1 + a cos 2 phi + b sin 2 phi)`` is
    fitted by least squares with one free scale per ring, so a mis-set
    pixel size or an uneven azimuthal spread of disks (texture) does not leak
    into the strain. Use rings that are well separated (spacing above
    ``2 * window``) and positions already measured from each pattern's own
    beam (:func:`track_direct_beam`).

    Parameters
    ----------
    qdet : array_like
        Disk positions ``(qy, qx)`` relative to the beam, ``(P, 2)``, in the
        same unit as ``ring_radii`` (pixels or inverse Angstrom).
    ring_radii : sequence of float
        Nominal radii of the rings to use, in the unit of ``qdet``; they need
        only be good to ``window``.
    window : float
        Half-width around a ring within which a disk belongs to it.
    min_disks : int, optional
        Rings with fewer disks are skipped. Default 50.

    Returns
    -------
    EllipseFit
        The strain components and the number of disks used.

    Raises
    ------
    ValueError
        If ``qdet`` is not ``(P, 2)`` or no ring has enough disks.
    """
    q = torch.as_tensor(np.asarray(qdet), dtype=torch.float64)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError(f"qdet must be (P, 2), got shape {tuple(q.shape)}")
    rings = torch.as_tensor(list(ring_radii), dtype=torch.float64)
    r = q.norm(dim=1)
    phi = torch.atan2(q[:, 0], q[:, 1])
    nearest = (r[:, None] - rings[None, :]).abs().argmin(dim=1)
    inside = (r - rings[nearest]).abs() < window
    keep_rings = [
        int(k)
        for k in range(len(rings))
        if int((inside & (nearest == k)).sum()) >= min_disks
    ]
    if not keep_rings:
        raise ValueError(
            f"no ring has at least {min_disks} disks within {window} of its radius"
        )
    use = inside & torch.isin(nearest, torch.tensor(keep_rings))
    r_u, phi_u, ring_u = r[use], phi[use], nearest[use]
    # per-ring reference radius: the ring's median, refined jointly below
    ref = torch.stack([r_u[ring_u == k].median() for k in keep_rings])
    index = {k: i for i, k in enumerate(keep_rings)}
    col = torch.tensor([index[int(k)] for k in ring_u])
    rho = r_u / ref[col] - 1.0
    onehot = torch.nn.functional.one_hot(col, len(keep_rings)).to(torch.float64)
    design = torch.cat(
        [torch.cos(2 * phi_u)[:, None], torch.sin(2 * phi_u)[:, None], onehot], dim=1
    )
    coef = torch.linalg.lstsq(design, rho[:, None]).solution[:, 0]
    return EllipseFit(a=float(coef[0]), b=float(coef[1]), n_disks=int(use.sum()))


def correct_ellipticity(qdet: Any, fit: EllipseFit | tuple[float, float]) -> Tensor:
    """Remove a fitted elliptical distortion from disk positions.

    Each position is divided radially by ``1 + a cos 2 phi + b sin 2 phi``.
    Positions must be measured from the beam centre.

    Parameters
    ----------
    qdet : array_like
        Positions ``(..., 2)`` as ``(qy, qx)`` relative to the beam, in any
        unit.
    fit : EllipseFit or tuple of float
        The distortion, or its ``(a, b)`` components.

    Returns
    -------
    torch.Tensor
        Corrected positions, same shape as ``qdet``, float64.

    Raises
    ------
    ValueError
        If the last axis of ``qdet`` is not 2.
    """
    q = torch.as_tensor(np.asarray(qdet), dtype=torch.float64)
    if q.shape[-1] != 2:
        raise ValueError(f"qdet must have a last axis of 2, got shape {tuple(q.shape)}")
    a, b = (fit.a, fit.b) if isinstance(fit, EllipseFit) else (fit[0], fit[1])
    phi = torch.atan2(q[..., 0], q[..., 1])
    scale = 1.0 + a * torch.cos(2 * phi) + b * torch.sin(2 * phi)
    return q / scale[..., None]


def pixels_to_q(
    positions_px: Any,
    scan_index: Any,
    beam_centers: Any,
    dk: float,
    *,
    ellipticity: EllipseFit | tuple[float, float] | None = None,
) -> Tensor:
    """Convert detector pixel positions to ``(qy, qx)`` in inverse Angstrom.

    Subtracts each pattern's own beam centre, optionally removes the elliptical
    distortion, then scales by the reciprocal pixel size. The result is what
    :meth:`~scatterem.data.sparse_bragg.BraggPeakTable.from_peak_list` takes as
    ``qdet``.

    Parameters
    ----------
    positions_px : array_like
        Disk positions ``(row, col)`` in pixels, ``(P, 2)``.
    scan_index : array_like
        Flattened scan index of every disk, ``(P,)`` integers indexing
        ``beam_centers``.
    beam_centers : array_like
        Beam position of every pattern, ``(N, 2)``, for example from
        :func:`track_direct_beam`.
    dk : float
        Reciprocal pixel size in inverse Angstrom per pixel.
    ellipticity : EllipseFit or tuple of float, optional
        Distortion to remove; ``None`` applies no correction.

    Returns
    -------
    torch.Tensor
        ``(P, 2)`` float32 positions in inverse Angstrom.

    Raises
    ------
    ValueError
        If the shapes disagree or ``scan_index`` points outside ``beam_centers``.
    """
    pos = torch.as_tensor(np.asarray(positions_px), dtype=torch.float64)
    idx = torch.as_tensor(np.asarray(scan_index)).long()
    centers = torch.as_tensor(np.asarray(beam_centers), dtype=torch.float64)
    if pos.ndim != 2 or pos.shape[1] != 2 or idx.shape != (pos.shape[0],):
        raise ValueError("positions_px must be (P, 2) and scan_index (P,)")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("beam_centers must be (N, 2)")
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= centers.shape[0]):
        raise ValueError("scan_index points outside beam_centers")
    rel = pos - centers[idx]
    if ellipticity is not None:
        rel = correct_ellipticity(rel, ellipticity)
    return (rel * float(dk)).float()


@dataclass(frozen=True)
class PixelSizeFit:
    """Reciprocal pixel size fitted from the occupied shells of a pattern set.

    Parameters
    ----------
    dk : float
        Reciprocal pixel size in inverse Angstrom per pixel.
    shells : tuple of float
        Radii (inverse Angstrom) of the shells that the data populate and the
        fit used, ascending.
    occupancy : tuple of float
        Disks on each used shell relative to the most populated one.
    measured : tuple of float
        Median measured radius of each used shell at the fitted ``dk``.
    n_disks : int
        Disks assigned to the used shells.
    """

    dk: float
    shells: tuple[float, ...]
    occupancy: tuple[float, ...]
    measured: tuple[float, ...]
    n_disks: int

    @property
    def residuals(self) -> tuple[float, ...]:
        """Relative position error ``measured / shell - 1`` of every used shell."""
        return tuple(
            m / q - 1.0 for m, q in zip(self.measured, self.shells, strict=True)
        )


def _assign(r_q: np.ndarray, shells: np.ndarray, window: float) -> np.ndarray:
    """Index of the shell each radius belongs to, ``-1`` when it belongs to none.

    A shell's window is at most ``window`` and at most 45% of the gap to its
    nearest neighbouring shell, so the tail of one ring is never counted as
    the neighbouring, possibly absent, ring.
    """
    gaps = np.diff(shells)
    nearest_gap = np.full(len(shells), np.inf)
    if len(shells) > 1:
        nearest_gap[:-1] = gaps
        nearest_gap[1:] = np.minimum(nearest_gap[1:], gaps)
    width = np.minimum(window, 0.45 * nearest_gap)
    near = np.abs(r_q[:, None] - shells[None, :]).argmin(axis=1)
    return np.where(np.abs(r_q - shells[near]) < width[near], near, -1)


def fit_pixel_size(
    radii_px: Any,
    shell_radii: Sequence[float],
    *,
    dk_guess: float,
    rel_range: float = 0.1,
    window: float = 0.02,
    min_occupancy: float = 0.3,
    min_disks: int = 50,
    max_samples: int = 50_000,
) -> PixelSizeFit:
    """Fit the reciprocal pixel size from disk radii and the candidate shells of a phase.

    A comb of the candidate shell radii is slid over the measured radii for a
    first estimate. The disks are then assigned to their nearest shell, and
    shells holding fewer than ``min_occupancy`` of the most populated shell's
    disks are dropped as absent (or too weak to rely on): a textured film does
    not show every kinematic ring, and expecting one that is not there biases
    the fit. The pixel size is
    finally the weighted least-squares scale between the median radii of the
    occupied shells and their theoretical radii, repeated until the set of used
    shells is stable.

    Parameters
    ----------
    radii_px : array_like
        Distances of the disks from their pattern's beam centre in pixels,
        ``(P,)`` (use :func:`track_direct_beam`; undistort first with
        :func:`correct_ellipticity` when the distortion is known).
    shell_radii : sequence of float
        Candidate shell radii of the phase in inverse Angstrom, all of them;
        absent ones are found and dropped.
    dk_guess : float
        Starting value in inverse Angstrom per pixel, good to within
        ``rel_range`` and to better than half the smallest shell spacing so the
        comb does not lock on the wrong shells.
    rel_range : float, optional
        Relative search range around ``dk_guess``. Default 0.1.
    window : float, optional
        Largest half-width in inverse Angstrom within which a disk belongs to a
        shell; closely spaced shells get at most 45% of their mutual gap.
        Default 0.02.
    min_occupancy : float, optional
        Occupancy below which a shell counts as absent. Weak shells are ignored
        on purpose: calibration should rest on well-populated rings, and the
        tail of a strong ring that spills into a neighbouring shell sits at
        10 to 20% occupancy. Default 0.3.
    min_disks : int, optional
        A shell needs at least this many disks to be used. Default 50.
    max_samples : int, optional
        Disks used for the first comb estimate. Default 50000.

    Returns
    -------
    PixelSizeFit
        The pixel size with the shells used and their residuals.

    Raises
    ------
    ValueError
        If no shell has ``min_disks`` disks within ``window``.
    """
    r = np.asarray(radii_px, dtype=np.float64).ravel()
    shells = np.sort(np.asarray(list(shell_radii), dtype=np.float64))
    sub = r[:: max(1, len(r) // max_samples)]
    grid = np.linspace(dk_guess * (1 - rel_range), dk_guess * (1 + rel_range), 400)
    sigma = window / 2.0
    score = [
        float(
            np.exp(-((sub[:, None] * k - shells[None, :]) ** 2) / (2 * sigma**2)).sum()
        )
        for k in grid
    ]
    dk = float(grid[int(np.argmax(score))])
    used = np.arange(len(shells))
    for _ in range(5):
        near = _assign(r * dk, shells[used], window)
        counts = np.array([(near == i).sum() for i in range(len(used))])
        if counts.max(initial=0) < min_disks:
            raise ValueError(
                f"no shell has at least {min_disks} disks within {window} of it"
            )
        keep = counts >= max(min_disks, min_occupancy * counts.max())
        med = np.array(
            [np.median(r[near == i]) if keep[i] else 0.0 for i in range(len(used))]
        )
        n = np.where(keep, counts, 0).astype(np.float64)
        dk = float((n * shells[used] * med).sum() / (n * med**2).sum())
        if keep.all():
            break
        used = used[keep]
    near = _assign(r * dk, shells[used], window)
    counts = np.array([(near == i).sum() for i in range(len(used))])
    measured = tuple(float(np.median(r[near == i]) * dk) for i in range(len(used)))
    return PixelSizeFit(
        dk=dk,
        shells=tuple(float(q) for q in shells[used]),
        occupancy=tuple(float(c) / float(counts.max()) for c in counts),
        measured=measured,
        n_disks=int(counts.sum()),
    )

"""Seed aperture of a probe from the bright-field shifts of one scan.

The first stage of the two-stage probe retrieval of S. You et al.,
*Transverse quantum-state characterization of programmable electron optics*,
arXiv:2608.05749 (2026). It needs no iterative fit:

1. Each bright-field detector pixel gives a virtual bright-field image.
   :func:`pairwise_bright_field_shifts` measures the shift of each image by
   pairwise registration of neighbour pixels and a graph synchronization,
   first on binned detector pixels, then on the native pixels.
2. :func:`~scatterem.reconstruction.ptychography.direct.complex_aperture_from_bright_field_shifts`
   fits a polar cubic B-spline phase ``chi`` to the shifts in one linear
   least-squares solve, with a curvature prior and Huber reweighting.
3. :meth:`FreeformSeed.seed_aperture` gives the seed of the second stage, the
   aperture amplitude times ``exp(1j * gain * chi)``.

No vortex is modelled. An excluded band along the seam (the needle shadow of
the device) makes the fitted domain simply connected, so a winding shows up
only as the jump of ``chi`` across the seam (:attr:`FreeformSeed.seam_winding`).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from scatterem.utils.subpixel import (
    make_neighbor_pairs,
    pairwise_relative_shifts,
    synchronize_shifts,
)

from ._freeform_aperture import complex_aperture_from_bright_field_shifts

logger = logging.getLogger(__name__)

__all__ = [
    "FreeformSeed",
    "FreeformSeedConfig",
    "freeform_seed_from_scan",
    "pairwise_bright_field_shifts",
    "point_invert_detector",
]


def _interp_to_all(
    src_xy: np.ndarray, vals: np.ndarray, dst_xy: np.ndarray
) -> np.ndarray:
    """Cubic scattered interpolation; nearest outside the convex hull."""
    from scipy.interpolate import griddata  # noqa: PLC0415  (scipy loads slowly)

    out = griddata(src_xy, vals, dst_xy, method="cubic", fill_value=np.nan)
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        out[bad] = griddata(src_xy, vals, dst_xy[bad], method="nearest")
    return out


def _bin_nodes(
    spectra: Tensor, coords: np.ndarray, bin_factor: int
) -> tuple[np.ndarray, Tensor, np.ndarray]:
    """Average the spectra of the pixels in each ``bin_factor`` detector block.

    Returns the integer block keys, the mean spectrum of each block and the
    mean pixel position of each block.
    """
    dev = spectra.device
    cen = coords.mean(0)
    key = np.ceil((coords - cen) / bin_factor).astype(np.int64)
    uniq, inv_np = np.unique(key, axis=0, return_inverse=True)
    inv_np = inv_np.reshape(-1)
    inv = torch.as_tensor(inv_np, device=dev)
    nb = len(uniq)
    cnt = torch.bincount(inv, minlength=nb).to(spectra.real.dtype)
    binned = torch.zeros((nb, *spectra.shape[1:]), device=dev, dtype=spectra.dtype)
    binned.index_add_(0, inv, spectra)
    binned /= cnt[:, None, None]
    node_xy = np.stack([np.bincount(inv_np, coords[:, d], nb) for d in (0, 1)], 1)
    node_xy /= np.bincount(inv_np, minlength=nb)[:, None]
    return uniq, binned, node_xy


def _log_pass(
    bin_factor: int, pairs: Tensor, inc: Tensor, t: Tensor, d: Tensor
) -> None:
    """Log the size of the increment and the pair residual of one pass."""
    q = torch.quantile(
        inc.norm(dim=1), torch.tensor([0.5, 0.9, 0.99, 1.0], device=inc.device)
    )
    res = (t[pairs[:, 1]] - t[pairs[:, 0]] - d).norm(dim=1)
    logger.info(
        "pairwise bin=%d: %d pairs, |inc| p50/p90/p99/max=%s px, "
        "pair residual p50/p99=%.3f/%.3f px",
        bin_factor,
        len(pairs),
        "/".join(f"{float(v):.2f}" for v in q),
        float(res.median()),
        float(torch.quantile(res, 0.99)),
    )


def pairwise_bright_field_shifts(
    spectra: Tensor,
    coords: np.ndarray,
    bin_factors: tuple[int, ...] = (2, 1),
    upsample: int = 10,
    connectivity: int = 8,
    sync_irls: int = 0,
) -> Tensor:
    """Measure the shifts of virtual bright-field images, coarse to fine.

    Each pass registers neighbour pixels pairwise
    (:func:`~scatterem.utils.subpixel.pairwise_relative_shifts`) and solves for
    one shift per node (:func:`~scatterem.utils.subpixel.synchronize_shifts`).
    A pass with ``bin_factor > 1`` averages the images of each detector block,
    and cubic interpolation carries the block shifts to all pixels. Each pass
    measures the residual shift after the images are moved back by the shifts
    of the earlier passes.

    Parameters
    ----------
    spectra : Tensor
        ``(N, Ry, Rx)`` complex 2D FFTs of the virtual bright-field images.
    coords : numpy.ndarray
        ``(N, 2)`` integer detector pixels ``[row, col]`` of the images.
    bin_factors : tuple of int, optional
        Detector binning of each pass. Default is ``(2, 1)``.
    upsample : int, optional
        Upsampling factor of the sub-pixel registration. Default is 10.
    connectivity : int, optional
        4 or 8 neighbours per pixel. Default is 8.
    sync_irls : int, optional
        Huber reweighting passes of the synchronization. Without them a few
        grossly wrong pairs spread over the graph. Default is 0.

    Returns
    -------
    Tensor
        ``(N, 2)`` float32 shifts ``[y, x]`` in scan pixels, zero mean.
    """
    dev = spectra.device
    n, ry, rx = spectra.shape
    ky = torch.fft.fftfreq(ry, device=dev).reshape(1, ry, 1)
    kx = torch.fft.fftfreq(rx, device=dev).reshape(1, 1, rx)
    total = torch.zeros((n, 2), device=dev)
    work = spectra
    for bn in bin_factors:
        if bn > 1:
            node_coords, nodes, node_xy = _bin_nodes(work, coords, bn)
        else:
            node_coords, nodes, node_xy = coords, work, None
        pairs = make_neighbor_pairs(torch.as_tensor(node_coords), connectivity).to(dev)
        d = pairwise_relative_shifts(nodes, pairs, upsample)
        t = synchronize_shifts(len(node_coords), pairs, d.double(), n_irls=sync_irls)
        t = (t - t.mean(0)).float()
        if node_xy is not None:
            inc = torch.as_tensor(
                _interp_to_all(node_xy, t.cpu().numpy(), coords.astype(float)),
                device=dev,
                dtype=torch.float32,
            )
        else:
            inc = t
        inc = inc - inc.mean(0)
        total = total + inc
        work = work * torch.exp(
            -2j * math.pi * (inc[:, 1, None, None] * kx + inc[:, 0, None, None] * ky)
        )
        if logger.isEnabledFor(logging.INFO):
            _log_pass(bn, pairs, inc, t, d)
    return total


@dataclass(frozen=True)
class FreeformSeedConfig:
    """Settings of :func:`freeform_seed_from_scan`.

    The defaults are the settings of the paper's production runs.

    Parameters
    ----------
    bf_threshold : float
        Bright-field pixels: mean pattern over its maximum above this value.
    bin_factors : tuple of int
        Detector binning of each registration pass, coarse to fine.
    upsample : int
        Upsampling factor of the sub-pixel registration.
    sync_irls : int
        Huber reweighting passes of the shift synchronization.
    scan_crop : int or None
        Use only the centred ``scan_crop`` x ``scan_crop`` scan positions for
        the virtual images. None uses all positions.
    resolution : tuple of int
        Control grid ``(n_r, n_t)`` of the polar spline.
    smoothness : float
        Weight of the curvature prior, relative to the mean column energy of
        the shift operator.
    n_irls : int
        Huber reweighting passes of the phase fit.
    huber_delta : float or None
        Huber threshold of the phase fit in Angstrom. None: plain least squares.
    band_half_width : float
        Half width in pixels of the excluded band along the seam. 0 excludes
        no band.
    polar_center : tuple of float or None
        Polar origin ``(row, col)`` on the bright-field-centred grid. None: the
        grid centre, which is the bright-field centroid.
    """

    bf_threshold: float = 0.3
    bin_factors: tuple[int, ...] = (2, 1)
    upsample: int = 10
    sync_irls: int = 3
    scan_crop: int | None = None
    resolution: tuple[int, int] = (12, 24)
    smoothness: float = 1e-2
    n_irls: int = 5
    huber_delta: float | None = 5.0
    band_half_width: float = 7.0
    polar_center: tuple[float, float] | None = None


@dataclass(frozen=True)
class FreeformSeed:
    """Result of :func:`freeform_seed_from_scan`.

    All tensors are on the device of the scan.

    Parameters
    ----------
    complex_aperture : Tensor
        ``amplitude * exp(-1j * chi)``, complex64, ``(H, W)``, on the
        bright-field-centred grid.
    aberration_phase : Tensor
        Fitted phase ``chi`` in radians, float32, ``(H, W)``.
    aperture_amplitude : Tensor
        Rolled mean pattern over its maximum, zero in the band, float32.
    seam_winding : Tensor
        Phase jump across the seam per radial control row inside the data, in
        units of ``2 pi``. A diagnostic only.
    polar_center : tuple of float
        Polar origin ``(row, col)`` of the fit.
    fit_rms : float
        RMS shift residual of the fit in Angstrom.
    shifts : Tensor
        ``(N, 2)`` bright-field shifts ``[y, x]`` in Angstrom, zero mean.
    fit_mask : Tensor
        Boolean ``(H, W)``: the pixels whose shifts were fitted.
    timings : dict
        Wall time in seconds of each step and of the total.
    """

    complex_aperture: Tensor
    aberration_phase: Tensor
    aperture_amplitude: Tensor
    seam_winding: Tensor
    polar_center: tuple[float, float]
    fit_rms: float
    shifts: Tensor
    fit_mask: Tensor
    timings: dict[str, float] = field(default_factory=dict)

    def seed_aperture(self, gain: float = 1.0) -> Tensor:
        """Seed of the second stage: ``amplitude * exp(1j * gain * chi)``.

        The sign of the phase is the one of the paper's production runs,
        which point-invert the detector (:func:`point_invert_detector`) before
        the second stage. ``gain`` scales the whole phase; no term of ``chi``
        is singled out.

        Parameters
        ----------
        gain : float, optional
            Factor on ``chi``. Default is 1.0.

        Returns
        -------
        Tensor
            Complex64 ``(H, W)`` aperture.
        """
        phase = torch.exp(1j * gain * self.aberration_phase)
        return (self.aperture_amplitude * phase).to(torch.complex64)


def point_invert_detector(x: Tensor) -> Tensor:
    """Point-invert the last two axes, ``k -> -k`` on an FFT-centred grid.

    ``roll(flip(x, (-2, -1)), (1, 1), (-2, -1))``: pixel ``(i, j)`` goes to
    ``(-i, -j)`` modulo the grid size. The map is its own inverse.

    Parameters
    ----------
    x : Tensor
        Array with the detector on its last two axes.

    Returns
    -------
    Tensor
        The point-inverted array.
    """
    return torch.roll(torch.flip(x, dims=(-2, -1)), shifts=(1, 1), dims=(-2, -1))


class _Timer:
    """Wall time per step; synchronizes CUDA before each reading."""

    def __init__(self, cuda: bool) -> None:
        self.t: dict[str, float] = {}
        self._cuda = cuda
        self._t0 = time.perf_counter()
        self._last = self._t0

    def lap(self, name: str) -> None:
        if self._cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.t[name] = now - self._last
        self._last = now

    def done(self) -> dict[str, float]:
        return dict(self.t, total=self._last - self._t0)


def _virtual_spectra(cube: Tensor, mask: Tensor, scan_crop: int | None) -> Tensor:
    """FFTs of the virtual bright-field images of the pixels in ``mask``."""
    inds = torch.argwhere(mask)
    sub = cube
    if scan_crop:
        ry, rx = cube.shape[:2]
        y0, x0 = (ry - scan_crop) // 2, (rx - scan_crop) // 2
        sub = cube[y0 : y0 + scan_crop, x0 : x0 + scan_crop]
    vbf = sub[:, :, inds[:, 0], inds[:, 1]]
    return torch.fft.fft2(vbf.permute(2, 0, 1).contiguous(), norm="ortho")


def freeform_seed_from_scan(
    cube: Tensor,
    dk: float,
    dr: float,
    rotation_deg: float,
    seam_deg: float,
    config: FreeformSeedConfig | None = None,
    *,
    operator_cache: dict | None = None,
) -> FreeformSeed:
    """Seed aperture of the probe from the bright-field shifts of one scan.

    Parameters
    ----------
    cube : Tensor
        ``(Ry, Rx, H, W)`` float32 intensities, scan axes first. The detector
        frame is the frame before any point inversion.
    dk : float
        Detector pixel size in 1/Angstrom.
    dr : float
        Scan step in Angstrom (of the positions in ``cube``).
    rotation_deg : float
        Scan rotation in degrees.
    seam_deg : float
        Azimuth of the seam (the needle shadow), ``atan2(dy, dx)`` in degrees.
    config : FreeformSeedConfig, optional
        Settings. Default is None, which uses ``FreeformSeedConfig()``.
    operator_cache : dict, optional
        Cache of the fit operator, shared by fits on the same geometry.

    Returns
    -------
    FreeformSeed
        The aperture, the phase, the shifts and the diagnostics.

    Raises
    ------
    ValueError
        If ``cube`` is not 4-D.
    """
    if cube.ndim != 4:
        raise ValueError(f"cube must be 4-D, got shape {tuple(cube.shape)}")
    cfg = FreeformSeedConfig() if config is None else config
    tm = _Timer(cube.is_cuda)
    mean_dp = cube.mean((0, 1))
    mask = mean_dp / mean_dp.max() > cfg.bf_threshold
    coords = torch.argwhere(mask).cpu().numpy()
    spectra = _virtual_spectra(cube, mask, cfg.scan_crop)
    tm.lap("vbf_fft")
    shifts_px = pairwise_bright_field_shifts(
        spectra, coords, cfg.bin_factors, cfg.upsample, sync_irls=cfg.sync_irls
    )
    del spectra
    tm.lap("pairwise_shifts")
    shifts = (shifts_px - shifts_px.mean(0)) * dr
    fa = complex_aperture_from_bright_field_shifts(
        mean_dp,
        shifts,
        dk,
        rotation_deg,
        bright_field_mask=mask,
        polar_center=cfg.polar_center,
        seam_deg=seam_deg,
        excluded_band_half_width=cfg.band_half_width,
        resolution=tuple(cfg.resolution),
        smoothness=cfg.smoothness,
        huber_delta=cfg.huber_delta,
        n_irls=cfg.n_irls,
        operator_cache=operator_cache,
    )
    tm.lap("chi_fit")
    fit = fa.fit
    return FreeformSeed(
        complex_aperture=fa.complex_aperture,
        aberration_phase=fit.chi.float(),
        aperture_amplitude=fa.amplitude,
        seam_winding=torch.as_tensor(fit.seam_winding),
        polar_center=(float(fit.polar_center[0]), float(fit.polar_center[1])),
        fit_rms=float(fit.fit_rms),
        shifts=shifts,
        fit_mask=fit.fit_mask,
        timings=tm.done(),
    )

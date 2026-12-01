"""Streamed preparation of a large 4D-STEM scan into a centred, binned cache.

The preprocessing of the MEMS vortex-probe paper (S. You et al., *Transverse
quantum-state characterization of programmable electron optics*,
arXiv:2608.05749, 2026). A scan of 512 x 512 positions with a 192 x 192
detector is 39 GB as float32, so :func:`prepare_scan_cache` never holds the
cube in memory. It reads the raw frames three times, in chunks:

1. Mean of the gain-corrected frames. Bad pixels (the detector pixel mask and
   non-finite gain) get the local mean of their good neighbours as fill value.
   The detector rows are flipped, and an ellipse fit
   (:func:`~scatterem.data.calibration.detector_ellipse.fit_detector_ellipse`)
   gives the centre and the radius of the bright-field disk. A known disk
   (:attr:`ScanCacheConfig.disk`) replaces the fit.
2. Total counts and centre of mass (COM) of each pattern inside
   ``com_radius`` disk radii. A least-squares plane over the scan fits the
   descan.
3. Each pattern is shifted by minus the descan plane plus the sub-pixel
   offset that puts the disk centre on the centre pixel of the binned window
   (a Fourier shift). Then the window is cut, binned and written to a ``.npy``
   memory map.

The cache files are ``scan_<name>_bin<b>.npy`` (``(n, N, N)`` float32),
``scan_<name>_bin<b>_mean.npy`` (mean binned pattern),
``scan_<name>_tot.npy`` (window counts of every position) and
``scan_<name>_bin<b>.json`` (calibration and diagnostics).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scatterem.physics.constants import debroglie_at

from ._scan_cache_passes import (
    Frames,
    Window,
    com_pass,
    descan,
    mean_and_fill,
    noise_check,
    robust,
    scan_geometry,
    shift_bin_pass,
    store_into,
)

logger = logging.getLogger(__name__)

__all__ = ["ScanCacheConfig", "prepare_scan_cache", "read_dectris_master"]

_FRAME_ORDER = (
    "flip detector rows (cube.flip(2) on (ny,nx,H,W)) applied before all fits"
)


@dataclass(frozen=True)
class ScanCacheConfig:
    """Settings of :func:`prepare_scan_cache`.

    Parameters
    ----------
    fov_nm : float
        Scan field of view in nm (both directions).
    semiangle_mrad : float
        Probe semi-angle in mrad; with the disk radius it sets ``dk``.
    energy_ev : float
        Beam energy in eV.
    bin_factor : int
        Detector binning of the cache. Default is 2.
    window : int
        Raw detector window around the disk centre, in pixels. Default 192.
    stride : int
        Keep every ``stride``-th scan position in both directions. Default 1.
    crop : int or None
        Keep only the centred ``crop`` x ``crop`` positions (all fits still
        use the full scan). None keeps all.
    chunk : int
        Frames read per chunk. Default 8192.
    shift_chunk : int
        Frames per Fourier-shift batch. Default 4096.
    com_radius : float
        COM window radius in disk radii. Default 1.3.
    fill_size : int
        Box size of the local mean that fills bad pixels. Default 5.
    clip_max : int
        Raw counts above this value are clipped (saturated or flagged
        pixels). Default 60000.
    noise_rows : int
        Scan rows of the cache used by the noise check. Default 64.
    device : str
        Torch device of the computation. Default ``"cuda"``.
    disk : tuple of float or None
        Known bright-field disk ``(row, col, radius)`` in raw pixels, in the
        frame with the detector rows flipped. It replaces both ellipse fits
        (raw and binned); the binned disk is then the window centre and
        ``radius / bin_factor``, round. None fits the disk. Default None.
    """

    fov_nm: float
    semiangle_mrad: float
    energy_ev: float
    bin_factor: int = 2
    window: int = 192
    stride: int = 1
    crop: int | None = None
    chunk: int = 8192
    shift_chunk: int = 4096
    com_radius: float = 1.3
    fill_size: int = 5
    clip_max: int = 60000
    noise_rows: int = 64
    device: str = "cuda"
    disk: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class _KnownDisk:
    """A round disk with the attributes of a ``DetectorEllipse``."""

    center_yx_px: tuple[float, float]
    radius_px: float
    ellipticity: float = 0.0
    tilt_deg: float = 0.0

    @property
    def semi_major_px(self) -> float:
        return self.radius_px

    @property
    def semi_minor_px(self) -> float:
        return self.radius_px


def _fit_disk(pattern: np.ndarray, mask: np.ndarray | None = None) -> Any:
    """The ellipse fit of the bright-field disk (imported on use)."""
    from scatterem.data.calibration.detector_ellipse import (  # noqa: PLC0415
        fit_detector_ellipse,
    )

    return fit_detector_ellipse(pattern, mask=mask)


def read_dectris_master(path: str | Path) -> tuple[Any, np.ndarray, Any]:
    """Open the frames and the pixel mask of a Dectris master file.

    Parameters
    ----------
    path : str or Path
        ``<scan>_master.h5``; its data file must be in the same directory.

    Returns
    -------
    tuple
        ``(frames, pixel_mask, file)``: the ``(n, H, W)`` HDF5 dataset
        ``entry/data/data_000001``, the boolean bad-pixel mask and the open
        ``h5py.File`` (close it after use).

    Raises
    ------
    ValueError
        If the entries at the Dectris paths are not datasets.
    """
    import h5py  # noqa: PLC0415
    import hdf5plugin  # noqa: F401, PLC0415  (registers the bitshuffle filter)

    f = h5py.File(path, "r")
    frames = f["entry/data/data_000001"]
    mask_ds = f["entry/instrument/detector/detectorSpecific/pixel_mask"]
    if not isinstance(frames, h5py.Dataset) or not isinstance(mask_ds, h5py.Dataset):
        f.close()
        raise ValueError(f"{path} is not a Dectris master file")
    mask = np.asarray(mask_ds[()]) != 0
    return frames, mask, f


def _ellipse_info(e: Any) -> dict[str, Any]:
    return dict(
        centre_yx=list(e.center_yx_px),
        R_px=e.radius_px,
        ellipticity=e.ellipticity,
        tilt_deg=e.tilt_deg,
        semi_major=e.semi_major_px,
        semi_minor=e.semi_minor_px,
    )


def _calibrate(reader: Frames, n: int, bad: np.ndarray) -> Any:
    """Pass 1 and the bright-field disk: fitted, or ``cfg.disk`` (rows flipped)."""
    h, w = reader.frames.shape[1:]
    logger.info("pass 1: mean (%d patterns, %dx%d)", n, h, w)
    mean = mean_and_fill(reader, n, bad, reader.cfg.fill_size)
    disk = reader.cfg.disk
    if disk is not None:
        e = _KnownDisk((float(disk[0]), float(disk[1])), float(disk[2]))
    else:
        mean_f = np.ascontiguousarray(mean[::-1])
        bad_f = bad[::-1].copy()
        e = _fit_disk(robust(mean_f, bad_f), mask=bad_f)
    logger.info(
        "disk centre (%.2f, %.2f), R %.2f px, ellipticity %.2f %%",
        *e.center_yx_px,
        e.radius_px,
        100 * e.ellipticity,
    )
    return e


def _cache_info(
    name: str, cfg: ScanCacheConfig, e: Any, eb: Any, geometry: dict[str, Any]
) -> dict[str, Any]:
    """The ``.json`` record of a cache, in the layout of the paper's runs."""
    lam = debroglie_at(cfg.energy_ev)
    dk = cfg.semiangle_mrad * 1e-3 / e.radius_px / lam
    step = cfg.fov_nm * 10 / geometry["ns_full"]
    return dict(
        scan=name,
        bin=cfg.bin_factor,
        window=cfg.window,
        N=geometry["N"],
        ns=geometry["ns"],
        ns_full=geometry["ns_full"],
        crop=cfg.crop or 0,
        stride=cfg.stride,
        alpha_mrad=cfg.semiangle_mrad,
        lam_A=lam,
        fov_nm=cfg.fov_nm,
        prep="scatterem.data.scan_cache.prepare_scan_cache",
        raw=dict(
            centre_yx=list(e.center_yx_px),
            R_px=e.radius_px,
            ellipticity_pct=100 * e.ellipticity,
            tilt_deg=e.tilt_deg,
        ),
        binned=_ellipse_info(eb),
        dk_raw=dk,
        dk=dk * cfg.bin_factor,
        step_A=step * cfg.stride,
    )


def _counts(tot: np.ndarray, tot_win: np.ndarray) -> dict[str, float]:
    return dict(
        total_raw_median=float(np.median(tot)),
        total_raw_p98=float(np.percentile(tot, 98)),
        window_median=float(np.median(tot_win)),
        window_p98=float(np.percentile(tot_win, 98)),
        window_p99_5=float(np.percentile(tot_win, 99.5)),
    )


def prepare_scan_cache(
    frames: Any,
    pixel_mask: np.ndarray,
    gain: np.ndarray,
    out_dir: str | Path,
    name: str,
    config: ScanCacheConfig,
) -> dict[str, Any]:
    """Prepare one square scan into a centred, descanned, binned cache.

    Parameters
    ----------
    frames : array_like
        ``(n, H, W)`` raw counts of a square scan in row-major scan order;
        ``frames[i:j]`` must return a numpy array (an HDF5 dataset does).
    pixel_mask : numpy.ndarray
        Boolean ``(H, W)``: True on bad pixels.
    gain : numpy.ndarray
        ``(H, W)`` flat-field gain; the counts are divided by it. Non-finite
        values mark bad pixels.
    out_dir : str or Path
        Directory of the cache files.
    name : str
        Scan name in the cache file names.
    config : ScanCacheConfig
        Settings.

    Returns
    -------
    dict
        The calibration and diagnostics, also written as the ``.json`` file:
        ``dk`` (1/Angstrom per cache pixel), ``step_A`` (scan step of the
        cache), ``ns`` (cache positions per side), ``N`` (cache detector
        side), the raw and binned disk fits, the descan plane, the counts and
        the noise check.

    Raises
    ------
    ValueError
        If the scan is not square, or the crop is not a multiple of the stride.
    """
    cfg, out_dir = config, Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n, h, w = (int(v) for v in frames.shape)
    ns, nc, c0 = scan_geometry(n, cfg)
    bad = np.asarray(pixel_mask, bool) | ~np.isfinite(gain)
    reader = Frames(frames, bad, gain, cfg)
    e = _calibrate(reader, n, bad)
    cy, cx = e.center_yx_px
    logger.info("pass 2: total counts and COM inside %.1f R", cfg.com_radius)
    tot, com = com_pass(reader, n, cy, cx, e.radius_px)
    plane, coef, ptp, com_rms = descan(com, ns)
    logger.info("plane ptp dy %.2f, dx %.2f px; COM rms after %.3f px", *ptp, com_rms)
    window = Window.around(cy, cx, (h, w), cfg)
    target = torch.tensor([window.ty - cy, window.tx - cx], dtype=torch.float64)
    shifts = (-plane.reshape(n, 2) + target).float().to(reader.dev)
    ncs, nb = nc // cfg.stride, window.n_bin
    stem = out_dir / f"scan_{name}_bin{cfg.bin_factor}"
    out = np.lib.format.open_memmap(
        f"{stem}.npy", mode="w+", dtype=np.float32, shape=(ncs * ncs, nb, nb)
    )
    logger.info("pass 3: shift, window, bin %d -> %d", cfg.window, nb)
    store = store_into(out, ns, nc, c0, cfg.stride)
    mean_b, tot_win = shift_bin_pass(reader, n, ns, shifts, window, store)
    out.flush()
    if cfg.disk is not None:
        c = float(nb // 2)
        eb = _KnownDisk((c, c), e.radius_px / cfg.bin_factor)
    else:
        eb = _fit_disk(robust(mean_b))
    geometry = (ns, nc, c0, cfg.stride)
    vm = noise_check(out, tot_win, mean_b, geometry, cfg.noise_rows, reader.dev)
    logger.info("noise: var/mean on bright field %.3f", vm)
    info = _cache_info(name, cfg, e, eb, dict(N=nb, ns=ncs, ns_full=ns))
    info.update(
        descan=dict(coef=coef.tolist(), ptp_px=ptp, com_rms_after_px=com_rms),
        counts=_counts(tot, tot_win),
        noise_var_over_mean=vm,
        frame_order=_FRAME_ORDER,
    )
    np.save(f"{stem}_mean.npy", mean_b)
    np.save(out_dir / f"scan_{name}_tot.npy", tot_win)
    Path(f"{stem}.json").write_text(json.dumps(info, indent=1))
    logger.info("written %s.npy (%d x %d of %d x %d positions)", stem, ncs, ncs, ns, ns)
    return info

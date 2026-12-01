#!/usr/bin/env python3
"""Prepare one raw MEMS vortex scan into the cache of the reconstruction.

The preprocessing of S. You et al., *Transverse quantum-state
characterization of programmable electron optics*, arXiv:2608.05749 (2026):
flat-field gain, bad-pixel fill, detector row flip, disk fit, descan plane,
sub-pixel centring, window and binning
(:func:`scatterem.data.scan_cache.prepare_scan_cache`).

The paper's runs used the native pixels (``--bin 1``), a 192-pixel window,
all positions (``--stride 1``) and the requested field of view of 190.32 nm.
Stage 1 alone needs only every second position (``--stride 2``).

Usage::

    python prep_scan.py <raw dir>/scan_1074_master.h5 \\
        --gain flatfield_gain.npy --out <work>/cache [--bin 1] [--stride 1]

Output: ``<out>/scan_<n>_bin<b>.npy`` and its ``_mean.npy``, ``.json`` and
``scan_<n>_tot.npy``.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import numpy as np

from scatterem.data.scan_cache import (
    ScanCacheConfig,
    prepare_scan_cache,
    read_dectris_master,
)

FOV_NM = 190.32  # requested field of view of the purity series (DATA_MANIFEST 5)
SEMIANGLE_MRAD = 2.084
ENERGY_EV = 200e3


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare one raw MEMS vortex scan.")
    p.add_argument("master", type=Path, help="scan_<n>_master.h5")
    p.add_argument("--gain", type=Path, required=True, help="flat-field gain .npy")
    p.add_argument("--out", type=Path, required=True, help="cache directory")
    p.add_argument("--bin", type=int, default=1)
    p.add_argument("--window", type=int, default=192)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--crop", type=int, default=None)
    p.add_argument("--fov-nm", type=float, default=FOV_NM)
    p.add_argument("--semiangle-mrad", type=float, default=SEMIANGLE_MRAD)
    p.add_argument("--energy-ev", type=float, default=ENERGY_EV)
    p.add_argument("--name", default=None, help="default: <n> of scan_<n>_master")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--disk",
        type=float,
        nargs=3,
        default=None,
        metavar=("ROW", "COL", "RADIUS"),
        help="known bright-field disk (raw pixels, rows flipped); skips the fit",
    )
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(relativeCreated)8.0f ms %(message)s"
    )
    name = args.name
    if name is None:
        m = re.fullmatch(r"scan_(.+)_master\.h5", args.master.name)
        name = m.group(1) if m else args.master.stem
    cfg = ScanCacheConfig(
        fov_nm=args.fov_nm,
        semiangle_mrad=args.semiangle_mrad,
        energy_ev=args.energy_ev,
        bin_factor=args.bin,
        window=args.window,
        stride=args.stride,
        crop=args.crop,
        device=args.device,
        disk=tuple(args.disk) if args.disk else None,
    )
    t0 = time.perf_counter()
    frames, mask, f = read_dectris_master(args.master)
    try:
        info = prepare_scan_cache(frames, mask, np.load(args.gain), args.out, name, cfg)
    finally:
        f.close()
    print(
        f"scan {name}: {info['ns']} x {info['ns']} positions, N {info['N']}, "
        f"dk {info['dk']:.6e} 1/A, step {info['step_A']:.4f} A, "
        f"noise var/mean {info['noise_var_over_mean']:.3f}, "
        f"{time.perf_counter() - t0:.0f} s"
    )


if __name__ == "__main__":
    main()

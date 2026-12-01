#!/usr/bin/env python3
"""Reconstruct one measured MEMS vortex scan with the paper's settings.

The reconstruction of S. You et al., *Transverse quantum-state
characterization of programmable electron optics*, arXiv:2608.05749 (2026),
with the public scatterem API only. Its input is the cache of
``prep_scan.py`` (native pixels, ``--bin 1``, all positions).

1. Calibration: the needle azimuth (``branch_deg``) and the needle band half
   width (7 px x R / 35.65) from the mean pattern; ``dk`` and the scan step
   from the cache; scan rotation 3 deg.
2. Stage 1, the seed aperture: bright-field shifts on every second position
   and a free-form phase fit
   (:func:`scatterem.reconstruction.ptychography.direct.freeform_seed_from_scan`),
   point-inverted to the frame of stage 2 and kept on the data disk.
3. Stage 2: the detector point-inverted (k -> -k), a 288-pixel model grid,
   the detector mask (measured pixels without the needle band), the probe
   support (measured bounding box without the band widened by 2 px), the
   absorption bound 2.5, mode orthogonalisation and radial support, refined
   positions, ``solve_ptychography(..., solver="secant_gd")`` for 150 passes,
   the last pass returned.
4. End ``a``: 40 one-mode passes at batch 128, then 9 modes at batch 512. End
   ``b``: 9 modes at batch 512 from the seed.

With the device retracted (``--retracted``), there is no needle: no band, no
probe mask in the band, and the seam of stage 1 at 0 deg.

The batch partition (a seeded permutation) and the GPU summation order are not
the ones of the production runs; the purity and the mean OAM agree within the
run-to-run spread of those runs.

Output: ``<out>/fast_<scan>_accurate_<tag>.json`` and ``.npz``: purity, mode
powers, mean OAM (``l_mean``), the OAM spectrum and the per-pass trace.

Usage::

    python reconstruct_scan.py <scan> <a|b> --cache <dir> --out <dir> \\
        [--retracted] [--tag pub] [--volt 1.0]
    # a quick check on a crop:
    python reconstruct_scan.py 1074 a --cache <dir> --out <dir> \\
        --crop 64 --one-mode-passes 3 --passes 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from scatterem.diagnostics.metrics import (
    oam_spectrum,
    remove_probe_gauges,
    to_aperture_plane,
)
from scatterem.nn.modules.mixed_probe_modes import probe_stack_from_aperture
from scatterem.reconstruction.ptychography.direct import (
    FreeformSeedConfig,
    freeform_seed_from_scan,
    point_invert_detector,
)
from scatterem.reconstruction.ptychography.iterative.regularization.aperture_support import (  # noqa: E501
    embed_centred,
    measured_bbox_support,
    ray_band_mask,
)
from scatterem.reconstruction.ptychography.iterative.second_order import (
    PassStopCallback,
    PassStopRule,
    PlanarPtychography,
    solve_ptychography,
)
from scatterem.reconstruction.ptychography.iterative.second_order.planar_constraints import (  # noqa: E501
    PlanarConstraints,
    radial_support,
)

MODEL_GRID = 288
PMODES, MODE0_FRAC = 9, 0.96
PASSES = 150
ONE_MODE_PASSES = 40
BATCH_ONE_MODE, BATCH = 128, 512
ROTATION = 3.0
OBJ_CLAMP = 2.5
STAGE1_STRIDE = 2
CHOP_MARGIN = 2.0
# The OAM sorter of the production runs: rings 4 to 39 px, |l| <= 30.
OAM_L_MAX, OAM_R_MIN, OAM_R_MAX, OAM_N_R, OAM_N_THETA = 30, 4.0, 39.0, 36, 256


def calibration(
    cube: np.ndarray, info: dict, retracted: bool
) -> tuple[dict, float, int]:
    """Needle azimuth, band half width and shadow pixels of the mean pattern."""
    mean = np.asarray(cube[::8, ::8]).mean((0, 1))
    y, x = np.indices(mean.shape)
    cy, cx = (mean * y).sum() / mean.sum(), (mean * x).sum() / mean.sum()
    r = np.hypot(y - cy, x - cx)
    binned = info.get("binned", {})
    if "semi_major" in binned:
        rb = float(np.sqrt(binned["semi_major"] * binned["semi_minor"]))
    else:
        rb = 0.37 * mean.shape[0]
    inside = r < 0.9 * rb
    shadow = inside & (mean < 0.5 * np.median(mean[inside])) & (r > 4)
    branch = float(
        np.degrees(np.arctan2((y - cy)[shadow].mean(), (x - cx)[shadow].mean()))
    )
    band = 0.0 if retracted else 7.0 * rb / 35.65
    calib = dict(
        dk=info["dk"],
        dr=info["step_A"],
        rotation=ROTATION,
        branch_deg=0.0 if retracted else branch,
    )
    return calib, band, int(shadow.sum())


def stage1_seed(cube: np.ndarray, calib: dict, band: float) -> tuple[np.ndarray, dict]:
    """Seed aperture from every second position, in the frame of stage 2."""
    sub = np.ascontiguousarray(cube[::STAGE1_STRIDE, ::STAGE1_STRIDE])
    ct = torch.as_tensor(sub, device="cuda").float()
    seed = freeform_seed_from_scan(
        ct,
        calib["dk"],
        STAGE1_STRIDE * calib["dr"],
        calib["rotation"],
        calib["branch_deg"],
        FreeformSeedConfig(band_half_width=band),
    )
    del ct
    ap = point_invert_detector(seed.seed_aperture()).cpu().numpy()
    return ap, {"seam_winding": seed.seam_winding.tolist(), "timings": seed.timings}


def upload(cube: np.ndarray) -> torch.Tensor:
    """The cube on the GPU, point-inverted (k -> -k), in row blocks."""
    ry, rx, nb, _ = cube.shape
    a = torch.zeros((ry, rx, nb, nb), device="cuda", dtype=torch.float32)
    step = max(1, (1 << 28) // (rx * nb * nb))
    for i in range(0, ry, step):
        j = min(i + step, ry)
        c = torch.as_tensor(np.ascontiguousarray(cube[i:j]), device="cuda").float()
        a[i:j] = point_invert_detector(c)
        del c
    return a


def masks(arr: torch.Tensor, calib: dict, band: float):
    """Detector mask and probe support; the needle ray turned by 180 deg."""
    ndet = arr.shape[-1]
    measured = arr.sum((0, 1)) > 0
    support = measured_bbox_support(measured, (MODEL_GRID, MODEL_GRID))
    if band <= 0:
        return measured, support
    mp = arr.mean((0, 1)).double()
    yy, xx = torch.meshgrid(
        torch.arange(ndet, device=arr.device, dtype=torch.float64),
        torch.arange(ndet, device=arr.device, dtype=torch.float64),
        indexing="ij",
    )
    centre = (float((yy * mp).sum() / mp.sum()), float((xx * mp).sum() / mp.sum()))
    angle = calib["branch_deg"] + 180.0
    needle = ray_band_mask((ndet, ndet), centre, angle, band, device=arr.device)
    chop = ray_band_mask(
        (ndet, ndet), centre, angle, band + CHOP_MARGIN, device=arr.device
    )
    support[embed_centred(chop, (MODEL_GRID, MODEL_GRID))] = 0.0
    return measured & ~needle, support


def mean_loss(model: PlanarPtychography, batches: list) -> float:
    """Mean batch loss, no gradient."""
    with torch.no_grad():
        return sum(float(model.loss(b)) for b in batches) / len(batches)


def probe_metrics(probe: np.ndarray) -> dict:
    """Purity, mode powers, mean OAM and OAM spectrum of a probe stack."""
    p = np.asarray(
        remove_probe_gauges(np.asarray(probe, dtype=np.complex128), drop_last=True)
    )
    pw = (np.abs(p) ** 2).sum((1, 2))
    ls, pl = oam_spectrum(
        to_aperture_plane(p / np.sqrt(pw.sum())),
        l_max=OAM_L_MAX,
        r_min=OAM_R_MIN,
        r_max=OAM_R_MAX,
        n_r=OAM_N_R,
        n_theta=OAM_N_THETA,
    )
    ls, pl = np.asarray(ls), np.asarray(pl)
    return dict(
        mode_powers=pw / pw.sum(),
        purity=float(((pw / pw.sum()) ** 2).sum()),
        l_mean=float((ls * pl).sum()),
        oam_ls=ls,
        oam_spectrum=pl,
    )


def solve(model, batches, n_passes, rule, trace, t0) -> tuple[list, int | None]:
    """One stage-2 solve; the trace holds the probe metrics of each pass."""
    cb = PassStopCallback(model, rule, return_last=True)

    def callback(k, log):
        stop = cb(k, log)
        if model.probe.shape[0] > 1:
            m = probe_metrics(model.probe.detach().cpu().numpy())
            h = cb.history[-1]
            rel = h["rel"] if h["rel"] is not None else float("nan")
            trace.append(
                dict(
                    k=int(k),
                    loss=float(h["loss"]),
                    rel=float(rel),
                    dloss=float(h["dloss"]),
                    reverted=bool(h["reverted"]),
                    purity=m["purity"],
                    l_mean=m["l_mean"],
                    p0=float(m["mode_powers"].max()),
                    t=time.perf_counter() - t0,
                )
            )
        return stop

    log = solve_ptychography(
        model,
        batches,
        n_iter=n_passes,
        solver="secant_gd",
        optimize_probe=True,
        optimize_positions=True,
        position_step_px=0.5,
        per_group_alpha=True,
        probe_mode_groups=True,
        callback=callback,
    )
    cb.restore_last()
    return list(log.losses), rule.stopped_at


def build_model(arr, calib, band, ap, pmodes: int, seed: int) -> PlanarPtychography:
    """The 2D mixed-state model of stage 2; ``arr`` is consumed."""
    detector_mask, support = masks(arr, calib, band)
    constraints = PlanarConstraints(
        orthogonalize=True,
        radial_support=(1.2, 8.0),
        aperture_support=support,
        absorption_width=OBJ_CLAMP,
        absorption_margin=64,
    )
    ndet = arr.shape[-1]
    stack = probe_stack_from_aperture(ap, ndet, pmodes, MODE0_FRAC, keep_position=True)
    torch.manual_seed(seed)
    return PlanarPtychography.from_scan(
        arr,
        calib["dr"],
        calib["dk"],
        stack,
        rotation_deg=calib["rotation"],
        model_grid=MODEL_GRID,
        detector_mask=detector_mask,
        constraints=constraints,
        in_place=True,
    )


def reconstruct(arr, calib, band, ap, args) -> dict:
    """Stage 2, end a or b; ``arr`` is consumed."""
    end = args.end
    model = build_model(arr, calib, band, ap, 1 if end == "a" else PMODES, args.seed)
    del arr
    trace: list = []
    rec: dict = {}
    t0 = time.perf_counter()
    if end == "a":
        k1 = args.one_mode_passes
        one = PassStopRule(probe_tol=None, min_iters=k1)
        batches1 = model.batches(BATCH_ONE_MODE, args.seed)
        losses1, _ = solve(model, batches1, k1, one, [], t0)
        model, ratio = model.expand_modes(PMODES, MODE0_FRAC)
        rec["one_mode"] = {"loss": losses1[-1], "passes": len(losses1), "c": ratio}
    batches = model.batches(BATCH, args.seed)
    loss0 = mean_loss(model, batches)
    rule = PassStopRule(
        probe_tol=0.005, loss_tol=2e-3, min_iters=args.passes, passes_after_move=1000
    )
    losses, stopped = solve(model, batches, args.passes, rule, trace, t0)
    with torch.no_grad():
        model.probe.copy_(radial_support(model.probe.detach(), 1.2, 8.0))
    probe = model.probe.detach().cpu().numpy()
    rec.update(
        probe=probe,
        object=model.object.detach().cpu().numpy()[None, None],
        losses=losses,
        loss0=loss0,
        loss=mean_loss(model, batches),
        stopped_at=stopped,
        trace=trace,
        **probe_metrics(probe),
    )
    return rec


def summary(args, rec, s1, calib, band, shadow, n, ns, times) -> dict:
    """The run record, in the layout of the production results."""
    return dict(
        scan=args.scan,
        preset="accurate",
        tag=f"{args.tag}{args.end}",
        device="out" if args.retracted else "in",
        volt=args.volt,
        needle_band_px=band,
        shadow_px=shadow,
        bin=1,
        N=n,
        pad_to=None,
        gpu=torch.cuda.get_device_name(0),
        calib=calib,
        t_stage2=times[2] - times[1],
        stopped_at=rec["stopped_at"],
        t_total=times[2] - times[0],
        t_stage1=times[1] - times[0],
        passes=len(rec["losses"]),
        purity=rec["purity"],
        l_mean=rec["l_mean"],
        mode_powers=np.round(rec["mode_powers"], 4).tolist(),
        oam={
            int(charge): round(float(p), 4)
            for charge, p in zip(rec["oam_ls"], rec["oam_spectrum"], strict=True)
            if p > 0.01
        },
        seam_winding=s1["seam_winding"],
        stage2=dict(
            min_iters=args.passes,
            iters=args.passes,
            passes_after_move=1000,
            return_last=True,
            positions=True,
            roi=ns,
            trace=True,
            path="PlanarPtychography + solve_ptychography(secant_gd)",
            stage1="freeform_seed_from_scan",
            one_mode=rec.get("one_mode"),
        ),
        losses=[float(x) for x in rec["losses"]],
        loss0=rec["loss0"],
        loss=rec["loss"],
        trace=rec["trace"],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reconstruct one MEMS vortex scan.")
    p.add_argument("scan", type=int)
    p.add_argument("end", choices=("a", "b"))
    p.add_argument("--cache", required=True, type=Path, help="dir of scan_<n>_bin1")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tag", default="pub")
    p.add_argument("--volt", default="")
    p.add_argument("--retracted", action="store_true", help="device retracted")
    p.add_argument("--seed", type=int, default=0, help="mode start and batches")
    p.add_argument("--crop", type=int, default=None, help="central positions")
    p.add_argument("--passes", type=int, default=PASSES)
    p.add_argument("--one-mode-passes", type=int, default=ONE_MODE_PASSES)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    stem = args.cache / f"scan_{args.scan}_bin1"
    info = json.loads(stem.with_suffix(".json").read_text())
    ns, n = info["ns"], info["N"]
    cube = np.load(stem.with_suffix(".npy"), mmap_mode="r").reshape(ns, ns, n, n)
    calib, band, shadow = calibration(cube, info, args.retracted)
    if args.crop:
        c0 = (ns - args.crop) // 2
        cube, ns = cube[c0 : c0 + args.crop, c0 : c0 + args.crop], args.crop
    print(f"scan {args.scan}: calib {calib}, band {band:.3f} px", flush=True)
    t0 = time.perf_counter()
    ap, s1 = stage1_seed(cube, calib, band)
    t1 = time.perf_counter()
    rec = reconstruct(upload(cube), calib, band, ap, args)
    t2 = time.perf_counter()
    summ = summary(args, rec, s1, calib, band, shadow, n, ns, (t0, t1, t2))
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"fast_{args.scan}_accurate_{summ['tag']}"
    np.savez_compressed(
        name.with_suffix(".npz"),
        probe=rec["probe"],
        object=rec["object"],
        mode_powers=rec["mode_powers"],
        oam_ls=rec["oam_ls"],
        oam_spectrum=rec["oam_spectrum"],
        calib=json.dumps(calib),
    )
    name.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("purity", "l_mean", "loss", "passes")}))
    if not math.isfinite(summ["loss"]):
        raise SystemExit("the final loss is not finite")


if __name__ == "__main__":
    main()

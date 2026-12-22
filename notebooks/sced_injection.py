# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "scatterem==0.7.0",
#     "marimo==0.25.2",
#     "h5py>=3.10",
#     "hdf5plugin>=4.4",
#     "matplotlib>=3.10",
#     "numpy>=2.1.0",
#     "scipy>=1.13",
# ]
# ///
"""Injection benchmark of Friedel-pair detection on filtered and unfiltered 4D-SCED."""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Injection benchmark: how weak a Friedel pair can each method find?

    In a real film the true crystallites are unknown. This notebook adds
    synthetic (100) Friedel pairs of known orientation to the measured
    filtered and unfiltered scans of annealed P3HT:PC₇₁BM, and counts how
    many each method recovers at 1 % control-band false alarms.

    The pairs have the shape of the measured ones (radial σ 0.07 nm⁻¹, arc σ
    12°). Each pair fills a 3 × 3 block of scan positions; the blocks sit on
    a 7-pitch grid with random orientations. The amplitude is $c \cdot A_0$,
    where $A_0$ is the mean isotropic intensity per pixel at the (100) radius
    of the filtered scan. The same $A_0$ is used for the unfiltered scan, so
    both scans get the same elastic signal. Recovery counts a block centre
    as found when its score is above the threshold and the angle is within
    15° of the injected one, minus the same rate without injection.

    **Paper:** M. Wu, I. Kraus, K. Dengel, P. Pelz, E. Spiecker, *Mapping
    nanodomains with weak reflections in low-dose 4D-SCED of organic
    solar-cell blends by energy filtering and noise-normalized methods*
    (2026). This is Table 4 of the paper.

    **Data:** the scans `P3HT_TA10min` (F) and
    `P3HT_TA10min_0001` (U) of the paper's data record on Zenodo (licence
    **CC-BY-4.0**). The notebook downloads lossless HDF5 copies from the
    Hugging Face dataset `philipp-pelz/public-4dstem`; they decode to the
    recorded frames bit for bit. If you use the data, cite the record and the
    paper. To use local copies, set `SCED_DATA_DIR` to their folder.

    ## Before you run this

    numpy and scipy only; a CPU is enough. Each level re-runs the four
    methods on both scans: with the default seven levels the benchmark takes
    about 3.5 minutes on 20 cores, after about 3 minutes to read the data
    (0.55 GB to download). It needs about 14 GB of RAM.
    """)
    return


@app.cell
def _():
    import hashlib
    import os
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import scatterem
    from scipy.ndimage import gaussian_filter1d

    from scatterem.reconstruction.crystallography import friedel_pairs as fp
    from scatterem.vis import colormap_for_role
    from scatterem.vis.scale_bar import draw_scale_bar

    print(f"scatterem {scatterem.__version__}, numpy {np.__version__}")
    return (
        Path,
        colormap_for_role,
        draw_scale_bar,
        fp,
        gaussian_filter1d,
        hashlib,
        np,
        os,
        plt,
        time,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Download and read the data

    Each file holds `/data`, the counts as recorded, `(512, 512, 192, 192)`
    uint16 (scan rows, scan columns, detector rows, detector columns), the
    detector flat field `/flatfield_gain` and the bad-pixel map `/pixel_mask`.
    The reader applies the corrections of the paper, in this order:

    1. bin 2 × 2 in real space (pitch 6.15 nm, still finer than the probe
       footprint of about 8.5 nm) and multiply by the flat field;
    2. replace each bad pixel by the median of its good neighbours;
    3. mirror each pattern left–right (the detector frame of the paper);
    4. drop the first 6 rows and columns and 10 more fly-back columns
       (250 × 240 patterns are left).

    Then `beam_centers` finds the centre of the unscattered beam in every
    pattern, and `polar_cube` resamples every pattern around its own centre
    onto 96 radii (1 px) × 72 azimuths (5°). All methods work on this polar
    cube.
    """)
    return


@app.cell
def _(Path, hashlib, os):
    REPO = "philipp-pelz/public-4dstem"
    HF_DIR = "data/Wu2026_P3HT_EF4DSCED"
    # variant: (file, sha256, scan step in nm, paper q per detector px in 1/nm (Table 1))
    SCANS = {
        "annealed_F": ("Wu2026_P3HT_EF4DSCED_annealed_F.h5", "129c727e7b3e2aadb4543bb2b175570afdf069a50260626f0af528ad9c629d4e", 3.076, 0.0477),
        "annealed_U": ("Wu2026_P3HT_EF4DSCED_annealed_U.h5", "9901cba7ce00caa14185d57f35052a426652afb1f8cf183ee60d74a665272539", 3.076, 0.0465),
        "ascast_F": ("Wu2026_P3HT_EF4DSCED_ascast_F.h5", "a4d90a6e7f96aa5e227c367495a4d1a73a23a8c1d2c85e10975afb6abf230355", 2.734, 0.0410),
        "ascast_U": ("Wu2026_P3HT_EF4DSCED_ascast_U.h5", "64a273179803412337567008ab43fbacdfbb21af66b537e138161db2659201a6", 2.734, 0.0412),
    }

    def sha256(path):
        """The sha256 of a file, read in 16 MB blocks."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        return h.hexdigest()

    def fetch(variant):
        """Local path of one scan; downloads it and checks its sha256 if needed."""
        name, digest = SCANS[variant][:2]
        local = os.environ.get("SCED_DATA_DIR")
        root = Path(local or os.path.expanduser("~/.cache/scatterem/public-4dstem"))
        path = root / name
        if not path.exists():
            if local:
                raise FileNotFoundError(f"{path} not found (SCED_DATA_DIR)")
            from scatterem.data.public.utils import download_url

            download_url(
                f"https://huggingface.co/datasets/{REPO}/resolve/main/{HF_DIR}/{name}",
                root,
            )
        if sha256(path) != digest:
            raise RuntimeError(f"sha256 of {path} does not match; delete it")
        return path

    return SCANS, fetch


@app.cell
def _(fp, np, time):
    import h5py
    import hdf5plugin  # noqa: F401  (registers the Blosc2 filter of /data)

    def load_scan(path, crop=6, flyback=10):
        """Polar cube of one scan, preprocessed as in the paper.

        Returns ``(P, npix, cy, cx)``: the polar cube (Sy, Sx, 96, 72), the
        number of detector pixels per polar bin and the beam centres.
        """
        t0 = time.time()
        with h5py.File(path, "r") as f:
            d = f["data"]
            ny, nx, qy, qx = d.shape
            gain = f["flatfield_gain"][()].astype(np.float32)
            gain = np.where((gain > 0) & np.isfinite(gain), gain, 1.0)
            bad = f["pixel_mask"][()] > 0
            stack = np.empty((ny // 2, nx // 2, qy, qx), np.float32)
            total = np.zeros((qy, qx), np.float64)
            for i in range(ny // 2):
                rows = d[2 * i : 2 * i + 2].astype(np.float32)
                total += rows.sum((0, 1))
                b = rows.reshape(2, nx // 2, 2, qy, qx).sum(axis=(0, 2))
                stack[i] = b * gain
        bad |= total == 0
        for a, b in np.argwhere(bad):
            a0, a1 = max(a - 1, 0), min(a + 2, qy)
            b0, b1 = max(b - 1, 0), min(b + 2, qx)
            nb = stack[:, :, a0:a1, b0:b1].reshape(*stack.shape[:2], -1)
            keep = ~bad[a0:a1, b0:b1].ravel()
            stack[:, :, a, b] = np.median(nb[:, :, keep], axis=2)
        stack = stack[crop:, crop:, :, ::-1]
        cy, cx = fp.beam_centers(stack)
        P, npix = fp.polar_cube(stack, cy, cx)
        del stack
        sl = (slice(None), slice(flyback, None))
        print(f"{path.name}: polar cube {P[sl].shape} in {time.time() - t0:.0f} s")
        return P[sl], npix, cy[sl], cx[sl]

    return (load_scan,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Download and read the data

    The reader is the one of the notebook `sced_energy_filter.py`: 2 × 2
    real-space binning, flat field, bad pixels, left–right mirror, fly-back
    crop, then the beam centre and the polar cube (96 radii × 72 azimuths)
    of every pattern.
    """)
    return


@app.cell
def _(fetch, load_scan):
    cubes = {v: load_scan(fetch(v)) for v in ("annealed_F", "annealed_U")}
    return (cubes,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Calibrate each scan on its own π–π reflection

    In 4D-SCED the specimen is raised above the probe cross-over, so the
    effective camera length depends on the specimen height and changes from
    scan to scan. Each scan is therefore calibrated on its own oriented
    π–π (010) reflection, $d_{010} = 0.38$ nm. The two-fold harmonic gives
    the oriented intensity per radius; the three-fold harmonic gives the
    noise at the same radius. Their ratio peaks at the π–π radius.
    """)
    return


@app.cell
def _(SCANS, cubes, fp, gaussian_filter1d, np):
    D_PIPI = 0.38  # nm

    def calibrate(P, search=(35, 80)):
        """q per px (1/nm) from the peak of the two- to three-fold ratio."""
        prep = fp.harmonic_prep(P, orders=(2, 3), zb_model=False)
        S = np.maximum(prep.profile, 1e-9)
        z2 = (np.abs(prep.anis[2]) ** 2 / S).mean((0, 1))
        z3 = (np.abs(prep.anis[3]) ** 2 / S).mean((0, 1))
        spec = gaussian_filter1d(z2 / z3, 1)
        i = search[0] + int(np.argmax(spec[search[0] : search[1]]))
        y0, y1, y2 = spec[i - 1 : i + 2]
        r = i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        return 1 / D_PIPI / r, spec

    calib, spectra = {}, {}
    for _v, (_P, *_rest) in cubes.items():
        calib[_v], spectra[_v] = calibrate(_P)
        print(
            f"{_v}: {100 * calib[_v]:.3f} x 10^-2 nm^-1 per px "
            f"(paper {100 * SCANS[_v][3]:.2f})"
        )
    return calib, spectra


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Run the benchmark

    Select the amplitude levels $c$. The paper uses all seven levels. Each
    change runs the benchmark again (about 15 s per level on 20 cores).
    """)
    return


@app.cell
def _(mo):
    levels = mo.ui.multiselect(
        options=["0.1", "0.2", "0.35", "0.5", "0.75", "1.0", "1.5"],
        value=["0.1", "0.2", "0.35", "0.5", "0.75", "1.0", "1.5"],
        label="levels c",
    )
    levels
    return (levels,)


@app.cell
def _(calib, cubes, fp, levels, mo, time):
    mo.stop(not levels.value, mo.md("Select at least one level."))
    BANDS = {"100": (0.52, 0.70), "control": (1.45, 1.60)}
    _lv = sorted(float(c) for c in levels.value)
    _PF, _npF = cubes["annealed_F"][:2]
    A0 = fp.isotropic_level(_PF, _npF, calib["annealed_F"], 0.61)
    bench = {}
    for _v in ("annealed_F", "annealed_U"):
        _t0 = time.time()
        _P, _npix = cubes[_v][:2]
        bench[_v] = fp.injection_benchmark(
            _P, _npix, calib[_v], BANDS, band="100", levels=_lv, A0=A0,
            exact_var=False,
        )  # fmt: skip
        print(f"{_v}: {time.time() - _t0:.0f} s")
    print(f"A0 = {A0:.4f} counts per pixel (paper 0.7123)")
    return (bench,)


@app.cell
def _(bench, plt):
    # Recovery of the paper (Table 4), level -> method -> fraction.
    PAPER = {
        "annealed_F": {
            "0.1": {"vdf": 0.005, "peaks": 0.003, "harm": 0.022, "glrt": 0.018},
            "0.2": {"vdf": 0.008, "peaks": 0.008, "harm": 0.04, "glrt": 0.045},
            "0.35": {"vdf": 0.02, "peaks": 0.014, "harm": 0.071, "glrt": 0.087},
            "0.5": {"vdf": 0.036, "peaks": 0.017, "harm": 0.132, "glrt": 0.17},
            "0.75": {"vdf": 0.053, "peaks": 0.024, "harm": 0.236, "glrt": 0.351},
            "1.0": {"vdf": 0.109, "peaks": 0.054, "harm": 0.36, "glrt": 0.55},
            "1.5": {"vdf": 0.255, "peaks": 0.169, "harm": 0.572, "glrt": 0.739},
        },
        "annealed_U": {
            "0.1": {"vdf": 0.002, "peaks": 0.001, "harm": 0.009, "glrt": 0.012},
            "0.2": {"vdf": 0.006, "peaks": 0.003, "harm": 0.028, "glrt": 0.039},
            "0.35": {"vdf": 0.013, "peaks": 0.005, "harm": 0.058, "glrt": 0.083},
            "0.5": {"vdf": 0.024, "peaks": 0.013, "harm": 0.095, "glrt": 0.136},
            "0.75": {"vdf": 0.049, "peaks": 0.019, "harm": 0.182, "glrt": 0.288},
            "1.0": {"vdf": 0.073, "peaks": 0.031, "harm": 0.276, "glrt": 0.475},
            "1.5": {"vdf": 0.21, "peaks": 0.06, "harm": 0.471, "glrt": 0.721},
        },
    }
    MARK = {"vdf": "s", "peaks": "^", "harm": "o", "glrt": "D"}
    fig, _ax = plt.subplots(figsize=(5.5, 4))
    for _v, _ls in (("annealed_F", "-"), ("annealed_U", "--")):
        _lv = bench[_v]["levels"]
        for _m, _mk in MARK.items():
            _y = [bench[_v][str(c)]["recovery"][_m] for c in _lv]
            _ax.plot(_lv, _y, _ls, marker=_mk, color="k", ms=4,
                     label=f"{_m} {_v[-1]}")  # fmt: skip
    _ax.set_xlabel("injected amplitude c (units of A₀)")
    _ax.set_ylabel("recovery above chance")
    _ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig
    return (PAPER,)


@app.cell
def _(PAPER, bench, mo):
    _rows, _worst = [], 0.0
    for _v in bench:
        for _c in bench[_v]["levels"]:
            for _m in ("vdf", "peaks", "harm", "glrt"):
                _got = bench[_v][str(_c)]["recovery"][_m]
                _want = PAPER[_v][str(_c)][_m]
                _worst = max(_worst, abs(_got - _want))
                _rows.append({"scan": _v, "c": _c, "method": _m,
                              "recovery": round(_got, 3), "paper": _want})  # fmt: skip
    print(f"check: largest difference from the paper {_worst:.3f} (tolerance 0.01)")
    mo.vstack([
        mo.md(f"Largest difference from the paper: **{_worst:.3f}** (expected "
              "at most 0.01: the beam centres and the calibration are measured "
              "again here)."),
        mo.ui.table(_rows, selection=None, page_size=14),
    ])  # fmt: skip
    return


if __name__ == "__main__":
    app.run()

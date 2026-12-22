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
"""Energy-filtered 4D-SCED of annealed P3HT:PC71BM: four peak detection methods at equal false alarms."""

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
    # Weak reflections in energy-filtered 4D-SCED

    This notebook compares a zero-loss filtered and an unfiltered 4D-SCED scan
    of the same annealed P3HT:PC₇₁BM film at equal dose. In each diffraction
    pattern it looks for one weak, oriented Friedel pair of arcs: the
    lamellar (100) reflection of a P3HT crystallite, close to the unscattered
    beam, or the π–π (010) reflection.

    Four peak detection methods of
    `scatterem.reconstruction.crystallography.friedel_pairs` score every
    pattern:

    - **vDF** — virtual dark-field sectors (Wu *et al.* 2022);
    - **peaks** — polar peak finding (as in Tsarfati *et al.* 2024);
    - **harm** — the two-fold radial harmonic, with the three-fold harmonic
      as a measured noise reference;
    - **GLRT** — a generalized likelihood-ratio test that fits the arc shape.

    One rule sets every threshold: 1 % false alarms in a reflection-free
    control band (1.45–1.60 nm⁻¹) of the same scan. The notebook then gives
    the fraction of patterns with a detection in each band, for the filtered
    (F) and the unfiltered (U) scan.

    **Paper:** M. Wu, I. Kraus, K. Dengel, P. Pelz, E. Spiecker, *Mapping
    nanodomains with weak reflections in low-dose 4D-SCED of organic
    solar-cell blends by energy filtering and noise-normalized methods*
    (2026). Figs. 1–5 and Tables 2–3 of the paper use these two scans.

    **Data:** the scans `P3HT_TA10min` (F) and `P3HT_TA10min_0001` (U) of the
    paper's data record on Zenodo (licence **CC-BY-4.0**). The notebook
    downloads lossless HDF5 copies from the Hugging Face dataset
    `philipp-pelz/public-4dstem`; they decode to the recorded frames bit for
    bit. If you use the data, cite the record and the paper.

    ## Before you run this

    The methods use numpy and scipy only, so a CPU is enough. Each scan is
    512 × 512 patterns of 192 × 192 pixels, read in row blocks; the two scans
    are 0.55 GB to download. With the files on disk, the run takes about 5
    minutes on 20 cores and needs about 14 GB of RAM.
    To use local copies, set `SCED_DATA_DIR` to their folder.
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
    ## 3. What energy filtering removes

    The plot shows the mean radial profile per detector pixel of each scan
    and its noise factor α. α is the variance of the three-fold harmonic in
    units of the Poisson variance; it is 1 for pure counting noise. The
    filter removes the inelastic background between the reflections (the
    profile drops by a factor of 2–4) at nearly the same α.
    """)
    return


@app.cell
def _(calib, cubes, fp, np, plt):
    BANDS = {
        "100": (0.52, 0.70),
        "200": (1.13, 1.33),
        "300": (1.70, 1.90),
        "pipi": (2.50, 2.80),
        "control": (1.45, 1.60),
    }
    fig1, (ax_p, ax_a) = plt.subplots(1, 2, figsize=(9, 3.4))
    for _v, _ls in (("annealed_F", "-"), ("annealed_U", "--")):
        _P, _npix = cubes[_v][:2]
        _k = calib[_v]
        _q = np.arange(_P.shape[2]) * _k
        _prof = _P.sum(-1).mean((0, 1)) / np.maximum(_npix.sum(-1), 1e-9)
        ax_p.semilogy(_q[2:], _prof[2:], _ls, color="k", label=_v[-1])
        _prep = fp.harmonic_prep(_P, orders=(3,))
        _sw = fp.var_factor(_P.shape[:2], 1.0)
        _al = [fp.noise_factor(_prep, r, r + 2, _sw, (3,)) for r in range(8, 94, 2)]
        ax_a.plot(_q[8:94:2] + _k, _al, _ls, color="k", label=_v[-1])
    for _ax in (ax_p, ax_a):
        for _b, (_lo, _hi) in BANDS.items():
            _ax.axvspan(_lo, _hi, color="0.85" if _b == "control" else "0.93", lw=0)
        _ax.set_xlabel("q = 1/d (nm⁻¹)")
        _ax.legend(frameon=False)
    ax_p.set_ylabel("counts per pixel and pattern")
    ax_a.set_ylabel("noise factor α")
    ax_a.axhline(1, color="0.5", lw=0.8)
    fig1.tight_layout()
    fig1
    return (BANDS,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Four methods, one false-alarm rule

    `run_methods` scores every pattern with each method in each band, sets
    each method's threshold at the 99th percentile of its score in the
    control band, and counts the detections. The switch below selects the
    smoothing variance: off reproduces the paper's numbers (the published
    analysis), on uses the exact variance at the scan edges (the default of
    scatterem).
    """)
    return


@app.cell
def _(mo):
    exact = mo.ui.switch(value=False, label="exact smoothing variance at the edges")
    exact
    return (exact,)


@app.cell
def _(BANDS, calib, cubes, exact, fp, time):
    results = {}
    for _v in ("annealed_F", "annealed_U"):
        _t0 = time.time()
        results[_v] = fp.run_methods(
            cubes[_v][0], calib[_v], BANDS, exact_var=exact.value
        )
        print(f"{_v}: {time.time() - _t0:.0f} s")
    return (results,)


@app.cell
def _(mo, results):
    # Detection fractions of the paper (Table 2; exact_var=False).
    PAPER = {
        "annealed_F": {
            "vdf": {"100": 0.1915, "200": 0.0634, "300": 0.0984, "pipi": 0.0582},
            "peaks": {"100": 0.1993, "200": 0.0249, "300": 0.0495, "pipi": 0.1133},
            "harm": {"100": 0.4702, "200": 0.0759, "300": 0.1148, "pipi": 0.5605},
            "glrt": {"100": 0.5905, "200": 0.1302, "300": 0.2248, "pipi": 0.6773},
        },
        "annealed_U": {
            "vdf": {"100": 0.185, "200": 0.0324, "300": 0.0788, "pipi": 0.0865},
            "peaks": {"100": 0.0797, "200": 0.0125, "300": 0.0198, "pipi": 0.0418},
            "harm": {"100": 0.4422, "200": 0.0397, "300": 0.0729, "pipi": 0.5105},
            "glrt": {"100": 0.5448, "200": 0.0576, "300": 0.1461, "pipi": 0.6032},
        },
    }
    rows = []
    for _m in ("vdf", "peaks", "harm", "glrt"):
        for _b in ("100", "200", "300", "pipi"):
            _f = results["annealed_F"]["frac"][_m][_b]
            _u = results["annealed_U"]["frac"][_m][_b]
            rows.append(
                {
                    "method": _m,
                    "band": _b,
                    "F": round(_f, 4),
                    "U": round(_u, 4),
                    "F/U": round(_f / max(_u, 1e-9), 2),
                    "paper F": PAPER["annealed_F"][_m][_b],
                    "paper U": PAPER["annealed_U"][_m][_b],
                }
            )
    _a = {v: round(results[v]["alpha"]["100"], 2) for v in results}
    mo.vstack(
        [
            mo.md(
                "Fraction of patterns with a detection, 1 % control-band false "
                f"alarms. Noise factor α of the (100) band: F {_a['annealed_F']}, "
                f"U {_a['annealed_U']}."
            ),
            mo.ui.table(rows, selection=None, page_size=16),
        ]
    )
    return (PAPER,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Where the crystallites are

    Orientation of the (100) Friedel pairs that the GLRT detects (colour:
    direction of **g** in the detector frame; the scan–diffraction rotation
    is not applied). Grey: no detection.
    """)
    return


@app.cell
def _(SCANS, colormap_for_role, draw_scale_bar, np, plt, results):
    _cmap = colormap_for_role("angle").cmap.copy()
    _cmap.set_bad("0.82")  # grey: no detection
    fig2, _axes = plt.subplots(1, 2, figsize=(8, 3.9), layout="constrained")
    for _ax, _v in zip(_axes, ("annealed_F", "annealed_U")):
        _s, _a = results[_v]["maps"][("glrt", "100")]
        _det = _s > results[_v]["thr"]["glrt"]
        _im = _ax.imshow(
            np.where(_det, np.degrees(_a), np.nan),
            cmap=_cmap,
            vmin=-90,
            vmax=90,
            interpolation="nearest",
        )
        _ax.set_title(f"{_v}: {100 * _det.mean():.0f} % detected")
        _ax.set_axis_off()
        draw_scale_bar(
            _ax, _s.shape[1], pixel_size=2 * SCANS[_v][2], unit="nm", fontsize=10
        )
    fig2.colorbar(_im, ax=_axes, shrink=0.85, label="(100) orientation (deg)")
    fig2
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Check against the paper

    With the switch off, every detection fraction should agree with the
    paper within 0.002 (the beam centres and the calibration are measured
    again here, so the last digit can move).
    """)
    return


@app.cell
def _(PAPER, exact, mo, results):
    _worst = max(
        abs(results[v]["frac"][m][b] - PAPER[v][m][b])
        for v in PAPER
        for m in PAPER[v]
        for b in PAPER[v][m]
    )
    _ok = _worst <= 0.002
    print(f"check: largest difference from the paper {_worst:.4f} (tolerance 0.002)")
    mo.md(
        f"Largest difference from the paper: **{_worst:.4f}** — "
        + (
            "agrees with the paper."
            if _ok
            else (
                "outside the tolerance; switch the exact variance off."
                if exact.value
                else "outside the tolerance."
            )
        )
    )
    return


if __name__ == "__main__":
    app.run()

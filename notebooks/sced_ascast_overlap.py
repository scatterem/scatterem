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
"""As-cast P3HT:PC71BM in filtered and unfiltered 4D-SCED, and overlapping crystallites (GLRT2)."""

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
    # The as-cast film, and two crystallites in one pattern

    The as-cast P3HT:PC₇₁BM film is the harder case: its ordered domains are
    fewer and smaller than in the annealed film. This notebook

    1. compares the zero-loss filtered (F) and unfiltered (U) scans of the
       as-cast film at equal dose with the radial harmonics and the GLRT, at
       1 % control-band false alarms;
    2. searches for a second Friedel pair in each pattern with `glrt2`: the
       best pair is fitted and subtracted, and the search is repeated at
       least 30° away. A second pair counts when it passes the same
       threshold as the first. This finds overlapping crystallites; the
       control band gives the chance level.

    **Paper:** M. Wu, I. Kraus, K. Dengel, P. Pelz, E. Spiecker, *Mapping
    nanodomains with weak reflections in low-dose 4D-SCED of organic
    solar-cell blends by energy filtering and noise-normalized methods*
    (2026). This is Figs. 6 and 7 of the paper.

    **Data:** the scans `P3HT_WO_0002` (F), `P3HT_WO_0003` (U) and
    `P3HT_TA10min` (annealed, F) of the paper's data record on Zenodo (licence
    **CC-BY-4.0**). The notebook downloads lossless HDF5 copies from the
    Hugging Face dataset `philipp-pelz/public-4dstem`; they decode to the
    recorded frames bit for bit. If you use the data, cite the record and the
    paper. To use local copies, set `SCED_DATA_DIR` to their folder.

    ## Before you run this

    numpy and scipy only; a CPU is enough. The notebook reads three scans
    (about 0.73 GB to download); with the files on disk it takes about 6
    minutes on 20 cores and needs about 15 GB of RAM.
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
    cubes = {v: load_scan(fetch(v)) for v in ("ascast_F", "ascast_U", "annealed_F")}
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
    ## 3. Filtered and unfiltered as-cast film

    Fraction of patterns with a detection per band. The lamellar (100)
    reflection of the as-cast film lies in the tail of the unscattered beam,
    where the inelastic background is strongest.
    """)
    return


@app.cell
def _(calib, cubes, fp, mo, time):
    BANDS = {
        "100": (0.52, 0.70),
        "200": (1.13, 1.33),
        "pipi": (2.50, 2.80),
        "control": (1.45, 1.60),
    }
    PAPER = {
        "ascast_F": {"harm": {"100": 0.1948, "200": 0.0135, "pipi": 0.4758},
                     "glrt": {"100": 0.2464, "200": 0.0156, "pipi": 0.6553}},
        "ascast_U": {"harm": {"100": 0.0961, "200": 0.012, "pipi": 0.3747},
                     "glrt": {"100": 0.123, "200": 0.0108, "pipi": 0.5247}},
    }  # fmt: skip
    results = {}
    for _v in ("ascast_F", "ascast_U"):
        _t0 = time.time()
        results[_v] = fp.run_methods(cubes[_v][0], calib[_v], BANDS,
                                     methods=("harm", "glrt"), exact_var=False)  # fmt: skip
        print(f"{_v}: {time.time() - _t0:.0f} s")
    _rows, _worst = [], 0.0
    for _m in ("harm", "glrt"):
        for _b in ("100", "200", "pipi"):
            _f = results["ascast_F"]["frac"][_m][_b]
            _u = results["ascast_U"]["frac"][_m][_b]
            _worst = max(_worst, abs(_f - PAPER["ascast_F"][_m][_b]),
                         abs(_u - PAPER["ascast_U"][_m][_b]))  # fmt: skip
            _rows.append({"method": _m, "band": _b, "F": round(_f, 4),
                          "U": round(_u, 4), "F/U": round(_f / max(_u, 1e-9), 2),
                          "paper F": PAPER["ascast_F"][_m][_b],
                          "paper U": PAPER["ascast_U"][_m][_b]})  # fmt: skip
    print(f"check: largest difference from the paper {_worst:.4f} (tolerance 0.002)")
    mo.vstack([
        mo.ui.table(_rows, selection=None),
        mo.md(f"Largest difference from the paper: **{_worst:.4f}** "
              "(expected at most 0.002)."),
    ])  # fmt: skip
    return BANDS, results


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Two crystallites in one pattern

    `glrt2` returns the score and the angle of the best pair and of the best
    second pair. The table gives, per scan, the fraction of patterns with a
    first pair and the fraction of those with a second pair, in the (100)
    band and in the control band (chance level).
    """)
    return


@app.cell
def _(BANDS, calib, cubes, fp, mo, np):
    PAPER2 = {"annealed_F": 0.1891, "ascast_F": 0.0647}
    two = {}
    _rows = []
    for _v in ("annealed_F", "ascast_F"):
        _P, _k = cubes[_v][0], calib[_v]
        _X = fp.zb_features(_P)
        _out = {}
        for _b in ("100", "control"):
            _r0, _r1 = fp.band_px(_k, *BANDS[_b])
            _al = fp.harmonics(_P, _r0, _r1, exact_var=False)[2]
            _out[_b] = fp.glrt2(_P, _r0, _r1, _k, alpha=_al, X=_X, exact_var=False)
        _t = fp.threshold(_out["control"][0])
        _frac = {}
        for _b in ("100", "control"):
            _s1, _a1, _s2, _a2 = _out[_b]
            _det = _s1 > _t
            _two = _det & (_s2 > _t)
            _frac[_b] = (_det.mean(), _two.sum() / max(_det.sum(), 1))
        two[_v] = (_out["100"], _t)
        _rows.append({"scan": _v, "(100) first pair": round(_frac["100"][0], 4),
                      "(100) second | first": round(_frac["100"][1], 4),
                      "control second | first": round(_frac["control"][1], 4),
                      "paper (100) second | first": PAPER2[_v]})  # fmt: skip
    for _r in _rows:
        print(f"check: {_r['scan']} second | first {_r['(100) second | first']} "
              f"(paper {_r['paper (100) second | first']})")
    mo.ui.table(_rows, selection=None)
    return (two,)


@app.cell
def _(fp, np, plt, two):
    fig, _ax = plt.subplots(figsize=(5, 3.4))
    _edges = np.arange(27.5, 95, 5)
    for _v, _ls in (("annealed_F", "-"), ("ascast_F", "--")):
        (_s1, _a1, _s2, _a2), _t = two[_v]
        _m = (_s1 > _t) & (_s2 > _t)
        _sep = fp.separation_deg(_a1[_m], _a2[_m])
        _h, _ = np.histogram(_sep, _edges)
        _ax.step(_edges[:-1] + 2.5, _h / max(_m.sum(), 1), _ls, where="mid",
                 color="k", label=_v)  # fmt: skip
    _ax.set_xlabel("angle between the two (100) pairs (deg)")
    _ax.set_ylabel("fraction of two-pair patterns")
    _ax.legend(frameon=False)
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()

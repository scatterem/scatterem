# Transverse quantum-state characterization of programmable electron optics

Scripts that reconstruct the measured scans of the paper with the public
scatterem code:

> S. You *et al.*, *"Transverse quantum-state characterization of programmable
> electron optics"*, arXiv:2608.05749 (2026).
> [doi:10.48550/arXiv.2608.05749](https://doi.org/10.48550/arXiv.2608.05749)

The raw data are in Zenodo record
[24444109](https://doi.org/10.5281/zenodo.24444109) (CC-BY-4.0): the master
and data files of each scan and the flat-field gain.

## Steps

1. Prepare the cache of one scan (native pixels, all positions):

   ```bash
   python prep_scan.py <raw>/scan_1074_master.h5 \
       --gain <raw>/flatfield_gain.npy --out <work>/cache
   ```

   This is `scatterem.data.scan_cache.prepare_scan_cache`: flat-field gain,
   bad-pixel fill, detector row flip, disk fit, descan plane, sub-pixel
   centring, a 192-pixel window. The cache of a 512 × 512 scan is 39 GB.
2. Reconstruct end `a` or `b`:

   ```bash
   python reconstruct_scan.py 1074 a --cache <work>/cache --out <work>/results --volt 1.0
   python reconstruct_scan.py 1068 a --cache <work>/cache --out <work>/results --retracted
   ```

   Stage 1 is `freeform_seed_from_scan` on every second position. Stage 2 is
   `PlanarPtychography` with `solve_ptychography(..., solver="secant_gd")`,
   9 probe modes, 150 passes; end `a` starts with 40 one-mode passes. The run
   file `fast_<scan>_accurate_<tag>.json` holds the purity, the mode powers,
   the mean OAM (`l_mean`), the OAM spectrum and the per-pass trace.

The paper's runs used a GPU with 95 GB of memory (GH200) for the full scan.
For a quick check on a smaller GPU, use a central crop and a few passes:
`--crop 64 --one-mode-passes 3 --passes 3`.

## Agreement with the production runs

The production runs used research scripts with the same steps. On the same
raw scan, `prepare_scan_cache` gives a cache that is bit-identical to theirs.
`freeform_seed_from_scan` gives the same seed aperture within the run-to-run
differences of the GPU (relative 1e-7; scans 1068, 1074, 1081 and 1087). With
the production seed, the stage 2 of release 0.5.0 reproduced the purity and
the mean OAM of the production runs within their run-to-run spread. The batch
partition and the GPU summation order differ.

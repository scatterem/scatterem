# Changelog

## 0.7.1 — EELS maps of thick specimens

- Fix the intensity of `PrismEelsSimulator.eels_map` and `qeels`, and of
  `prism_eels_image` below them. Earlier versions gave too little signal
  for atoms deep in the specimen: 6 % at 51 Å and 19 % at 203 Å for Ti L in
  SrTiO₃ [001] at 200 kV. The map now equals the sum of `eels_cube` over the
  collection aperture.
- `prism_eels_image` now also takes absorbing transmission functions.
- `eels_cube`, elastic PRISM and all other functions do not change.

## 0.7.0 — Friedel pairs

- Add the detection of weak oriented Friedel pairs in low-dose scanning
  diffraction, `scatterem.reconstruction.crystallography.friedel_pairs`
  (M. Wu *et al.*, energy-filtered 4D-SCED, 2026). It scores every pattern of
  a polar cube with radial harmonics (noise factor from odd harmonics), a
  generalized likelihood-ratio test for one or two pairs, and the published
  virtual dark-field and polar peak-finding references. One rule sets every
  threshold: a false-alarm rate in a reflection-free control band.
- Add an injection benchmark (synthetic pairs added to measured data), an
  in-band false-alarm estimate (antisymmetric GLRT) and `LivePairDetector`,
  which scores a scan while it is recorded.
- Add three gallery notebooks on the four scans of the paper, and the script
  `examples/friedel_pairs_synthetic.py`.
- The package needs numpy and scipy only. Every class, function and default
  of 0.6.0 stays as it was.

## 0.6.0 — ACOM

- Add automated crystal orientation mapping (ACOM) in
  `scatterem.reconstruction.crystallography.acom`. It maps orientations from
  sparse Bragg peak lists by analytic azimuthal-harmonic correlation against
  kinematic templates. It refines the orientations, segments grains and
  decomposes phases. The point-process refiner uses the kinematic intensity
  model.
- Add the modules that ACOM uses: Bragg-disk detection
  (`reconstruction.crystallography.bragg_detect`), the kinematic peak model
  (`simulation.kinematic`), the structure factors of `physics.bloch`, crystal
  symmetry, lattice and orientation helpers (`crystal`), rotations
  (`rotation`) and masks (`physics.masks`).
- ACOM runs on the torch path, with optional NVIDIA Warp kernels.
- Every class, function and default of 0.5.1 stays as it was.

The release notes of 0.5.1 and of earlier releases are on the GitHub
releases page.

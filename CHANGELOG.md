# Changelog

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

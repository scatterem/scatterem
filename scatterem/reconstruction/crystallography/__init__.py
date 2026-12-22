"""Crystallographic reconstruction from Bragg diffraction.

Written for the public release. It ships three modules:

- :mod:`.acom` -- automated crystal orientation mapping by analytic
  azimuthal-harmonic correlation of peak lists or dense patterns, with
  refinement, grain segmentation and phase decomposition.
- :mod:`.bragg_detect` -- Bragg-disk detection (FFT cross-correlation,
  non-maximum suppression, sub-pixel refinement).
- :mod:`.friedel_pairs` -- detection of weak oriented Friedel pairs in
  low-dose scanning electron diffraction (radial harmonics, GLRT and the
  published references), compared at equal false alarms.

Import from the submodules; this package re-exports nothing.
"""

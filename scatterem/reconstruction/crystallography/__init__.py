"""Crystallographic reconstruction from Bragg diffraction.

Written for the public release. It ships two modules:

- :mod:`.acom` -- automated crystal orientation mapping by analytic
  azimuthal-harmonic correlation of peak lists or dense patterns, with
  refinement, grain segmentation and phase decomposition.
- :mod:`.bragg_detect` -- Bragg-disk detection (FFT cross-correlation,
  non-maximum suppression, sub-pixel refinement).

Import from the submodules; this package re-exports nothing.
"""

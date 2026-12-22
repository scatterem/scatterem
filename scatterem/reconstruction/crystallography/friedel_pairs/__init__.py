"""Detection of weak oriented Friedel pairs in scanning electron diffraction.

For semicrystalline films (e.g. polymer:fullerene blends) whose crystallites
give one weak arc pair per pattern on a strong amorphous and direct-beam
background. Every method works on the same polar cube ``P(sy, sx, r, phi)``
(:func:`polar_cube`, or :class:`LivePairDetector` frame by frame) and returns,
for a radial band ``[r0, r1)`` in px, a score and the pair orientation per
scan position (radians in ``[-pi/2, pi/2)``, direction of g in the detector
frame; the scan-diffraction rotation is not applied).

Methods (keys of :func:`run_methods`; the tuples ``METHODS``, ``MATCHED`` and
``ALL_METHODS`` are in :mod:`.methods`, the template constants in :mod:`.glrt`):

* ``"harm"`` -- radial harmonics (:func:`harmonics`): z of the band-summed
  two-fold harmonic, average anisotropy and direct-beam-core model removed,
  noise factor from odd harmonics.
* ``"glrt"`` -- generalised likelihood ratio (:func:`glrt`) of one pair
  template against a direct-beam nuisance; :func:`glrt2` for a second
  (overlapping) crystallite, :func:`glrt_multi` for a free arc width,
  :func:`glrt_antisymmetric` and :func:`antisymmetric_false_alarm` for the
  false-alarm rate inside a band with reflections (an upper bound when the
  band has odd-order artefacts; see :mod:`.null`).
* ``"vdf"``, ``"peaks"`` -- the published references (:func:`vdf`,
  :func:`polar_peaks`); ``"vdf_n"``, ``"peaks_s1"``, ``"glrt_mw"`` -- their
  matched versions (same normalisation and pooling as the others).

One threshold rule for all (:func:`threshold`): the ``1 - fa`` quantile of the
same score in a reflection-free control band of the same dataset. The
injection benchmark (:func:`injection_benchmark`) measures recovery of
synthetic pairs added to real data. Calibrate every scan from its own
reflections (the camera length changes with specimen height).

The methods are those of M. Wu *et al.*, *Mapping nanodomains with weak
reflections in low-dose 4D-SCED of organic solar-cell blends by energy
filtering and noise-normalized methods* (2026), on zero-loss filtered and
unfiltered 4D-SCED of P3HT:PC71BM. ``exact_var=False`` reproduces the
numbers of that paper.

Not imported by :mod:`scatterem.reconstruction.crystallography`; import from
this package.
"""

from ._noise import smoothing_sumw2, threshold, var_factor
from .angles import angle_error, angle_of_bin, band_px, fold, separation_deg
from .glrt import (
    glrt,
    glrt2,
    glrt_multi,
    zb_features,
)
from .harmonics import (
    HarmonicParams,
    HarmonicPrep,
    anisotropy,
    band_z,
    harmonic_prep,
    harmonics,
    noise_factor,
)
from .injection import (
    inject,
    injection_benchmark,
    injection_grid,
    isotropic_level,
    recovery,
)
from .live import LivePairDetector
from .methods import agreement, run_methods
from .null import antisymmetric_false_alarm, glrt_antisymmetric
from .polar import PolarTransform, beam_centers, phi_bins, polar_cube
from .reference import polar_peaks, vdf, vdf_noise

__all__ = [
    "HarmonicParams",
    "HarmonicPrep",
    "LivePairDetector",
    "PolarTransform",
    "agreement",
    "antisymmetric_false_alarm",
    "angle_error",
    "angle_of_bin",
    "anisotropy",
    "band_px",
    "band_z",
    "beam_centers",
    "fold",
    "glrt",
    "glrt2",
    "glrt_antisymmetric",
    "glrt_multi",
    "harmonic_prep",
    "harmonics",
    "inject",
    "injection_benchmark",
    "injection_grid",
    "isotropic_level",
    "noise_factor",
    "phi_bins",
    "polar_cube",
    "polar_peaks",
    "recovery",
    "run_methods",
    "separation_deg",
    "smoothing_sumw2",
    "threshold",
    "var_factor",
    "vdf",
    "vdf_noise",
    "zb_features",
]

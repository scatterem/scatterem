"""Crystal phases and their kinematic diffraction.

Written for the public release. A :class:`PhaseTable` holds one phase's
reflection set; :func:`kinematic_peaks` turns it and a set of orientations
into Bragg peak positions and intensities. The Laue-group operators and the
detection of a phase's group are in :mod:`scatterem.crystal.symmetry`. Used by
ACOM (:mod:`scatterem.reconstruction.crystallography.acom`).
"""

from .kinematics import (
    kinematic_peaks,
    merge_peaks,
    peaks_from_segments,
    precession_beam_dirs,
)
from .phases import PhaseTable, make_phase

__all__ = [
    "PhaseTable",
    "make_phase",
    "kinematic_peaks",
    "merge_peaks",
    "peaks_from_segments",
    "precession_beam_dirs",
]

"""Electron structure factors and reflection geometry for kinematic diffraction.

Written for the public release. It ships only what
:mod:`scatterem.simulation.kinematic` needs: the complex structure-factor
table ``U_g`` (elastic and absorptive parts) and the reflection and
excitation-error helpers.

* :func:`dynamical_structure_factors` -- the ``U_g`` table of a phase, as a
  :class:`StructureFactors`.
* :func:`enumerate_beams`, :func:`excitation_errors` -- the reflections
  inside a reciprocal-space radius and their excitation errors.
"""

from ._lattice import enumerate_beams, excitation_errors
from .structure_factors import StructureFactors, dynamical_structure_factors

__all__ = [
    "StructureFactors",
    "dynamical_structure_factors",
    "enumerate_beams",
    "excitation_errors",
]

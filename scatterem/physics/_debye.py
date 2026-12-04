"""The per-element Debye parameter ``B = 8 pi^2 <u^2>``, one convention for all users.

The TDS absorptive potential of the structure factors
(:mod:`scatterem.physics.bloch`) gives an element one ``B``: the
occupancy-weighted mean ``<u^2>`` over the atoms of that element.
"""

from __future__ import annotations

import math

import numpy as np


def element_debye_b(z, occupancy, u2, element: int) -> float:
    """Occupancy-weighted ``B = 8 pi^2 sum(occ u^2) / sum(occ)`` of one element.

    Parameters
    ----------
    z : array_like
        ``(n_atoms,)`` atomic numbers.
    occupancy : array_like
        ``(n_atoms,)`` site occupancies.
    u2 : array_like
        ``(n_atoms,)`` mean-square displacements ``<u^2>`` [Angstrom^2].
    element : int
        Atomic number of the element.

    Returns
    -------
    float
        ``B`` [Angstrom^2]. When every atom of the element has zero occupancy,
        the plain mean of its ``<u^2>``; 0 when the element is absent.
    """
    z = np.rint(np.asarray(z, dtype=np.float64)).astype(int)
    occ = np.asarray(occupancy, dtype=np.float64)
    msd = np.asarray(u2, dtype=np.float64)
    sel = z == int(element)
    if not sel.any():
        return 0.0
    weight = occ[sel] if occ[sel].sum() > 0.0 else np.ones(int(sel.sum()))
    return 8.0 * math.pi**2 * float((weight * msd[sel]).sum() / weight.sum())

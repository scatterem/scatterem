"""Per-phase reflection tables built from the Bloch primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.crystal import symmetry
from scatterem.physics.bloch import (
    StructureFactors,
    dynamical_structure_factors,
    enumerate_beams,
)
from scatterem.utils._device import resolve_device

__all__ = ["PhaseTable", "make_phase"]


@dataclass
class PhaseTable:
    """Reflection table of one crystalline phase (crystal frame, 1/A, no 2*pi).

    The central beam (0, 0, 0) is excluded — peak prediction concerns
    scattered beams only.

    Parameters
    ----------
    name : str
        Phase identifier.
    hkl : Tensor
        Integer Miller indices, shape ``(M, 3)``, int64.
    g : Tensor
        Crystal-frame Cartesian reciprocal vectors ``(gx, gy, gz)``, shape
        ``(M, 3)``, float32.
    U : Tensor
        Structure factors ``U_g`` [1/Angstrom^2], shape ``(M,)``, complex64.
    cell : Tensor
        Real-space unit cell, shape ``(3, 3)``, rows are edge vectors
        [Angstrom].
    q_max : float
        Maximum ``|g|`` [1/Angstrom] included in the table.
    sf : StructureFactors
        Full ``U_g`` lookup table this phase was built from, kept for
        Bloch-mode intensity calculations.
    laue_group : str or None, optional
        Laue group symbol (see
        :func:`~scatterem.crystal.symmetry.laue_group`) the
        reflection set obeys in the standard Cartesian setting. ``None``
        (default) detects it with
        :func:`~scatterem.crystal.symmetry.detect_laue_group`,
        which returns a subgroup of the true Laue group. Orientation plans
        sample zone axes over this group's fundamental domain by default.
    """

    name: str
    hkl: Tensor  # (M, 3) int64
    g: Tensor  # (M, 3) float32 crystal-frame Cartesian (gx, gy, gz)
    U: Tensor  # (M,) complex64 structure factors U_g [1/A^2]
    cell: Tensor  # (3, 3) real-space cell, rows = edge vectors [A]
    q_max: float
    sf: StructureFactors  # full U_g table, kept for bloch-mode intensities
    laue_group: str | None = None  # None: detected from the reflection set

    def __post_init__(self) -> None:
        if self.laue_group is None:
            self.laue_group = symmetry.detect_laue_group(
                self.hkl, self.g, self.U, self.q_max, name=self.name
            )

    def to(self, device) -> PhaseTable:
        """Move all tensor fields of this table to ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device.

        Returns
        -------
        PhaseTable
            A new table with every tensor field moved to ``device``.
        """
        return PhaseTable(
            self.name,
            self.hkl.to(device),
            self.g.to(device),
            self.U.to(device),
            self.cell.to(device),
            self.q_max,
            self.sf,
            self.laue_group,
        )


def make_phase(
    structure,
    *,
    eV: float,
    q_max: float,
    name: str = "",
    min_rel_U: float = 1e-4,
    method: str = "lobato",
    device=None,
    laue_group: str | None = None,
) -> PhaseTable:
    """Build a PhaseTable from an ``AtomSet``.

    Reflections with ``|U_g| < min_rel_U * max|U_g|`` (symmetry-forbidden)
    are dropped, as is the central beam. ``method`` is forwarded to
    :func:`~scatterem.physics.bloch.structure_factors.dynamical_structure_factors`
    unchanged. The default is the elastic ``"lobato"`` table: a kinematic
    phase needs no absorptive channel, and the ``"tds"``
    channel carries the full all-angle absorption, which moves ``|U_g|^2`` by
    up to 7.7 % at high ``|g|``. Pass ``method="tds"`` for that table. The
    table is also stored as ``PhaseTable.sf``.

    Parameters
    ----------
    structure : AtomSet
        Crystal to build the phase's reflection table from.
    eV : float
        Beam energy [eV].
    q_max : float
        Maximum ``|g|`` [1/Angstrom] to enumerate reflections out to.
    name : str, optional
        Phase identifier stored on the returned table; defaults to
        ``"phase"`` when empty.
    min_rel_U : float, optional
        Relative structure-factor threshold; reflections with
        ``|U_g| < min_rel_U * max|U_g|`` are dropped as symmetry-forbidden.
    method : str, optional
        Structure-factor method forwarded unchanged to
        :func:`~scatterem.physics.bloch.structure_factors.dynamical_structure_factors`.
        Default ``"lobato"`` (elastic only).
    device : torch.device or str or None, optional
        Device the returned table's tensors are placed on. ``None`` (default)
        is CPU (:func:`~scatterem.utils._device.resolve_device`).
    laue_group : str or None, optional
        Laue group symbol to store on the table, overriding detection; must
        be one :func:`~scatterem.crystal.symmetry.laue_group` accepts.
        ``None`` (default) detects it from the reflection set
        (:func:`~scatterem.crystal.symmetry.detect_laue_group`).

    Returns
    -------
    PhaseTable
        Reflection table of kept beams (central beam and symmetry-forbidden
        reflections excluded) for this phase.

    Raises
    ------
    ValueError
        If ``laue_group`` is not a Laue group symbol.
    """
    if laue_group is not None:
        symmetry.laue_group(laue_group)  # raises ValueError on an unknown symbol
    device = resolve_device(device)
    sf = dynamical_structure_factors(
        structure, eV=float(eV), k_max=float(q_max), method=method
    )
    hkl, g = enumerate_beams(sf.cell, k_max=float(q_max))
    keep = (hkl != 0).any(dim=1)
    hkl, g = hkl[keep], g[keep]
    U = sf(hkl)
    mag = U.abs()
    keep = mag > float(min_rel_U) * mag.max()
    return PhaseTable(
        name=name or "phase",
        hkl=hkl[keep].to(torch.int64).to(device),
        g=g[keep].to(torch.float32).to(device),
        U=U[keep].to(torch.complex64).to(device),
        cell=sf.cell.to(torch.float32),
        q_max=float(q_max),
        sf=sf,
        laue_group=laue_group,
    )

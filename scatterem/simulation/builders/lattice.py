"""Lattice generation, number density, target scaling, and the ``AtomSet`` bridge.

Pure numpy; the ASE converter is duck-typed (no ``import ase``)."""

import numpy as np

from scatterem.physics.atom_set import AtomSet

# Mean-square displacement <u^2> (A^2, ~300 K). Approximate; Peng/Ren/Dudarev/
# Whelan-range values. Single source of truth (the nanoparticle builder imports
# this). New keys: Cr/Co/Ni/Ti/Sr; the rest predate this module.
DEFAULT_DWF = {
    6: 0.005,  # C
    8: 0.006,  # O
    12: 0.010,  # Mg
    22: 0.0064,  # Ti
    24: 0.0052,  # Cr
    26: 0.005,  # Fe
    27: 0.0050,  # Co
    28: 0.0050,  # Ni
    38: 0.0086,  # Sr
    47: 0.009,  # Ag
    78: 0.006,  # Pt
    79: 0.008,  # Au
}
DEFAULT_DWF_FALLBACK = 0.006

_FCC_BASIS = np.array(
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
)

# Cubic SrTiO3 (Pm-3m): Sr corner, Ti body-centre, O face-centres.
_STO_BASIS_FRAC = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]
)
_STO_BASIS_Z = np.array([38, 22, 8, 8, 8])


def _cell_origins(nx, ny, nz):
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(float)


def fcc_sites(a, nx, ny, nz):
    """Generate the Cartesian FCC sites of a tiled conventional cubic cell.

    Parameters
    ----------
    a : float
        Conventional cubic lattice parameter in Angstrom.
    nx, ny, nz : int
        Number of conventional cells along each Cartesian axis.

    Returns
    -------
    ndarray
        Shape ``(4 * nx * ny * nz, 3)``, float64 Cartesian coordinates in
        Angstrom. Four sites per conventional cell (corner plus three face
        centres).
    """
    cells = _cell_origins(nx, ny, nz)
    return ((cells[:, None, :] + _FCC_BASIS[None, :, :]).reshape(-1, 3)) * a


def sto_sites(a, nx, ny, nz):
    """Generate the sites and species of tiled cubic SrTiO3 (Pm-3m).

    One formula unit per conventional cell: Sr at the corner, Ti at the body
    centre and three O at the face centres.

    Parameters
    ----------
    a : float
        Cubic lattice parameter in Angstrom (about 3.905 for SrTiO3).
    nx, ny, nz : int
        Number of conventional cells along each Cartesian axis.

    Returns
    -------
    positions : ndarray
        Shape ``(5 * nx * ny * nz, 3)``, float64 Cartesian coordinates in
        Angstrom.
    numbers : ndarray
        Shape ``(5 * nx * ny * nz,)``, the atomic number of each site, in the
        same order.
    """
    cells = _cell_origins(nx, ny, nz)
    pos = ((cells[:, None, :] + _STO_BASIS_FRAC[None, :, :]).reshape(-1, 3)) * a
    Z = np.tile(_STO_BASIS_Z, len(cells))
    return pos, Z


def number_density(a, atoms_per_cell):
    """Return the atomic number density of a cubic cell.

    Parameters
    ----------
    a : float
        Cubic cell parameter in Angstrom.
    atoms_per_cell : int
        Atoms in one conventional cell -- 4 for FCC, 5 for cubic perovskite.

    Returns
    -------
    float
        Number density in atoms per cubic Angstrom.
    """
    return atoms_per_cell / (a**3)


def estimate_atom_count(kind, **p):
    """Estimate how many atoms a builder geometry will contain.

    Uses the ideal-lattice number density times the analytic volume of the
    shape, so the answer is within a surface term of what the masked builder
    actually returns.

    Parameters
    ----------
    kind : str
        Geometry to size. ``"tip"`` is a cylinder of ``radius`` and ``length``
        with hemispherical caps; ``"bilayer"`` is a square slab of side
        ``lateral`` and thickness ``total_thickness - gap``.
    **p : float
        Geometry parameters in Angstrom, plus the cubic lattice parameter
        ``a``. ``"tip"`` needs ``a``, ``radius``, ``length``; ``"bilayer"``
        needs ``a``, ``lateral``, ``total_thickness``, ``gap``.

    Returns
    -------
    int
        Estimated atom count, rounded to the nearest integer.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the geometries above.
    KeyError
        If a required geometry parameter is missing.
    """
    if kind == "tip":
        n = number_density(p["a"], 4)
        R, L = p["radius"], p["length"]
        V = np.pi * R**2 * L + (4.0 / 3.0) * np.pi * R**3
        return int(round(n * V))
    if kind == "bilayer":
        n = number_density(p["a"], 5)
        V = p["lateral"] ** 2 * (p["total_thickness"] - p["gap"])
        return int(round(n * V))
    raise ValueError(f"unknown kind {kind!r}")


def scale_to_target(kind, target_atoms, **fixed):
    """Solve for the one free dimension that hits a target atom count.

    The inverse of :func:`estimate_atom_count`: every geometry parameter is
    held fixed except the one named below, which is solved for in closed form.

    Parameters
    ----------
    kind : str
        ``"tip"`` solves ``length`` (capped cylinder), ``"tapered_tip"`` solves
        ``length`` for a spherical apex tangent to a cone of half-angle
        ``half_angle_rad``, and ``"bilayer"`` solves ``lateral``.
    target_atoms : int
        Desired atom count.
    **fixed : float
        The geometry parameters to hold fixed, in Angstrom, plus the cubic
        lattice parameter ``a``.

    Returns
    -------
    dict
        A copy of ``fixed`` with the solved dimension added. For
        ``"tapered_tip"`` a target smaller than the apex cap itself degenerates
        to the apex length rather than a negative one.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the geometries above.
    """
    out = dict(fixed)
    if kind == "tip":
        n = number_density(fixed["a"], 4)
        R = fixed["radius"]
        out["length"] = float(
            (target_atoms / n - (4.0 / 3.0) * np.pi * R**3) / (np.pi * R**2)
        )
        return out
    if kind == "tapered_tip":
        # APT needle: spherical apex (radius R) tangent to a cone of half-angle
        # ``a`` at s_t = R(1-sin a), r_t = R cos a. Solve the apex->base length
        # L so the solid-of-revolution volume V(L) = target_atoms / n. The cone
        # integral is monotonic in L, so L inverts in closed form.
        n = number_density(fixed["a"], 4)
        R = float(fixed["radius"])
        a = float(fixed["half_angle_rad"])
        s_t = R * (1.0 - np.sin(a))
        r_t = R * np.cos(a)
        # Apex-cap volume / pi  (∫_0^{s_t} r(s)^2 ds for the spherical profile).
        i_sphere = R * R * s_t - R**3 * (1.0 - np.sin(a) ** 3) / 3.0
        v_target = target_atoms / n
        tan_a = np.tan(a)
        # (r_t + Lc*tan a)^3 = r_t^3 + 3 tan a (V_target/pi - i_sphere)
        c = r_t**3 + 3.0 * tan_a * (v_target / np.pi - i_sphere)
        if c <= r_t**3:
            # Target smaller than the apex cap itself -> degenerate tiny tip.
            out["length"] = float(s_t)
        else:
            lc = (c ** (1.0 / 3.0) - r_t) / tan_a
            out["length"] = float(s_t + lc)
        return out
    if kind == "bilayer":
        n = number_density(fixed["a"], 5)
        t = fixed["total_thickness"] - fixed["gap"]
        out["lateral"] = float(np.sqrt(target_atoms / (n * t)))
        return out
    raise ValueError(f"unknown kind {kind!r}")


def random_species(n, species, seed=0):
    """Draw atomic numbers matching a target composition, deterministically.

    Counts are assigned by largest remainder rather than sampled, so the
    composition is exact up to one atom per species, and the assignment is then
    shuffled so the species are spatially uncorrelated.

    Parameters
    ----------
    n : int
        Number of atoms to label.
    species : sequence of tuple
        ``((Z, weight), ...)``. Weights are normalized internally, so they may
        be counts, fractions or percentages.
    seed : int
        Seed of the :class:`numpy.random.Generator` used for the shuffle. The
        same seed gives the same labelling.
        Default 0.

    Returns
    -------
    ndarray
        Shape ``(n,)`` of atomic numbers.
    """
    Zs = np.array([int(s[0]) for s in species])
    w = np.array([float(s[1]) for s in species], dtype=float)
    w = w / w.sum()
    counts = np.floor(w * n).astype(int)
    rem = n - int(counts.sum())
    if rem > 0:
        order = np.argsort(-(w * n - counts))
        for i in range(rem):
            counts[order[i % len(counts)]] += 1
    labels = np.concatenate([np.full(c, Zs[i]) for i, c in enumerate(counts)])
    np.random.default_rng(seed).shuffle(labels)
    return labels


def structure_from_arrays(frac, Z, unitcell, dwf_by_Z=None, title=""):
    """Build an :class:`~scatterem.physics.atom_set.AtomSet` from arrays.

    Parameters
    ----------
    frac : array_like
        Shape ``(N, 3)``, fractional coordinates in ``[0, 1)``.
    Z : array_like
        Shape ``(N,)``, atomic numbers.
    unitcell : array_like
        Shape ``(3,)``, the box side lengths in Angstrom (``AtomSet.sides``).
    dwf_by_Z : dict, optional
        Per-element mean-square displacement ``<u^2>`` in Angstrom squared,
        overriding :data:`DEFAULT_DWF`. Elements in neither table fall back to
        :data:`DEFAULT_DWF_FALLBACK`.
    title : str
        Free text, stored as ``AtomSet.remark``.
        Default "".

    Returns
    -------
    AtomSet
        Structure with unit occupancy on every site.
    """
    Z = np.asarray(Z)
    table = dict(DEFAULT_DWF)
    if dwf_by_Z:
        table.update(dwf_by_Z)
    # One python dict probe per DISTINCT Z, then a vectorised gather -- not one per
    # ATOM.  The table has ~a dozen entries and a structure has 1e3-1e6 atoms, so
    # ``[table.get(int(z), FALLBACK) for z in Z]`` was an O(N_atom) python loop for
    # O(n_species) distinct answers.  Bit-exact: ``vals`` holds the same python
    # floats, indexed to the same positions, and the value MULTISET is unchanged so
    # numpy infers the same dtype; ``astype(np.int64)`` truncates toward zero exactly
    # as ``int(z)`` does.  A caller that rebuilds one AtomSet per section repeats
    # this per section, and it grows with the atom count.
    zi = np.asarray(Z).reshape(-1).astype(np.int64)
    uz, inv = np.unique(zi, return_inverse=True)
    vals = np.array([table.get(int(z), DEFAULT_DWF_FALLBACK) for z in uz])
    dwf = vals[inv.reshape(-1)]
    return AtomSet(
        np.asarray(unitcell, dtype=float),
        np.asarray(frac, dtype=float).reshape(-1, 3),
        zi,
        msd=dwf,
        remark=title,
    )


def to_structure(atoms, dwf_by_Z=None, title=""):
    """Convert an ASE-like ``Atoms`` object to an ``AtomSet``.

    The argument is duck-typed -- only ``atoms.cell.array``,
    ``atoms.get_positions()`` and ``atoms.get_atomic_numbers()`` are used -- so
    this module never imports ASE.

    Parameters
    ----------
    atoms : Atoms
        An ASE-like object with a diagonal (orthorhombic) cell.
    dwf_by_Z : dict, optional
        Per-element mean-square displacement ``<u^2>`` in Angstrom squared;
        see :func:`structure_from_arrays`.
    title : str
        Free text, stored as ``AtomSet.remark``.
        Default "".

    Returns
    -------
    AtomSet
        Structure with fractional coordinates.

    Raises
    ------
    ValueError
        If the cell is not diagonal. The simulation grid assumes orthorhombic
        axes, so a general cell has to be converted deliberately upstream.
    """
    cell = np.asarray(atoms.cell.array, dtype=float)
    if not np.allclose(cell - np.diag(np.diag(cell)), 0.0, atol=1e-6):
        raise ValueError("cell is not orthorhombic (diagonal); refusing to convert")
    sides = np.diag(cell).astype(float)
    Z = atoms.get_atomic_numbers().astype(float)
    frac = atoms.get_positions().astype(float) / sides[np.newaxis, :]
    return structure_from_arrays(frac, Z, sides, dwf_by_Z=dwf_by_Z, title=title)


__all__ = [
    "estimate_atom_count",
    "fcc_sites",
    "number_density",
    "random_species",
    "scale_to_target",
    "structure_from_arrays",
    "sto_sites",
    "to_structure",
]

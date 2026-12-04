import numpy as np

from scatterem.simulation.builders.lattice import (
    DEFAULT_DWF,
    estimate_atom_count,
    fcc_sites,
    number_density,
    random_species,
    scale_to_target,
    sto_sites,
    structure_from_arrays,
)


def test_dwf_table_has_alloy_and_sto_species():
    for Z in (24, 27, 28, 22, 38, 8):  # Cr Co Ni Ti Sr O
        assert Z in DEFAULT_DWF


def test_fcc_sites_count_and_density():
    a = 3.566
    pos = fcc_sites(a, 2, 3, 4)
    assert pos.shape == (4 * 2 * 3 * 4, 3)  # 4 sites/conventional cell
    assert np.isclose(number_density(a, 4), 4 / a**3)
    # The basis OFFSETS, not just the count. Mutation testing (2026-09-14)
    # showed `cells + _FCC_BASIS` -> `cells - _FCC_BASIS` surviving: a shape
    # assertion cannot see the sign of the basis, and neither could the density
    # check, which never looks at a coordinate. Within one conventional cell the
    # four sites are the corner and the three face centres, in units of `a`.
    first_cell = pos[:4] / a
    assert np.allclose(
        np.sort(first_cell, axis=0),
        np.sort(
            np.array(
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
            ),
            axis=0,
        ),
    )
    # No site is negative, which a sign flip on the basis would produce.
    assert np.all(pos >= 0.0)


def test_sto_sites_ratio():
    pos, Z = sto_sites(3.905, 2, 2, 2)
    assert pos.shape[0] == 5 * 8
    # Sr:Ti:O = 1:1:3
    assert (Z == 38).sum() == 8
    assert (Z == 22).sum() == 8
    assert (Z == 8).sum() == 24


def test_random_species_equiatomic_and_seeded():
    Z = random_species(99, ((24, 1), (27, 1), (28, 1)), seed=0)
    counts = [(Z == z).sum() for z in (24, 27, 28)]
    assert counts == [33, 33, 33]  # exact equiatomic
    assert np.array_equal(Z, random_species(99, ((24, 1), (27, 1), (28, 1)), seed=0))
    # The DEFAULT seed is part of the contract: two calls that pass no seed
    # must agree with each other and with seed=0, or a "deterministic" builder
    # is only deterministic when the caller remembers to say so. Mutation
    # testing showed `seed=0` -> `seed=1` in the signature surviving, because
    # every existing call site passed the seed explicitly.
    assert np.array_equal(Z, random_species(99, ((24, 1), (27, 1), (28, 1))))


def test_estimate_and_scale_roundtrip_tip():
    est = estimate_atom_count("tip", a=3.566, radius=100.0, length=600.0)
    assert 1.9e6 < est < 2.1e6  # ~2.0M at defaults
    p = scale_to_target("tip", 10_000_000, a=3.566, radius=100.0)
    assert 3400.0 < p["length"] < 3550.0  # ~348 nm shaft
    assert (
        abs(
            estimate_atom_count("tip", a=3.566, radius=100.0, length=p["length"])
            - 10_000_000
        )
        < 5000
    )


def test_estimate_and_scale_roundtrip_bilayer():
    est = estimate_atom_count(
        "bilayer", a=3.905, total_thickness=150.0, gap=1.953, lateral=300.0
    )
    assert 1.0e6 < est < 1.2e6  # ~1.13M at defaults
    p = scale_to_target(
        "bilayer", 10_000_000, a=3.905, total_thickness=150.0, gap=1.953
    )
    assert 880.0 < p["lateral"] < 900.0  # ~89 nm


def test_structure_from_arrays_builds_valid_structure():
    frac = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    Z = np.array([24, 28])
    s = structure_from_arrays(frac, Z, [10.0, 10.0, 10.0], title="t")
    assert len(s) == 2
    assert np.allclose(s.sides, [10, 10, 10])
    assert np.isclose(s.msd[0], DEFAULT_DWF[24])  # dwf filled from table


def test_dwf_lookup_matches_the_per_atom_dict_probe():
    """The vectorised DWF lookup == one ``table.get(int(z), FALLBACK)`` per atom.

    ``structure_from_arrays`` resolves the DWF for each DISTINCT Z and gathers,
    rather than probing the dict once per atom (an O(N_atom) python loop for
    O(n_species) distinct answers; large-volume builders run 1e6 atoms). The
    cases that matter here are the rare ones: an unknown Z falling back, a ``dwf_by_Z``
    override, duplicated/unsorted Z, and a non-integral float Z where ``int(z)``
    truncation is the contract.
    """
    from scatterem.simulation.builders.lattice import DEFAULT_DWF_FALLBACK

    cases = [
        (np.array([24.0, 27.0, 28.0] * 5), None),
        (np.array([28]), None),
        (np.array([], dtype=float), None),
        (
            np.array([1, 2, 92, 118]),
            None,
        ),  # every Z unknown -> fallback (AtomSet takes Z <= 118)
        (np.array([28, 92, 6, 79]), None),  # mixed known / unknown
        (np.array([28, 28, 92]), {92: 0.0123, 28: 0.0001}),
        (np.array([79, 6, 79, 6, 47, 6]), None),  # unsorted + duplicated
        (np.array([27.9, 28.0, 6.2]), None),  # int() truncates toward zero
        ([29, 29, 29, 29], None),  # python list input
    ]
    for Z, over in cases:
        table = dict(DEFAULT_DWF)
        if over:
            table.update(over)
        want = np.array(
            [table.get(int(z), DEFAULT_DWF_FALLBACK) for z in np.asarray(Z)]
        )
        n = len(np.asarray(Z))
        s = structure_from_arrays(
            np.zeros((n, 3)), Z, [10.0, 10.0, 10.0], dwf_by_Z=over
        )
        got = s.msd
        assert got.shape == want.shape
        assert np.array_equal(got, want.astype(got.dtype)), (Z, over)



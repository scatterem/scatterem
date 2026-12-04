"""Generic Laue groups: operator closure, operator-derived zone sampling, and
round trips on non-cubic phases."""

import numpy as np
import pytest
import torch
from test_acom_match import WAVELENGTH, _synthetic_table

from scatterem.crystal.fundamental import fundamental_directions
from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom.match import match_orientations
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.phases import make_phase

# proper-subgroup orders (half the Laue group order)
_ORDERS = {
    "-1": 1,
    "2/m": 2,
    "mmm": 4,
    "4/m": 4,
    "4/mmm": 8,
    "-3": 3,
    "-3m": 6,
    "6/m": 6,
    "6/mmm": 12,
    "m-3": 12,
    "m-3m": 24,
}


@pytest.mark.parametrize("group", sorted(_ORDERS))
def test_laue_rotations_are_a_group_of_the_right_order(group: str) -> None:
    ops = laue_group(group)
    n = _ORDERS[group]
    assert ops.shape == (n, 3, 3)
    assert torch.allclose(ops[0], torch.eye(3, dtype=ops.dtype))
    assert torch.allclose(torch.linalg.det(ops), torch.ones(n, dtype=ops.dtype))
    prod = torch.einsum("aij,bjk->abik", ops, ops).reshape(-1, 3, 3)
    d = (prod[:, None] - ops[None]).abs().amax(dim=(-1, -2))
    assert (d.min(dim=1).values < 1e-6).all()


def test_laue_rotations_alias_and_unknown() -> None:
    assert laue_group("1").shape == (1, 3, 3)
    with pytest.raises(ValueError, match="unknown Laue group"):
        laue_group("4mm")


@pytest.mark.parametrize("group", sorted(_ORDERS))
def test_fundamental_zone_axes_cover_every_direction_once(group: str) -> None:
    step = 4.0
    ops = laue_group(group)
    zones = fundamental_directions(ops, step)
    assert torch.allclose(zones.norm(dim=1), torch.ones(len(zones), dtype=zones.dtype))
    # size: a fundamental domain holds 1/N of the hemisphere grid; grid points
    # ON a symmetry plane are canonical on both sides, so allow that surplus
    full = fundamental_directions(torch.eye(3, dtype=torch.float64)[None], step)
    ratio = len(zones) * len(ops) / len(full)
    assert 0.8 < ratio < 1.8, (len(zones), len(full), ratio)
    # coverage: every random direction has an orbit member within ~1 step
    g = torch.Generator().manual_seed(0)
    d = torch.randn(200, 3, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=1, keepdim=True)
    orbit = torch.einsum("mij,nj->nmi", ops, d)
    orbit = torch.cat([orbit, -orbit], dim=1)  # (200, 2M, 3)
    cosang = torch.einsum("nmi,zi->nmz", orbit, zones).clamp(-1, 1)
    nearest = torch.rad2deg(torch.arccos(cosang)).amin(dim=(1, 2))
    assert nearest.max() < 1.05 * step, nearest.max()


def test_fundamental_zone_axes_start_at_001_for_cubic() -> None:
    zones = fundamental_directions(laue_group("m-3m"), 4.0)
    assert torch.allclose(zones[0], torch.tensor([0.0, 0.0, 1.0], dtype=zones.dtype))


def _round_trip(phase, group: str, n: int = 16, seed: int = 3) -> torch.Tensor:
    plan = build_orientation_plan(
        phase, WAVELENGTH, point_group=group, zone_step_deg=2.0, n_gamma=360
    )
    quats = random_quaternions(n, seed=seed)
    result = match_orientations(_synthetic_table(phase, quats), [plan])
    return misorientation_deg_sym(result.quats[:, 0], quats, plan.laue_ops)


def test_round_trip_tetragonal_4mmm() -> None:
    phase = make_phase(
        structure_from_arrays(np.zeros((1, 3)), [79], [4.0, 4.0, 6.0]),
        eV=300e3,
        q_max=1.5,
        name="tetragonal",
    )
    mis = _round_trip(phase, "4/mmm")
    assert (mis < 4.0).float().sum() >= 14, mis


def test_round_trip_orthorhombic_mmm() -> None:
    phase = make_phase(
        structure_from_arrays(np.zeros((1, 3)), [79], [3.6, 4.2, 5.0]),
        eV=300e3,
        q_max=1.5,
        name="orthorhombic",
    )
    mis = _round_trip(phase, "mmm")
    assert (mis < 4.0).float().sum() >= 14, mis


def test_round_trip_hexagonal_6mmm() -> None:
    from scatterem.physics.atom_set import AtomSet

    a, c = 2.95, 4.68  # hcp Ti; the 3x3 cell is tiled to an orthorhombic supercell
    cell = np.array([[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, c]])
    atoms = np.array([[0.0, 0.0, 0.0, 22], [1 / 3, 2 / 3, 0.5, 22]])
    phase = make_phase(
        AtomSet(cell, atoms[:, :3], atoms[:, 3], remark="Ti"), eV=300e3, q_max=1.5
    )
    mis = _round_trip(phase, "6/mmm")
    assert (mis < 4.0).float().sum() >= 14, mis

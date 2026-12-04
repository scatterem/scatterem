"""Laue-group detection on PhaseTable and the plan default that follows it."""

import dataclasses

import numpy as np
import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase
from test_acom_phase import _iron_phase, _titanium_phase

from scatterem.crystal.symmetry import detect_laue_group, laue_group
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation import axis_angle
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic import make_phase


def _turn(axis, theta):
    """``rotation.axis_angle.to_matrix`` of a NumPy axis and angle, as NumPy."""
    return axis_angle.to_matrix(
        torch.as_tensor(np.asarray(axis, dtype=np.float64)),
        torch.as_tensor(float(theta), dtype=torch.float64),
    ).numpy()


def _is_subset(ops: torch.Tensor, group: torch.Tensor) -> bool:
    """Every matrix of ``ops`` is (to 1e-6) one of ``group``."""
    d = (ops[:, None] - group[None]).abs().amax(dim=(-1, -2))
    return bool((d.min(dim=1).values < 1e-6).all())


def _toy_phase(lattice: list[float]):
    return make_phase(
        structure_from_arrays(np.zeros((1, 3)), [79], lattice), eV=300e3, q_max=1.5
    )


def _maps_onto_itself(phase, op: torch.Tensor) -> bool:
    """Independent check in Cartesian g: R g lands on a reflection with equal |U|."""
    g = phase.g.double()
    u = phase.U.abs().double()
    inside = g.norm(dim=1) <= phase.q_max * (1 - 1e-4)
    rotated = g[inside] @ op.T
    dist, idx = torch.cdist(rotated, g).min(dim=1)
    return bool((dist < 1e-4).all()) and bool(
        torch.allclose(u[idx], u[inside], rtol=1e-3, atol=0.0)
    )


def _rotated(phase, rotation: np.ndarray):
    """The same crystal with its Cartesian frame turned: g -> R g, cell -> cell R^T."""
    rot = torch.as_tensor(rotation, dtype=torch.float64)
    return dataclasses.replace(
        phase,
        g=(phase.g.double() @ rot.T).float(),
        cell=(phase.cell.double() @ rot.T).float(),
        laue_group=None,
    )


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (_gold_phase, "m-3m"),
        (_iron_phase, "m-3m"),
        (_titanium_phase, "6/mmm"),
        (lambda: _toy_phase([4.0, 4.0, 6.0]), "4/mmm"),
        (lambda: _toy_phase([3.6, 4.2, 5.0]), "mmm"),
    ],
    ids=["fcc-Au", "bcc-Fe", "hcp-Ti", "tetragonal", "orthorhombic"],
)
def test_detected_laue_group_of_standard_phases(factory, expected: str) -> None:
    phase = factory()
    assert phase.laue_group == expected
    assert detect_laue_group(phase.hkl, phase.g, phase.U, phase.q_max) == expected
    assert all(_maps_onto_itself(phase, op) for op in laue_group(expected))


def test_detected_group_follows_g_not_cell() -> None:
    """Only g turned, cell untouched: the group is that of g's frame."""
    gold = _gold_phase()
    rot = torch.as_tensor(
        _turn(np.array([0.0, 0.0, 1.0]), np.deg2rad(30.0)),
        dtype=torch.float64,
    )
    turned = dataclasses.replace(
        gold, g=(gold.g.double() @ rot.T).float(), laue_group=None
    )
    assert torch.equal(turned.cell, gold.cell)
    assert turned.laue_group == "4/m"
    assert all(_maps_onto_itself(turned, op) for op in laue_group("4/m"))


def test_detection_rejects_g_unrelated_to_hkl() -> None:
    gold = _gold_phase()
    shuffled = gold.g[
        torch.randperm(len(gold.g), generator=torch.Generator().manual_seed(0))
    ]
    with pytest.raises(ValueError, match="'Au'.*not related by one linear map"):
        dataclasses.replace(gold, g=shuffled, laue_group=None)


@pytest.mark.parametrize(
    ("axis", "angle_deg"),
    [((0.0, 0.0, 1.0), 30.0), ((1.0, 2.0, 3.0), 17.0), ((1.0, 1.0, 0.0), 45.0)],
)
def test_rotated_cubic_cell_gets_a_proper_subgroup_of_m3m(axis, angle_deg) -> None:
    gold = _gold_phase()
    unit = np.asarray(axis) / np.linalg.norm(axis)
    rotation = _turn(unit, np.deg2rad(angle_deg))
    turned = _rotated(gold, rotation)
    group = turned.laue_group
    assert group is not None and group != "m-3m"
    # a subgroup only enlarges the sampled zone domain: never a wrong operator
    ops = laue_group(group)
    assert all(_maps_onto_itself(turned, op) for op in ops)
    # ... and a subgroup of the true group, m-3m conjugated into the new frame
    rot = torch.as_tensor(rotation, dtype=torch.float64)
    true_group = rot @ laue_group("m-3m") @ rot.T
    assert _is_subset(ops, true_group)
    assert len(ops) < len(true_group)
    # 30 deg about z keeps the cubic 4-fold axis along z
    if axis == (0.0, 0.0, 1.0):
        assert group == "4/m"


def test_detection_is_device_independent() -> None:
    gold = _gold_phase()
    assert dataclasses.replace(gold, laue_group=None).laue_group == "m-3m"
    if torch.cuda.is_available():
        assert gold.to("cuda").laue_group == "m-3m"
        on_gpu = gold.to("cuda")
        assert detect_laue_group(on_gpu.hkl, on_gpu.g, on_gpu.U, on_gpu.q_max) == "m-3m"


def test_to_carries_laue_group_and_override_wins() -> None:
    tetragonal = make_phase(
        structure_from_arrays(np.zeros((1, 3)), [79], [4.0, 4.0, 6.0]),
        eV=300e3,
        q_max=1.5,
        laue_group="mmm",
    )
    assert tetragonal.laue_group == "mmm"
    assert tetragonal.to("cpu").laue_group == "mmm"


def test_make_phase_rejects_an_unknown_laue_group() -> None:
    with pytest.raises(ValueError, match="unknown Laue group"):
        make_phase(
            structure_from_arrays(np.zeros((1, 3)), [79], [4.0, 4.0, 4.0]),
            eV=300e3,
            q_max=1.0,
            laue_group="4mm",
        )


def test_phase_with_no_reflection_is_triclinic() -> None:
    gold = _gold_phase()
    empty = dataclasses.replace(
        gold, hkl=gold.hkl[:0], g=gold.g[:0], U=gold.U[:0], laue_group=None
    )
    assert empty.laue_group == "-1"


def test_default_plan_uses_the_phase_laue_group() -> None:
    ti = _titanium_phase()
    kwargs = {"zone_step_deg": 4.0, "n_gamma": 90}
    default = build_orientation_plan(ti, WAVELENGTH, **kwargs)
    explicit = build_orientation_plan(ti, WAVELENGTH, point_group="6/mmm", **kwargs)
    assert default.point_group == "6/mmm"
    assert torch.equal(default.zones, explicit.zones)
    assert torch.equal(default.coeffs, explicit.coeffs)
    # an explicit symbol still wins
    cubic = build_orientation_plan(ti, WAVELENGTH, point_group="m-3m", **kwargs)
    assert cubic.point_group == "m-3m"
    assert len(cubic.zones) < len(default.zones)


def test_cubic_default_plan_is_the_former_m3m_default() -> None:
    gold = _gold_phase()
    kwargs = {"zone_step_deg": 4.0, "n_gamma": 90}
    default = build_orientation_plan(gold, WAVELENGTH, **kwargs)
    explicit = build_orientation_plan(gold, WAVELENGTH, point_group="m-3m", **kwargs)
    assert default.point_group == "m-3m"
    assert torch.equal(default.zones, explicit.zones)
    assert torch.equal(default.coeffs, explicit.coeffs)
    assert torch.equal(default.laue_ops, explicit.laue_ops)

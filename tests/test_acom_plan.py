import warnings

import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom.plan import (
    DenseShellWarning,
    OrientationPlan,
    _zone_coefficients,
    build_orientation_plan,
    cluster_shells,
    grid_shells,
)
from scatterem.reconstruction.crystallography.acom.template import TemplateModel
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.phases import make_phase

WAVELENGTH = 0.0197  # Angstrom, 300 kV


def _gold_phase():
    # fcc Au, a = 4.0782 A, four atoms on the conventional cell
    frac = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    )
    structure = structure_from_arrays(frac, [79] * 4, [4.0782] * 3, title="Au")
    return make_phase(structure, eV=300e3, q_max=1.5, name="Au")


def test_cluster_shells_groups_by_tolerance() -> None:
    radii = torch.tensor([0.42, 0.421, 0.49, 0.4905, 0.70])
    q_shells, idx = cluster_shells(radii, tol=0.01)
    assert len(q_shells) == 3
    assert idx.tolist() == [0, 0, 1, 1, 2]
    assert torch.all(q_shells[1:] > q_shells[:-1])


def test_build_orientation_plan_shapes_and_norm() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(
        phase, WAVELENGTH, point_group="m-3m", zone_step_deg=4.0, n_gamma=180
    )
    z, s, k = plan.coeffs.shape
    assert z == len(plan.zones)
    assert s == len(plan.q_shells)
    assert k == 180 // 2 + 1
    assert plan.coeffs.dtype == torch.complex64
    # per-zone normalization by the two-sided (kernel) norm
    from scatterem.reconstruction.crystallography.acom.harmonics import two_sided_norm

    assert torch.allclose(two_sided_norm(plan.coeffs), torch.ones(z), atol=1e-4)


def test_plan_001_zone_has_fourfold_azimuthal_content() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(
        phase, WAVELENGTH, point_group="m-3m", zone_step_deg=4.0, n_gamma=180
    )
    # zone 0 is [001] (first wedge corner); fcc [001] pattern is 4-fold:
    # power concentrated in harmonics k = 0 mod 4
    p = plan.coeffs[0].abs().square().sum(dim=0)  # (K,)
    k = torch.arange(len(p))
    on = p[(k % 4 == 0)].sum()
    off = p[(k % 4 != 0)].sum()
    assert on > 20 * off


def test_default_excitation_cutoff_is_delta() -> None:
    phase = _gold_phase()
    kwargs = dict(zone_step_deg=8.0, n_gamma=90, delta=0.08)

    default = build_orientation_plan(phase, WAVELENGTH, **kwargs)
    explicit = build_orientation_plan(
        phase, WAVELENGTH, **kwargs, excitation_cutoff_q=0.08
    )

    assert torch.equal(default.zones, explicit.zones)
    assert torch.equal(default.rotations, explicit.rotations)
    assert torch.equal(default.q_shells, explicit.q_shells)
    assert torch.equal(default.coeffs, explicit.coeffs)
    assert default.excitation_cutoff_q == explicit.excitation_cutoff_q == 0.08


def test_orientation_plan_requires_a_valid_excitation_cutoff() -> None:
    plan = build_orientation_plan(_gold_phase(), WAVELENGTH, zone_step_deg=8.0)
    fields = {f: getattr(plan, f) for f in plan.__dataclass_fields__}
    fields.pop("excitation_cutoff_q")
    with pytest.raises(TypeError, match="excitation_cutoff_q"):
        OrientationPlan(**fields)
    with pytest.raises(ValueError, match="excitation_cutoff_q"):
        OrientationPlan(**fields, excitation_cutoff_q=0.0)


def test_plan_model_carries_the_plan_parameters() -> None:
    plan = build_orientation_plan(
        _gold_phase(),
        WAVELENGTH,
        zone_step_deg=8.0,
        sigma_s=0.03,
        omega=0.5,
        excitation_cutoff_q=0.05,
        precession_deg=1.0,
        n_precession=6,
    )
    model = plan.model
    assert model is plan.model  # built once
    assert (model.sigma_s, model.omega, model.excitation_cutoff_q) == (
        0.03,
        0.5,
        0.05,
    )
    assert model.wavelength == plan.wavelength and model.phase is plan.phase
    assert model.beam_dirs is plan.beam_dirs
    assert plan.to("cpu").model.sigma_s == 0.03


def test_excitation_cutoff_is_independent_of_detector_kernel_width() -> None:
    g_beam = torch.tensor([[0.5, 0.0, 0.01], [0.5, 0.0, 0.04]])
    common = dict(
        u2=torch.ones(2),
        shell_index=torch.zeros(2, dtype=torch.long),
        q_shells=torch.tensor([0.5]),
        delta=0.08,
        radial_power=0.0,
        n_harmonics=3,
    )

    def model(cutoff: float) -> TemplateModel:
        return TemplateModel(
            phase=_gold_phase(),
            wavelength=0.02,
            sigma_s=0.05,
            excitation_cutoff_q=cutoff,
            omega=1.0,
        )

    narrow = _zone_coefficients(g_beam, model=model(0.02), **common)
    wide = _zone_coefficients(g_beam, model=model(0.05), **common)

    assert wide[0, 0].real > narrow[0, 0].real
    assert narrow.shape == wide.shape == (1, 3)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("delta", 0.0),
        ("delta", float("nan")),
        ("sigma_s", -0.1),
        ("shell_tol", float("inf")),
        ("excitation_cutoff_q", 0.0),
        ("excitation_cutoff_q", float("nan")),
    ],
)
def test_plan_rejects_invalid_positive_scales(name: str, value: float) -> None:
    kwargs = {name: value, "zone_step_deg": 8.0, "n_gamma": 90}
    with pytest.raises(ValueError, match=name):
        build_orientation_plan(_gold_phase(), WAVELENGTH, **kwargs)


def _copper_phase():
    frac = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    )
    structure = structure_from_arrays(frac, [29] * 4, [3.6149] * 3, title="Cu")
    return make_phase(structure, eV=300e3, q_max=1.5, name="Cu")


def dense_phase():
    """Orthorhombic cell with long, nearly equal a and c: dense ``|g|``."""
    frac = np.array(
        [[0.1, 0.25, 0.2], [0.4, 0.75, 0.3], [0.6, 0.25, 0.7], [0.9, 0.75, 0.8]]
    )
    structure = structure_from_arrays(
        frac, [51, 51, 34, 34], [11.79, 3.99, 11.65], title="dense"
    )
    return make_phase(structure, eV=300e3, q_max=1.0, name="dense")


_FAST = dict(zone_step_deg=30.0, n_gamma=30, point_group="mmm")


def _max_spread(plan_shells: torch.Tensor, phase, tol: float, mode: str) -> float:
    radii = phase.g.norm(dim=1)
    fn = cluster_shells if mode == "cluster" else grid_shells
    _, idx = fn(radii, tol)
    return max(
        (radii[idx == k].max() - radii[idx == k].min()).item()
        for k in range(int(idx.max()) + 1)
    )


def test_grid_shells_contract() -> None:
    radii = torch.tensor([0.503, 0.498, 0.10, 0.2049, 0.2051, 0.30])
    q_shells, idx = grid_shells(radii, spacing=0.1)
    # occupied grid points only, ascending: 0.1, 0.2, 0.3, 0.5
    assert torch.allclose(q_shells, torch.tensor([0.1, 0.2, 0.3, 0.5]), atol=1e-6)
    assert idx.tolist() == [3, 3, 0, 1, 1, 2]
    assert idx.dtype == torch.long
    assert torch.all(q_shells[1:] > q_shells[:-1])
    assert (radii - q_shells[idx]).abs().max() <= 0.05 + 1e-6


def test_grid_shells_rejects_bad_spacing() -> None:
    with pytest.raises(ValueError, match="spacing"):
        grid_shells(torch.tensor([0.1]), spacing=0.0)


def test_cluster_default_is_unchanged_for_fcc() -> None:
    phase = _gold_phase()
    kwargs = dict(zone_step_deg=8.0, n_gamma=90)
    default = build_orientation_plan(phase, WAVELENGTH, **kwargs)
    explicit = build_orientation_plan(phase, WAVELENGTH, shells="cluster", **kwargs)
    radii = phase.g.to(torch.float64).norm(dim=1).float()
    q_ref, _ = cluster_shells(radii, tol=0.01)
    assert torch.equal(default.q_shells, q_ref)
    assert torch.equal(default.q_shells, explicit.q_shells)
    assert torch.equal(default.coeffs, explicit.coeffs)


def test_unknown_shells_mode_raises() -> None:
    with pytest.raises(ValueError, match="shells"):
        build_orientation_plan(_gold_phase(), WAVELENGTH, shells="bogus")


def test_dense_phase_warns_for_cluster_and_grid_fixes_it() -> None:
    phase = dense_phase()
    assert _max_spread(None, phase, 0.01, "cluster") > 0.08
    with pytest.warns(DenseShellWarning, match=r"shells=.grid.") as rec:
        plan_c = build_orientation_plan(phase, WAVELENGTH, **_FAST)
    assert "shell_tol" in str(rec[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan_g = build_orientation_plan(phase, WAVELENGTH, shells="grid", **_FAST)
    assert len(plan_g.q_shells) > len(plan_c.q_shells)
    assert _max_spread(None, phase, 0.01, "grid") <= 0.01 + 1e-6


@pytest.mark.parametrize("make", [_gold_phase, _copper_phase])
def test_fcc_defaults_do_not_warn(make) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DenseShellWarning)
        build_orientation_plan(make(), WAVELENGTH, zone_step_deg=8.0, n_gamma=90)

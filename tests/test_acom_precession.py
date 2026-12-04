"""Precession-aware template intensities."""

import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.reconstruction.crystallography.acom.match import match_orientations
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.reconstruction.crystallography.acom.template import excitation_error
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.kinematic.kinematics import precession_beam_dirs


def test_excitation_error_batches_over_beam_dirs_and_matches_axial() -> None:
    g = torch.randn(30, 3) * 0.5
    axial = excitation_error(g, WAVELENGTH)
    dirs = precession_beam_dirs(1.0, 8)
    s = excitation_error(g, WAVELENGTH, dirs)
    assert s.shape == (8, 30)
    # the axial beam is the P=1 quadrature of zero precession
    z = torch.tensor([[0.0, 0.0, 1.0]])
    assert torch.allclose(excitation_error(g, WAVELENGTH, z)[0], axial)
    # precession moves the Ewald sphere: every direction differs from axial
    assert (s - axial[None]).abs().amax(dim=1).min() > 1e-4


def test_precession_excites_more_template_reflections() -> None:
    phase = _gold_phase()
    axial = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=8.0, n_gamma=90)
    prec = build_orientation_plan(
        phase, WAVELENGTH, zone_step_deg=8.0, n_gamma=90, precession_deg=1.5
    )
    assert prec.precession_deg == 1.5
    assert prec.beam_dirs is not None and prec.beam_dirs.shape == (12, 3)
    assert axial.beam_dirs is None
    # the envelope average changes every zone's weights measurably ...
    rel = (prec.coeffs - axial.coeffs).abs().sum() / axial.coeffs.abs().sum()
    assert rel > 1e-3, rel
    # ... and the excited set can only grow (kept if ANY beam direction excites)
    on_axial = axial.coeffs.abs().sum(dim=-1) > 1e-6  # (Z, S)
    on_prec = prec.coeffs.abs().sum(dim=-1) > 1e-6
    assert (on_prec | on_axial).sum() == on_prec.sum()
    assert on_prec.sum() >= on_axial.sum()


def test_round_trip_precession_patterns_with_precession_plan() -> None:
    phase = _gold_phase()
    dirs = precession_beam_dirs(1.0, 12)
    plan = build_orientation_plan(
        phase, WAVELENGTH, zone_step_deg=2.0, n_gamma=360, precession_deg=1.0
    )
    quats = random_quaternions(16, seed=8)
    table = _synthetic_table(phase, quats, beam_dirs=dirs)
    result = match_orientations(table, [plan])
    mis = misorientation_deg_sym(result.quats[:, 0], quats, plan.laue_ops)
    assert (mis < 4.0).float().sum() >= 14, mis

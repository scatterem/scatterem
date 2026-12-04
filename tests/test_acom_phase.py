"""NNLS phase decomposition."""

import numpy as np
import torch
from test_acom_match import (
    WAVELENGTH,
    _gold_phase,
    _synthetic_table,
    _with_direct_beam,
)

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom.phase import (
    _nnls_exhaustive,
    decompose_phases,
)
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.phases import make_phase


def _iron_phase():
    return make_phase(
        structure_from_arrays(
            np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), [26, 26], [2.856] * 3
        ),
        eV=300e3,
        q_max=1.5,
        name="Fe",
    )


def _titanium_phase():
    from scatterem.physics.atom_set import AtomSet

    a, c = 2.95, 4.68
    cell = np.array([[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, c]])
    atoms = np.array([[0.0, 0.0, 0.0, 22], [1 / 3, 2 / 3, 0.5, 22]])
    return make_phase(
        AtomSet(cell, atoms[:, :3], atoms[:, 3], remark="Ti"), eV=300e3, q_max=1.5
    )


def test_nnls_exhaustive_matches_unconstrained_when_feasible_and_clips() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.rand(5, 40, 3, generator=g)
    w_true = torch.tensor([[1.0, 0.5, 0.0]]).expand(5, 3)
    y = torch.einsum("npj,nj->np", a, w_true)
    w, res = _nnls_exhaustive(a, y)
    assert torch.allclose(w, w_true, atol=1e-4)
    assert (res < 1e-4 * y.square().sum(1)).all()
    # a negative-only target gives the all-zero solution, never negative weights
    w0, res0 = _nnls_exhaustive(a, -y)
    assert (w0 == 0).all() and torch.allclose(res0, y.square().sum(1))


def test_pure_gold_gets_gold_weight_only() -> None:
    # bcc Fe is the hard case: a_Au ~ sqrt(2) a_Fe puts its reflections on
    # Au's radii, so only intensity separates them; hcp Ti is the easy one
    au, fe, ti = _gold_phase(), _iron_phase(), _titanium_phase()
    plans = [
        build_orientation_plan(
            p, WAVELENGTH, point_group=g, zone_step_deg=3.0, n_gamma=180
        )
        for p, g in ((au, "m-3m"), (fe, "m-3m"), (ti, "6/mmm"))
    ]
    quats = random_quaternions(8, seed=13)
    dec = decompose_phases(_synthetic_table(au, quats), plans)
    assert dec.weights.shape == (8, 3)
    assert (dec.weights >= 0).all()
    frac = dec.fractions()
    assert (frac[:, 0] > 0.85).float().sum() >= 7, frac
    assert (dec.residual < 0.5).float().sum() >= 7, dec.residual
    assert dec.weight_map().shape == (1, 8, 3)
    assert (dec.phase_map() == 0).float().mean() >= 7 / 8


def test_two_phase_mixture_recovers_both_weights() -> None:
    au, ti = _gold_phase(), _titanium_phase()
    plans = [
        build_orientation_plan(
            p, WAVELENGTH, point_group=g, zone_step_deg=3.0, n_gamma=180
        )
        for p, g in ((au, "m-3m"), (ti, "6/mmm"))
    ]
    qa = random_quaternions(6, seed=41)
    qb = random_quaternions(6, seed=42)
    ta = _synthetic_table(au, qa)
    tb = _synthetic_table(ti, qb)
    scale_ti = 0.5
    merged = BraggPeakTable.from_peak_list(
        torch.cat([ta.scan_index_per_peak(), tb.scan_index_per_peak()]),
        torch.cat([ta.qdet, tb.qdet]),
        torch.cat([ta.intensity, scale_ti * tb.intensity]),
        scan_shape=(1, 6),
    )
    dec = decompose_phases(merged, plans)
    # the fixture's 20 A relrod peaks at |U|^2 t^2, the plan's template model
    # at |U|^2 (both decay with s on a similar width), so the weights are the
    # mixing scale factors times t^2: 1 for Au, 0.5 for Ti
    w = dec.weights / 20.0**2
    good = ((w[:, 0] - 1.0).abs() < 0.35) & ((w[:, 1] - scale_ti).abs() < 0.3)
    assert good.float().sum() >= 4, dec.weights
    assert (dec.residual < 0.6).float().sum() >= 4, dec.residual


def test_direct_beam_does_not_enter_the_residual() -> None:
    # The matcher drops the q = 0 peak; NNLS must too, or one beam per
    # pattern makes the relative residual 1 everywhere.
    au, ti = _gold_phase(), _titanium_phase()
    plans = [
        build_orientation_plan(
            p, WAVELENGTH, point_group=g, zone_step_deg=3.0, n_gamma=180
        )
        for p, g in ((au, "m-3m"), (ti, "6/mmm"))
    ]
    table = _synthetic_table(au, random_quaternions(4, seed=13))
    plain = decompose_phases(table, plans)
    beam = decompose_phases(_with_direct_beam(table), plans)
    assert (plain.residual < 0.5).all(), plain.residual
    torch.testing.assert_close(beam.residual, plain.residual)
    torch.testing.assert_close(beam.fractions(), plain.fractions())


def test_column_stage_is_chunked_under_the_budget(monkeypatch) -> None:
    import scatterem.reconstruction.crystallography.acom.phase as phase_mod

    au, ti = _gold_phase(), _titanium_phase()
    plans = [
        build_orientation_plan(
            p, WAVELENGTH, point_group=g, zone_step_deg=6.0, n_gamma=120
        )
        for p, g in ((au, "m-3m"), (ti, "6/mmm"))
    ]
    table = _synthetic_table(au, random_quaternions(9, seed=5))
    ref = decompose_phases(table, plans, refine_steps=3, rounds=1)
    seen = []
    original = phase_mod._template_columns

    def recording(qdet, *args, **kwargs):
        seen.append(qdet.shape[0])
        return original(qdet, *args, **kwargs)

    monkeypatch.setattr(phase_mod, "_template_columns", recording)
    qdet, _, _ = table.to_padded()
    reflections = max(p.phase.g.shape[0] for p in plans)
    per = 4 * qdet.shape[1] * (5 * reflections + 2 * len(plans))
    # big enough for the match and refinement to run whole, small enough to
    # split the columns
    budget = 4 * per
    got = phase_mod._fit_round(
        qdet,
        torch.ones_like(qdet[..., 0], dtype=torch.bool),
        torch.ones_like(qdet[..., 0]),
        [ref.quats[:, 0], ref.quats[:, 1]],
        plans,
        delta=0.02,
        max_working_bytes=budget,
    )
    assert max(seen) <= 4 and sum(seen) == 2 * 9
    seen.clear()
    whole = phase_mod._fit_round(
        qdet,
        torch.ones_like(qdet[..., 0], dtype=torch.bool),
        torch.ones_like(qdet[..., 0]),
        [ref.quats[:, 0], ref.quats[:, 1]],
        plans,
        delta=0.02,
        max_working_bytes=10**12,
    )
    assert seen == [9, 9]
    for a, b in zip(got, whole, strict=True):
        if a.device.type == "cpu":  # row blocks are bit-exact on CPU
            assert torch.equal(a, b)
        else:
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)

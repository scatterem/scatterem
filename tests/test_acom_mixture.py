"""Joint, phase-aware refinement of overlapping orientation components."""

import math

import pytest
import torch
from test_acom_match import (
    _FCC_FRAC,
    WAVELENGTH,
    _gold_phase,
    _synthetic_table,
    _with_direct_beam,
)
from test_acom_phase import _titanium_phase
from test_acom_refine import _perturb

import scatterem.reconstruction.crystallography.acom._mixture_core as mixture_core
from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom._result import OrientationResult
from scatterem.reconstruction.crystallography.acom.mixture import (
    _component_columns,
    _relative_residual,
    _soft_responsibilities,
    refine_orientation_mixtures,
)
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.reconstruction.crystallography.acom.refine import refine_orientations
from scatterem.reconstruction.crystallography.acom.template import excitation_error
from scatterem.rotation import quaternion, sixd
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.kinematics import kinematic_peaks
from scatterem.simulation.kinematic.phases import make_phase


def _seeds(quats, phase_id, valid=None) -> OrientationResult:
    """Seeds as the OrientationResult the mixture refiner takes."""
    corr = torch.ones(quats.shape[:2], device=quats.device)
    return OrientationResult(
        quats=quats,
        corr=corr,
        reliability=None,
        phase_id=phase_id,
        mirror=torch.zeros_like(corr, dtype=torch.bool),
        scan_shape=(1, quats.shape[0]),
        valid=valid,
    )


@pytest.fixture(scope="module")
def gold_plan():
    return build_orientation_plan(
        _gold_phase(), WAVELENGTH, zone_step_deg=12.0, n_gamma=60
    )


def test_soft_responsibilities_have_closed_form_and_mask_padding() -> None:
    columns = torch.tensor([[[2.0, 2.0], [2.0, 0.0], [3.0, 1.0], [9.0, 9.0]]])
    measured = torch.tensor([[4.0, 2.0, 0.0, 5.0]])
    valid = torch.tensor([[True, True, True, False]])

    responsibility, unassigned = _soft_responsibilities(
        columns,
        measured,
        torch.ones(1, 2),
        valid,
        noise_floor=0.0,
    )

    assert torch.equal(responsibility[0, 0], torch.tensor([0.5, 0.5]))
    assert torch.equal(responsibility[0, 1], torch.tensor([1.0, 0.0]))
    assert torch.equal(responsibility[0, 2], torch.zeros(2))
    assert unassigned[0, 2] == 1.0
    assert torch.equal(responsibility[0, 3], torch.zeros(2))
    assert unassigned[0, 3] == 0.0
    assert torch.allclose(
        responsibility.sum(dim=-1) + unassigned,
        valid.to(torch.float32),
    )


def test_relative_residual_is_independent_of_column_order() -> None:
    columns = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]])
    weights = torch.tensor([[3.0, 2.0]])
    measured = torch.tensor([[3.0, 4.0, 5.0]])
    valid = torch.ones(1, 3, dtype=torch.bool)

    direct = _relative_residual(columns, measured, weights, valid)
    permuted = _relative_residual(
        columns[..., [1, 0]], measured, weights[:, [1, 0]], valid
    )

    assert direct.item() == pytest.approx(0.0, abs=1e-7)
    assert torch.equal(direct, permuted)


def test_near_unassigned_peak_has_negligible_orientation_gradient() -> None:
    measured = torch.tensor([[1.0, 1000.0]])
    valid = torch.ones(1, 2, dtype=torch.bool)
    weights = torch.ones(1, 1)
    columns = torch.tensor([[[0.8], [1e-8]]], requires_grad=True)
    responsibility, _ = _soft_responsibilities(
        columns.detach(), measured, weights, valid, noise_floor=1e-3
    )

    loss, active = mixture_core._orientation_loss(
        columns, measured, weights, responsibility, valid
    )
    loss[active].sum().backward()
    with_outlier = columns.grad.detach().clone()

    baseline = torch.tensor([[[0.8]]], requires_grad=True)
    baseline_valid = torch.ones(1, 1, dtype=torch.bool)
    baseline_responsibility, _ = _soft_responsibilities(
        baseline.detach(), measured[:, :1], weights, baseline_valid, noise_floor=1e-3
    )
    baseline_loss, baseline_active = mixture_core._orientation_loss(
        baseline,
        measured[:, :1],
        weights,
        baseline_responsibility,
        baseline_valid,
    )
    baseline_loss[baseline_active].sum().backward()

    assert responsibility[0, 1, 0] < 1e-10
    assert abs(with_outlier[0, 1, 0]) < 1e-6
    torch.testing.assert_close(
        with_outlier[0, 0, 0], baseline.grad[0, 0, 0], rtol=2e-5, atol=1e-6
    )


def test_component_column_matches_direct_forward_and_has_gradients(gold_plan) -> None:
    phase = gold_plan.phase
    quat = random_quaternions(1, seed=21, dtype=torch.float64)
    rotation = quaternion.to_matrix(quat)
    q_template, intensity, _ = gold_plan.model.predict(rotation)
    # the column is built from the plan's own template model, not the 3D
    # simulator's relrod: excited reflections carry |U|^2 times the envelope
    s = excitation_error(gold_plan.model.beam_frame(rotation), WAVELENGTH)
    envelope = torch.exp(-s.square() / (2.0 * gold_plan.sigma_s**2))
    u2 = phase.U.abs().square().to(torch.float64)
    excited = s.abs() < gold_plan.excitation_cutoff_q
    torch.testing.assert_close(intensity, u2 * envelope * excited)
    qdet = q_template[:, :5].detach()
    valid = torch.ones(1, 5, dtype=torch.bool)
    phase_id = torch.zeros(1, 1, dtype=torch.int64)
    delta = 0.03

    actual = _component_columns(
        qdet,
        valid,
        rotation[:, None],
        phase_id,
        [gold_plan],
        delta=delta,
    )
    d2 = (qdet[:, :, None] - q_template[:, None]).square().sum(dim=-1)
    expected = (torch.exp(-d2 / (2.0 * delta**2)) * intensity[:, None]).sum(-1)
    assert torch.allclose(actual[..., 0], expected, rtol=1e-10, atol=1e-10)

    d6 = sixd.from_matrix(rotation).unsqueeze(1).requires_grad_(True)

    def forward(value):
        return _component_columns(
            qdet,
            valid,
            sixd.to_matrix(value),
            phase_id,
            [gold_plan],
            delta=delta,
        )

    assert torch.autograd.gradcheck(forward, (d6,), eps=1e-6, atol=2e-4)


def _one_pattern_table(*, intensity: torch.Tensor | None = None) -> BraggPeakTable:
    if intensity is None:
        intensity = torch.tensor([1.0, 2.0])
    return BraggPeakTable(
        offsets=torch.tensor([0, 2]),
        qdet=torch.tensor([[0.3, 0.1], [-0.2, 0.4]]),
        intensity=intensity,
        scan_shape=(1, 1),
    )


def _mixture_table(first, second, *, second_scale: float) -> BraggPeakTable:
    return BraggPeakTable.from_peak_list(
        torch.cat([first.scan_index_per_peak(), second.scan_index_per_peak()]),
        torch.cat([first.qdet, second.qdet]),
        torch.cat([first.intensity, second_scale * second.intensity]),
        first.scan_shape,
    )


def _fit_validation_split(
    table: BraggPeakTable,
) -> tuple[BraggPeakTable, BraggPeakTable]:
    fit_rows, fit_q, fit_i = [], [], []
    score_rows, score_q, score_i = [], [], []
    generator = torch.Generator().manual_seed(9)
    for pattern in range(len(table)):
        start, stop = int(table.offsets[pattern]), int(table.offsets[pattern + 1])
        index = torch.arange(stop - start)
        fit = index.remainder(2) == 0
        n_spurious = 2
        fit_rows.append(torch.full((int(fit.sum()) + n_spurious,), pattern))
        fit_q.append(
            torch.cat(
                [
                    table.qdet[start:stop][fit],
                    1.2 * (torch.rand(n_spurious, 2, generator=generator) - 0.5),
                ]
            )
        )
        spurious_i = table.intensity[start:stop].median() * 0.01
        fit_i.append(
            torch.cat(
                [
                    table.intensity[start:stop][fit],
                    torch.full((n_spurious,), float(spurious_i)),
                ]
            )
        )
        score_rows.append(torch.full((int((~fit).sum()),), pattern))
        score_q.append(table.qdet[start:stop][~fit])
        score_i.append(table.intensity[start:stop][~fit])
    fit_table = BraggPeakTable.from_peak_list(
        torch.cat(fit_rows), torch.cat(fit_q), torch.cat(fit_i), table.scan_shape
    )
    score_table = BraggPeakTable.from_peak_list(
        torch.cat(score_rows), torch.cat(score_q), torch.cat(score_i), table.scan_shape
    )
    return fit_table, score_table


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda q, p, kw: (q[:, :0], p[:, :0], kw), "K"),
        (
            lambda q, p, kw: (
                q.expand(-1, 9, -1).clone(),
                p.expand(-1, 9).clone(),
                kw,
            ),
            "K",
        ),
        (lambda q, p, kw: (q.repeat(2, 1, 1), p, kw), "seeds.quats"),
        (lambda q, p, kw: (q, p[:, :0], kw), "phase_id"),
        (lambda q, p, kw: (q.fill_(math.nan), p, kw), "seeds.quats"),
        (lambda q, p, kw: (q, p.fill_(3), kw), "phase_id"),
        (lambda q, p, kw: (q, p, {**kw, "delta": 0.0}), "delta"),
        (lambda q, p, kw: (q, p, {**kw, "rounds": -1}), "rounds"),
        (
            lambda q, p, kw: (q, p, {**kw, "steps_per_round": 0}),
            "steps_per_round",
        ),
        (lambda q, p, kw: (q, p, {**kw, "noise_floor": -1.0}), "noise_floor"),
        (
            lambda q, p, kw: (q, p, {**kw, "min_relative_improvement": -1.0}),
            "min_relative_improvement",
        ),
    ],
)
def test_refine_orientation_mixtures_rejects_invalid_inputs(
    gold_plan, mutate, message
) -> None:
    table = _one_pattern_table()
    quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    phase_id = torch.zeros(1, 1, dtype=torch.int64)
    changed_q, changed_phase, kwargs = mutate(quats.clone(), phase_id.clone(), {})

    with pytest.raises(ValueError, match=message):
        refine_orientation_mixtures(
            table, _seeds(changed_q, changed_phase), [gold_plan], **kwargs
        )


def test_refine_orientation_mixtures_rejects_negative_intensity(gold_plan) -> None:
    with pytest.raises(ValueError, match="intensity"):
        refine_orientation_mixtures(
            _one_pattern_table(intensity=torch.tensor([1.0, -1.0])),
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            [gold_plan],
        )


def test_refine_orientation_mixtures_rejects_nonfinite_coordinates(gold_plan) -> None:
    table = _one_pattern_table()
    table.qdet[0, 0] = torch.nan
    with pytest.raises(ValueError, match="qdet.*finite"):
        refine_orientation_mixtures(
            table,
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            [gold_plan],
        )


def test_refine_orientation_mixtures_rejects_zero_seed_and_mixed_devices(
    gold_plan,
) -> None:
    table = _one_pattern_table()
    with pytest.raises(ValueError, match="nonzero"):
        refine_orientation_mixtures(
            table,
            _seeds(torch.zeros(1, 1, 4), torch.zeros(1, 1, dtype=torch.int64)),
            [gold_plan],
        )
    with pytest.raises(ValueError, match="same device"):
        refine_orientation_mixtures(
            table,
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.int64, device="meta"),
            ),
            [gold_plan],
        )


def test_refine_orientation_mixtures_rejects_seed_dtype_mismatch(gold_plan) -> None:
    with pytest.raises(ValueError, match="same dtype"):
        refine_orientation_mixtures(
            _one_pattern_table(),
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            [gold_plan],
        )


def test_refine_orientation_mixtures_rejects_validation_scan_mismatch(
    gold_plan,
) -> None:
    validation = BraggPeakTable.from_peak_list(
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, 2),
        torch.zeros(0),
        (1, 2),
    )
    with pytest.raises(ValueError, match="validation_table scan_shape"):
        refine_orientation_mixtures(
            _one_pattern_table(),
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            [gold_plan],
            validation_table=validation,
        )


def test_refine_orientation_mixtures_rejects_validation_device_mismatch(
    gold_plan,
) -> None:
    validation = _one_pattern_table()
    validation.qdet = validation.qdet.to("meta")
    with pytest.raises(ValueError, match="validation_table.*same device"):
        refine_orientation_mixtures(
            _one_pattern_table(),
            _seeds(
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.int64),
            ),
            [gold_plan],
            validation_table=validation,
        )


def test_rounds_zero_preserves_seeds_and_returns_consistent_state(gold_plan) -> None:
    truth = random_quaternions(2, seed=7)
    table = _synthetic_table(gold_plan.phase, truth)
    seeds = torch.stack([truth, random_quaternions(2, seed=8)], dim=1)
    phase_id = torch.zeros(2, 2, dtype=torch.int64)

    result = refine_orientation_mixtures(
        table, _seeds(seeds, phase_id), [gold_plan], rounds=0
    )

    assert torch.equal(result.quats, seeds)
    assert torch.equal(result.phase_id, phase_id)
    assert torch.isfinite(result.weights).all()
    assert (result.weights >= 0).all()
    assert torch.equal(result.initial_relative_residual, result.relative_residual)
    assert torch.equal(result.score_relative_residual, result.relative_residual)
    assert not result.accepted.any()
    counts = table.offsets.diff().long()
    valid_rows = torch.repeat_interleave(torch.arange(2), counts)
    ownership_sum = result.responsibilities.sum(-1) + result.unassigned
    assert torch.allclose(ownership_sum, torch.ones_like(ownership_sum))
    assert result.responsibilities.shape == (table.n_peaks, 2)
    assert valid_rows.numel() == table.n_peaks


def test_nonfinite_optimizer_state_falls_back_before_next_nnls(
    gold_plan, monkeypatch
) -> None:
    truth = random_quaternions(1, seed=19)
    table = _synthetic_table(gold_plan.phase, truth)
    original_step = torch.optim.Adam.step
    original_nnls = mixture_core._nnls_exhaustive
    calls = 0

    def corrupting_step(optimizer, closure=None):
        nonlocal calls
        result = original_step(optimizer, closure)
        calls += 1
        if calls == 1:
            optimizer.param_groups[0]["params"][0].data.fill_(math.nan)
        return result

    monkeypatch.setattr(mixture_core.torch.optim.Adam, "step", corrupting_step)

    def finite_nnls(columns, measured):
        assert torch.isfinite(columns).all(), "nonfinite proposal reached NNLS"
        return original_nnls(columns, measured)

    monkeypatch.setattr(mixture_core, "_nnls_exhaustive", finite_nnls)
    result = refine_orientation_mixtures(
        table,
        _seeds(truth[:, None], torch.zeros(1, 1, dtype=torch.int64)),
        [gold_plan],
        rounds=2,
        steps_per_round=1,
    )

    assert not result.accepted.item()
    assert torch.equal(result.quats, truth[:, None])
    assert torch.isfinite(result.weights).all()
    assert torch.isfinite(result.relative_residual).all()


def test_single_component_refinement_remains_compatible_with_existing_path() -> None:
    # tests refiner compatibility, independent of the absorption model
    gold = structure_from_arrays(_FCC_FRAC, [79] * 4, [4.0782] * 3, title="Au")
    phase = make_phase(gold, eV=300e3, q_max=1.5, name="Au", method="lobato")
    gold_plan = build_orientation_plan(
        phase, WAVELENGTH, zone_step_deg=12.0, n_gamma=60
    )
    truth = random_quaternions(4, seed=104)
    seeds = _perturb(truth, deg=1.5, seed=200)
    table = _synthetic_table(gold_plan.phase, truth)
    result = refine_orientation_mixtures(
        table,
        _seeds(seeds[:, None], torch.zeros(4, 1, dtype=torch.int64)),
        [gold_plan],
    )
    # at the mixture's own default kernel width, so the two paths compare
    existing, _ = refine_orientations(table, seeds, gold_plan, delta=0.03)
    ops = laue_group("m-3m")
    before = misorientation_deg_sym(seeds, truth, ops)
    after = misorientation_deg_sym(result.quats[:, 0], truth, ops)
    existing_error = misorientation_deg_sym(existing, truth, ops)

    assert result.accepted.all()
    assert after.median() < before.median()
    assert after.median() <= existing_error.median() + 0.05


def test_mixture_refinement_recovers_weak_same_phase_component_on_held_out_peaks(
    gold_plan,
) -> None:
    majority = random_quaternions(6, seed=33)
    minority = random_quaternions(6, seed=53)
    majority_table = _synthetic_table(gold_plan.phase, majority, noise_q=0.002, seed=3)
    minority_table = _synthetic_table(gold_plan.phase, minority, noise_q=0.002, seed=4)
    mixture = _mixture_table(majority_table, minority_table, second_scale=0.25)
    fit_table, score_table = _fit_validation_split(mixture)
    majority_seed = _perturb(majority, deg=1.0, seed=73)
    minority_seed = _perturb(minority, deg=1.0, seed=83)
    seeds = torch.stack([majority_seed, minority_seed], dim=1)
    phase_id = torch.zeros(6, 2, dtype=torch.int64)

    fit_q, fit_i, fit_valid = fit_table.to_padded()
    initial_rotations = quaternion.to_matrix(seeds)
    _, initial_weights, _ = mixture_core._fit_state(
        fit_q,
        fit_i,
        fit_valid,
        initial_rotations,
        phase_id,
        [gold_plan],
        delta=0.04,
    )
    initial_score = mixture_core._score_state(
        score_table,
        initial_rotations,
        phase_id,
        [gold_plan],
        initial_weights,
        delta=0.04,
    )
    result = refine_orientation_mixtures(
        fit_table,
        _seeds(seeds, phase_id),
        [gold_plan],
        validation_table=score_table,
        delta=0.04,
    )
    ops = laue_group("m-3m")
    minority_before = misorientation_deg_sym(minority_seed, minority, ops)
    minority_after = misorientation_deg_sym(result.quats[:, 1], minority, ops)
    component_separation = misorientation_deg_sym(
        result.quats[:, 0], result.quats[:, 1], ops
    )

    assert result.accepted.sum() >= 5
    assert (result.score_relative_residual < initial_score)[result.accepted].all()
    assert (minority_after < minority_before).sum() >= 5
    assert minority_after.median() < minority_before.median()
    assert (component_separation[result.accepted] > 20.0).all()
    assert result.phase_id.equal(phase_id)
    assert (result.weights[:, 0] > result.weights[:, 1]).sum() >= 5


def test_direct_beam_is_kept_out_of_residuals_scores_and_acceptance(
    gold_plan,
) -> None:
    # One bright q = 0 peak per pattern must not dilute the residuals the
    # acceptance test compares; it is reported as fully unassigned.
    majority = random_quaternions(3, seed=33)
    minority = random_quaternions(3, seed=53)
    mixture = _mixture_table(
        _synthetic_table(gold_plan.phase, majority, noise_q=0.002, seed=3),
        _synthetic_table(gold_plan.phase, minority, noise_q=0.002, seed=4),
        second_scale=0.25,
    )
    fit_table, score_table = _fit_validation_split(mixture)
    seeds = torch.stack(
        [_perturb(majority, deg=1.0, seed=73), _perturb(minority, deg=1.0, seed=83)],
        dim=1,
    )
    phase_id = torch.zeros(3, 2, dtype=torch.int64)
    options = {"delta": 0.04, "rounds": 2, "min_relative_improvement": 0.05}
    plain = refine_orientation_mixtures(
        fit_table,
        _seeds(seeds, phase_id),
        [gold_plan],
        validation_table=score_table,
        **options,
    )
    beam_fit = _with_direct_beam(fit_table)
    beam = refine_orientation_mixtures(
        beam_fit,
        _seeds(seeds, phase_id),
        [gold_plan],
        validation_table=_with_direct_beam(score_table),
        **options,
    )

    assert plain.accepted.any()
    assert torch.equal(beam.accepted, plain.accepted)
    for name in (
        "initial_relative_residual",
        "relative_residual",
        "score_relative_residual",
        "weights",
        "quats",
    ):
        torch.testing.assert_close(getattr(beam, name), getattr(plain, name))
    at_beam = torch.linalg.vector_norm(beam_fit.qdet, dim=-1) == 0
    assert int(at_beam.sum()) == len(beam_fit)
    assert torch.equal(beam.responsibilities[at_beam], torch.zeros(3, 2))
    assert torch.equal(beam.unassigned[at_beam], torch.ones(3))
    torch.testing.assert_close(beam.responsibilities[~at_beam], plain.responsibilities)
    torch.testing.assert_close(beam.unassigned[~at_beam], plain.unassigned)
    ownership = beam.responsibilities.sum(-1) + beam.unassigned
    torch.testing.assert_close(ownership, torch.ones_like(ownership))


def test_three_component_noop_is_permutation_invariant(gold_plan) -> None:
    truth = random_quaternions(3, seed=121)
    tables = [
        _synthetic_table(gold_plan.phase, truth[index : index + 1])
        for index in range(3)
    ]
    table = BraggPeakTable.from_peak_list(
        torch.zeros(sum(item.n_peaks for item in tables), dtype=torch.int64),
        torch.cat([item.qdet for item in tables]),
        torch.cat(
            [tables[0].intensity, 0.5 * tables[1].intensity, 0.2 * tables[2].intensity]
        ),
        (1, 1),
    )
    seeds = truth.reshape(1, 3, 4)
    phase_id = torch.zeros(1, 3, dtype=torch.int64)
    direct = refine_orientation_mixtures(
        table, _seeds(seeds, phase_id), [gold_plan], rounds=0
    )
    permutation = torch.tensor([2, 0, 1])
    permuted = refine_orientation_mixtures(
        table,
        _seeds(seeds[:, permutation], phase_id[:, permutation]),
        [gold_plan],
        rounds=0,
    )
    inverse = torch.argsort(permutation)

    torch.testing.assert_close(permuted.relative_residual, direct.relative_residual)
    torch.testing.assert_close(permuted.weights[:, inverse], direct.weights)
    torch.testing.assert_close(
        permuted.responsibilities[:, inverse], direct.responsibilities
    )


def test_component_columns_route_mixed_phases_and_precession() -> None:
    gold = build_orientation_plan(
        _gold_phase(),
        WAVELENGTH,
        zone_step_deg=12.0,
        n_gamma=60,
        precession_deg=1.0,
        n_precession=4,
    )
    titanium = build_orientation_plan(
        _titanium_phase(),
        WAVELENGTH,
        point_group="6/mmm",
        zone_step_deg=12.0,
        n_gamma=60,
    )
    quats = random_quaternions(2, seed=55)
    rotations = quaternion.to_matrix(quats)[:, None]
    phase_id = torch.tensor([[0], [1]], dtype=torch.int64)
    direct_q = []
    for row, plan in enumerate((gold, titanium)):
        q, _ = kinematic_peaks(
            rotations[row],
            plan.phase,
            thickness=torch.tensor([20.0]),
            weight=torch.ones(1),
            wavelength=plan.wavelength,
            beam_dirs=plan.beam_dirs,
            soft=True,
        )
        direct_q.append(q[0, :6])
    qdet = torch.stack(direct_q)
    valid = torch.ones(2, 6, dtype=torch.bool)
    columns = _component_columns(
        qdet,
        valid,
        rotations,
        phase_id,
        [gold, titanium, gold],
        delta=0.03,
    )

    assert columns.shape == (2, 6, 1)
    assert torch.isfinite(columns).all()
    assert (columns.sum(dim=1) > 0).all()
    assert not torch.allclose(columns[0], columns[1])


@pytest.mark.gpu
def test_mixture_forward_and_short_refinement_cpu_cuda_parity(gold_plan) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    truth = random_quaternions(1, seed=901)
    seeds = _perturb(truth, deg=1.0, seed=902)[:, None]
    table = _synthetic_table(gold_plan.phase, truth)
    phase_id = torch.zeros(1, 1, dtype=torch.int64)
    cpu = refine_orientation_mixtures(
        table,
        _seeds(seeds, phase_id),
        [gold_plan],
        rounds=1,
        steps_per_round=3,
    )
    cuda = refine_orientation_mixtures(
        table.to("cuda"),
        _seeds(seeds.to("cuda"), phase_id.to("cuda")),
        [gold_plan.to("cuda")],
        rounds=1,
        steps_per_round=3,
    )

    assert torch.equal(cuda.accepted.cpu(), cpu.accepted)
    torch.testing.assert_close(cuda.weights.cpu(), cpu.weights, rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(
        cuda.relative_residual.cpu(), cpu.relative_residual, rtol=2e-3, atol=2e-4
    )
    torch.testing.assert_close(cuda.quats.cpu(), cpu.quats, rtol=2e-3, atol=2e-4)


def test_padding_seed_slots_are_zero_columns_and_stay_padding(gold_plan) -> None:
    """An invalid seed slot is an all-zero NNLS column: weight 0, no ownership,
    no gradient, and its output slot is padding again. The valid slot's fit is
    the single-component fit up to the NNLS ridge, which the zero column's
    diagonal shifts by a relative 32 eps."""
    truth = random_quaternions(3, seed=31)
    seeds = _perturb(truth, deg=1.0, seed=32)
    table = _synthetic_table(gold_plan.phase, truth)
    garbage = random_quaternions(3, seed=33)
    padded = _seeds(
        torch.stack([seeds, garbage], dim=1),
        torch.tensor([[0, 5]] * 3),  # out of range, but the slot is invalid
        valid=torch.tensor([[True, False]] * 3),
    )

    single = refine_orientation_mixtures(
        table, _seeds(seeds[:, None], torch.zeros(3, 1, dtype=torch.int64)), [gold_plan]
    )
    result = refine_orientation_mixtures(table, padded, [gold_plan])

    # the zero column gets weight exactly 0 and owns nothing
    columns = _component_columns(
        *table.to_padded()[::2],
        quaternion.to_matrix(result.quats),
        result.phase_id,
        [gold_plan],
        delta=0.03,
    )
    assert torch.equal(columns[..., 1], torch.zeros_like(columns[..., 1]))
    assert torch.equal(result.weights[:, 1], torch.zeros(3))
    assert torch.equal(result.responsibilities[:, 1], torch.zeros(table.n_peaks))
    # the padding slot comes back as padding
    assert result.phase_id[:, 1].tolist() == [-1, -1, -1]
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert torch.equal(result.quats[:, 1], identity.expand(3, 4))
    assert result.valid.tolist() == [[True, False]] * 3
    # and the valid slot is the single-component fit
    assert torch.equal(result.accepted, single.accepted)
    torch.testing.assert_close(result.quats[:, :1], single.quats, atol=1e-5, rtol=0)
    torch.testing.assert_close(result.weights[:, :1], single.weights, rtol=1e-4, atol=0)


def test_pattern_chunks_concatenate_in_table_order(gold_plan) -> None:
    truth = random_quaternions(5, seed=310)
    table = _synthetic_table(gold_plan.phase, truth)
    seeds = _seeds(
        _perturb(truth, deg=1.0, seed=311)[:, None],
        torch.zeros(5, 1, dtype=torch.int64),
    )
    kwargs = {"rounds": 1, "steps_per_round": 2}
    whole = refine_orientation_mixtures(table, seeds, [gold_plan], **kwargs)
    same = refine_orientation_mixtures(
        table, seeds, [gold_plan], pattern_chunk_size=5, **kwargs
    )
    for name in ("quats", "weights", "responsibilities", "relative_residual"):
        assert torch.equal(getattr(same, name), getattr(whole, name))
    split = refine_orientation_mixtures(
        table, seeds, [gold_plan], pattern_chunk_size=2, **kwargs
    )
    assert split.quats.shape == whole.quats.shape
    assert split.responsibilities.shape == (table.n_peaks, 1)
    assert torch.equal(split.valid, whole.valid)
    assert torch.equal(split.phase_id, whole.phase_id)
    # each block is the same fit run on its own patterns
    first = refine_orientation_mixtures(
        table.slice_scans(0, 2),
        _seeds(seeds.quats[:2], seeds.phase_id[:2]),
        [gold_plan],
        **kwargs,
    )
    assert torch.equal(split.quats[:2], first.quats)
    assert torch.equal(
        split.responsibilities[: int(table.offsets[2])], first.responsibilities
    )
    with pytest.raises(ValueError, match="pattern_chunk_size"):
        refine_orientation_mixtures(table, seeds, [gold_plan], pattern_chunk_size=0)

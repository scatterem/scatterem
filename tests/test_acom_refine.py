import functools
import math

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom import refine as refine_mod
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.reconstruction.crystallography.acom.refine import refine_orientations
from scatterem.reconstruction.crystallography.acom.template import excitation_error
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.kinematic.kinematics import (
    kinematic_peaks,
    precession_beam_dirs,
)


@functools.cache
def _plan(**kwargs):
    """A cheap gold plan: refinement uses only its model and delta."""
    return build_orientation_plan(
        _gold_phase(), WAVELENGTH, zone_step_deg=15.0, n_gamma=36, **kwargs
    )


def _perturb(quats: torch.Tensor, deg: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    axis = torch.randn(len(quats), 3, generator=g)
    axis = axis / axis.norm(dim=1, keepdim=True)
    half = math.radians(deg) / 2.0
    dq = torch.cat(
        [torch.full((len(quats), 1), math.cos(half)), math.sin(half) * axis], dim=1
    )
    return quaternion.multiply(dq, quats)


def test_refinement_recovers_subdegree_accuracy() -> None:
    phase = _gold_phase()
    true_q = random_quaternions(8, seed=42)
    table = _synthetic_table(phase, true_q)
    start_q = _perturb(true_q, deg=1.5, seed=7)  # like a 2-deg-grid coarse match
    refined_q, corr = refine_orientations(table, start_q, _plan())
    ops = laue_group("m-3m")
    before = misorientation_deg_sym(start_q, true_q, ops)
    after = misorientation_deg_sym(refined_q, true_q, ops)
    assert after.median() < 0.3
    assert (after < before).float().mean() >= 0.75
    assert corr.shape == (8,)


def test_direct_beam_is_excluded_from_refinement() -> None:
    # a saturated central beam inside half the smallest reflection radius must
    # not change the kernel correlation the refiner optimises
    phase = _gold_phase()
    quats = random_quaternions(2, seed=11)
    table = _synthetic_table(phase, quats)
    counts = (table.offsets[1:] - table.offsets[:-1]).long()
    rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
    dirty = BraggPeakTable.from_peak_list(
        torch.cat([rows, torch.tensor([0])]),
        torch.cat([table.qdet, torch.tensor([[0.0, 0.05]])]),
        torch.cat([table.intensity, torch.tensor([1e8])]),
        scan_shape=(1, 2),
    )
    _, corr_clean = refine_orientations(table, quats, _plan(), steps=0, delta=0.1)
    _, corr_dirty = refine_orientations(dirty, quats, _plan(), steps=0, delta=0.1)
    assert torch.allclose(corr_dirty, corr_clean, atol=1e-4)


def _fixture(n: int = 7):
    phase = _gold_phase()
    true_q = random_quaternions(n, seed=3)
    table = _synthetic_table(phase, true_q)
    return table, _perturb(true_q, deg=1.0, seed=5)


def test_beam_frame_rows_do_not_depend_on_the_batch() -> None:
    # The chunking contract below rests on this: a float32 GEMM here gave one
    # rotation a different last ulp in a batch of 1 than in a batch of 7 on an
    # AMD EPYC with MKL, so beam_frame is elementwise. The GEMM was
    # batch-invariant on an Intel CPU, so a pass there proves nothing.
    model = _plan().model
    r = quaternion.to_matrix(random_quaternions(7, seed=1))
    full = model.beam_frame(r)
    for b in range(len(r)):
        assert torch.equal(model.beam_frame(r[b : b + 1])[0], full[b])


def _assert_chunk_invariant(got, want) -> None:
    # Adam is elementwise: bit for bit on CPU, last-ulp reductions on CUDA.
    if got.device.type == "cpu":
        assert torch.equal(got, want)
    else:
        torch.testing.assert_close(got, want, atol=1e-6, rtol=0)


@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 100])
@pytest.mark.parametrize(
    ("plan_kw", "kw"),
    [
        ({}, {}),
        ({}, {"normalizer": "seed"}),
        ({"precession_deg": 1.0, "n_precession": 4}, {}),
    ],
)
def test_chunked_equals_unchunked(chunk: int, plan_kw: dict, kw: dict) -> None:
    table, start = _fixture()
    plan = _plan(**plan_kw)
    q0, c0 = refine_orientations(table, start, plan, steps=10, **kw)
    q1, c1 = refine_orientations(
        table, start, plan, steps=10, pattern_chunk_size=chunk, **kw
    )
    _assert_chunk_invariant(q1, q0)
    _assert_chunk_invariant(c1, c0)


@pytest.mark.parametrize("bad", [0, -2, 1.5, True])
def test_invalid_chunk_size_raises(bad) -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="pattern_chunk_size"):
        refine_orientations(table, start, _plan(), steps=1, pattern_chunk_size=bad)


def test_defaults_equal_explicit_plan_width_and_current_normalizer() -> None:
    table, start = _fixture()
    plan = _plan()
    ref = refine_orientations(table, start, plan, steps=8)
    exp = refine_orientations(
        table,
        start,
        plan,
        steps=8,
        delta=plan.delta,
        normalizer="current",
        objective="gated",
        gate_width=2e-3,
        pattern_chunk_size=None,
    )
    assert torch.equal(ref[0], exp[0]) and torch.equal(ref[1], exp[1])


def test_default_path_matches_reference_formula() -> None:
    # steps=0 returns the kernel correlation at the seed: recompute it
    # independently from the documented formula with the plan's parameters
    table, start = _fixture(3)
    plan = _plan()
    _, corr = refine_orientations(table, start, plan, steps=0)
    qdet, inten, valid = table.to_padded()
    phase = plan.phase
    g = phase.g.float()
    u2 = phase.U.abs().square().float()
    w_m = inten.clamp_min(0).pow(plan.omega) * valid.float()
    w_m = w_m * (qdet.norm(dim=-1) >= 0.5 * g.norm(dim=1).min()).float()
    gb = torch.einsum("bij,mj->bmi", quaternion.to_matrix(start), g)
    s = excitation_error(gb, WAVELENGTH)
    w = (u2[None] * torch.exp(-(s**2) / (2 * plan.sigma_s**2))).pow(plan.omega)
    w = w * torch.sigmoid((plan.excitation_cutoff_q - s.abs()) / 2e-3)  # the gate
    qt = torch.stack([gb[..., 1], gb[..., 0]], -1)
    d2 = ((qdet[:, :, None] - qt[:, None]) ** 2).sum(-1)
    k = torch.exp(-d2 / (2 * plan.delta**2))
    want = (w_m[:, :, None] * w[:, None] * k).sum((1, 2)) / w.square().sum(1).sqrt()
    assert torch.allclose(corr, want, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("kw", [{"objective": "positions"}, {"gate_width": 0.0}])
def test_invalid_objective_or_gate_width_raises(kw) -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="objective|gate_width"):
        refine_orientations(table, start, _plan(), steps=1, **kw)


def test_invalid_normalizer_raises() -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="normalizer"):
        refine_orientations(table, start, _plan(), normalizer="frozen")


def test_seed_normalizer_denominator_is_constant(monkeypatch) -> None:
    table, start = _fixture(4)
    seen: list[torch.Tensor] = []
    orig = refine_mod._kernel_correlation

    def spy(*a, **kw):
        corr, denom = orig(*a, **kw)
        seen.append(denom.detach().clone())
        assert kw.get("denom") is None or not kw["denom"].requires_grad
        return corr, denom

    monkeypatch.setattr(refine_mod, "_kernel_correlation", spy)
    refine_orientations(table, start, _plan(), steps=5, normalizer="seed")
    assert len(seen) == 1 + 5 + 1
    assert all(torch.equal(seen[0], d) for d in seen[1:])
    # the default normalizer is re-evaluated and therefore moves
    seen.clear()
    refine_orientations(table, start, _plan(), steps=5, normalizer="current")
    assert not torch.equal(seen[0], seen[-1])


def test_seed_normalizer_corr_uses_fixed_denominator_and_moves() -> None:
    table, start = _fixture(4)
    q_seed, c_seed = refine_orientations(
        table, start, _plan(), steps=20, normalizer="seed"
    )
    q_cur, _ = refine_orientations(table, start, _plan(), steps=20)
    assert torch.isfinite(c_seed).all()
    assert not torch.allclose(q_seed, q_cur)
    assert c_seed.shape == (4,)


def test_precession_weights_equal_direct_average() -> None:
    plan = _plan(precession_deg=1.0, n_precession=6)
    phase = plan.phase
    gb = torch.einsum(
        "bij,mj->bmi",
        quaternion.to_matrix(random_quaternions(3, seed=1)),
        phase.g.float(),
    )
    u2 = phase.U.abs().square().float()
    got = plan.model.weights(gb)
    dirs = precession_beam_dirs(1.0, 6, dtype=torch.float32)
    s = torch.stack([excitation_error(gb, WAVELENGTH, d[None])[0] for d in dirs])
    env = torch.exp(-(s**2) / (2 * plan.sigma_s**2)).mean(0)
    want = (u2[None] * env).pow(plan.omega)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-7)


def test_precession_plan_refines_with_precession() -> None:
    table, start = _fixture(4)
    a = refine_orientations(table, start, _plan(), steps=5)
    b = refine_orientations(table, start, _plan(precession_deg=0.0), steps=5)
    c = refine_orientations(table, start, _plan(precession_deg=1.0), steps=5)
    assert torch.equal(a[0], b[0])
    assert not torch.allclose(a[1], c[1])


def test_precession_weights_have_finite_gradients_when_envelope_underflows() -> None:
    g = _gold_phase().g.float()
    for sigma in (1e-4, 2e-3):  # exp(-s^2/2sigma^2) underflows to 0.0
        model = _plan(precession_deg=1.0, n_precession=4, sigma_s=sigma).model
        gb = torch.einsum(
            "bij,mj->bmi", quaternion.to_matrix(random_quaternions(2, seed=2)), g
        ).requires_grad_(True)
        w = model.weights(gb)
        w.sum().backward()
        assert torch.isfinite(w).all()
        assert gb.grad is not None and torch.isfinite(gb.grad).all()


def test_precession_refinement_has_no_nan_with_narrow_envelope() -> None:
    table, start = _fixture(3)
    plan = _plan(precession_deg=1.0, sigma_s=1e-3)
    q, c = refine_orientations(table, start, plan, steps=3)
    assert torch.isfinite(q).all() and torch.isfinite(c).all()


def _detected_precessed_table(phase, quats, thickness: float, rel_threshold: float):
    """Precessed kinematic peaks above a relative detection threshold."""
    n = len(quats)
    qdet, inten = kinematic_peaks(
        quaternion.to_matrix(quats.double()),
        phase,
        torch.full((n,), thickness, dtype=torch.float64),
        torch.ones(n, dtype=torch.float64),
        WAVELENGTH,
        beam_dirs=precession_beam_dirs(1.0, 12, dtype=torch.float64),
    )
    rows, qs, ints = [], [], []
    for b in range(n):
        keep = inten[b] > rel_threshold * inten[b].max()
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(qdet[b, keep].float())
        ints.append(inten[b, keep].float())
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, n)
    )


def test_matched_precession_and_seed_normalizer_do_not_drift_more() -> None:
    # Truth-seeded single-grain patterns, 10 nm, 1 deg precession, weak peaks
    # below a detection threshold missing (as in real peak lists). At the
    # library's default plan (cutoff 0.08 = 4 sigma_s) the gate is inactive
    # and the refinement walks off the truth because tilting de-excites
    # unmatched template reflections and shrinks its normalizer; refining
    # against the matching precession plan with the seed normalizer must not
    # drift more.
    phase = _gold_phase()
    truth = random_quaternions(16, seed=1)
    table = _detected_precessed_table(phase, truth, 100.0, 0.3)
    ops = laue_group("m-3m")
    kw = {"steps": 60, "delta": 0.03}
    q_def, _ = refine_orientations(table, truth, _plan(), **kw)
    q_fix, _ = refine_orientations(
        table,
        truth,
        _plan(precession_deg=1.0, n_precession=12),
        normalizer="seed",
        **kw,
    )
    d_def = misorientation_deg_sym(q_def, truth, ops).mean()
    d_fix = misorientation_deg_sym(q_fix, truth, ops).mean()
    assert d_fix <= d_def


@pytest.mark.parametrize("precession", [False, True])
def test_budget_derived_chunks_bound_the_dense_stage(monkeypatch, precession) -> None:
    table, start = _fixture(7)
    plan = _plan(**({"precession_deg": 1.0, "n_precession": 4} if precession else {}))
    qdet, _, _ = table.to_padded()
    per = refine_mod._refine_bytes_per_pattern(qdet, plan.model)
    reflections = plan.phase.g.shape[0]
    directions = 4 if precession else 1
    assert per == 4 * reflections * (12 * qdet.shape[1] + 12 * directions)
    ungated = refine_mod._refine_bytes_per_pattern(qdet, plan.model, gated=False)
    assert ungated == 4 * reflections * (12 * qdet.shape[1] + 6 * directions)
    fused = refine_mod._refine_bytes_per_pattern(qdet, plan.model, fused=True)
    assert fused == 4 * reflections * (16 + 12 * directions)
    q0, c0 = refine_orientations(table, start, plan, steps=6)
    seen = []
    original = refine_mod._refine_chunk

    def recording(r6, *args, **kwargs):
        seen.append(r6.shape[0])
        return original(r6, *args, **kwargs)

    monkeypatch.setattr(refine_mod, "_refine_chunk", recording)
    q1, c1 = refine_orientations(table, start, plan, steps=6, max_working_bytes=3 * per)
    assert seen == [3, 2, 2]  # balanced, not 3, 3, 1
    _assert_chunk_invariant(q1, q0)
    _assert_chunk_invariant(c1, c0)
    seen.clear()
    refine_orientations(table, start, plan, steps=1)
    assert seen == [7]  # the whole fixture fits the default budget


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_invalid_working_bytes_raise(bad) -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="max_working_bytes"):
        refine_orientations(table, start, _plan(), steps=1, max_working_bytes=bad)


def _precession_plan():
    return _plan(
        precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.02, omega=0.25
    )


def _template_table(plan, quats) -> BraggPeakTable:
    """Peaks the plan's own template predicts: positions, excited set and
    intensities of ``plan.model`` at the given orientations."""
    qdet, inten, excited = plan.model.predict(quaternion.to_matrix(quats.double()))
    rows, qs, ints = [], [], []
    for b in range(len(quats)):
        keep = excited[b] & (inten[b] > 0)
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(qdet[b, keep].float())
        ints.append(inten[b, keep].float())
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, len(quats))
    )


def test_refinement_holds_the_truth_on_template_peaks() -> None:
    # Seeded at the truth on peaks the plan's template generated, there is
    # nothing to gain by moving. The ungated weights have no excitation cutoff
    # and omega lifts their tails, so the kernel objective gains score by
    # de-exciting reflections no peak can match and walks off (0.22 deg median
    # over 64 orientations); the gate holds the truth to 0.09 deg.
    plan = _precession_plan()
    truth = random_quaternions(24, seed=3)
    table = _template_table(plan, truth)
    ops = laue_group("m-3m")
    gated, _ = refine_orientations(table, truth, plan)
    kernel, _ = refine_orientations(table, truth, plan, objective="kernel")
    d_gated = misorientation_deg_sym(gated, truth, ops)
    d_kernel = misorientation_deg_sym(kernel, truth, ops)
    assert float(d_gated.median()) < 0.15
    assert float(d_gated.max()) < 0.5
    assert float(d_kernel.median()) > 1.5 * float(d_gated.median())


def test_refinement_converges_from_a_coarse_seed_on_template_peaks() -> None:
    plan = _precession_plan()
    truth = random_quaternions(24, seed=3)
    table = _template_table(plan, truth)
    start = _perturb(truth, deg=1.0, seed=5)
    refined, _ = refine_orientations(table, start, plan)
    after = misorientation_deg_sym(refined, truth, laue_group("m-3m"))
    assert float(after.median()) < 0.15


def _relrod_setup(n: int):
    """Truth, plan, thresholded relrod table and fitted detection model."""
    # Imported here: test_acom_pointprocess imports this module.
    from test_acom_pointprocess import _relrod_peaks, _thresholded_relrod_table

    from scatterem.reconstruction.crystallography.acom import fit_detection_model

    phase = _gold_phase()
    plan = _plan(
        precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.01, omega=0.25
    )
    truth = random_quaternions(n, seed=3)
    _, inten = _relrod_peaks(phase, truth, 100.0)
    thr_abs = float(torch.quantile(inten[inten > 0].float(), 0.3))
    table = _thresholded_relrod_table(phase, truth, 100.0, thr_abs)
    detection = fit_detection_model(table, truth[:, None], plan, steps=300)
    return truth, plan, table, detection


@pytest.mark.xfail(
    strict=True,
    reason="model class: the Gaussian excitation envelope of the point-process "
    "refiner cannot represent the sinc^2 side lobes (about 4.7 % of the peak) "
    "of the relrods. The fitted width 0.0037 1/A equals the matched Gaussian "
    "width 0.0038, so the fit is not pinched. Measured from truth: median "
    "0.064 deg, max 0.39 deg (0.058 and 1.6 deg at the old lr = 5e-3, 200 "
    "steps).",
)
def test_refinement_holds_the_truth_on_relrod_data() -> None:
    from scatterem.reconstruction.crystallography.acom import (
        refine_orientations_pointprocess,
    )

    truth, plan, table, detection = _relrod_setup(24)
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    drift = misorientation_deg_sym(out.quats[:, 0], truth, laue_group("m-3m"))
    assert float(drift.median()) < 0.05
    assert float(drift.max()) < 0.2


def test_pointprocess_beats_gated_refinement_on_relrod_data() -> None:
    from scatterem.reconstruction.crystallography.acom import (
        refine_orientations_pointprocess,
    )

    truth, plan, table, detection = _relrod_setup(24)
    ops = laue_group("m-3m")
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    gated, _ = refine_orientations(table, truth, plan)
    point = misorientation_deg_sym(out.quats[:, 0], truth, ops)
    old = misorientation_deg_sym(gated, truth, ops)
    print(
        "relrod median: pointprocess",
        float(point.median()),
        "gated",
        float(old.median()),
    )
    assert float(point.median()) < float(old.median())

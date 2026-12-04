"""Scan-level detection fit and the refiner of the point-process model."""

import logging
import math
from types import SimpleNamespace

import pytest
import torch
from test_acom_refine import (
    WAVELENGTH,
    _gold_phase,
    _perturb,
    _plan,
    _precession_plan,
    _template_table,
)
from test_acom_refine_ground_truth import _sum_tables

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom import pointprocess as pp_module
from scatterem.reconstruction.crystallography.acom import (
    pointprocess_refine as refine_module,
)
from scatterem.reconstruction.crystallography.acom._pointprocess_chunk import (
    _width_range,
)
from scatterem.reconstruction.crystallography.acom._pointprocess_core import (
    DetectionModel,
    KinematicIntensity,
    loglik,
    pad_table,
)
from scatterem.reconstruction.crystallography.acom.pointprocess import (
    _DEFAULT_STEPS,
    _WIDTH_FLOOR,
    _resolve_sigma_q,
    fit_detection_model,
)
from scatterem.reconstruction.crystallography.acom.pointprocess_refine import (
    PointProcessResult,
    refine_orientations_pointprocess,
)
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.kinematic.kinematics import (
    kinematic_peaks,
    precession_beam_dirs,
)

_PP_LOGGER = "scatterem.reconstruction.crystallography.acom.pointprocess"


def _relrod_peaks(phase, quats, thickness: float):
    """Kinematic peaks under 1 degree precession over 12 directions."""
    n = len(quats)
    return kinematic_peaks(
        quaternion.to_matrix(quats.double()),
        phase,
        torch.full((n,), thickness, dtype=torch.float64),
        torch.ones(n, dtype=torch.float64),
        WAVELENGTH,
        beam_dirs=precession_beam_dirs(1.0, 12, dtype=torch.float64),
    )


def _thresholded_relrod_table(phase, quats, thickness: float, thr_abs: float):
    """Precessed kinematic peaks that exceed an absolute threshold."""
    qdet, inten = _relrod_peaks(phase, quats, thickness)
    rows, qs, ints = [], [], []
    for b in range(len(quats)):
        keep = inten[b] > thr_abs
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(qdet[b, keep].float())
        ints.append(inten[b, keep].float())
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, len(quats))
    )


@pytest.mark.parametrize("sigma_s", [0.004, 0.02, 0.12])
def test_detection_fit_recovers_a_planted_threshold(sigma_s: float) -> None:
    phase = _gold_phase()
    truth = random_quaternions(96, seed=3)
    _, inten = _relrod_peaks(phase, truth, 100.0)
    thr0 = float(torch.quantile(inten[inten > 0].float(), 0.3))
    table = _thresholded_relrod_table(phase, truth, 100.0, thr0)
    # The table has a sinc relrod of half-width about 1/t = 0.01 1/Angstrom;
    # the Gaussian that fits it best has a width of 0.0038. The
    # fit frees the width, so the plan width is only its start value.
    # Measured from every start in [0.004, 0.12]: threshold ratio 1.00,
    # width 0.0036. The peaks carry no noise, so sigma_i is small (0.017).
    # Before the width was fitted, the start 0.02 gave a ratio of 1.56.
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=sigma_s)
    model = fit_detection_model(table, truth[:, None], plan, steps=300)
    assert 1 / 1.1 < math.exp(model.log_thr) / thr0 < 1.1
    assert model.sigma_s is not None
    assert 0.7 < model.sigma_s / 0.0038 < 1.3
    assert 0.0 < model.sigma_i <= 2.0
    assert model.nu == 4.0


def test_detection_fit_clamps_a_wide_sigma_q_with_a_warning(caplog) -> None:
    # A sigma_q above half the smallest shell gap used to raise, and the
    # default call failed on every experimental data set tried. The fit now
    # clamps it to 0.99 of the half gap and logs a warning.
    phase = _gold_phase()
    truth = random_quaternions(8, seed=4)
    plan = _plan(precession_deg=1.0, n_precession=12)
    table = _thresholded_relrod_table(phase, truth, 100.0, 0.0)
    shells = torch.unique(plan.q_shells.double().flatten())
    half_gap = 0.5 * float(shells.diff().min())
    assert half_gap < 0.5
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        assert _resolve_sigma_q(table, plan, 0.5) == 0.99 * half_gap
    assert "exceeds half the smallest shell gap" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        assert _resolve_sigma_q(table, plan, 0.5 * half_gap) == 0.5 * half_gap
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        model = fit_detection_model(table, truth[:, None], plan, sigma_q=0.5, steps=5)
    assert "clamped to" in caplog.text
    assert math.isfinite(model.log_thr)


def test_detection_fit_rejects_too_few_peaks() -> None:
    truth = random_quaternions(8, seed=4)
    plan = _plan(precession_deg=1.0, n_precession=12)
    tiny = BraggPeakTable.from_peak_list(
        torch.zeros(2, dtype=torch.long),
        torch.tensor([[0.5, 0.1], [0.3, 0.4]]),
        torch.ones(2),
        scan_shape=(1, 1),
    )
    with pytest.raises(ValueError, match="peaks"):
        fit_detection_model(tiny, truth[:1, None], plan)


def test_loglik_passes_a_gradient_to_a_tensor_noise_scale() -> None:

    phase = _gold_phase()
    truth = random_quaternions(4, seed=5)
    table = _thresholded_relrod_table(phase, truth, 100.0, 0.0)
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.01)
    padded = pad_table(table, plan.model)
    sigma_i = torch.tensor(0.5, requires_grad=True)
    ll, _ = loglik(
        torch.zeros(4, 1, 3),
        torch.zeros(4, 1),
        torch.full((4, 1), math.log(0.01)),
        torch.zeros(4),
        truth[:, None],
        padded,
        plan.model,
        KinematicIntensity(plan.model),
        DetectionModel(torch.tensor(0.0), sigma_i),
        1e-3,
        10.0,
    )
    ll.sum().backward()
    assert sigma_i.grad is not None
    assert sigma_i.grad.abs() > 0


_OPS = laue_group("m-3m")


def _drift(result_quats: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return misorientation_deg_sym(result_quats, truth, _OPS)


def _template_plant(n: int = 24):
    plan = _precession_plan()
    truth = random_quaternions(n, seed=3)
    table = _template_table(plan, truth)
    return plan, truth, table, _fitted_detection(table, truth[:, None], plan)


def _fitted_detection(table, seeds, plan) -> DetectionModel:
    """Detection fit of the table, with a floor on the noise scale.

    The template peaks carry no intensity noise, so the fit drives the noise
    scale to about 0.003 and the likelihood becomes needle-sharp. A floor at
    0.05 keeps it smooth. The threshold is the fitted one.
    """
    fit = fit_detection_model(table, seeds, plan, steps=300)
    return DetectionModel(fit.log_thr, max(fit.sigma_i, 0.05), fit.nu)


def _relrod_plant(n: int = 24):
    phase = _gold_phase()
    # The matched relrod width: sigma_s = 0.01.
    plan = _plan(
        precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.01, omega=0.25
    )
    truth = random_quaternions(n, seed=3)
    _, inten = _relrod_peaks(phase, truth, 100.0)
    thr0 = float(torch.quantile(inten[inten > 0].float(), 0.3))
    table = _thresholded_relrod_table(phase, truth, 100.0, thr0)
    detection = fit_detection_model(table, truth[:, None], plan, steps=300)
    return plan, truth, table, detection


def test_holds_the_truth_on_template_peaks() -> None:
    plan, truth, table, detection = _template_plant()
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    assert isinstance(out, PointProcessResult)
    drift = _drift(out.quats[:, 0], truth)
    print("template from truth", float(drift.median()), float(drift.max()))
    assert float(drift.median()) < 0.05
    assert float(drift.max()) < 0.2
    assert out.quats.shape == (24, 1, 4)
    assert out.log_scale.shape == out.sigma_s.shape == (24, 1)
    assert out.background.shape == out.loglik.shape == out.loglik_gain.shape == (24,)
    assert out.explained.shape == (24, 1)
    assert bool((out.loglik_gain >= 0).all())


def test_converges_from_one_degree_on_template_peaks() -> None:
    plan, truth, table, detection = _template_plant()
    start = _perturb(truth, deg=1.0, seed=5)
    out = refine_orientations_pointprocess(
        table, start[:, None], plan, detection=detection
    )
    drift = _drift(out.quats[:, 0], truth)
    print("template from 1 deg", float(drift.median()), float(drift.max()))
    assert float(drift.median()) < 0.05


_RELROD_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="model class: the Gaussian envelope cannot represent the sinc^2 side "
    "lobes (about 4.7 % of the peak), which pull the tilt on patterns with 8 "
    "or 9 peaks. The fitted width 0.0037 equals the matched Gaussian width "
    "0.0038, so the tanh range does not pinch it. Measured from truth at "
    "sigma_s = 0.01: median 0.064 deg, max 0.39 deg (0.058 and 1.6 deg at the old "
    "lr = 5e-3, 200 steps). At sigma_s = 0.004 (old defaults): median 0.033, "
    "max 0.92.",
)


@_RELROD_XFAIL
def test_holds_the_truth_on_thresholded_relrod_peaks() -> None:
    plan, truth, table, detection = _relrod_plant()
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    drift = _drift(out.quats[:, 0], truth)
    print("relrod from truth", float(drift.median()), float(drift.max()))
    assert float(drift.median()) < 0.05
    assert float(drift.max()) < 0.2


@_RELROD_XFAIL
def test_converges_from_one_degree_on_thresholded_relrod_peaks() -> None:
    plan, truth, table, detection = _relrod_plant()
    start = _perturb(truth, deg=1.0, seed=5)
    out = refine_orientations_pointprocess(
        table, start[:, None], plan, detection=detection
    )
    drift = _drift(out.quats[:, 0], truth)
    print("relrod from 1 deg", float(drift.median()), float(drift.max()))
    assert float(drift.median()) < 0.05


def _two_grain_plant():
    plan = _precession_plan()
    first = random_quaternions(16, seed=3)
    second = random_quaternions(16, seed=4)
    t1, t2 = _template_table(plan, first), _template_table(plan, second)
    table = _sum_tables(t1, t2)
    own = torch.stack([t1.offsets.diff(), t2.offsets.diff()], dim=1)
    return plan, first, second, table, own


@pytest.mark.parametrize("deg", [0.0, 1.0])
def test_two_overlapping_grains_both_hold(deg: float) -> None:
    plan, first, second, table, own = _two_grain_plant()
    truth = torch.stack([first, second], dim=1)
    detection = _fitted_detection(table, truth, plan)
    seeds = torch.stack([first, _perturb(second, deg, seed=6)], dim=1)
    out = refine_orientations_pointprocess(table, seeds, plan, detection=detection)
    for k, ref in enumerate((first, second)):
        drift = _drift(out.quats[:, k], ref)
        print("two grains", deg, k, float(drift.median()), float(drift.max()))
        assert float(drift.median()) < 0.05
    assert bool((out.explained >= 0.8 * own).all())


def test_duplicate_seeds_do_not_diverge() -> None:
    plan, truth, table, detection = _template_plant(12)
    seeds = torch.stack([truth, _perturb(truth, 0.3, seed=8)], dim=1)
    out = refine_orientations_pointprocess(table, seeds, plan, detection=detection)
    assert bool(torch.isfinite(out.quats).all())
    assert bool(torch.isfinite(out.loglik).all())
    best = torch.minimum(_drift(out.quats[:, 0], truth), _drift(out.quats[:, 1], truth))
    worst = torch.maximum(
        _drift(out.quats[:, 0], truth), _drift(out.quats[:, 1], truth)
    )
    print("duplicate", float(best.max()), float(worst.max()))
    # Measured at the defaults: maximum of the better component 0.29 deg
    # (0.83 deg at the old lr = 5e-3, 200 steps).
    assert float(best.median()) < 0.05
    assert bool((out.loglik_gain >= 0).all())


def test_empty_or_tiny_patterns_return_seeds() -> None:
    plan = _precession_plan()
    truth = random_quaternions(3, seed=3)
    full = _template_table(plan, truth[:1])
    qs = torch.cat([full.qdet, torch.tensor([[0.4, 0.2]])])
    ints = torch.cat([full.intensity, torch.tensor([1.0])])
    rows = torch.cat(
        [torch.zeros(len(full.intensity), dtype=torch.long), torch.tensor([2])]
    )
    table = BraggPeakTable.from_peak_list(rows, qs, ints, scan_shape=(1, 3))
    seeds = torch.stack([truth, _perturb(truth, 0.5, seed=1)], dim=1)
    detection = DetectionModel(math.log(1e-4), 0.7)
    out = refine_orientations_pointprocess(table, seeds, plan, detection=detection)
    unit = seeds / seeds.norm(dim=-1, keepdim=True)
    assert torch.equal(out.quats[1:], unit[1:])
    assert bool((out.loglik_gain[1:] == 0).all())
    assert bool((out.explained[1:] == 0).all())
    assert bool(torch.isfinite(out.quats).all())


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_chunked_equals_unchunked(chunk: int) -> None:
    plan, truth, table, detection = _template_plant(6)
    start = _perturb(truth, 0.5, seed=2)[:, None]
    kw = {"detection": detection, "steps": 30}
    ref = refine_orientations_pointprocess(table, start, plan, **kw)
    out = refine_orientations_pointprocess(
        table, start, plan, pattern_chunk_size=chunk, **kw
    )
    assert torch.equal(out.explained, ref.explained)
    names = ("quats", "log_scale", "sigma_s", "background", "loglik")
    if out.quats.device.type == "cpu":
        # Each pattern's likelihood and gradient are computed without a GEMM
        # or a reduction whose order depends on the batch (beam_frame and the
        # precession g.z are elementwise; the width gradient sums a contiguous
        # (D, M) block), and Adam is elementwise: bit for bit on a CPU at one
        # torch thread (the test session's pin). At more threads a block of one
        # pattern-candidate with D * M > 32768 can split its sum. Before
        # that, log_scale moved by up to 6.3e-5 between chunkings on an AMD
        # EPYC, against the old bar of 1e-5.
        for name in names:
            assert torch.equal(getattr(out, name), getattr(ref, name)), name
        return
    # CUDA reductions may still split by the batch: the measured maximum
    # difference of the quaternions is 1.2e-7.
    torch.testing.assert_close(out.quats, ref.quats, rtol=0.0, atol=1e-6)
    for name in names[1:]:
        torch.testing.assert_close(
            getattr(out, name), getattr(ref, name), rtol=1e-4, atol=1e-5, msg=name
        )


def test_a_small_budget_chunks_like_the_default() -> None:
    plan, truth, table, detection = _template_plant(6)
    start = _perturb(truth, 0.5, seed=2)[:, None]
    kw = {"detection": detection, "steps": 10}
    ref = refine_orientations_pointprocess(table, start, plan, **kw)
    out = refine_orientations_pointprocess(
        table, start, plan, max_working_bytes=1_000_000, **kw
    )
    torch.testing.assert_close(out.quats, ref.quats, rtol=0.0, atol=1e-6)


def test_steps_zero_returns_seeds_with_zero_gain() -> None:
    plan, truth, table, detection = _template_plant(6)
    start = _perturb(truth, 0.5, seed=2)[:, None]
    out = refine_orientations_pointprocess(
        table, start, plan, detection=detection, steps=0
    )
    assert torch.allclose(out.quats, start, atol=1e-7)
    assert bool((out.loglik_gain == 0).all())
    assert bool(torch.isfinite(out.loglik).all())


def test_corruption_threshold_times_two_degrades_gracefully() -> None:
    plan, truth, table, detection = _template_plant()
    bad = DetectionModel(
        detection.log_thr + math.log(2.0), detection.sigma_i, detection.nu
    )
    out = refine_orientations_pointprocess(table, truth[:, None], plan, detection=bad)
    drift = _drift(out.quats[:, 0], truth)
    print("threshold x2", float(drift.median()), float(drift.max()))
    assert float(drift.max()) < 0.5


def _swap_two_peaks(table: BraggPeakTable, seed: int) -> BraggPeakTable:
    """Table with the intensities of two random peaks of each pattern swapped."""
    gen = torch.Generator().manual_seed(seed)
    intensity = table.intensity.clone()
    for lo, hi in zip(table.offsets[:-1], table.offsets[1:], strict=True):
        i, j = (int(lo) + torch.randperm(int(hi - lo), generator=gen)[:2]).tolist()
        intensity[i], intensity[j] = table.intensity[j], table.intensity[i]
    rows = torch.repeat_interleave(torch.arange(len(table)), table.offsets.diff())
    return BraggPeakTable.from_peak_list(
        rows, table.qdet, intensity, scan_shape=table.scan_shape
    )


def _swapped_and_good(seed: int):
    plan, truth, table, detection = _template_plant()
    good = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    bad = refine_orientations_pointprocess(
        _swap_two_peaks(table, seed), truth[:, None], plan, detection=detection
    )
    return truth, good, bad


def test_corruption_swapped_intensities_move_responsibilities_not_orientation() -> None:
    # Spec 4.4 swaps the intensities of two peaks. A full shuffle of all the
    # intensities is a harsher experiment that is not the spec's control: it
    # gives a median drift of 0.79 deg on this plant. Measured here (seed 11)
    # at the defaults: median 0.0 deg, max 0.131 deg, against an uncorrupted
    # max of 0.132 deg (old lr = 5e-3, 200 steps: 0.237 against 0.153).
    # The median carries the control; the max margin of 0.15 deg allows the
    # worst pattern, where a swapped strong peak moves the fit.
    truth, good, bad = _swapped_and_good(seed=11)
    base = _drift(good.quats[:, 0], truth)
    drift = _drift(bad.quats[:, 0], truth)
    print("two swapped", float(drift.median()), float(drift.max()))
    assert float(drift.median()) < 0.05
    assert float(drift.max()) <= float(base.max()) + 0.15
    assert bool(((good.explained - bad.explained).abs() > 1e-3).any())


def test_invalid_arguments_raise() -> None:
    plan, truth, table, detection = _template_plant(8)
    seeds = truth[:, None]
    kw = {"detection": detection}
    with pytest.raises(ValueError, match="steps"):
        refine_orientations_pointprocess(table, seeds, plan, steps=-1, **kw)
    with pytest.raises(ValueError, match="lr"):
        refine_orientations_pointprocess(table, seeds, plan, lr=0.0, **kw)
    with pytest.raises(ValueError, match="lr_scalars"):
        refine_orientations_pointprocess(table, seeds, plan, lr_scalars=-1.0, **kw)
    with pytest.raises(ValueError, match="intensity_model"):
        refine_orientations_pointprocess(
            table, seeds, plan, intensity_model="bloch", **kw
        )
    with pytest.raises(ValueError, match="seeds"):
        refine_orientations_pointprocess(table, truth, plan, **kw)
    with pytest.raises(ValueError, match="pattern_chunk_size"):
        refine_orientations_pointprocess(table, seeds, plan, pattern_chunk_size=0, **kw)


def _gaussian_width_plant(width: float, n: int = 96):
    """Template peaks of a plan whose Gaussian excitation width is ``width``."""
    plan = _plan(
        precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=width, omega=0.25
    )
    truth = random_quaternions(n, seed=3)
    return truth, _template_table(plan, truth)


def test_detection_fit_recovers_a_planted_width() -> None:
    # The plan handed to the fit has a width three times the planted one; the
    # old refiner could not reach below plan.sigma_s / 3.
    truth, table = _gaussian_width_plant(0.01)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.03)
    model = fit_detection_model(table, truth[:, None], plan, steps=300)
    assert model.sigma_s is not None
    print("fitted width", model.sigma_s)
    assert 0.7 < model.sigma_s / 0.01 < 1.3
    pinned = fit_detection_model(table, truth[:, None], plan, steps=50, width=0.02)
    assert pinned.sigma_s == 0.02


def test_detection_fit_default_is_200_steps_without_a_stop() -> None:
    # The shipped fit is the 200-step fit of v2. The
    # default call equals an explicit 200-step call with no stop, and it
    # differs from the converged fit, which widens the scan width at seeds
    # 1.5 deg off (the mechanism that costs recovered grains at L = 5).
    assert _DEFAULT_STEPS == 200
    truth, table = _gaussian_width_plant(0.004, n=48)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.12)
    seeds = _perturb(truth, 1.5, seed=2)[:, None]
    default = fit_detection_model(table, seeds, plan)
    explicit = fit_detection_model(table, seeds, plan, steps=200, tol=None)
    assert default == explicit
    assert default == fit_detection_model(table, seeds, plan, steps=200, tol=0.0)
    converged = fit_detection_model(table, seeds, plan, steps=1000, tol=0.1)
    assert default.sigma_s is not None and converged.sigma_s is not None
    print("default width", default.sigma_s, "converged", converged.sigma_s)
    assert converged.sigma_s > 1.1 * default.sigma_s


def test_detection_fit_converges_with_tol() -> None:
    # Opt-in convergence stop: with tol the fit is converged, so doubling
    # the step ceiling changes the width by less than 5 %. The start is far
    # from the data (plan width 0.12 against a planted 0.004). The noise
    # scale is checked on the noisy plant: on noise-free peaks its optimum
    # is zero and it creeps down for as long as the fit runs.
    truth, table = _gaussian_width_plant(0.004)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.12)
    kw = {"tol": 0.1}
    one = fit_detection_model(table, truth[:, None], plan, steps=1000, **kw)
    two = fit_detection_model(table, truth[:, None], plan, steps=2000, **kw)
    assert one.sigma_s is not None and two.sigma_s is not None
    print("width 1000", one.sigma_s, "2000", two.sigma_s)
    assert abs(one.sigma_s / two.sigma_s - 1.0) < 0.05
    truth, table, _ = _noisy_relrod_table(0.3)
    one = fit_detection_model(table, truth[:, None], plan, steps=1000, **kw)
    two = fit_detection_model(table, truth[:, None], plan, steps=2000, **kw)
    assert one.sigma_s is not None and two.sigma_s is not None
    print("noisy 1000", one.sigma_s, one.sigma_i, "2000", two.sigma_s, two.sigma_i)
    assert abs(one.sigma_s / two.sigma_s - 1.0) < 0.05
    assert abs(one.sigma_i / two.sigma_i - 1.0) < 0.10
    with pytest.raises(ValueError, match="tol"):
        fit_detection_model(table, truth[:, None], plan, tol=-1.0)


def test_refiner_width_follows_the_detection_width_not_the_plan() -> None:
    truth, table = _gaussian_width_plant(0.01, n=24)
    # Old range at this plan width: [0.03, 0.27], which excludes 0.01.
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.09)
    detection = DetectionModel(math.log(1e-4), 0.3, 4.0, sigma_s=0.01)
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection
    )
    med = float(out.sigma_s.median())
    print("fitted widths", med)
    assert 0.01 / 3 <= med <= 0.03
    assert med < 0.02
    forced = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=detection, width=0.05, steps=0
    )
    assert torch.allclose(forced.sigma_s, torch.full_like(forced.sigma_s, 0.05))
    # Without a width on the detection model, the refiner keeps the plan width.
    legacy = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=DetectionModel(math.log(1e-4), 0.3),
        steps=0,
    )  # fmt: skip
    assert torch.allclose(legacy.sigma_s, torch.full_like(legacy.sigma_s, 0.09))


def _noisy_relrod_table(noise: float):
    """Thresholded relrod peaks with log-normal intensity noise of scale ``noise``."""
    phase = _gold_phase()
    truth = random_quaternions(96, seed=3)
    _, inten = _relrod_peaks(phase, truth, 100.0)
    gen = torch.Generator().manual_seed(9)
    inten = inten * torch.exp(noise * torch.randn(inten.shape, generator=gen))
    thr0 = float(torch.quantile(inten[inten > 0].float(), 0.3))
    rows, qs, ints = [], [], []
    qdet, _ = _relrod_peaks(phase, truth, 100.0)
    for b in range(len(truth)):
        keep = inten[b] > thr0
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(qdet[b, keep].float())
        ints.append(inten[b, keep].float())
    table = BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, len(truth))
    )
    return truth, table, thr0


def test_detection_fit_bounds_the_noise_scale() -> None:
    # Intensity noise of scale 3 in log intensity: the free fit ran the noise
    # scale and the threshold away together, because the Student-t detection
    # law is flat over a factor e^3 once sigma_i > 1. The bound stops it.
    truth, table, _ = _noisy_relrod_table(3.0)
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.01)
    model = fit_detection_model(table, truth[:, None], plan, steps=300)
    print("bounded noise", model.sigma_i, math.exp(model.log_thr))
    assert model.sigma_i <= 1.0
    assert math.exp(model.log_thr) <= float(table.intensity.max())


def test_detection_fit_pins_a_given_threshold() -> None:
    truth, table, _ = _noisy_relrod_table(0.3)
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.01)
    model = fit_detection_model(table, truth[:, None], plan, steps=100, threshold=50.0)
    assert model.log_thr == math.log(50.0)
    assert 0.0 < model.sigma_i <= 1.0
    with pytest.raises(ValueError, match="threshold"):
        fit_detection_model(table, truth[:, None], plan, threshold=0.0)


def test_warmup_fits_the_scalars_before_the_rotation_moves() -> None:
    # The warm-up runs on the scale and the background alone at the seed
    # orientation and the cold likelihood. With a vanishing learning rate
    # for the rotation and one joint step, the run without a warm-up holds
    # the seed state or one scalar step; the run with it holds 30 scalar
    # steps more. The orientation stays at the seed, the width too, and the
    # likelihood rises on most patterns. Noise-free template peaks start at
    # the exact scales, so the plant carries intensity noise of scale 0.3.
    truth, table, _ = _noisy_relrod_table(0.3)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.01)
    detection = fit_detection_model(table, truth[:, None], plan, steps=100)
    start = _perturb(truth, 0.5, seed=2)[:, None]
    kw = {"detection": detection, "steps": 1, "lr": 1e-9}
    cold = refine_orientations_pointprocess(table, start, plan, warmup_steps=0, **kw)
    warm = refine_orientations_pointprocess(table, start, plan, warmup_steps=30, **kw)
    unit = start / start.norm(dim=-1, keepdim=True)
    assert torch.allclose(warm.quats, unit, atol=1e-6)
    # The warm-up never moves the width: with one joint step, every width
    # is at the range centre or one Adam step (0.05 in u) away from it.
    centre, half = _width_range(detection.sigma_s)
    one_step = half * math.tanh(0.05) + 1e-6
    for out in (warm, cold):
        assert bool(((torch.log(out.sigma_s) - centre).abs() <= one_step).all())
    gain = warm.loglik - cold.loglik
    print("warm-up gain", float(gain.median()), float(gain.min()))
    assert float(gain.median()) > 0.1
    assert float((gain > 0).float().mean()) > 0.7
    assert bool((warm.loglik_gain >= 0).all())
    with pytest.raises(ValueError, match="warmup_steps"):
        refine_orientations_pointprocess(table, start, plan, warmup_steps=-1, **kw)


def test_fit_kwargs_must_not_set_sigma_q() -> None:
    # The refiner passes its own sigma_q to every refit; a second value in
    # fit_kwargs would reach fit_detection_model twice. The library says so
    # instead of letting Python raise a duplicate-keyword TypeError.
    truth, table = _gaussian_width_plant(0.004, n=8)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.12)
    seeds = _perturb(truth, 1.5, seed=2)[:, None]
    detection = fit_detection_model(table, seeds, plan, steps=5)
    with pytest.raises(ValueError, match="sigma_q"):
        refine_orientations_pointprocess(
            table, seeds, plan, detection=detection, steps=2, rounds=2,
            fit_kwargs={"sigma_q": 0.002},
        )  # fmt: skip


def test_second_round_refits_the_width_at_the_refined_orientations() -> None:
    # Seeds 1.5 deg off bias the scan-level width fit upward (the excitation
    # Gaussian widens to cover the misfit). Round 2 refits the detection
    # model at the refined orientations of round 1 and refines again from
    # there. Its width must be closer to the planted 0.004 than round 1's,
    # and the drift to the truth must not grow.
    truth, table = _gaussian_width_plant(0.004, n=48)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.12)
    seeds = _perturb(truth, 1.5, seed=2)[:, None]
    detection = fit_detection_model(table, seeds, plan)
    kw = {"detection": detection, "steps": 200}
    one = refine_orientations_pointprocess(table, seeds, plan, rounds=1, **kw)
    two = refine_orientations_pointprocess(table, seeds, plan, rounds=2, **kw)
    assert one.detections == (detection,)
    assert len(two.detections) == 2 and two.detections[0] is detection
    w1, w2 = two.detections[0].sigma_s, two.detections[1].sigma_s
    assert w1 is not None and w2 is not None
    d1, d2 = _drift(one.quats[:, 0], truth), _drift(two.quats[:, 0], truth)
    print("widths", w1, w2, "drift medians", float(d1.median()), float(d2.median()))
    assert w1 / 0.004 > 1.15
    assert abs(math.log(w2 / 0.004)) < abs(math.log(w1 / 0.004))
    assert float(d2.median()) <= float(d1.median()) + 0.02
    assert float(d2.quantile(0.9)) <= float(d1.quantile(0.9)) + 0.05
    # The best iterate across rounds is kept under the final model, so the
    # gain is never negative and the log-likelihood never below round 1's
    # state re-scored under the final model.
    assert bool((two.loglik_gain >= 0).all())
    assert two.loglik.shape == one.loglik.shape
    with pytest.raises(ValueError, match="rounds"):
        refine_orientations_pointprocess(table, seeds, plan, rounds=0, **kw)


def test_fit_and_refine_are_reproducible_on_cpu() -> None:
    """Two runs of the detection fit and the refiner give the same bits."""
    plan = _precession_plan()
    truth = random_quaternions(8, seed=3)
    table = _template_table(plan, truth)
    seeds = _perturb(truth, 0.7, seed=5)[:, None]

    def run():
        det = fit_detection_model(table, seeds, plan, steps=50)
        return det, refine_orientations_pointprocess(
            table, seeds, plan, detection=det, steps=30
        )

    det_a, out_a = run()
    det_b, out_b = run()
    assert (det_a.log_thr, det_a.sigma_i, det_a.sigma_s) == (
        det_b.log_thr,
        det_b.sigma_i,
        det_b.sigma_s,
    )
    assert torch.equal(out_a.quats, out_b.quats)
    assert torch.equal(out_a.loglik, out_b.loglik)


@pytest.mark.parametrize("old", [True, False], ids=["lr5e-3_200", "defaults"])
def test_one_ulp_moves_free_slots_only_at_the_old_step_size(old: bool) -> None:
    """One ulp of the threshold: the old step size moves free slots far.

    Two overlapping grains with seeds 1 deg off plus two random seeds (free
    slots, as the extra matches of the benchmark). One float32 ulp of
    ``log_thr`` moves the free slots chaotically, so the counts depend on the
    CPU. Measured with ``lr=5e-3`` and 200 steps: 6 of 8 patterns moved by
    more than 0.5 deg on one CPU (max 7.0 deg), 3 of 8 on another (max 8.0
    deg). With the defaults: 0 of 8 (max 0.21 deg) and 1 of 8 (max 0.74
    deg); the benchmark gives 6.4 % of the patterns at the defaults. The
    test is a threshold regression guard on the largest free-slot move: the
    old setting must jump by more than 2 deg, the defaults by less than
    1.5 deg, so it fails if the defaults go back to ``lr=5e-3, steps=200``.
    The true slots stay below 0.5 deg in both.
    """
    import inspect

    sig = inspect.signature(refine_orientations_pointprocess).parameters
    assert sig["lr"].default == 1e-3 and sig["steps"].default == 400
    plan = _precession_plan()
    first, second = random_quaternions(8, seed=3), random_quaternions(8, seed=4)
    table = _sum_tables(_template_table(plan, first), _template_table(plan, second))
    truth = torch.stack([first, second], dim=1)
    det = _fitted_detection(table, truth, plan)
    bumped = DetectionModel(float(det.log_thr) * (1 + 2.0**-23), det.sigma_i, det.nu)
    n = first.shape[0]
    seeds = torch.stack(
        [
            _perturb(first, 1.0, seed=6),
            _perturb(second, 1.0, seed=7),
            random_quaternions(n, seed=20),
            random_quaternions(n, seed=21),
        ],
        dim=1,
    )
    kw = {"lr": 5e-3, "steps": 200} if old else {}
    a = refine_orientations_pointprocess(table, seeds, plan, detection=det, **kw)
    b = refine_orientations_pointprocess(table, seeds, plan, detection=bumped, **kw)
    moved = torch.stack(
        [misorientation_deg_sym(a.quats[:, k], b.quats[:, k], _OPS) for k in range(4)],
        dim=1,
    )
    # the true slots (0, 1) stay put in both arms; the free slots (2, 3) jump
    # only at the old rate
    assert float(moved[:, :2].max()) < 0.5, moved[:, :2].max()
    jump = float(moved[:, 2:].max())
    if old:
        assert jump > 2.0, jump
    else:
        assert jump < 1.5, jump
    for out in (a, b):
        for k, ref in enumerate((first, second)):
            assert float(_drift(out.quats[:, k], ref).median()) < 0.05


def test_a_fit_at_the_width_floor_refines_without_raising() -> None:
    # The fit clamped log(width) in float32, so exp() of the clamped
    # floor returned 9.99999904e-4, below the floor that the refiner checks.
    # A planted width of 5e-4 drives the fit to the floor.
    assert math.exp(torch.tensor(math.log(_WIDTH_FLOOR)).item()) < _WIDTH_FLOOR
    truth, table = _gaussian_width_plant(5e-4, n=48)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.002)
    det = fit_detection_model(table, truth[:, None], plan, steps=100)
    assert det.sigma_s == _WIDTH_FLOOR
    floored = DetectionModel(det.log_thr, max(det.sigma_i, 0.05), det.nu, det.sigma_s)
    out = refine_orientations_pointprocess(
        table, truth[:, None], plan, detection=floored, steps=5
    )
    assert bool(torch.isfinite(out.quats).all())


def _record_block_sizes(monkeypatch) -> list[int]:
    """Record the pattern count of every likelihood and start-value call."""
    sizes: list[int] = []
    for name in ("loglik", "_initial_scales"):
        real = getattr(pp_module, name)

        def wrapped(*args, _real=real, _name=name, **kw):
            padded = args[5] if _name == "loglik" else args[0]
            sizes.append(int(padded.qdet.shape[0]))
            return _real(*args, **kw)

        monkeypatch.setattr(pp_module, name, wrapped)
    return sizes


@pytest.mark.parametrize("chunk", [1, 5])
def test_chunked_detection_fit_equals_unchunked(chunk: int, monkeypatch) -> None:
    # The fit sums the gradient over pattern blocks before each step,
    # so the chunked fit equals the unchunked one up to float rounding, and
    # no likelihood call sees more than ``chunk`` patterns.
    truth, table = _gaussian_width_plant(0.01, n=12)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.03)
    seeds = truth[:, None]
    ref = fit_detection_model(table, seeds, plan, steps=40)
    sizes = _record_block_sizes(monkeypatch)
    out = fit_detection_model(table, seeds, plan, steps=40, pattern_chunk_size=chunk)
    assert max(sizes) == chunk
    assert ref.sigma_s is not None and out.sigma_s is not None
    assert math.isclose(out.log_thr, ref.log_thr, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(out.sigma_i, ref.sigma_i, rel_tol=1e-4, abs_tol=1e-6)
    assert math.isclose(out.sigma_s, ref.sigma_s, rel_tol=1e-4)


def test_a_small_budget_chunks_the_detection_fit(monkeypatch) -> None:
    truth, table = _gaussian_width_plant(0.01, n=12)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.03)
    seeds = truth[:, None]
    ref = fit_detection_model(table, seeds, plan, steps=20)
    sizes = _record_block_sizes(monkeypatch)
    out = fit_detection_model(table, seeds, plan, steps=20, max_working_bytes=200_000)
    assert 1 <= max(sizes) < 12
    assert ref.sigma_s is not None and out.sigma_s is not None
    assert math.isclose(out.sigma_s, ref.sigma_s, rel_tol=1e-4)
    with pytest.raises(ValueError, match="pattern_chunk_size"):
        fit_detection_model(table, seeds, plan, pattern_chunk_size=0)
    with pytest.raises(ValueError, match="max_working_bytes"):
        fit_detection_model(table, seeds, plan, max_working_bytes=0)


@pytest.mark.parametrize("measured", [None, 0.002, float("nan")])
def test_sigma_q_clamp_drops_repeated_shells_and_undercuts_the_floor(
    measured, monkeypatch, caplog
) -> None:
    # A repeated shell radius must not give a gap of zero. The distinct
    # shells here have a half gap of 7.5e-4, so the clamp gives 7.425e-4,
    # below the 1e-3 floor of a measured sigma_q. The clamp applies to a given
    # value (measured None) and to a measured one (radial scatter 0.002, or
    # nan, which the floor sets to 1e-3).
    plan = SimpleNamespace(
        q_shells=torch.tensor([0.5, 0.5, 0.5015, 0.8, 0.8], dtype=torch.float64),
        phase=None,
    )
    monkeypatch.setattr(pp_module, "radial_scatter", lambda table, phase: measured)
    given = 0.5 if measured is None else None
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        out = _resolve_sigma_q(None, plan, given)
    assert math.isclose(out, 0.99 * 0.5 * 0.0015, rel_tol=1e-9)
    assert out < 1e-3
    assert "clamped to" in caplog.text


def test_detection_fit_and_refiner_use_the_clamped_sigma_q(monkeypatch, caplog) -> None:
    # The warning alone does not show that the clamped value is used. The
    # likelihood of the fit and every round of the refiner must receive it.
    truth, table = _gaussian_width_plant(0.004, n=8)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.03)
    shells = torch.unique(plan.q_shells.double().flatten())
    clamped = 0.99 * 0.5 * float(shells.diff().min())
    seen: list[float] = []
    real_loglik = pp_module.loglik

    def spy_loglik(*args, **kw):
        seen.append(args[9])
        return real_loglik(*args, **kw)

    monkeypatch.setattr(pp_module, "loglik", spy_loglik)
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        det = fit_detection_model(table, truth[:, None], plan, sigma_q=0.5, steps=2)
    assert seen and all(v == clamped for v in seen)
    rounds_seen: list[float] = []
    real_round = refine_module._run_round

    def spy_round(*args, **kw):
        rounds_seen.append(args[6])
        return real_round(*args, **kw)

    monkeypatch.setattr(refine_module, "_run_round", spy_round)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_PP_LOGGER):
        refine_orientations_pointprocess(
            table, truth[:, None], plan, detection=det, sigma_q=0.5, steps=2
        )
    assert rounds_seen == [clamped]
    assert caplog.text.count("clamped to") == 1


@pytest.mark.parametrize(
    ("refiner_kw", "fit_kw", "expected"),
    [
        ({"pattern_chunk_size": 3}, None, (3, None)),
        ({"max_working_bytes": 10**6}, None, (None, 10**6)),
        ({"pattern_chunk_size": 3}, {"pattern_chunk_size": None}, (None, None)),
        ({"pattern_chunk_size": 3}, {"max_working_bytes": 5 * 10**5}, (3, 5 * 10**5)),
    ],
)
def test_refits_take_the_refiner_chunk_settings(
    refiner_kw, fit_kw, expected, monkeypatch
) -> None:
    # The refits of round 2 and later take the refiner's chunk settings;
    # a value in fit_kwargs overrides them, also an explicit None.
    truth, table = _gaussian_width_plant(0.004, n=8)
    plan = _plan(precession_deg=1.0, n_precession=12, delta=0.03, sigma_s=0.03)
    seeds = truth[:, None]
    det = fit_detection_model(table, seeds, plan, steps=2)
    calls: list[dict] = []
    real_fit = refine_module.fit_detection_model

    def spy_fit(*args, **kw):
        calls.append(kw)
        return real_fit(*args, **kw)

    monkeypatch.setattr(refine_module, "fit_detection_model", spy_fit)
    refine_orientations_pointprocess(
        table, seeds, plan, detection=det, steps=2, rounds=2,
        fit_kwargs={"steps": 2, **(fit_kw or {})}, **refiner_kw,
    )  # fmt: skip
    assert len(calls) == 1
    chunk, budget = expected
    assert calls[0]["pattern_chunk_size"] == chunk
    default = pp_module.DEFAULT_MAX_WORKING_BYTES
    assert calls[0]["max_working_bytes"] == (default if budget is None else budget)

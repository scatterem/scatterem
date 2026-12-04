import math

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.reconstruction.crystallography.acom.bandwidth import (
    estimate_position_bandwidth,
)
from scatterem.reconstruction.crystallography.acom.match import match_orientations
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation.sampling import random_quaternions


def _calibration_pairs(*, n: int = 2 * 10**4, sigma: float = 0.012):
    generator = torch.Generator().manual_seed(31)
    reference = torch.randn(n, 2, generator=generator)
    bias = torch.tensor([0.004, -0.006])
    residual = sigma * torch.randn(n, 2, generator=generator) + bias
    return reference + residual, reference, bias


def test_estimate_position_bandwidth_recovers_isotropic_scale_and_bias() -> None:
    observed, reference, bias = _calibration_pairs()

    estimate = estimate_position_bandwidth(observed, reference)

    assert estimate.n_samples == len(observed)
    assert estimate.quantile == 0.5
    assert estimate.bias_q == pytest.approx(tuple(bias.tolist()), abs=8e-4)
    assert estimate.sigma_q == pytest.approx(0.012, rel=0.05)


def test_estimate_position_bandwidth_is_robust_to_five_percent_outliers() -> None:
    observed, reference, _ = _calibration_pairs()
    observed[:1000] += torch.tensor([0.4, -0.35])

    estimate = estimate_position_bandwidth(observed, reference)

    assert estimate.sigma_q == pytest.approx(0.012, rel=0.10)


def test_estimate_position_bandwidth_applies_floor_to_zero_residuals() -> None:
    reference = torch.zeros(32, 2)

    estimate = estimate_position_bandwidth(reference, reference, floor_q=0.003)

    assert estimate.sigma_q == 0.003
    assert estimate.bias_q == (0.0, 0.0)


def test_estimate_position_bandwidth_agrees_across_float_dtypes() -> None:
    observed, reference, _ = _calibration_pairs(n=1000)

    single = estimate_position_bandwidth(observed, reference)
    double = estimate_position_bandwidth(observed.double(), reference.double())

    assert single.sigma_q == pytest.approx(double.sigma_q, rel=1e-5)
    assert single.bias_q == pytest.approx(double.bias_q, abs=1e-7)


def test_estimate_position_bandwidth_promotes_half_precision_offline() -> None:
    observed, reference, _ = _calibration_pairs(n=1000)

    estimate = estimate_position_bandwidth(observed.half(), reference.half())

    assert math.isfinite(estimate.sigma_q)
    assert estimate.sigma_q == pytest.approx(0.012, rel=0.06)


@pytest.mark.parametrize(
    ("observed", "reference", "kwargs", "message"),
    [
        (torch.zeros(16, 3), torch.zeros(16, 3), {}, "shape"),
        (torch.zeros(16, 2), torch.zeros(15, 2), {}, "shape"),
        (torch.zeros(16, 2, dtype=torch.int64), torch.zeros(16, 2), {}, "floating"),
        (torch.zeros(16, 2), torch.zeros(16, 2, dtype=torch.int64), {}, "floating"),
        (torch.full((16, 2), math.nan), torch.zeros(16, 2), {}, "finite"),
        (torch.zeros(16, 2), torch.full((16, 2), math.inf), {}, "finite"),
        (torch.zeros(15, 2), torch.zeros(15, 2), {}, "min_samples"),
        (torch.zeros(16, 2), torch.zeros(16, 2), {"quantile": 0.0}, "quantile"),
        (torch.zeros(16, 2), torch.zeros(16, 2), {"quantile": 1.0}, "quantile"),
        (torch.zeros(16, 2), torch.zeros(16, 2), {"floor_q": -1.0}, "floor_q"),
    ],
)
def test_estimate_position_bandwidth_rejects_invalid_inputs(
    observed: torch.Tensor,
    reference: torch.Tensor,
    kwargs: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        estimate_position_bandwidth(observed, reference, **kwargs)


def test_estimated_bandwidth_configures_matching_without_coupling_excitation() -> None:
    phase = _gold_phase()
    truth = random_quaternions(8, seed=3)
    ideal = _synthetic_table(phase, truth)
    noisy = _synthetic_table(phase, truth, noise_q=0.012, seed=72)
    estimate = estimate_position_bandwidth(noisy.qdet, ideal.qdet)
    plan = build_orientation_plan(
        phase,
        WAVELENGTH,
        zone_step_deg=3.0,
        n_gamma=180,
        delta=estimate.sigma_q,
        excitation_cutoff_q=0.08,
    )
    too_narrow = build_orientation_plan(
        phase,
        WAVELENGTH,
        zone_step_deg=3.0,
        n_gamma=180,
        delta=estimate.sigma_q / 10.0,
        excitation_cutoff_q=0.08,
    )

    result = match_orientations(noisy, [plan])
    narrow_result = match_orientations(noisy, [too_narrow])
    error = misorientation_deg_sym(result.quats[:, 0], truth, plan.laue_ops)

    assert (error < 6.0).sum() >= 6
    assert result.corr[:, 0].mean() > narrow_result.corr[:, 0].mean()
    assert plan.delta == estimate.sigma_q
    assert plan.excitation_cutoff_q == too_narrow.excitation_cutoff_q == 0.08

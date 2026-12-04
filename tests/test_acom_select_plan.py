"""Selecting the plan's three acquisition parameters together.

``delta`` was the first (P1-C). Two more turned out to matter just as much
and to be just as dataset-specific: on the AuAgPd nanowire, moving
``sigma_s`` 0.02 -> 0.12 and ``omega`` 0.25 -> 0.75 took explained peaks from
50.0% to 57.9%, while the SAME change cost WS2 3.8 points. They also
interact -- at the wide ``sigma_s`` the previously-best ``delta`` collapses --
so they cannot be chosen one at a time.
"""

import warnings

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table
from test_acom_plan import dense_phase

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom import delta as delta_mod
from scatterem.reconstruction.crystallography.acom.delta import (
    PlanParameters,
    select_delta,
    select_plan_parameters,
)
from scatterem.reconstruction.crystallography.acom.plan import DenseShellWarning
from scatterem.rotation.sampling import random_quaternions


@pytest.fixture(scope="module")
def noisy_gold():
    phase = _gold_phase()
    return phase, _synthetic_table(
        phase, random_quaternions(16, seed=21), noise_q=0.01, seed=2
    )


def test_it_returns_a_point_from_the_grid_and_every_score(noisy_gold) -> None:
    phase, table = noisy_gold
    best, scores = select_plan_parameters(
        table,
        phase,
        WAVELENGTH,
        deltas=(0.03, 0.08),
        sigmas=(0.02, 0.08),
        omegas=(0.25, 0.75),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
    )
    assert isinstance(best, PlanParameters)
    assert len(scores) == 8  # the full product, so interactions are visible
    assert (best.delta, best.sigma_s, best.omega) in scores
    assert scores[(best.delta, best.sigma_s, best.omega)] == max(scores.values())
    assert best.explained == pytest.approx(max(scores.values()))


def test_it_searches_the_product_not_one_axis_at_a_time(noisy_gold) -> None:
    """The interaction is the reason this exists rather than three sweeps."""
    phase, table = noisy_gold
    _, scores = select_plan_parameters(
        table,
        phase,
        WAVELENGTH,
        deltas=(0.03, 0.08),
        sigmas=(0.02, 0.12),
        omegas=(0.25,),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
    )
    deltas_seen = {k[0] for k in scores}
    sigmas_seen = {k[1] for k in scores}
    assert deltas_seen == {0.03, 0.08}
    assert sigmas_seen == {0.02, 0.12}


def test_validation(noisy_gold) -> None:
    phase, table = noisy_gold
    with pytest.raises(ValueError, match="must not be empty"):
        select_plan_parameters(table, phase, WAVELENGTH, deltas=())
    with pytest.raises(ValueError, match="positive"):
        select_plan_parameters(table, phase, WAVELENGTH, deltas=(0.05,), sigmas=(0.0,))
    with pytest.raises(ValueError, match="positive"):
        select_plan_parameters(table, phase, WAVELENGTH, deltas=(0.05,), omegas=(-1.0,))


def test_an_empty_table_scores_zero_everywhere(noisy_gold) -> None:
    from scatterem.data.sparse_bragg import BraggPeakTable

    phase, _ = noisy_gold
    empty = BraggPeakTable.from_peak_list(
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, 2),
        torch.zeros(0),
        scan_shape=(1, 2),
    )
    best, scores = select_plan_parameters(
        empty,
        phase,
        WAVELENGTH,
        deltas=(0.05,),
        sigmas=(0.02,),
        omegas=(0.25,),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
    )
    assert best.explained == 0.0
    assert set(scores.values()) == {0.0}


def test_select_plan_parameters_forwards_shells_and_shell_tol(
    noisy_gold, monkeypatch
) -> None:
    phase, table = noisy_gold
    seen = []
    real = delta_mod.build_orientation_plan

    def spy(*args, **kwargs):
        seen.append((kwargs.get("shells"), kwargs.get("shell_tol")))
        return real(*args, **kwargs)

    monkeypatch.setattr(delta_mod, "build_orientation_plan", spy)
    select_plan_parameters(
        table,
        phase,
        WAVELENGTH,
        deltas=(0.03, 0.08),
        sigmas=(0.02,),
        omegas=(0.25,),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
        shells="grid",
        shell_tol=0.02,
    )
    assert seen == [("grid", 0.02)] * 2
    seen.clear()
    select_plan_parameters(
        table,
        phase,
        WAVELENGTH,
        deltas=(0.05,),
        sigmas=(0.02,),
        omegas=(0.25,),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
    )
    assert seen == [("cluster", 0.01)]


def _dense_table(phase, n=200, seed=0) -> BraggPeakTable:
    g = torch.Generator().manual_seed(seed)
    radii = 0.05 + 0.9 * torch.rand(n, generator=g)
    ang = 6.2831853 * torch.rand(n, generator=g)
    qdet = torch.stack([radii * ang.sin(), radii * ang.cos()], dim=1)
    return BraggPeakTable.from_peak_list(
        torch.zeros(n, dtype=torch.long), qdet, torch.ones(n), scan_shape=(1, 1)
    )


_SEL = dict(zone_step_deg=45.0, n_gamma=30, point_group="mmm")


def test_derived_tol_warns_on_dense_phase() -> None:
    phase = dense_phase()
    table = _dense_table(phase)
    with pytest.warns(DenseShellWarning, match="tol"):
        select_plan_parameters(
            table,
            phase,
            WAVELENGTH,
            deltas=(0.05,),
            sigmas=(0.02,),
            omegas=(0.25,),
            shells="grid",
            **_SEL,
        )
    with pytest.warns(DenseShellWarning, match="tol"):
        select_delta(
            table, phase, WAVELENGTH, candidates=(0.05,), shells="grid", **_SEL
        )
    # an explicit tol is the user's decision, so it is not second-guessed
    with warnings.catch_warnings():
        warnings.simplefilter("error", DenseShellWarning)
        select_delta(
            table,
            phase,
            WAVELENGTH,
            candidates=(0.05,),
            tol=0.002,
            shells="grid",
            **_SEL,
        )


def test_derived_tol_does_not_warn_on_fcc(noisy_gold) -> None:
    phase, table = noisy_gold
    with warnings.catch_warnings():
        warnings.simplefilter("error", DenseShellWarning)
        select_plan_parameters(
            table,
            phase,
            WAVELENGTH,
            deltas=(0.05,),
            sigmas=(0.02,),
            omegas=(0.25,),
            zone_step_deg=12.0,
            n_gamma=60,
        )

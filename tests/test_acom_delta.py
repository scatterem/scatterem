"""Choosing the correlation kernel width from the measurement.

``delta`` cannot be derived from the structure alone: on the two benchmark
datasets the working value is 2.7x the measured radial scatter on Au and
~15x on WS2, and ``0.5 * smallest shell gap`` lands below the noise on both.
What does work is scoring candidates by the fraction of measured peaks the
resulting solution explains, which is what :func:`select_delta` does.
"""

import math

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table

from scatterem.reconstruction.crystallography.acom.delta import (
    explained_peak_fraction,
    select_delta,
)
from scatterem.rotation.sampling import random_quaternions


@pytest.fixture(scope="module")
def noisy_gold():
    """Au patterns whose peak positions carry a known radial scatter."""
    phase = _gold_phase()
    quats = random_quaternions(24, seed=17)
    noise = 0.01
    table = _synthetic_table(phase, quats, noise_q=noise, seed=3)
    return phase, table, noise


def test_explained_fraction_is_a_fraction(noisy_gold) -> None:
    phase, table, _ = noisy_gold
    frac = explained_peak_fraction(
        table, phase, WAVELENGTH, delta=0.05, zone_step_deg=12.0, n_gamma=60, tol=0.05
    )
    assert 0.0 <= frac <= 1.0


def test_a_kernel_under_the_noise_explains_less(noisy_gold) -> None:
    """The failure the falsified auto-rule walked into, in miniature."""
    phase, table, noise = noisy_gold
    kw = dict(zone_step_deg=12.0, n_gamma=60, tol=0.05)
    under = explained_peak_fraction(table, phase, WAVELENGTH, delta=noise / 4, **kw)
    matched = explained_peak_fraction(table, phase, WAVELENGTH, delta=4 * noise, **kw)
    assert matched > under


def test_select_delta_rejects_a_kernel_under_the_noise(noisy_gold) -> None:
    phase, table, noise = noisy_gold
    best, scores = select_delta(
        table,
        phase,
        WAVELENGTH,
        candidates=(noise / 4, noise, 4 * noise, 8 * noise),
        zone_step_deg=12.0,
        n_gamma=60,
        tol=0.05,
    )
    assert best > noise / 4
    assert set(scores) == {noise / 4, noise, 4 * noise, 8 * noise}
    assert best == max(scores, key=lambda d: scores[d])


def test_select_delta_validates_its_candidates(noisy_gold) -> None:
    phase, table, _ = noisy_gold
    with pytest.raises(ValueError, match="candidates"):
        select_delta(table, phase, WAVELENGTH, candidates=())
    with pytest.raises(ValueError, match="positive"):
        select_delta(table, phase, WAVELENGTH, candidates=(0.0, 0.05))
    with pytest.raises(ValueError, match="positive"):
        select_delta(table, phase, WAVELENGTH, candidates=(0.05,), tol=-1.0)


def test_radial_scatter_recovers_a_known_noise(noisy_gold) -> None:
    from scatterem.reconstruction.crystallography.acom.delta import radial_scatter

    phase, table, noise = noisy_gold
    # the injected noise is isotropic in (qy,qx); its radial component has the
    # same scale, so a normalised MAD should land within a factor of ~2
    got = radial_scatter(table, phase)
    assert math.isfinite(got)
    assert 0.3 * noise < got < 3.0 * noise


def test_explained_fraction_counts_every_measured_peak(noisy_gold) -> None:
    """A tolerance larger than the detector explains everything, and 0 nothing."""
    phase, table, _ = noisy_gold
    kw = dict(zone_step_deg=12.0, n_gamma=60, delta=0.05)
    assert explained_peak_fraction(table, phase, WAVELENGTH, tol=1e6, **kw) == 1.0
    assert explained_peak_fraction(table, phase, WAVELENGTH, tol=1e-12, **kw) == 0.0


def test_empty_table_explains_nothing() -> None:
    from scatterem.data.sparse_bragg import BraggPeakTable

    phase = _gold_phase()
    empty = BraggPeakTable.from_peak_list(
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, 2),
        torch.zeros(0),
        scan_shape=(1, 2),
    )
    assert (
        explained_peak_fraction(
            empty,
            phase,
            WAVELENGTH,
            delta=0.05,
            zone_step_deg=12.0,
            n_gamma=60,
            tol=0.05,
        )
        == 0.0
    )


@pytest.mark.gpu
def test_scoring_accepts_a_cuda_table_with_a_cpu_phase(noisy_gold) -> None:
    """The combination the plan and the matcher already accept.

    ``build_orientation_plan`` and ``match_orientations`` both take a CUDA
    table against a CPU phase, so the scoring pass must too: the matched
    quaternions follow the table while the reflections stay on the CPU.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    phase, table, _ = noisy_gold
    kw = dict(zone_step_deg=12.0, n_gamma=60, tol=0.05, num_matches=1)

    on_cpu = explained_peak_fraction(table, phase, WAVELENGTH, delta=0.05, **kw)
    mixed = explained_peak_fraction(
        table.to("cuda"), phase, WAVELENGTH, delta=0.05, **kw
    )
    assert mixed == pytest.approx(on_cpu, abs=0.02)


def test_nearest_shell_search_equals_the_dense_minimum() -> None:
    # radial_scatter finds each peak's nearest shell by a binary search, so
    # its memory is linear in the peak count. The result must equal the dense
    # (peaks, shells) minimum, with exact hits, exact midpoints and radii
    # outside the shell range.
    from scatterem.reconstruction.crystallography.acom.delta import _nearest_shell

    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        m = int(torch.randint(1, 40, (1,), generator=gen))
        raw = torch.rand(m, generator=gen, dtype=torch.float64) * 2.0
        shells = torch.unique(torch.round(raw * 1e4) / 1e4)
        radii = torch.rand(2000, generator=gen, dtype=torch.float64) * 2.5
        radii = torch.cat([radii, shells, 0.5 * (shells[:-1] + shells[1:])])
        dense = (radii[:, None] - shells[None, :]).abs().min(dim=1)
        residual, index = _nearest_shell(radii, shells)
        assert torch.equal(residual, dense.values)
        assert torch.equal(index, dense.indices)

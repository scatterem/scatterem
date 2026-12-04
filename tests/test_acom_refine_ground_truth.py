"""Refinement must not walk away from an orientation that is already correct.

On noise-free kinematic patterns the generating orientation is the answer, so
a refiner seeded there has nothing to gain by moving. ``refine_orientations``
does move: its objective ``num / sqrt(sum_m w_g^2)`` normalises by a quantity
that depends on the orientation being fitted, so tilting off the zone axis
de-excites template reflections and shrinks the normaliser faster than it
loses peak overlap. The bias grows as the relrod shortens, which is why the
20 A fixture in ``test_acom_refine`` does not expose it and a 50 A one does.
"""

import math

import torch
from test_acom_match import WAVELENGTH, _gold_phase
from test_acom_mixture import _seeds

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom.mixture import (
    refine_orientation_mixtures,
)
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation import quaternion
from scatterem.simulation.kinematic.kinematics import kinematic_peaks

THICKNESS_A = 50.0
# The plan's excitation envelope exp(-s^2 / 2 sigma_s^2) matched to the
# fixture's relrod: sinc^2(t s) ~ exp(-(pi t s)^2 / 3), so sigma_s =
# sqrt(3/2) / (pi t) (0.0078 1/A at 50 A). The refiner scores against the
# plan's model, so a plan that describes the data is what "the generating
# orientation is the answer" requires; the library default 0.02 describes a
# ~20 A foil and puts the optimum elsewhere.
SIGMA_S = math.sqrt(1.5) / (math.pi * THICKNESS_A)
TILT_DEG = 0.3
N_PATTERNS = 12


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    u = axis / axis.norm(dim=1, keepdim=True)
    k = torch.zeros(u.shape[0], 3, 3, dtype=torch.float64)
    k[:, 0, 1], k[:, 0, 2] = -u[:, 2], u[:, 1]
    k[:, 1, 0], k[:, 1, 2] = u[:, 2], -u[:, 0]
    k[:, 2, 0], k[:, 2, 1] = -u[:, 1], u[:, 0]
    eye = torch.eye(3, dtype=torch.float64).expand_as(k)
    s = torch.sin(angle)[:, None, None]
    c = torch.cos(angle)[:, None, None]
    return eye + s * k + (1 - c) * (k @ k)


def _zone_axis_quats(plan, n: int, seed: int) -> torch.Tensor:
    """Crystal->lab orientations near zone axes, tilted just off the grid.

    A uniformly random orientation excites almost nothing at this thickness,
    so the indexable case -- and the one the benchmark scans -- is a zone axis
    with a free in-plane angle.
    """
    gen = torch.Generator().manual_seed(seed)
    r0 = plan.rotations[torch.randint(plan.rotations.shape[0], (n,), generator=gen)]
    gamma = torch.rand(n, generator=gen, dtype=torch.float64) * 2 * math.pi
    spin = _axis_angle(
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64).expand(n, 3).contiguous(),
        gamma,
    )
    tilt = _axis_angle(
        torch.randn(n, 3, generator=gen, dtype=torch.float64),
        torch.full((n,), math.radians(TILT_DEG), dtype=torch.float64),
    )
    return quaternion.from_matrix(tilt @ spin @ r0.to(torch.float64)).float()


def _table_at_thickness(phase, quats, thickness: float) -> BraggPeakTable:
    """Peak lists of the excited reflections only, at a chosen foil thickness."""
    n = len(quats)
    r = quaternion.to_matrix(quats.double())
    qdet, intensity = kinematic_peaks(
        r,
        phase,
        torch.full((n,), thickness, dtype=torch.float64),
        torch.ones(n, dtype=torch.float64),
        WAVELENGTH,
    )
    rows, qs, ints = [], [], []
    for b in range(n):
        keep = intensity[b] > 1e-12
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(qdet[b, keep].float())
        ints.append(intensity[b, keep].float())
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, n)
    )


def test_mixture_refinement_holds_a_correct_orientation() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(
        phase, WAVELENGTH, zone_step_deg=6.0, n_gamma=180, sigma_s=SIGMA_S
    )
    truth = _zone_axis_quats(plan, N_PATTERNS, seed=0)
    table = _table_at_thickness(phase, truth, THICKNESS_A)

    seeds = truth[:, None, :].to(table.qdet.dtype).clone()
    phase_id = torch.zeros(seeds.shape[:2], dtype=torch.int64)
    result = refine_orientation_mixtures(
        table, _seeds(seeds, phase_id), [plan], delta=0.08
    )

    drift = misorientation_deg_sym(
        result.quats[:, 0].float(), truth, laue_group("m-3m")
    )
    # rejected patterns return their seeds untouched, which here IS the truth,
    # so only accepted patterns test the refinement itself
    accepted = result.accepted.bool()
    assert bool(accepted.any())
    assert float(drift[accepted].max()) < 0.5


def test_mixture_refinement_holds_both_grains_of_an_overlapped_pattern() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(
        phase, WAVELENGTH, zone_step_deg=6.0, n_gamma=180, sigma_s=SIGMA_S
    )
    truth_a = _zone_axis_quats(plan, N_PATTERNS, seed=0)
    truth_b = _zone_axis_quats(plan, N_PATTERNS, seed=1)

    table_a = _table_at_thickness(phase, truth_a, THICKNESS_A)
    table_b = _table_at_thickness(phase, truth_b, THICKNESS_A)
    table = _sum_tables(table_a, table_b)

    seeds = torch.stack([truth_a, truth_b], dim=1).to(table.qdet.dtype).clone()
    phase_id = torch.zeros(seeds.shape[:2], dtype=torch.int64)
    result = refine_orientation_mixtures(
        table, _seeds(seeds, phase_id), [plan], delta=0.08
    )

    ops = laue_group("m-3m")
    accepted = result.accepted.bool()
    assert bool(accepted.any())
    for k, truth in enumerate((truth_a, truth_b)):
        drift = misorientation_deg_sym(result.quats[:, k].float(), truth, ops)
        assert float(drift[accepted].median()) < 0.5


def _sum_tables(first: BraggPeakTable, second: BraggPeakTable) -> BraggPeakTable:
    """One pattern per scan position holding both tables' peaks."""
    n = len(first)
    rows, qs, ints = [], [], []
    for b in range(n):
        for table in (first, second):
            i0, i1 = int(table.offsets[b]), int(table.offsets[b + 1])
            rows.append(torch.full((i1 - i0,), b, dtype=torch.long))
            qs.append(table.qdet[i0:i1])
            ints.append(table.intensity[i0:i1])
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, n)
    )

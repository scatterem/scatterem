import numpy as np
import torch

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom import OrientationResult
from scatterem.reconstruction.crystallography.acom.match import match_orientations
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions
from scatterem.simulation.builders.lattice import structure_from_arrays
from scatterem.simulation.kinematic.kinematics import kinematic_peaks
from scatterem.simulation.kinematic.phases import make_phase

WAVELENGTH = 0.0197  # 300 kV, Angstrom

_FCC_FRAC = np.array(
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
)


def _gold_phase():
    structure = structure_from_arrays(_FCC_FRAC, [79] * 4, [4.0782] * 3, title="Au")
    return make_phase(structure, eV=300e3, q_max=1.5, name="Au")


def _synthetic_table(
    phase, quats, *, noise_q: float = 0.0, seed: int = 0, beam_dirs=None
):
    """Peak lists for known orientations via the existing kinematic engine."""
    r = quaternion.to_matrix(quats)  # (B,3,3) crystal->lab
    n = len(quats)
    qdet, intensity = kinematic_peaks(
        r,
        phase,
        thickness=torch.full((n,), 20.0),
        weight=torch.ones(n),
        wavelength=WAVELENGTH,
        beam_dirs=beam_dirs,
    )  # (B,M,2), (B,M); zero-intensity rows are padding
    g = torch.Generator().manual_seed(seed)
    rows, qs, ints = [], [], []
    for b in range(n):
        keep = intensity[b] > 1e-6 * intensity[b].max()
        q = qdet[b, keep]
        if noise_q > 0:
            q = q + noise_q * torch.randn(q.shape, generator=g)
        rows.append(torch.full((int(keep.sum()),), b, dtype=torch.long))
        qs.append(q)
        ints.append(intensity[b, keep])
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), scan_shape=(1, n)
    )


def _with_direct_beam(table: BraggPeakTable, factor: float = 100.0) -> BraggPeakTable:
    """Append a q = 0 peak ``factor`` times the brightest peak to every pattern.

    Detectors report the direct beam and it outshines every disk; the stable
    CSR sort puts it last in each pattern.
    """
    n = len(table)
    beam = factor * float(table.intensity.max())
    return BraggPeakTable.from_peak_list(
        torch.cat([table.scan_index_per_peak(), torch.arange(n)]),
        torch.cat([table.qdet, torch.zeros(n, 2, dtype=table.qdet.dtype)]),
        torch.cat([table.intensity, torch.full((n,), beam)]),
        scan_shape=tuple(table.scan_shape),
    )


def test_round_trip_random_orientations() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=2.0, n_gamma=360)
    quats = random_quaternions(16, seed=3)
    table = _synthetic_table(phase, quats)
    result = match_orientations(table, [plan])
    ops = laue_group("m-3m")
    mis = misorientation_deg_sym(result.quats[:, 0], quats, ops)
    # coarse match must land within ~2x the zone grid step for >= 14/16
    assert (mis < 4.0).float().sum() >= 14
    assert result.corr.shape == (16, 1)
    assert result.reliability.shape == (16,)


def test_round_trip_with_position_noise() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=2.0, n_gamma=360)
    quats = random_quaternions(8, seed=5)
    table = _synthetic_table(phase, quats, noise_q=0.005)
    result = match_orientations(table, [plan])
    ops = laue_group("m-3m")
    mis = misorientation_deg_sym(result.quats[:, 0], quats, ops)
    assert (mis < 5.0).float().sum() >= 6


def test_empty_pattern_returns_zero_corr() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=4.0, n_gamma=180)
    table = BraggPeakTable.from_peak_list(
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, 2),
        torch.zeros(0),
        scan_shape=(1, 1),
    )
    result = match_orientations(table, [plan])
    assert result.corr[0, 0].item() == 0.0


def test_reliability_higher_for_clean_patterns_than_random_peaks() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=2.0, n_gamma=360)
    quats = random_quaternions(8, seed=11)
    clean = match_orientations(_synthetic_table(phase, quats), [plan])
    g = torch.Generator().manual_seed(1)
    n_fake = 20 * 8
    qdet = 1.2 * (torch.rand(n_fake, 2, generator=g) - 0.5)
    junk_table = BraggPeakTable.from_peak_list(
        torch.arange(8).repeat_interleave(20),
        qdet,
        torch.ones(n_fake),
        scan_shape=(1, 8),
    )
    junk = match_orientations(junk_table, [plan])
    assert clean.reliability.median() > junk.reliability.median()


def test_multi_phase_picks_generating_phase() -> None:
    au = _gold_phase()
    # bcc Fe: genuinely different geometry -> should lose to Au on Au data
    fe = make_phase(
        structure_from_arrays(
            np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), [26, 26], [2.856] * 3
        ),
        eV=300e3,
        q_max=1.5,
        name="Fe",
    )
    plans = [
        build_orientation_plan(p, WAVELENGTH, zone_step_deg=3.0, n_gamma=180)
        for p in (au, fe)
    ]
    quats = random_quaternions(8, seed=21)
    result = match_orientations(_synthetic_table(au, quats), plans)
    assert (result.phase_id[:, 0] == 0).float().mean() >= 0.75


def test_two_overlapping_orientations_both_found() -> None:
    phase = _gold_phase()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=2.0, n_gamma=360)
    qa = random_quaternions(4, seed=31)
    qb = random_quaternions(4, seed=32)
    ta = _synthetic_table(phase, qa)
    tb = _synthetic_table(phase, qb)
    merged = BraggPeakTable.from_peak_list(
        torch.cat([ta.scan_index_per_peak(), tb.scan_index_per_peak()]),
        torch.cat([ta.qdet, tb.qdet]),
        torch.cat([ta.intensity, tb.intensity]),
        scan_shape=(1, 4),
    )
    result = match_orientations(merged, [plan], num_matches=2)
    assert result.quats.shape == (4, 2, 4)
    ops = laue_group("m-3m")
    found = 0
    for b in range(4):
        m_a = misorientation_deg_sym(result.quats[b], qa[b].expand(2, 4), ops).min()
        m_b = misorientation_deg_sym(result.quats[b], qb[b].expand(2, 4), ops).min()
        if m_a < 4.0 and m_b < 4.0:
            found += 1
    assert found >= 3


def test_multi_match_deletes_with_the_winning_phase_plan() -> None:
    # Ti patterns matched against [Au, Ti]: the peaks Ti explained must be
    # deleted with Ti's templates, not with the first plan's (Au), or the
    # second pass finds the same Ti orientation again.
    from test_acom_phase import _titanium_phase

    au, ti = _gold_phase(), _titanium_phase()
    plan_au = build_orientation_plan(
        au, WAVELENGTH, point_group="m-3m", zone_step_deg=3.0, n_gamma=180
    )
    plan_ti = build_orientation_plan(
        ti, WAVELENGTH, point_group="6/mmm", zone_step_deg=3.0, n_gamma=180
    )
    # two Ti grains per pattern: deleting the first match with Ti's own
    # template removes that grain completely, so a single-grain pattern would
    # leave nothing (an all-zero pattern ties every plan, and ties go to the
    # lowest plan index by design) -- the second grain is what a correct
    # deletion must expose
    quats = random_quaternions(4, seed=61)
    first = _synthetic_table(ti, quats)
    second = _synthetic_table(ti, random_quaternions(4, seed=62))
    table = BraggPeakTable.from_peak_list(
        torch.cat([first.scan_index_per_peak(), second.scan_index_per_peak()]),
        torch.cat([first.qdet, second.qdet]),
        torch.cat([first.intensity, 0.5 * second.intensity]),
        scan_shape=(1, 4),
    )
    au_first = match_orientations(table, [plan_au, plan_ti], num_matches=2)
    ti_first = match_orientations(table, [plan_ti, plan_au], num_matches=2)

    # neither pass may depend on the order of the plans
    assert torch.equal(au_first.quats, ti_first.quats)
    assert torch.equal(au_first.corr, ti_first.corr)
    assert torch.equal(au_first.phase_id, 1 - ti_first.phase_id)
    assert (au_first.phase_id[:, 0] == 1).all(), au_first.phase_id
    # Deleting with Au's templates left Ti's peaks in place and the second
    # pass returned the first orientation exactly (0 degrees). A second Ti
    # match must be a different orientation: more than a third of the 3-degree
    # zone grid away. (A neighbouring orientation found on the leftover,
    # partly attenuated peaks, 3-5 degrees off, is not this defect.)
    same_phase = 0
    for b in range(len(quats)):
        if int(au_first.phase_id[b, 1]) != 1:
            continue  # a different phase is a different match
        same_phase += 1
        mis = misorientation_deg_sym(
            au_first.quats[b, :1], au_first.quats[b, 1:], plan_ti.laue_ops
        )
        assert float(mis) > 1.0, (b, float(mis))
    assert same_phase >= 1




def _hand_result(reliability) -> OrientationResult:
    """Four positions on a (2, 2) scan, two matches each."""
    corr = torch.tensor([[0.9, 0.1], [0.05, 0.0], [0.4, 0.3], [-1.0, -2.0]])
    quats = torch.zeros(4, 2, 4)
    quats[..., 0] = 1.0
    phase_id = torch.tensor([[0, 1], [1, 0], [1, 1], [0, 0]])
    return OrientationResult(
        quats=quats,
        corr=corr,
        reliability=reliability,
        phase_id=phase_id,
        mirror=torch.zeros(4, 2, dtype=torch.bool),
        scan_shape=(2, 2),
    )







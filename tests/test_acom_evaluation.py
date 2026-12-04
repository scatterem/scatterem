"""Independent contracts for ACOM prediction and orientation-set metrics."""

import itertools
import math

import pytest
import torch

from scatterem.crystal.symmetry import laue_group
from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom.evaluation import (
    _maximum_cardinality_assignment,
    _rates,
    match_orientation_sets,
    peak_support,
)
from scatterem.rotation import quaternion


def _table(rows, qdet, scan_shape=(1, 4)):
    return BraggPeakTable.from_peak_list(
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(qdet, dtype=torch.float32).reshape(-1, 2),
        torch.ones(len(rows)),
        scan_shape=scan_shape,
    )


def _zquat(deg: float, *, dtype=torch.float32):
    half = math.radians(deg) / 2.0
    return torch.tensor([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=dtype)


def test_peak_support_keeps_directional_denominators_and_empty_cases() -> None:
    measured = _table([0, 0, 1], [[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    predicted = _table(
        [0, 0, 0, 2],
        [[0.1, 0.0], [1.25, 0.0], [3.0, 0.0], [2.0, 2.0]],
    )

    result = peak_support(measured, predicted, tolerance=0.25)

    torch.testing.assert_close(
        result.measured_min_distance, torch.tensor([0.1, 0.25, torch.inf])
    )
    torch.testing.assert_close(
        result.predicted_min_distance, torch.tensor([0.1, 0.25, 2.0, torch.inf])
    )
    assert result.measured_supported.tolist() == [True, True, False]
    assert result.predicted_supported.tolist() == [True, True, False, False]
    assert result.measured_count.tolist() == [2, 1, 0, 0]
    assert result.predicted_count.tolist() == [3, 0, 1, 0]
    torch.testing.assert_close(result.measured_recall[:2], torch.tensor([1.0, 0.0]))
    assert torch.isnan(result.measured_recall[2:]).all()
    torch.testing.assert_close(
        result.prediction_support[[0, 2]], torch.tensor([2.0 / 3.0, 0.0])
    )
    assert torch.isnan(result.prediction_support[[1, 3]]).all()


@pytest.mark.parametrize("tolerance", [0.0, -0.1, float("nan"), float("inf")])
def test_peak_support_rejects_nonpositive_or_nonfinite_tolerance(tolerance) -> None:
    table = _table([], [], scan_shape=(1, 1))
    with pytest.raises(ValueError, match="tolerance"):
        peak_support(table, table, tolerance=tolerance)


def test_peak_support_rejects_different_scan_shapes() -> None:
    with pytest.raises(ValueError, match="scan_shape"):
        peak_support(
            _table([], [], scan_shape=(1, 1)),
            _table([], [], scan_shape=(1, 2)),
            tolerance=0.1,
        )


def test_peak_support_rejects_mixed_devices_and_dtypes() -> None:
    measured = _table([], [], scan_shape=(1, 1))
    predicted = _table([], [], scan_shape=(1, 1))
    predicted.qdet = predicted.qdet.to("meta")
    with pytest.raises(ValueError, match="device"):
        peak_support(measured, predicted, tolerance=0.1)

    predicted.qdet = torch.zeros(0, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="dtype"):
        peak_support(measured, predicted, tolerance=0.1)


@pytest.mark.parametrize("which", ["measured", "predicted"])
def test_peak_support_rejects_nonfinite_coordinates(which) -> None:
    measured = _table([0], [[0.0, 0.0]], scan_shape=(1, 1))
    predicted = _table([0], [[0.0, 0.0]], scan_shape=(1, 1))
    table = measured if which == "measured" else predicted
    table.qdet[0, 0] = torch.nan
    with pytest.raises(ValueError, match=rf"{which}.*finite"):
        peak_support(measured, predicted, tolerance=0.1)


def test_rate_helper_uses_the_declared_result_dtype() -> None:
    rate = _rates(
        torch.tensor([True, False, False]),
        torch.tensor([3]),
        torch.tensor([0, 3]),
        dtype=torch.float64,
    )
    assert rate.dtype == torch.float64
    assert rate.item() == 1.0 / 3.0


def test_set_matching_is_phase_aware_permutation_invariant_and_counts_absence() -> None:
    predicted = torch.stack(
        [
            torch.stack([_zquat(91), _zquat(2), _zquat(180)]),
            torch.stack([_zquat(1), _zquat(0), _zquat(0)]),
        ]
    )
    predicted_phase = torch.tensor([[1, 0, 0], [0, -1, -1]])
    reference = torch.stack(
        [
            torch.stack([_zquat(0), _zquat(90)]),
            torch.stack([_zquat(0), _zquat(30)]),
        ]
    )
    reference_phase = torch.tensor([[0, 1], [0, 0]])
    ops = [torch.eye(3, dtype=torch.float64)[None]] * 2

    result = match_orientation_sets(
        predicted,
        predicted_phase,
        reference,
        reference_phase,
        ops,
        max_error_deg=5.0,
    )

    assert result.prediction_for_reference.tolist() == [[1, 0], [0, -1]]
    torch.testing.assert_close(
        result.error_deg[0], torch.tensor([2.0, 1.0]), atol=2e-3, rtol=0
    )
    assert result.matched.tolist() == [[True, True], [True, False]]
    assert result.reference_count.tolist() == [2, 2]
    assert result.prediction_count.tolist() == [3, 1]
    assert result.matched_count.tolist() == [2, 1]
    assert result.missed_count.tolist() == [0, 1]
    assert result.spurious_count.tolist() == [1, 0]
    assert torch.isnan(result.error_deg[1, 1])


def test_set_matching_recognizes_crystal_side_symmetry() -> None:
    ops = laue_group("m-3m")
    r = torch.tensor(
        [[0.36, -0.48, 0.8], [0.8, 0.6, 0.0], [-0.48, 0.64, 0.6]],
        dtype=torch.float64,
    )
    q1 = quaternion.from_matrix(r.float())
    q2 = quaternion.from_matrix((r @ ops[7]).float())
    result = match_orientation_sets(
        q1.reshape(1, 1, 4),
        torch.tensor([[0]]),
        q2.reshape(1, 1, 4),
        torch.tensor([[0]]),
        [ops],
        max_error_deg=0.01,
    )
    assert result.matched.item()
    assert result.error_deg.item() < 1e-3


def test_assignment_maximizes_cardinality_before_minimizing_angle() -> None:
    # Greedy selection takes (0, 0) and strands row 1. The only two-pair
    # assignment is (0, 1), (1, 0), and cardinality must win despite its cost.
    cost = torch.tensor([[0.01, 4.0], [4.0, 99.0]], dtype=torch.float64)
    feasible = torch.tensor([[True, True], [True, False]])
    rows, cols = _maximum_cardinality_assignment(cost, feasible, max_error_deg=5.0)
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 1), (1, 0)]


def test_assignment_matches_exhaustive_oracle_for_three_by_three() -> None:
    cost = torch.tensor(
        [[0.2, 2.0, 4.0], [1.0, 0.3, 3.0], [4.0, 0.5, 0.4]],
        dtype=torch.float64,
    )
    feasible = torch.tensor(
        [[True, True, False], [True, True, True], [False, True, True]]
    )
    rows, cols = _maximum_cardinality_assignment(cost, feasible, max_error_deg=5.0)
    got = {int(r): int(c) for r, c in zip(rows, cols, strict=True)}

    candidates = []
    for perm in itertools.permutations(range(3)):
        if all(bool(feasible[r, c]) for r, c in enumerate(perm)):
            candidates.append(
                (sum(float(cost[r, c]) for r, c in enumerate(perm)), perm)
            )
    expected = min(candidates)[1]
    assert got == dict(enumerate(expected))


def test_assignment_handles_an_empty_side() -> None:
    rows, cols = _maximum_cardinality_assignment(
        torch.empty(0, 2), torch.empty(0, 2, dtype=torch.bool), max_error_deg=5.0
    )
    assert rows.numel() == cols.numel() == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("predicted_shape", "predicted_quats"),
        ("phase_shape", "predicted_phase_id"),
        ("reference_phase_shape", "reference_phase_id"),
        ("pattern_count", "pattern count"),
        ("phase_range", "phase_id"),
        ("threshold", "max_error_deg"),
        ("dtype", "floating"),
        ("reference_dtype", "same dtype"),
        ("device", "same device"),
        ("float_phase", "integer dtype"),
        ("bool_phase", "integer dtype"),
        ("empty_ops", "at least one phase"),
        ("ops_shape", "shape"),
        ("ops_not_tensor", "Tensor"),
        ("ops_nonfinite", "finite"),
        ("active_nonfinite", "finite"),
    ],
)
def test_set_matching_validates_contract(change, message) -> None:
    pq = _zquat(0).reshape(1, 1, 4)
    pp = torch.tensor([[0]])
    rq = pq.clone()
    rp = pp.clone()
    threshold = 5.0
    if change == "predicted_shape":
        pq = pq[..., :3]
    elif change == "phase_shape":
        pp = torch.tensor([0])
    elif change == "reference_phase_shape":
        rp = torch.tensor([0])
    elif change == "pattern_count":
        rq = rq.expand(2, 1, 4)
        rp = rp.expand(2, 1)
    elif change == "phase_range":
        pp = torch.tensor([[2]])
    elif change == "threshold":
        threshold = 0.0
    elif change == "dtype":
        pq = torch.ones(1, 1, 4, dtype=torch.int64)
    elif change == "reference_dtype":
        rq = rq.double()
    elif change == "device":
        rq = rq.to("meta")
    elif change == "float_phase":
        pp = pp.float()
    elif change == "bool_phase":
        pp = pp.bool()
    elif change == "empty_ops":
        pass
    elif change == "ops_shape":
        pass
    elif change == "ops_nonfinite":
        pass
    elif change == "active_nonfinite":
        pq[0, 0, 0] = torch.nan
    ops = [torch.eye(3, dtype=torch.float64)[None]]
    if change == "empty_ops":
        ops = []
    elif change == "ops_shape":
        ops = [torch.eye(2, dtype=torch.float64)[None]]
    elif change == "ops_not_tensor":
        ops = [[[1.0]]]
    elif change == "ops_nonfinite":
        bad = torch.eye(3, dtype=torch.float64)[None]
        bad[0, 0, 0] = torch.nan
        ops = [bad]
    with pytest.raises(ValueError, match=message):
        match_orientation_sets(
            pq,
            pp,
            rq,
            rp,
            ops,
            max_error_deg=threshold,
        )


def test_set_matching_empty_sets_return_nan_errors_and_zero_counts() -> None:
    q = torch.zeros(2, 3, 4)
    phases = torch.full((2, 3), -1)
    result = match_orientation_sets(
        q,
        phases,
        q,
        phases,
        [torch.eye(3, dtype=torch.float64)[None]],
        max_error_deg=5.0,
    )
    assert (result.prediction_for_reference == -1).all()
    assert torch.isnan(result.error_deg).all()
    assert result.matched_count.tolist() == [0, 0]
    assert result.missed_count.tolist() == [0, 0]
    assert result.spurious_count.tolist() == [0, 0]


def test_set_matching_ignores_padding_quaternions_but_rejects_zero_active() -> None:
    predicted = torch.stack([_zquat(0), torch.full((4,), torch.nan)]).reshape(1, 2, 4)
    phases = torch.tensor([[0, -1]])
    result = match_orientation_sets(
        predicted,
        phases,
        _zquat(0).reshape(1, 1, 4),
        torch.tensor([[0]]),
        [torch.eye(3, dtype=torch.float64)[None]],
        max_error_deg=1.0,
    )
    assert result.matched_count.item() == 1

    predicted[0, 0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        match_orientation_sets(
            predicted,
            phases,
            _zquat(0).reshape(1, 1, 4),
            torch.tensor([[0]]),
            [torch.eye(3, dtype=torch.float64)[None]],
            max_error_deg=1.0,
        )


@pytest.mark.parametrize(
    "ops",
    [
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))[None],
        torch.diag(torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64))[None],
    ],
)
def test_set_matching_rejects_empty_or_improper_symmetry_tables(ops) -> None:
    with pytest.raises(ValueError, match="symmetry_ops"):
        match_orientation_sets(
            _zquat(0).reshape(1, 1, 4),
            torch.tensor([[0]]),
            _zquat(0).reshape(1, 1, 4),
            torch.tensor([[0]]),
            [ops],
            max_error_deg=1.0,
        )


def test_set_matching_preserves_float64_error_dtype() -> None:
    q = _zquat(0, dtype=torch.float64).reshape(1, 1, 4)
    result = match_orientation_sets(
        q,
        torch.tensor([[0]]),
        q,
        torch.tensor([[0]]),
        [torch.eye(3, dtype=torch.float64)[None]],
        max_error_deg=1.0,
    )
    assert result.error_deg.dtype == torch.float64


def test_set_matching_accepts_float32_symmetry_operators() -> None:
    q = _zquat(0).reshape(1, 1, 4)
    result = match_orientation_sets(
        q,
        torch.tensor([[0]]),
        q,
        torch.tensor([[0]]),
        [torch.eye(3)[None]],
        max_error_deg=1.0,
    )
    assert result.matched.item()
    assert result.error_deg.dtype == torch.float32
    assert result.error_deg.item() == 0.0


def test_set_matching_validates_float16_cpu_symmetry_operators() -> None:
    q = _zquat(0).reshape(1, 1, 4)
    result = match_orientation_sets(
        q,
        torch.tensor([[0]]),
        q,
        torch.tensor([[0]]),
        [torch.eye(3, dtype=torch.float16)[None]],
        max_error_deg=1.0,
    )
    assert result.matched.item()

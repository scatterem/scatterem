"""2D grain segmentation and boundary lengths of ``acom.grain_map``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom.grain_map import (
    TwistLink,
    boundary_lengths,
    segment_orientation_map,
)
from scatterem.rotation import quaternion

LINK = TwistLink(
    (1.0, 1.0, 1.0), (0.0, 1.0, -1.0), max_twist_deg=1.0, max_tilt_deg=20.0
)


def _q(axis, deg):
    ax = torch.tensor([axis], dtype=torch.float64)
    return quaternion.from_axis_angle(
        ax, torch.tensor([math.radians(deg)], dtype=torch.float64)
    )[0]


def _fibre(twist_deg, tilt_deg=0.0, tilt_axis=(1.0, 0.0, 0.0)):
    """[111] along z, then a twist about z and a tilt about ``tilt_axis``."""
    align = _q((1.0, -1.0, 0.0), math.degrees(math.acos(1 / math.sqrt(3))))
    q = quaternion.multiply(_q((0.0, 0.0, 1.0), twist_deg)[None], align[None])
    return quaternion.multiply(_q(tilt_axis, tilt_deg)[None], q)[0]


def _map(rows):
    return torch.stack([torch.stack(r) for r in rows])


def test_two_grains_split_by_misorientation():
    a, b = _fibre(0.0), _fibre(30.0)
    q = _map([[a, a, b, b], [a, a, b, b]])
    lab = segment_orientation_map(q, np.ones((2, 4), bool), laue_group("m-3"))
    np.testing.assert_array_equal(lab, [[0, 0, 1, 1], [0, 0, 1, 1]])


def test_invalid_positions_are_minus_one_and_break_connectivity():
    a = _fibre(0.0)
    q = _map([[a, a, a]])
    lab = segment_orientation_map(q, np.array([[True, False, True]]), laue_group("m-3"))
    np.testing.assert_array_equal(lab, [[0, -1, 1]])


def test_beam_flip_joins_a_180_degree_rotation_about_z():
    a = _fibre(0.0)
    b = quaternion.multiply(_q((0.0, 0.0, 1.0), 180.0)[None], a[None])[0]
    q = _map([[a, b]])
    ops = laue_group("m-3")
    assert segment_orientation_map(q, np.ones((1, 2), bool), ops).max() == 1
    assert (
        segment_orientation_map(q, np.ones((1, 2), bool), ops, beam_flip=True).max()
        == 0
    )


def test_twist_link_joins_tilt_noise_with_equal_twist():
    # 8 deg tilt difference (> 5 deg threshold) but the same twist
    a, b = _fibre(10.0, 4.0, (1.0, 0.0, 0.0)), _fibre(10.0, -4.0, (1.0, 0.0, 0.0))
    q = _map([[a, b]])
    ops = laue_group("m-3")
    assert segment_orientation_map(q, np.ones((1, 2), bool), ops).max() == 1
    assert (
        segment_orientation_map(q, np.ones((1, 2), bool), ops, twist_link=LINK).max()
        == 0
    )


def test_twist_link_needs_both_near_the_fibre():
    a, b = _fibre(10.0, 25.0), _fibre(10.0, -4.0)
    q = _map([[a, b]])
    assert (
        segment_orientation_map(
            q, np.ones((1, 2), bool), laue_group("m-3"), twist_link=LINK
        ).max()
        == 1
    )


def test_shape_mismatch_raises():
    q = _map([[_fibre(0.0), _fibre(0.0)]])
    with pytest.raises(ValueError, match="ny, nx, 4"):
        segment_orientation_map(q, np.ones((2, 1), bool), laue_group("m-3"))


def test_boundary_lengths_count_shared_edges():
    lab = np.array([[0, 0, 1], [0, 2, 1], [-1, 2, 2]])
    pairs, lengths = boundary_lengths(lab)
    np.testing.assert_array_equal(pairs, [[0, 1], [0, 2], [1, 2]])
    np.testing.assert_array_equal(lengths, [1, 2, 2])


def test_boundary_lengths_of_a_single_grain_are_empty():
    pairs, lengths = boundary_lengths(np.zeros((3, 3), int))
    assert pairs.shape == (0, 2) and lengths.shape == (0,)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"direction": (0.0, 0.0, 0.0)}, "direction"),
        ({"reference": (1.0, 0.0, 0.0)}, "perpendicular"),
        ({"reference": (math.nan, 1.0, -1.0)}, "reference"),
        ({"max_twist_deg": -1.0}, "max_twist_deg"),
        ({"max_tilt_deg": math.nan}, "max_tilt_deg"),
        ({"max_tilt_deg": math.inf}, "max_tilt_deg"),
    ],
)
def test_twist_link_is_checked_at_construction(kw, match):
    args = {"direction": (1.0, 1.0, 1.0), "reference": (0.0, 1.0, -1.0)} | kw
    with pytest.raises(ValueError, match=match):
        TwistLink(**args)


def test_twist_link_does_not_join_opposite_polarity():
    # [111] up and [-1-1-1] up are 90 deg apart in m-3, with equal tilt and twist
    a = _fibre(0.0)
    b = quaternion.multiply(a[None], _q((0.0, 1.0, -1.0), 180.0)[None])[0]
    lab = segment_orientation_map(
        _map([[a, b]]), np.ones((1, 2), bool), laue_group("m-3"), twist_link=LINK
    )
    np.testing.assert_array_equal(lab, [[0, 1]])


def test_twist_link_joins_the_minus_member_coset_in_m3m():
    # b is a crystal-side 2-fold about [01-1] of a +/-4 deg tilt partner: the
    # same grain; that operator maps [111] to [-1-1-1], and a reference that
    # is not a 2-fold axis must still give the same twist
    link = TwistLink((1.0, 1.0, 1.0), (1.0, 1.0, -2.0), 1.0, 20.0)
    a = _fibre(10.0, 4.0)
    b = quaternion.multiply(
        _fibre(10.0, -4.0)[None], _q((0.0, 1.0, -1.0), 180.0)[None]
    )[0]
    lab = segment_orientation_map(
        _map([[a, b]]), np.ones((1, 2), bool), laue_group("m-3m"), twist_link=link
    )
    np.testing.assert_array_equal(lab, [[0, 0]])


@pytest.mark.parametrize("flip", [False, True])
def test_batches_of_neighbour_pairs_give_the_same_labels(monkeypatch, flip):
    from scatterem.reconstruction.crystallography.acom import grain_map
    from scatterem.rotation.sampling import random_quaternions

    # random grains of 3x3 blocks with tilt noise; batch size 7 splits pairs
    gen = torch.Generator().manual_seed(3)
    seeds = [_fibre(float(t), 0.0) for t in torch.rand(16, generator=gen) * 120]
    rows = []
    for y in range(12):
        row = []
        for x in range(12):
            g = seeds[(y // 3) * 4 + x // 3]
            tilt = _q((1.0, 0.0, 0.0), float(torch.randn(1, generator=gen)) * 3)
            row.append(quaternion.multiply(tilt[None], g[None])[0])
        rows.append(row)
    q = _map(rows)
    q[5, 5] = random_quaternions(1, seed=1, dtype=torch.float64)[0]
    valid = np.ones((12, 12), bool)
    valid[0, 7] = False
    ops = laue_group("m-3m")
    kw = {"beam_flip": flip, "twist_link": LINK}
    ref = segment_orientation_map(q, valid, ops, 2.0, **kw)
    monkeypatch.setattr(grain_map, "_CHUNK", 7)
    np.testing.assert_array_equal(
        segment_orientation_map(q, valid, ops, 2.0, **kw), ref
    )
    assert ref.max() > 3  # the test map has several grains


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_segmentation_on_cuda_matches_cpu(monkeypatch):
    from scatterem.reconstruction.crystallography.acom import grain_map

    a, b = _fibre(10.0, 4.0), _fibre(10.0, -4.0)
    c = _fibre(70.0)
    q = _map([[a, b, c], [b, a, c]])
    valid = np.ones((2, 3), bool)
    ops = laue_group("m-3m")
    monkeypatch.setattr(grain_map, "_CHUNK", 3)
    cpu = segment_orientation_map(q, valid, ops, twist_link=LINK)
    gpu = segment_orientation_map(
        q.cuda(), torch.as_tensor(valid).cuda(), ops.cuda(), twist_link=LINK
    )
    np.testing.assert_array_equal(gpu, cpu)
    np.testing.assert_array_equal(cpu, [[0, 0, 1], [0, 0, 1]])


def test_boundary_lengths_reject_labels_that_are_not_2d():
    with pytest.raises(ValueError, match="2-D"):
        boundary_lengths(np.zeros((1, 3, 3), int))

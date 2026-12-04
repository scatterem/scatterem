import math

import numpy as np
import pytest
import torch

from scatterem.reconstruction.crystallography.acom import (
    ClusterResult,
    NeighbourSimilarity,
    cluster_average,
    expand_to_scan,
    grow_clusters,
    neighbour_similarity,
    pattern_features,
    real_space_mask,
    select_growth_threshold,
)
from scatterem.reconstruction.crystallography.acom.similarity import NEIGHBOUR_OFFSETS

NY, NX, SIDE = 16, 20, 24


def _rate(spots: list[tuple[float, float]], amp: float = 6.0) -> np.ndarray:
    yy, xx = np.mgrid[:SIDE, :SIDE].astype(np.float64)
    out = np.full((SIDE, SIDE), 0.05)
    for cy, cx in spots:
        out += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.5**2))
    return out


RATE_A = _rate([(6, 6), (18, 18), (6, 18)])
RATE_B = _rate([(12, 4), (12, 20), (4, 12)])
VACUUM = np.full((SIDE, SIDE), 0.05)


def _scan(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Grain A left, grain B right, a vacuum strip in the last two rows; Poisson counts."""
    truth = np.empty((NY, NX, SIDE, SIDE))
    truth[:, : NX // 2] = RATE_A
    truth[:, NX // 2 :] = RATE_B
    truth[-2:] = VACUUM
    counts = np.random.default_rng(seed).poisson(truth).astype(np.float32)
    return counts.reshape(NY * NX, SIDE, SIDE), truth


@pytest.fixture(scope="module")
def scan():
    counts, truth = _scan()
    sim = neighbour_similarity(counts, (NY, NX), sigma_px=1.0, device="cpu")
    return counts, truth, sim


def test_similarity_shapes_edges_and_contrast(scan) -> None:
    _, _, sim = scan
    assert sim.directional.shape == (NY, NX, 8)
    assert sim.mean.shape == (NY, NX)
    # neighbours outside the scan are nan; inside, every value is a cosine
    up_left = NEIGHBOUR_OFFSETS.index((-1, -1))
    assert torch.isnan(sim.directional[0, :, up_left]).all()
    assert torch.isnan(sim.directional[:, 0, up_left]).all()
    finite = sim.directional[torch.isfinite(sim.directional)]
    assert float(finite.min()) >= -1e-6 and float(finite.max()) <= 1 + 1e-6
    # same grain: high similarity; across the A|B boundary: clearly lower
    right = NEIGHBOUR_OFFSETS.index((0, 1))
    inside = sim.directional[2:-3, 2 : NX // 2 - 2, right]
    across = sim.directional[2:-3, NX // 2 - 1, right]
    assert float(inside.mean()) > 0.8
    assert float(across.max()) < float(inside.min())


def test_identical_patterns_have_unit_similarity() -> None:
    frames = np.repeat(RATE_A[None], 6, axis=0).astype(np.float32)
    sim = neighbour_similarity(frames, (2, 3), sigma_px=0.0, device="cpu")
    finite = sim.directional[torch.isfinite(sim.directional)]
    assert torch.allclose(finite, torch.ones_like(finite), atol=1e-5)
    assert torch.allclose(sim.mean, torch.ones(2, 3), atol=1e-5)


def test_q_mask_and_binning_are_applied() -> None:
    counts, _ = _scan(seed=1)
    mask = np.ones((SIDE, SIDE), bool)
    mask[:, : SIDE // 2] = False  # compare only the right half of the detector
    sim = neighbour_similarity(
        counts, (NY, NX), sigma_px=0.0, q_mask=mask, bin_factor=2, device="cpu"
    )
    assert sim.directional.shape == (NY, NX, 8)
    assert torch.isfinite(sim.mean).all()


def test_grow_clusters_recovers_two_grains_and_drops_vacuum(scan) -> None:
    _, _, sim = scan
    mask = np.ones((NY, NX), bool)
    mask[-2:] = False
    res = grow_clusters(sim, threshold=0.7, mask=mask, min_size=4)
    assert isinstance(res, ClusterResult)
    assert res.n_clusters == 2
    assert (res.labels[-2:] == -1).all()
    left, right = res.labels[:-2, : NX // 2], res.labels[:-2, NX // 2 :]
    lab_l, lab_r = (
        np.bincount(left[left >= 0]).argmax(),
        np.bincount(right[right >= 0]).argmax(),
    )
    assert lab_l != lab_r
    assert (left == lab_l).mean() > 0.95 and (right == lab_r).mean() > 0.95
    assert res.sizes.sum() == (res.labels >= 0).sum()
    assert res.coverage == pytest.approx((res.labels >= 0).mean())
    # each seed lies inside its own cluster
    for k, (r, c) in enumerate(res.seeds):
        assert res.labels[r, c] == k


def test_min_size_discards_small_clusters(scan) -> None:
    _, _, sim = scan
    # an impossible threshold leaves only singletons, all discarded by min_size
    res = grow_clusters(sim, threshold=1.5, min_size=2)
    assert res.n_clusters == 0
    assert (res.labels == -1).all()
    assert res.seeds.shape == (0, 2)
    every = grow_clusters(sim, threshold=1.5)
    assert every.n_clusters == NY * NX


def test_grow_clusters_rejects_bad_arguments(scan) -> None:
    _, _, sim = scan
    with pytest.raises(ValueError, match="min_size"):
        grow_clusters(sim, 0.9, min_size=0)
    with pytest.raises(ValueError, match="mask"):
        grow_clusters(sim, 0.9, mask=np.ones((3, 3), bool))


def test_cluster_average_and_expand(scan) -> None:
    counts, truth, sim = scan
    mask = np.ones((NY, NX), bool)
    mask[-2:] = False
    res = grow_clusters(sim, threshold=0.7, mask=mask, min_size=4)
    means, n = cluster_average(counts, res)
    assert means.shape == (2, SIDE, SIDE)
    assert torch.equal(n, torch.as_tensor(res.sizes, dtype=torch.float32))
    for k in range(2):
        rows, cols = np.nonzero(res.labels == k)
        expected = truth[rows, cols].mean(axis=0)
        # the mean of ~140 Poisson patterns is close to the mean rate
        assert np.abs(means[k].numpy() - expected).max() < 0.25 * expected.max()
    per_pos = expand_to_scan(np.array([1.0, 2.0]), res)
    assert np.isnan(per_pos[-2:]).all()
    assert set(np.unique(per_pos[:-2][np.isfinite(per_pos[:-2])])) <= {1.0, 2.0}
    quats = expand_to_scan(np.eye(4)[:2], res, fill=0.0)
    assert quats.shape == (NY, NX, 4)
    with pytest.raises(ValueError, match="need 2 values"):
        expand_to_scan(np.zeros(3), res)


def test_real_space_mask_splits_bimodal_image() -> None:
    img = np.full((10, 10), 0.1)
    img[:, 5:] = 0.9
    img[0, 0] = math.nan
    m = real_space_mask(img)
    assert m[:, 5:].all() and not m[:, :5].any()
    assert not real_space_mask(np.full((2, 2), math.nan)).any()


def test_neighbour_similarity_rejects_bad_arguments() -> None:
    counts, _ = _scan()
    with pytest.raises(ValueError, match="scan_shape"):
        neighbour_similarity(counts, (NY, NX + 1), device="cpu")
    with pytest.raises(ValueError, match="sigma_px"):
        neighbour_similarity(counts, (NY, NX), sigma_px=-1.0, device="cpu")
    with pytest.raises(ValueError, match="bin_factor"):
        neighbour_similarity(counts, (NY, NX), bin_factor=5, device="cpu")
    with pytest.raises(ValueError, match="q_mask"):
        neighbour_similarity(
            counts, (NY, NX), q_mask=np.ones((3, 3), bool), device="cpu"
        )
    with pytest.raises(ValueError, match="must be"):
        neighbour_similarity(counts[0], (1, 1), device="cpu")


def test_single_row_scan_has_no_vertical_neighbours() -> None:
    counts, _ = _scan()
    sim = neighbour_similarity(counts[:NX], (1, NX), sigma_px=0.0, device="cpu")
    vertical = [k for k, (dy, _) in enumerate(NEIGHBOUR_OFFSETS) if dy != 0]
    assert torch.isnan(sim.directional[..., vertical]).all()
    assert isinstance(sim, NeighbourSimilarity)


def _two_halves(
    ny: int = 4, nx: int = 8, inside: float = 0.99, across: float = 0.95
) -> NeighbourSimilarity:
    """Similarity map of two half-scan grains joined by a weak boundary."""
    d = np.full((ny, nx, 8), np.nan, np.float32)
    for r in range(ny):
        for c in range(nx):
            for k, (dy, dx) in enumerate(NEIGHBOUR_OFFSETS):
                rr, cc = r + dy, c + dx
                if 0 <= rr < ny and 0 <= cc < nx:
                    d[r, c, k] = inside if (c < nx // 2) == (cc < nx // 2) else across
    t = torch.as_tensor(d)
    return NeighbourSimilarity(directional=t, mean=t.nanmean(dim=-1))


def test_select_growth_threshold_stops_percolation() -> None:
    sim = _two_halves()
    assert grow_clusters(sim, 0.9).n_clusters == 1  # the weak boundary is crossed
    t, res = select_growth_threshold(sim, [0.97, 0.9], max_fraction=0.6)
    assert t == pytest.approx(0.97)
    assert res.n_clusters == 2 and sorted(res.sizes.tolist()) == [16, 16]
    t_low, res_low = select_growth_threshold(sim, [0.9, 0.97], max_fraction=1.0)
    assert t_low == pytest.approx(0.9) and res_low.n_clusters == 1


def test_select_growth_threshold_rejects_bad_arguments() -> None:
    sim = _two_halves()
    with pytest.raises(ValueError, match="every threshold"):
        select_growth_threshold(sim, [0.9, 0.97], max_fraction=0.4)
    with pytest.raises(ValueError, match="empty"):
        select_growth_threshold(sim, [])
    with pytest.raises(ValueError, match="max_fraction"):
        select_growth_threshold(sim, [0.9], max_fraction=0.0)


def test_center_removes_a_shared_offset() -> None:
    # two different grains on a common floor: plain cosine is fooled, centred is not
    floor = 5.0
    frames = np.stack([RATE_A + floor, RATE_B + floor] * 2).astype(
        np.float32
    )  # 1 x 4 scan: A B A B
    right = NEIGHBOUR_OFFSETS.index((0, 1))
    plain = neighbour_similarity(frames, (1, 4), sigma_px=0.0, device="cpu")
    centred = neighbour_similarity(
        frames, (1, 4), sigma_px=0.0, center=True, device="cpu"
    )
    assert float(plain.directional[0, 0, right]) > 0.9
    assert float(centred.directional[0, 0, right]) < 0.1
    # identical patterns stay identical, with a mask and binning too
    mask = np.ones((SIDE, SIDE), bool)
    mask[:4] = False
    same = neighbour_similarity(
        np.repeat(frames[:1], 2, axis=0),
        (1, 2),
        sigma_px=1.0,
        q_mask=mask,
        bin_factor=2,
        center=True,
        device="cpu",
    )
    assert float(same.directional[0, 0, right]) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("bin_factor", [1, 2, 4, 8])
def test_center_removes_a_shared_offset_where_the_mask_cuts_bins(
    bin_factor: int,
) -> None:
    # a round beam stop cuts through bins; a common floor must still cancel
    yy, xx = np.mgrid[:SIDE, :SIDE]
    mask = np.hypot(yy - 12, xx - 12) > 3
    right = NEIGHBOUR_OFFSETS.index((0, 1))
    kw = dict(
        sigma_px=1.0, q_mask=mask, bin_factor=bin_factor, center=True, device="cpu"
    )
    pair = np.stack([RATE_A, RATE_B]).astype(np.float32)
    base = neighbour_similarity(pair, (1, 2), **kw)
    floored = neighbour_similarity(pair + 5.0, (1, 2), **kw)
    assert float(floored.directional[0, 0, right]) == pytest.approx(
        float(base.directional[0, 0, right]), abs=1e-4
    )


def test_pattern_features_reproduce_neighbour_similarity() -> None:
    counts, _ = _scan(seed=2)
    kw = dict(sigma_px=1.0, bin_factor=2, center=True, device="cpu")
    feats = pattern_features(counts, (NY, NX), dtype=torch.float32, **kw)
    assert feats.shape == (NY * NX, (SIDE // 2) ** 2)
    assert torch.allclose(feats.norm(dim=1), torch.ones(NY * NX), atol=1e-5)
    sim = neighbour_similarity(counts, (NY, NX), **kw)
    right = NEIGHBOUR_OFFSETS.index((0, 1))
    i = 5 * NX + 3
    assert float(feats[i] @ feats[i + 1]) == pytest.approx(
        float(sim.directional[5, 3, right]), abs=1e-5
    )
    with pytest.raises(ValueError, match="bin_factor"):
        pattern_features(counts, (NY, NX), bin_factor=5, device="cpu")


def _drifting_chain(
    n: int = 19, step_deg: float = 5.0
) -> tuple[NeighbourSimilarity, torch.Tensor]:
    """1 x n scan whose patterns rotate gradually from crystal A to crystal B (orthogonal)."""
    theta = np.deg2rad(step_deg) * np.arange(n)
    feats = torch.as_tensor(
        np.stack([np.cos(theta), np.sin(theta)], axis=1), dtype=torch.float32
    )
    d = np.full((1, n, 8), np.nan, np.float32)
    for k, (dy, dx) in enumerate(NEIGHBOUR_OFFSETS):
        if dy == 0:
            for c in range(n):
                if 0 <= c + dx < n:
                    d[0, c, k] = float(feats[c] @ feats[c + dx])
    t = torch.as_tensor(d)
    mean = t.nanmean(dim=-1)
    mean[0, 0] = 1.0  # crystal A's end seeds the first cluster
    return NeighbourSimilarity(directional=t, mean=mean), feats


def test_mean_reference_stops_chaining_across_a_gradual_transition() -> None:
    sim, feats = _drifting_chain()
    # neighbours are cos(5 deg) = 0.996 alike, so the paper's rule links A to B (90 deg apart)
    chained = grow_clusters(sim, 0.99)
    assert chained.n_clusters == 1
    # against the running mean, the chain breaks before drifting far from where it
    # started. Growing from position 0, the mean of positions 0..k-1 points at
    # 5 (k - 1) / 2 deg, so position k (at 5 k deg) is cos(5 (k + 1) / 2 deg) alike:
    # at least 0.95 (18.2 deg) up to k = 6. Against the seed alone (cos(5 k deg)) the
    # cluster would stop at k = 3.
    stopped = grow_clusters(sim, 0.99, features=feats, mean_threshold=0.95)
    assert tuple(stopped.seeds[0]) == (0, 0)
    np.testing.assert_array_equal(np.flatnonzero(stopped.labels[0] == 0), np.arange(7))
    assert stopped.n_clusters > 1
    for k in range(stopped.n_clusters):
        members = np.flatnonzero(stopped.labels[0] == k)
        spread = np.rad2deg(np.deg2rad(5.0) * (members.max() - members.min()))
        assert spread < 45.0
    # the default mean threshold is the neighbour threshold
    assert grow_clusters(sim, 0.99, features=feats).n_clusters >= stopped.n_clusters
    with pytest.raises(ValueError, match="features"):
        grow_clusters(sim, 0.99, features=feats[:3])
    t, res = select_growth_threshold(sim, [0.99], features=feats, max_fraction=1.0)
    assert t == pytest.approx(0.99) and res.n_clusters >= stopped.n_clusters


def _uniform_row(nx: int, seed_at: int) -> NeighbourSimilarity:
    """1 x nx scan, every neighbour pair 0.999 alike; position ``seed_at`` seeds."""
    d = np.full((1, nx, 8), np.nan, np.float32)
    left, right = NEIGHBOUR_OFFSETS.index((0, -1)), NEIGHBOUR_OFFSETS.index((0, 1))
    d[0, 1:, left] = d[0, :-1, right] = 0.999
    t = torch.as_tensor(d)
    mean = t.nanmean(dim=-1)
    mean[0, seed_at] = 1.0
    return NeighbourSimilarity(directional=t, mean=mean)


def test_mean_reference_grows_evenly_around_the_seed() -> None:
    # features turn by 0.1 rad per position on both sides of the seed. Grown
    # breadth first, the running mean stays on the seed and the cluster is
    # symmetric (3 positions each side for cos(0.35)); depth first, it ran down
    # one side, the mean followed it, and the other side was cut short.
    nx, c = 21, 10
    sim = _uniform_row(nx, c)
    ang = 0.1 * (np.arange(nx) - c)
    feats = np.stack([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)
    res = grow_clusters(sim, 0.99, features=feats, mean_threshold=math.cos(0.35))
    members = np.flatnonzero(res.labels[0] == 0)
    np.testing.assert_array_equal(members, np.arange(c - 3, c + 4))


def test_nan_features_never_join_a_cluster() -> None:
    nx = 6
    sim = _uniform_row(nx, 0)
    feats = np.tile(np.array([[1.0, 0.0]], np.float32), (nx, 1))
    feats[3] = np.nan
    res = grow_clusters(sim, 0.99, features=feats)
    # position 3 is rejected; 4 and 5 are only reachable through it
    np.testing.assert_array_equal(np.flatnonzero(res.labels[0] == 0), [0, 1, 2])
    assert res.labels[0, 3] != res.labels[0, 0]


def test_select_growth_threshold_rejects_nan_thresholds() -> None:
    with pytest.raises(ValueError, match="finite"):
        select_growth_threshold(_two_halves(), [0.97, math.nan])


def test_expand_to_scan_keeps_integer_dtypes_and_takes_tensors() -> None:
    res = ClusterResult(
        labels=np.array([[0, 1], [0, -1]]),
        sizes=np.array([2, 1]),
        seeds=np.zeros((2, 2), np.int64),
    )
    for dtype in (np.uint8, np.int32, np.bool_):
        out = expand_to_scan(np.array([1, 0], dtype), res, fill=0)
        assert out.dtype == dtype
        np.testing.assert_array_equal(out, np.array([[1, 0], [1, 0]], dtype))
    with pytest.raises(ValueError, match="does not fit"):
        expand_to_scan(np.array([1, 2], np.uint8), res, fill=-1)
    assert expand_to_scan(np.array([1, 2], np.int32), res).dtype == np.float64
    out = expand_to_scan(torch.tensor([1.0, 2.0]), res)
    np.testing.assert_array_equal(out[0], [1.0, 2.0])
    assert np.isnan(out[1, 1])


def test_cluster_average_under_a_float64_default_dtype() -> None:
    res = ClusterResult(
        labels=np.array([[0, 1], [0, -1]], np.int32),
        sizes=np.array([2, 1]),
        seeds=np.zeros((2, 2), np.int64),
    )
    frames = np.arange(4 * 9, dtype=np.float32).reshape(4, 3, 3)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        means, counts = cluster_average(frames, res)
    finally:
        torch.set_default_dtype(old)
    assert means.dtype == torch.float32 and counts.tolist() == [2.0, 1.0]
    np.testing.assert_allclose(means[0].numpy(), frames[[0, 2]].mean(axis=0))

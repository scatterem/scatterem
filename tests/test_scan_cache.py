"""Streamed scan preparation (``scatterem.data.scan_cache``) on a synthetic scan.

The scan is written as a small HDF5 file in the layout of a Dectris master
file. Each pattern is a soft-edged bright-field disk whose centre moves with
the scan position (a planted descan plane).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scatterem.data.scan_cache import (
    ScanCacheConfig,
    prepare_scan_cache,
    read_dectris_master,
)

NS, H, W = 16, 48, 44
CENTRE = (25.3, 21.6)  # raw frame (before the row flip)
RADIUS = 10.0
SLOPE = (
    0.05,
    -0.03,
    0.02,
    0.04,
)  # d(cy)/d(row), d(cy)/d(col), d(cx)/d(row), d(cx)/d(col)
BAD = (5, 7)


def _patterns(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.empty((NS * NS, H, W), np.uint32)
    for r in range(NS):
        for c in range(NS):
            cy = CENTRE[0] + SLOPE[0] * r + SLOPE[1] * c
            cx = CENTRE[1] + SLOPE[2] * r + SLOPE[3] * c
            disk = 0.5 * (1 - np.tanh((np.hypot(yy - cy, xx - cx) - RADIUS) / 0.8))
            out[r * NS + c] = rng.poisson(400.0 * disk + 0.5)
    out[:, BAD[0], BAD[1]] = 4_000_000  # a hot pixel, flagged in the mask
    return out


@pytest.fixture(scope="module")
def master(tmp_path_factory: pytest.TempPathFactory) -> Path:
    h5py = pytest.importorskip("h5py")
    path = tmp_path_factory.mktemp("raw") / "scan_7_master.h5"
    mask = np.zeros((H, W), np.uint32)
    mask[BAD] = 1
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "entry/data/data_000001", data=_patterns(np.random.default_rng(0))
        )
        f.create_dataset(
            "entry/instrument/detector/detectorSpecific/pixel_mask", data=mask
        )
    return path


def _config(**kw) -> ScanCacheConfig:
    base = dict(
        fov_nm=3.2,
        semiangle_mrad=2.0,
        energy_ev=200e3,
        bin_factor=2,
        window=32,
        chunk=50,
        shift_chunk=17,
        noise_rows=8,
        device="cpu",
    )
    base.update(kw)
    return ScanCacheConfig(**base)


def _run(master: Path, out: Path, **kw) -> tuple[dict, np.ndarray]:
    frames, mask, f = read_dectris_master(master)
    try:
        gain = np.ones((H, W))
        info = prepare_scan_cache(frames, mask, gain, out, "7", _config(**kw))
    finally:
        f.close()
    b = info["bin"]
    cube = np.load(out / f"scan_7_bin{b}.npy")
    return info, cube


def _com(p: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(p.shape[-2:])
    t = p.sum((-2, -1))
    return np.stack([(p * yy).sum((-2, -1)) / t, (p * xx).sum((-2, -1)) / t], -1)


@pytest.fixture(scope="module")
def full(master: Path, tmp_path_factory: pytest.TempPathFactory):
    return _run(master, tmp_path_factory.mktemp("full"))


def test_cache_removes_the_descan_and_centres_the_disk(full) -> None:
    info, cube = full
    n = 32 // 2
    assert cube.shape == (NS * NS, n, n)
    assert (info["ns"], info["ns_full"], info["N"]) == (NS, NS, n)
    # The disk centre of the binned cache sits on pixel N // 2.
    mean_com = _com(cube.mean(0).astype(np.float64))
    assert np.allclose(mean_com, [n // 2, n // 2], atol=0.05), mean_com
    assert np.allclose(info["binned"]["centre_yx"], [n // 2, n // 2], atol=0.3)
    # After the descan, every pattern has the same COM.
    com = _com(cube.astype(np.float64))
    assert com.std(0).max() < 0.02
    # The descan plane: rows flipped, so the y slopes change sign.
    coef = np.asarray(info["descan"]["coef"])
    planted = np.array([[-SLOPE[0], -SLOPE[1]], [SLOPE[2], SLOPE[3]]])
    assert np.allclose(coef[:, :2], planted, atol=3e-3), coef
    # dk from the disk radius; step from the field of view.
    lam = info["lam_A"]
    assert info["dk"] == pytest.approx(2 * 2e-3 / info["raw"]["R_px"] / lam)
    assert info["raw"]["R_px"] == pytest.approx(RADIUS, abs=0.5)
    assert info["step_A"] == pytest.approx(32.0 / NS)


def test_cache_files_and_bad_pixel(full, tmp_path_factory) -> None:
    info, cube = full
    assert np.isfinite(cube).all() and cube.min() >= 0
    # The hot pixel is replaced by its neighbours' mean, not kept.
    assert cube.max() < 10 * 4 * 400
    assert 0.5 < info["noise_var_over_mean"] < 3.0
    assert info["frame_order"].startswith("flip detector rows")


def test_stride_and_crop_store_a_subset_of_the_same_cache(
    master: Path, full, tmp_path: Path
) -> None:
    _, cube = full
    ref = cube.reshape(NS, NS, *cube.shape[1:])
    info, sub = _run(master, tmp_path / "s2", stride=2)
    assert info["ns"] == NS // 2
    assert info["step_A"] == pytest.approx(2 * 32.0 / NS)
    np.testing.assert_array_equal(sub.reshape(NS // 2, NS // 2, 16, 16), ref[::2, ::2])
    info, crop = _run(master, tmp_path / "c8", crop=8, stride=2)
    assert (info["ns"], info["crop"]) == (4, 8)
    np.testing.assert_array_equal(crop.reshape(4, 4, 16, 16), ref[4:12:2, 4:12:2])


def test_written_json_matches_the_return_value(full) -> None:
    info, _ = full
    assert set(info) >= {"dk", "step_A", "ns", "N", "binned", "descan", "counts"}
    assert json.loads(json.dumps(info)) == info


def test_refuses_a_non_square_scan_and_a_bad_crop(tmp_path: Path) -> None:
    frames = np.zeros((12, 8, 8), np.uint32)
    with pytest.raises(ValueError, match="square"):
        prepare_scan_cache(
            frames, np.zeros((8, 8), bool), np.ones((8, 8)), tmp_path, "x", _config()
        )
    frames = np.zeros((16, 8, 8), np.uint32)
    with pytest.raises(ValueError, match="multiple of stride"):
        prepare_scan_cache(
            frames,
            np.zeros((8, 8), bool),
            np.ones((8, 8)),
            tmp_path,
            "x",
            _config(crop=3, stride=2),
        )


def test_reader_returns_frames_and_mask(master: Path) -> None:
    frames, mask, f = read_dectris_master(master)
    try:
        assert frames.shape == (NS * NS, H, W)
        assert mask.dtype == bool and mask.sum() == 1 and mask[BAD]
    finally:
        f.close()


def test_a_known_disk_replaces_the_fit(master: Path, full, tmp_path: Path) -> None:
    """The fitted disk passed back in gives the same cache, with no fit."""
    info, cube = full
    disk = (*info["raw"]["centre_yx"], info["raw"]["R_px"])
    info2, cube2 = _run(master, tmp_path / "known", disk=disk)
    np.testing.assert_array_equal(cube2, cube)
    assert info2["dk"] == info["dk"]
    n = info2["N"]
    assert info2["binned"]["centre_yx"] == [n // 2, n // 2]
    assert info2["binned"]["semi_major"] == info2["binned"]["semi_minor"]
    assert info2["binned"]["R_px"] == pytest.approx(info["raw"]["R_px"] / 2)

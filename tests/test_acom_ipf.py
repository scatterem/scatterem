import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scatterem.crystal.fundamental import _SECTORS, reduce_to_sector
from scatterem.crystal.ipf import _bravais_label, ipf_colors, ipf_key
from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom._result import OrientationResult
from scatterem.reconstruction.crystallography.acom.ipf import (
    plot_ipf_key,
    plot_orientation_map,
)
from scatterem.rotation import quaternion

GROUPS = [*_SECTORS, "m-3", "m-3m"]


def _random_rotations(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=g, dtype=torch.float64))
    q[torch.det(q) < 0] *= -1
    return q


def _unit_sphere(n: int, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("group", GROUPS)
def test_colour_is_invariant_under_the_laue_group(group: str) -> None:
    """Orientations related by a crystal symmetry operator share one colour."""
    rot = _random_rotations(64)
    base = ipf_colors(quaternion.from_matrix(rot), group)
    for s in laue_group(group).to(rot.dtype):
        same = ipf_colors(quaternion.from_matrix(rot @ s), group)
        np.testing.assert_allclose(same, base, atol=1e-6)


@pytest.mark.parametrize("group", [g for g in GROUPS if g != "m-3"])
def test_region_is_a_fundamental_domain(group: str) -> None:
    """Each direction has one image in the region, so its area is 1/|G|."""
    v = _unit_sphere(200_000)
    inside = (np.abs(reduce_to_sector(v, group) - v) < 1e-9).all(axis=1)
    n_ops = 2 * len(laue_group(group)) if group != "m-3m" else 48
    assert inside.mean() == pytest.approx(1.0 / n_ops, rel=0.06)
    # and the reduction really lands in the region (idempotent)
    red = reduce_to_sector(v, group)
    np.testing.assert_allclose(reduce_to_sector(red, group), red, atol=1e-9)


@pytest.mark.parametrize("group", GROUPS)
def test_colours_are_valid_rgb(group: str) -> None:
    rot = _random_rotations(500, seed=1)
    rgb = ipf_colors(quaternion.from_matrix(rot), group)
    assert rgb.shape == (500, 3)
    assert np.isfinite(rgb).all() and rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_c_axis_along_beam_is_red_for_triangle_keys() -> None:
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    for group in ("m-3m", "6/mmm", "4/mmm", "mmm", "-3m"):
        np.testing.assert_allclose(ipf_colors(identity, group)[0], [1, 0, 0], atol=1e-6)


def test_cubic_corner_colours_are_pure_rgb() -> None:
    """[001] red, [011] green, [111] blue for a rotation sending each to the beam."""
    out = []
    for crystal_dir in ([0, 0, 1], [0, 1, 1], [1, 1, 1]):
        d = torch.tensor(crystal_dir, dtype=torch.float64)
        d = d / d.norm()
        # build R with R^T e_z = d, i.e. third row of R is d
        a = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        a = a - (a @ d) * d
        a = (
            a / a.norm()
            if a.norm() > 1e-9
            else torch.tensor([0, 1.0, 0], dtype=a.dtype)
        )
        rot = torch.stack([a, torch.linalg.cross(d, a), d])
        out.append(ipf_colors(quaternion.from_matrix(rot[None]), "m-3m")[0])
    np.testing.assert_allclose(np.array(out), np.eye(3), atol=1e-6)


@pytest.mark.parametrize("group", GROUPS)
def test_key_image_is_drawn_inside_the_region(group: str) -> None:
    img, extent = ipf_key(group, n=120)
    assert img.ndim == 3 and img.shape[2] == 4
    assert (img[..., 3] > 0).any()
    assert extent[0] < extent[1] and extent[2] < extent[3]
    assert img[..., :3].min() >= 0.0 and img[..., :3].max() <= 1.0


def test_key_and_map_use_the_same_colouring() -> None:
    """A colour in the key is the colour the map gives that direction."""
    img, (x0, x1, y0, y1) = ipf_key("m-3m", n=200)
    h, w = img.shape[:2]
    j, i = np.argwhere(img[..., 3] > 0)[len(np.argwhere(img[..., 3] > 0)) // 2]
    x, y = x0 + (i + 0.5) / w * (x1 - x0), y0 + (j + 0.5) / h * (y1 - y0)
    r2 = x * x + y * y
    d = np.array([2 * x, 2 * y, 1 - r2]) / (1 + r2)
    # an orientation whose beam sits at crystal direction d
    a = np.cross(d, [0.3, 0.5, 0.8])
    a /= np.linalg.norm(a)
    rot = torch.from_numpy(np.stack([a, np.cross(d, a), d])).double()
    colour = ipf_colors(quaternion.from_matrix(rot[None]), "m-3m")[0]
    np.testing.assert_allclose(colour, img[j, i, :3], atol=2e-2)


def test_sample_direction_changes_the_colour() -> None:
    rot = _random_rotations(8, seed=2)
    q = quaternion.from_matrix(rot)
    z = ipf_colors(q, "m-3m", (0, 0, 1))
    x = ipf_colors(q, "m-3m", (1, 0, 0))
    assert not np.allclose(z, x)
    # only the direction matters, not its length
    np.testing.assert_allclose(ipf_colors(q, "m-3m", (2, 0, 0)), x)


def test_rejects_bad_input() -> None:
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="unknown Laue group"):
        ipf_colors(q, "6/mm")
    with pytest.raises(ValueError, match="non-zero 3-vector"):
        ipf_colors(q, "m-3m", (0, 0, 0))


def test_bravais_labels() -> None:
    assert _bravais_label(0.0) == "[2-1-10]"
    assert _bravais_label(30.0) == "[10-10]"
    assert _bravais_label(60.0) == "[11-20]"


@pytest.mark.parametrize("group", ["6/mmm", "m-3m", "2/m", "-1"])
def test_orientation_map_always_carries_the_key(group: str) -> None:
    n = 6 * 5
    quats = quaternion.from_matrix(_random_rotations(n, seed=3)).float()
    result = OrientationResult(
        quats=quats[:, None],
        corr=torch.ones(n, 1),
        reliability=torch.ones(n),
        phase_id=torch.zeros(n, 1, dtype=torch.long),
        mirror=torch.zeros(n, 1, dtype=torch.bool),
        scan_shape=(6, 5),
    )
    fig = plot_orientation_map(result, group)
    (map_ax,) = fig.axes
    assert len(map_ax.child_axes) == 1  # the colour key, never the map alone
    key_ax = map_ax.child_axes[0]
    assert group in key_ax.get_title()
    assert len(map_ax.images) == 1 and len(key_ax.images) == 1
    plt.close(fig)


def test_map_accepts_raw_quaternions_and_a_mask() -> None:
    q = quaternion.from_matrix(_random_rotations(12, seed=4)).reshape(3, 4, 4)
    mask = np.zeros((3, 4), dtype=bool)
    mask[0] = True
    fig = plot_orientation_map(q, "m-3m", mask=mask)
    img = np.asarray(fig.axes[0].images[0].get_array())
    assert img.shape == (3, 4, 3) and (img[1:] == 0).all() and (img[0] > 0).any()
    plt.close(fig)
    with pytest.raises(ValueError, match="scan_shape is required"):
        plot_orientation_map(q.reshape(-1, 4), "m-3m")


def test_plot_key_alone_returns_axes() -> None:
    ax = plot_ipf_key("6/mmm")
    assert "6/mmm" in ax.get_title()
    labels = {t.get_text() for t in ax.texts}
    assert {"[0001]", "[2-1-10]", "[10-10]"} <= labels
    plt.close(ax.figure)


def test_vectorised_hsv_matches_colorsys() -> None:
    """The half-sphere keys' HSV conversion agrees with the standard library."""
    import colorsys

    from scatterem.crystal.ipf import _hsv_to_rgb

    rng = np.random.default_rng(1)
    h, s = rng.random(500), rng.random(500)
    want = np.array([colorsys.hsv_to_rgb(a, b, 1.0) for a, b in zip(h, s, strict=True)])
    np.testing.assert_allclose(_hsv_to_rgb(h, s), want, atol=1e-12)


def test_map_accepts_tensors_that_track_gradients() -> None:
    """Quaternions and a mask straight from a fit (grad-tracking tensors) plot."""
    q = quaternion.from_matrix(_random_rotations(6)).requires_grad_(True)
    mask = torch.tensor([True, False, True, True, False, True])
    fig = plot_orientation_map(q, "m-3m", scan_shape=(2, 3), mask=mask)
    img = np.asarray(fig.axes[0].images[0].get_array())
    assert (img.reshape(-1, 3)[~mask.numpy()] == 0).all()
    plt.close(fig)


def test_vacuum_of_a_match_result_is_drawn_black() -> None:
    """Unmatched positions (corr <= min_corr, or phase -1) are masked by default."""
    n = 6
    quats = quaternion.from_matrix(_random_rotations(n, seed=5)).float()
    corr = torch.tensor([0.9, 0.0, 0.5, 0.2, 0.8, 0.7])
    phase = torch.tensor([0, 0, 0, 0, -1, 0])
    result = OrientationResult(
        quats=quats[:, None],
        corr=corr[:, None],
        reliability=torch.ones(n),
        phase_id=phase[:, None],
        mirror=torch.zeros(n, 1, dtype=torch.bool),
        scan_shape=(2, 3),
    )

    def black(**kwargs: object) -> list[bool]:
        fig = plot_orientation_map(result, "m-3m", **kwargs)
        img = np.asarray(fig.axes[0].images[0].get_array()).reshape(-1, 3)
        plt.close(fig)
        return (img == 0).all(axis=1).tolist()

    assert black() == [False, True, False, False, True, False]
    assert black(min_corr=0.3) == [False, True, False, True, True, False]
    user = torch.tensor([True, True, True, True, True, False])
    assert black(mask=user) == [False, True, False, False, True, True]

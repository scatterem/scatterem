"""Two sharp edges in the sampling helpers, both hit while pairing on a GPU box.

``misorientation_deg_sym`` took its symmetry operators straight from
``laue_rotations``, which builds them on the CPU, and contracted them against
whatever device the quaternions were on. And ``fundamental_zone_axes`` kept
near-equivalent zones for the three mirror-free Laue classes, because the
sphere grid is not symmetry-adapted and two grid points near the domain
boundary can each look like their orbit's canonical member.
"""

import pytest
import torch

from scatterem.crystal.fundamental import fundamental_directions
from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.rotation.sampling import random_quaternions

MIRROR_FREE = ("6/m", "-3", "m-3")
ALL_LAUE = (
    "-1",
    "2/m",
    "mmm",
    "4/m",
    "4/mmm",
    "-3",
    "-3m",
    "6/m",
    "6/mmm",
    "m-3",
    "m-3m",
)


def _closest_equivalent_deg(ops: torch.Tensor, zones: torch.Tensor) -> torch.Tensor:
    """Angle from each zone to the nearest OTHER zone's symmetry orbit."""
    orbit = torch.einsum("oij,zj->ozi", ops, zones)
    cos = torch.einsum("ozi,wi->ozw", orbit, zones).abs().amax(dim=0)
    cos.fill_diagonal_(-1.0)
    return torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0))).min(dim=1).values


@pytest.mark.parametrize("point_group", ALL_LAUE)
def test_the_domain_holds_one_representative_per_orbit(point_group) -> None:
    """No kept zone is a symmetry copy of another, to within half a step."""
    step = 6.0
    ops = laue_group(point_group)
    zones = fundamental_directions(ops, step)
    assert len(zones) > 0
    closest = _closest_equivalent_deg(ops, zones)
    assert float(closest.min()) >= 0.5 * step


@pytest.mark.parametrize("point_group", MIRROR_FREE)
def test_refining_the_grid_does_not_reintroduce_duplicates(point_group) -> None:
    """The duplicates grew with grid density, so check a fine grid too."""
    step = 3.0
    ops = laue_group(point_group)
    zones = fundamental_directions(ops, step)
    assert float(_closest_equivalent_deg(ops, zones).min()) >= 0.5 * step


def test_the_domain_still_covers_the_sphere() -> None:
    """Deduplication must remove copies, not coverage."""
    step = 6.0
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(2000, 3, dtype=torch.float64, generator=generator)
    directions = directions / directions.norm(dim=1, keepdim=True)
    for point_group in ALL_LAUE:
        ops = laue_group(point_group)
        zones = fundamental_directions(ops, step)
        orbit = torch.einsum("oij,zj->ozi", ops, zones)
        cover = torch.einsum("ozi,di->ozd", orbit, directions).abs().amax(dim=(0, 1))
        worst = float(torch.rad2deg(torch.arccos(cover.clamp(max=1.0))).max())
        assert worst < 2.0 * step, f"{point_group} leaves a {worst:.1f} deg hole"


def test_misorientation_accepts_cpu_operators_with_cuda_quaternions() -> None:
    """``laue_rotations`` builds on the CPU; the quaternions may not be there."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ops = laue_group("m-3m")
    q1 = random_quaternions(16, seed=2)
    q2 = random_quaternions(16, seed=3)
    on_cpu = misorientation_deg_sym(q1, q2, ops)
    mixed = misorientation_deg_sym(q1.cuda(), q2.cuda(), ops)
    assert mixed.device.type == "cuda"
    torch.testing.assert_close(mixed.cpu(), on_cpu, rtol=1e-5, atol=1e-4)


def test_zone_axes_accept_operators_from_another_device() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ops = laue_group("m-3m")
    on_cpu = fundamental_directions(ops, 10.0)
    from_cuda = fundamental_directions(ops.cuda(), 10.0)
    torch.testing.assert_close(from_cuda.cpu(), on_cpu, rtol=0, atol=1e-12)

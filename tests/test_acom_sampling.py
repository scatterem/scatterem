import math

import torch

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom.sampling import zone_rotations
from scatterem.rotation.sampling import spherical_triangle_grid


def _m3m_wedge() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unit corners [001], [011], [111] of the m-3m standard triangle."""
    corners = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64
    )
    v0, v1, v2 = corners / corners.norm(dim=1, keepdim=True)
    return v0, v1, v2


def test_zone_axis_grid_m3m_counts_and_bounds() -> None:
    v0, v1, v2 = _m3m_wedge()
    zones = spherical_triangle_grid(v0, v1, v2, step_deg=2.0)
    # triangular grid: (N+1)(N+2)/2 points, N = round(max corner angle / step)
    ang = max(
        math.degrees(torch.arccos(v0 @ v1).item()),
        math.degrees(torch.arccos(v0 @ v2).item()),
    )
    n = max(round(ang / 2.0), 1)
    assert zones.shape == ((n + 1) * (n + 2) // 2, 3)
    assert torch.allclose(
        zones.norm(dim=1), torch.ones(len(zones), dtype=zones.dtype), atol=1e-6
    )
    # corners are included
    for corner in (v0, v1, v2):
        d = (zones - corner).norm(dim=1).min()
        assert d < 1e-5


def test_zone_axis_grid_neighbor_spacing() -> None:
    v0, v1, v2 = _m3m_wedge()
    zones = spherical_triangle_grid(v0, v1, v2, step_deg=2.0)
    # every zone has a neighbor within ~1.5x the step
    cosang = (zones @ zones.T).clamp(-1, 1)
    ang = torch.rad2deg(torch.arccos(cosang))
    ang.fill_diagonal_(180.0)
    assert ang.min(dim=1).values.max() < 3.0


def test_zone_rotations_map_zone_to_beam_axis() -> None:
    v0, v1, v2 = _m3m_wedge()
    zones = spherical_triangle_grid(v0, v1, v2, step_deg=4.0)
    rots = zone_rotations(zones)
    assert rots.shape == (len(zones), 3, 3)
    mapped = torch.einsum("zij,zj->zi", rots, zones)
    target = torch.tensor([0.0, 0.0, 1.0], dtype=zones.dtype).expand_as(mapped)
    assert torch.allclose(mapped, target, atol=1e-5)
    # proper rotations
    det = torch.linalg.det(rots)
    assert torch.allclose(det, torch.ones(len(zones), dtype=rots.dtype), atol=1e-5)


def test_laue_rotations_m3m_group_properties() -> None:
    ops = laue_group("m-3m")
    assert ops.shape == (24, 3, 3)
    assert torch.allclose(
        torch.linalg.det(ops), torch.ones(24, dtype=ops.dtype), atol=1e-6
    )
    # closure: every product is again in the set
    prod = torch.einsum("aij,bjk->abik", ops, ops).reshape(-1, 3, 3)
    d = (prod[:, None] - ops[None]).abs().amax(dim=(-1, -2))
    assert (d.min(dim=1).values < 1e-5).all()


def test_misorientation_deg_sym_identifies_symmetry_equivalents() -> None:
    from scatterem.rotation import quaternion

    ops = laue_group("m-3m")
    g = torch.linalg.qr(
        torch.randn(
            3, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
        )
    ).Q
    if torch.linalg.det(g) < 0:
        g[:, 0] *= -1
    q1 = quaternion.from_matrix(g.float()[None])[0]
    # apply a random cubic symmetry op on the crystal side
    q2 = quaternion.from_matrix((g @ ops[7].to(g.dtype)).float()[None])[0]
    assert misorientation_deg_sym(q1[None], q2[None], ops).item() < 0.01
    # a genuine 5 deg rotation survives reduction
    a = math.radians(5.0)
    r5 = torch.tensor(
        [
            [math.cos(a), -math.sin(a), 0.0],
            [math.sin(a), math.cos(a), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=g.dtype,
    )
    q3 = quaternion.from_matrix((r5 @ g).float()[None])[0]
    m = misorientation_deg_sym(q1[None], q3[None], ops).item()
    assert 4.5 < m < 5.5


def test_laue_rotations_6mmm_group_properties() -> None:
    from scatterem.rotation import quaternion

    ops = laue_group("6/mmm")
    assert ops.shape == (12, 3, 3)
    assert torch.allclose(ops[0], torch.eye(3, dtype=ops.dtype))
    assert torch.allclose(
        torch.linalg.det(ops), torch.ones(12, dtype=ops.dtype), atol=1e-6
    )
    # closure: every product is again in the set
    prod = torch.einsum("aij,bjk->abik", ops, ops).reshape(-1, 3, 3)
    d = (prod[:, None] - ops[None]).abs().amax(dim=(-1, -2))
    assert (d.min(dim=1).values < 1e-5).all()
    # a 60-deg in-plane rotation is a hexagonal symmetry: reduces to zero
    a = math.radians(60.0)
    r60 = torch.tensor(
        [
            [math.cos(a), -math.sin(a), 0.0],
            [math.sin(a), math.cos(a), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    q1 = quaternion.from_matrix(torch.eye(3)[None])[0]
    q2 = quaternion.from_matrix(r60.float()[None])[0]
    assert misorientation_deg_sym(q1[None], q2[None], ops).item() < 0.01

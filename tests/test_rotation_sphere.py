"""``scatterem.rotation.sphere`` and the sphere grids of ``rotation.sampling``.

``slerp`` and ``octahedral_sphere_grid`` carry bit pins in
``test_rotation_crystal_pins.py``; these tests check their geometry and the
stereographic projection.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from scatterem.rotation.sampling import octahedral_sphere_grid, spherical_triangle_grid
from scatterem.rotation.sphere import slerp, stereographic


def test_slerp_ends_and_constant_speed():
    a = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    b = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    t = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    p = slerp(a, b, t)
    assert torch.allclose(p[0], a) and torch.allclose(p[-1], b)
    steps = torch.arccos((p[:-1] * p[1:]).sum(1).clamp(-1, 1))
    assert torch.allclose(steps, torch.full_like(steps, math.pi / 8))
    assert torch.equal(slerp(a, a, t), a.expand(5, 3))


def test_stereographic_numpy_and_torch():
    v = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    xy = stereographic(v)
    np.testing.assert_allclose(xy, [[0.0, 0.0], [1.0, 0.0], [0.0, 0.6 / 1.8]])
    assert torch.allclose(stereographic(torch.from_numpy(v)), torch.from_numpy(xy))


def test_triangle_grid_counts_and_sphere_cover():
    ex, ey, ez = torch.eye(3, dtype=torch.float64)
    tri = spherical_triangle_grid(ez, ex, ey, 30.0)
    assert len(tri) == (3 + 1) * (3 + 2) // 2
    assert torch.allclose(tri.norm(dim=1), torch.ones(len(tri), dtype=torch.float64))
    pts = octahedral_sphere_grid(30.0)
    # 8 octants share their edges: 6 poles + 12 edges x 2 interior + 8 centres
    assert len(pts) == 6 + 12 * 2 + 8
    assert torch.allclose(
        pts.mean(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-12
    )

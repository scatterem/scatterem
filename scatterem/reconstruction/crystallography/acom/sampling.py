"""Zone-axis rotations for ACOM.

The zone axes themselves come from
:func:`scatterem.crystal.fundamental.fundamental_directions`, which samples
the fundamental domain of a Laue group
(:func:`scatterem.crystal.symmetry.laue_group`).
"""

from __future__ import annotations

import torch
from torch import Tensor


def zone_rotations(zones: Tensor) -> Tensor:
    """Rotations R0 (Z,3,3) with R0 @ zone = +z (beam axis), float64.

    Construction: R0 = Ry(-theta) @ Rz(-phi) with (phi, theta) the azimuth
    and polar angle of the zone axis; defines a consistent in-plane origin.
    """
    phi = torch.atan2(zones[:, 1], zones[:, 0])
    theta = torch.arccos(zones[:, 2].clamp(-1, 1))
    cz, sz = torch.cos(-phi), torch.sin(-phi)
    cy, sy = torch.cos(-theta), torch.sin(-theta)
    z = torch.zeros_like(phi)
    o = torch.ones_like(phi)
    rz = torch.stack([cz, -sz, z, sz, cz, z, z, z, o], dim=1).reshape(-1, 3, 3)
    ry = torch.stack([cy, z, sy, z, o, z, -sy, z, cy], dim=1).reshape(-1, 3, 3)
    return ry @ rz

"""All ACOM refine rows together, through ``refine_orientations`` on CUDA.

The four rows of ``scatterem.reconstruction._backends_acom``
each have their own test against float64 torch. This file runs
the whole refinement with every fast route against every reference route
(forced through ``resolve_backend``) on one planted Au scan: the refined
orientations and scores must agree to float32 rounding (bound below), the
fast routes must take the same words on a second run (no atomics), and the
active-set path (``active_every``, which declines the graph) must agree too.
TEETH: dropping one Adam step from the fast run is outside the bound.
"""

from __future__ import annotations

import pytest
import torch
from _acom_refine_rows import force

from scatterem.reconstruction.crystallography.acom import refine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fast routes are CUDA only"
)

REFERENCE = {
    "acom_refine_peak_sum": "torch",
    "acom_refine_chain": "torch",
    "acom_refine_compose": "torch",
    "acom_refine_graph": "eager",
}

# Float32 rounding of the summed routes over the Adam steps, the bound of
# the graph test. Measured here (sm_86): quats 8.9e-8, corr 3.0e-7 (2.3e-7
# with active_every=5).
BOUND = 2e-6


@pytest.fixture(scope="module")
def scan():
    import test_acom_match as tm  # noqa: PLC0415

    from scatterem.reconstruction.crystallography.acom.match import (  # noqa: PLC0415
        match_orientations,
    )
    from scatterem.reconstruction.crystallography.acom.plan import (  # noqa: PLC0415
        build_orientation_plan,
    )
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    phase = tm._gold_phase()
    table = tm._synthetic_table(
        phase, random_quaternions(48, seed=11), noise_q=0.003
    ).to("cuda")
    plan = build_orientation_plan(phase, tm.WAVELENGTH).to("cuda")
    return table, match_orientations(table, [plan]).quats[:, 0], plan


def _aligned(q):
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def _errors(a, b):
    (qa, ca), (qb, cb) = a, b
    dq = float((_aligned(qa) - _aligned(qb)).abs().max())
    dc = float(((ca - cb).abs() / cb.abs().clamp_min(1e-12)).max())
    return dq, dc


@pytest.mark.parametrize("active_every", [None, 5])
def test_fast_routes_match_the_reference_routes(scan, monkeypatch, active_every):
    table, q0, plan = scan
    kw = {"steps": 20, "active_every": active_every}
    fast = refine.refine_orientations(table, q0, plan, **kw)
    again = refine.refine_orientations(table, q0, plan, **kw)
    assert torch.equal(fast[0], again[0]) and torch.equal(fast[1], again[1])
    force(monkeypatch, REFERENCE)
    ref = refine.refine_orientations(table, q0, plan, **kw)
    dq, dc = _errors(fast, ref)
    assert dq < BOUND and dc < BOUND, (dq, dc)
    # TEETH: one Adam step fewer is far outside the rounding bound
    short = refine.refine_orientations(table, q0, plan, steps=19)
    assert max(_errors(fast, short)) > 10 * BOUND

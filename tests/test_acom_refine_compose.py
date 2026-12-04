"""The Warp rotation composition (``acom/_compose_warp.py``) against torch.

``refine._compose`` takes one Warp kernel each way on CUDA float32, with a
hand-written backward. The rotation AND its gradient with respect to the
rotation vector are checked against the torch composition evaluated in
float64, on rotation vectors that cover ``w = 0``, the series branch of
``h'(t) / t`` (``t < 1/2``) and the closed form (``t >= 1/2``), and on seeds
that are not unit norm. TEETH: the reversed product ``q_seed ⊗ a`` and a
transposed upstream gradient must each fail the same bounds.
"""

from __future__ import annotations

import pytest
import torch
from _acom_refine_rows import force

from scatterem.reconstruction.crystallography.acom import _compose_warp as cw
from scatterem.reconstruction.crystallography.acom import refine
from scatterem.rotation import quaternion

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the Warp composition is CUDA only"
)

BOUND = 2e-6  # float32 forms measured 5.1e-7 (R) and 2.4e-7 (grad)


def _inputs(n=64, seed=7):
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    g = torch.Generator().manual_seed(seed)
    q = random_quaternions(n, seed=seed).double()
    q[n // 2 :] *= 1.3  # to_matrix normalises: not unit seeds too
    w = 0.03 * torch.randn(n, 3, generator=g, dtype=torch.float64)
    w[0] = 0.0
    w[1] = torch.tensor([1e-4, -2e-4, 5e-5])
    w[2:6] *= 30.0  # |w| around 1.5 rad: closed form of h'(t) / t
    w[6] = torch.tensor([0.29, 0.0, 0.0])  # just below the switch at 1/2
    w[7] = torch.tensor([0.0, 0.0, 0.51])  # just above it
    up = torch.randn(n, 3, 3, generator=g, dtype=torch.float64)
    return w, q, up


def _reference(w, q, up, *, reverse=False):
    w = w.clone().requires_grad_(True)
    a = quaternion.from_rotation_vector(w)
    prod = quaternion.multiply(q, a) if reverse else quaternion.multiply(a, q)
    r = quaternion.to_matrix(prod)
    (r * up).sum().backward()
    return r.detach(), w.grad


def _warp(w, q, up):
    w = w.float().cuda().requires_grad_(True)
    r = cw.compose(w, q.float().cuda())
    (r * up.float().cuda()).sum().backward()
    return r.detach().double().cpu(), w.grad.double().cpu()


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def test_value_and_gradient_match_float64_torch():
    w, q, up = _inputs()
    r_ref, g_ref = _reference(w, q, up)
    r, g = _warp(w, q, up)
    assert _rel(r, r_ref) < BOUND
    assert _rel(g, g_ref) < BOUND
    # at w = 0 the gradient is finite and equals torch's
    assert torch.isfinite(g[0]).all()
    assert float((g[0] - g_ref[0]).abs().max()) < BOUND * float(g_ref.abs().max())


def test_teeth_reversed_product_and_transposed_gradient_fail():
    w, q, up = _inputs()
    r, g = _warp(w, q, up)
    r_rev, g_rev = _reference(w, q, up, reverse=True)
    assert _rel(r, r_rev) > 1e-2
    _, g_t = _reference(w, q, up.transpose(-1, -2))
    assert _rel(g, g_t) > 1e-2


def test_route_predicate():
    w = torch.zeros(4, 3, device="cuda")
    q = torch.ones(4, 4, device="cuda")
    assert cw.compose_supported(w, q)
    assert not cw.compose_supported(w.double(), q.double())
    assert not cw.compose_supported(w.cpu(), q.cpu())
    assert not cw.compose_supported(w, q.clone().requires_grad_(True))
    assert not cw.compose_supported(w[:0], q[:0])
    assert not cw.compose_supported(w, q[:3])


def test_refine_takes_the_route_and_matches_torch(monkeypatch):
    w, q, _ = _inputs(n=16)
    w = w.float().cuda()
    q = q.float().cuda()
    calls = []
    real = cw.compose

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(refine, "compose", spy)
    r = refine._compose(w, q)
    assert calls
    r_torch = quaternion.to_matrix(
        quaternion.multiply(quaternion.from_rotation_vector(w), q)
    )
    assert _rel(r.double(), r_torch.double()) < BOUND


def test_forced_torch_row_skips_the_kernel(monkeypatch):
    w, q, _ = _inputs(n=16)
    w = w.float().cuda()
    q = q.float().cuda()
    calls = []
    monkeypatch.setattr(refine, "compose", lambda *a: calls.append(1))
    force(monkeypatch, {"acom_refine_compose": "torch"})
    r = refine._compose(w, q)
    assert not calls
    r_torch = quaternion.to_matrix(
        quaternion.multiply(quaternion.from_rotation_vector(w), q)
    )
    assert torch.equal(r, r_torch)

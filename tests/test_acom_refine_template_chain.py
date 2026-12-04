"""The fused ACOM template chain (``acom/_template_chain_warp.py``) against torch.

The kernels replace ``beam_frame`` -> ``weights`` x excitation gate -> ``qt``
in ``refine._kernel_correlation`` and carry a hand-written backward, so the
values AND the gradient with respect to the rotations are checked against the
torch chain evaluated in float64. TEETH: dropping the gate's ``1 / width``,
using ``omega = 1`` or swapping ``qy`` / ``qx`` must each fail the same bounds.
"""

from __future__ import annotations

import pytest
import torch
from _acom_refine_rows import force

from scatterem.reconstruction.crystallography.acom import _template_chain_warp as tc
from scatterem.reconstruction.crystallography.acom import refine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused chain is CUDA only"
)

WIDTH = 2e-3


@pytest.fixture(scope="module")
def model():
    from test_acom_match import WAVELENGTH, _gold_phase  # noqa: PLC0415

    from scatterem.reconstruction.crystallography.acom.plan import (  # noqa: PLC0415
        build_orientation_plan,
    )

    return build_orientation_plan(_gold_phase(), WAVELENGTH).to("cuda").model


def _torch_chain(r, model, gate_width):
    gb = model.beam_frame(r)
    w_g = model.weights(gb)
    if gate_width is not None:
        w_g = w_g * refine._excitation_gate(gb, model, gate_width)
    return torch.stack([gb[..., 1], gb[..., 0]], dim=-1), w_g


def _rotations(n=24, seed=5):
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    r = refine.quaternion.to_matrix(random_quaternions(n, seed=seed).double())
    # off SO(3) by 1e-3 so the |gb|^2 term of s carries a gradient
    g = torch.Generator().manual_seed(seed)
    return r + 1e-3 * torch.randn(r.shape, generator=g, dtype=torch.float64)


def _run(fn, r, model, gate_width, up_q, up_w):
    r = r.clone().requires_grad_(True)
    qt, w_g = fn(r, model, gate_width)
    ((qt * up_q).sum() + (w_g * up_w).sum()).backward()
    return qt.detach(), w_g.detach(), r.grad


def _rel(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).abs().max() / b.abs().max())


def _compare(model, gate_width, fused_fn=tc.template_chain):
    r = _rotations()
    m = int(model.phase.g.shape[0])
    g = torch.Generator().manual_seed(7)
    up_q = torch.randn(r.shape[0], m, 2, generator=g, dtype=torch.float64)
    up_w = torch.randn(r.shape[0], m, generator=g, dtype=torch.float64)
    ref = _run(_torch_chain, r.cuda(), model, gate_width, up_q.cuda(), up_w.cuda())
    dev = (
        r.float().cuda(),
        model,
        gate_width,
        up_q.float().cuda(),
        up_w.float().cuda(),
    )
    got = _run(fused_fn, *dev)
    return [_rel(a, b) for a, b in zip(got, ref, strict=True)]


@pytest.mark.parametrize("gate_width", [WIDTH, None])
def test_chain_values_and_gradient_match_torch_float64(model, gate_width):
    errs = _compare(model, gate_width)
    assert max(errs) < 2e-5, errs


def _patched_constants(monkeypatch, index, value):
    real = tc._constants

    def patched(r, model, gate_width):
        g, u2w, scalars = real(r, model, gate_width)
        scalars = list(scalars)
        scalars[index] = value
        return g, u2w, scalars

    monkeypatch.setattr(tc, "_constants", patched)


def test_teeth_gate_without_inverse_width_is_caught(model, monkeypatch):
    _patched_constants(monkeypatch, 4, tc.wp.float32(1.0))
    errs = _compare(model, WIDTH)
    assert max(errs[1], errs[2]) > 1e-2, errs


def test_teeth_omega_one_is_caught(model, monkeypatch):
    assert model.omega != 1.0
    _patched_constants(monkeypatch, 1, tc.wp.float32(-1.0))
    errs = _compare(model, WIDTH)
    assert max(errs[1], errs[2]) > 1e-2, errs


def test_teeth_swapped_detector_axes_are_caught(model):
    def swapped(r, model, gate_width):
        qt, w_g = tc.template_chain(r, model, gate_width)
        return qt.flip(-1), w_g

    errs = _compare(model, WIDTH, swapped)
    assert errs[0] > 1e-2 and errs[2] > 1e-2, errs


def test_route_is_cuda_float32_axial_only(model):
    r = _rotations(4).float()
    assert tc.chain_supported(r.cuda(), model)
    assert not tc.chain_supported(r, model)
    assert not tc.chain_supported(r.double().cuda(), model)
    assert not tc.chain_supported(r[:0].cuda(), model)
    dirs = torch.tensor([[0.0, 0.0, 1.0]], device="cuda")
    precession = tc.TemplateModel(
        model.phase, model.wavelength, model.sigma_s, model.excitation_cutoff_q,
        model.omega, beam_dirs=dirs,
    )  # fmt: skip
    assert not tc.chain_supported(r.cuda(), precession)


def test_kernel_correlation_chain_route_equals_its_torch_route(model, monkeypatch):
    """Through ``refine._kernel_correlation`` with both normalizers' forms."""
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    q = random_quaternions(16, seed=5).cuda()
    gb = model.beam_frame(refine.quaternion.to_matrix(q))
    qdet = torch.stack([gb[..., 1], gb[..., 0]], -1)[:, :40].contiguous()
    w_m = torch.rand(16, 40, generator=torch.Generator().manual_seed(1)).cuda()
    w = torch.zeros(16, 3, device="cuda", requires_grad=True)

    calls = []
    real = tc.template_chain

    def spy(*a):
        calls.append(1)
        return real(*a)

    def run():
        w.grad = None
        corr, _ = refine._kernel_correlation(
            refine._compose(w, q), qdet, w_m, model, delta=0.03, gate_width=WIDTH
        )
        corr.sum().backward()
        return corr.detach(), w.grad.clone()

    monkeypatch.setattr(refine, "template_chain", spy)
    fused = run()
    assert calls, "the CUDA float32 axial call did not take the chain route"
    force(monkeypatch, {"acom_refine_chain": "torch"})
    calls.clear()
    torch_route = run()
    assert not calls
    torch.testing.assert_close(fused[0], torch_route[0], rtol=2e-5, atol=0)
    torch.testing.assert_close(fused[1], torch_route[1], rtol=1e-3, atol=1e-4)


def test_backward_tile_reduction_covers_every_reflection(model):
    """The tiled backward reduces all M reflections (M is not a multiple of it)."""
    assert int(model.phase.g.shape[0]) % tc._BLOCK != 0
    assert tc._launch_block() == tc._BLOCK
    assert max(_compare(model, WIDTH)) < 2e-5


def test_teeth_backward_launch_narrower_than_its_stride_is_caught(model, monkeypatch):
    """TEETH: lanes 32..63 never run, so their reflections drop out of dR."""
    monkeypatch.setattr(tc, "_launch_block", lambda: tc._BLOCK // 2)
    errs = _compare(model, WIDTH)
    assert errs[0] < 2e-5 and errs[1] < 2e-5, errs  # the forward is untouched
    assert errs[2] > 1e-2, errs


def test_active_set_model_takes_the_chain_route(model, monkeypatch):
    """A reflection subset (``active_every``) runs the chain, an empty one does not."""
    from scatterem.reconstruction.crystallography.acom._active import (  # noqa: PLC0415
        _active_model,
    )

    r = _rotations(8).float().cuda()
    sub = _active_model(model, r, reach_rad=0.0, gate_width=WIDTH)
    m_sub = int(sub.phase.g.shape[0])
    assert 0 < m_sub < int(model.phase.g.shape[0])
    assert tc.chain_supported(r, sub)
    assert max(_compare(sub, WIDTH)) < 2e-5
    none = _active_model(model, r, reach_rad=0.0, gate_width=-1e3)
    assert int(none.phase.g.shape[0]) == 0
    assert not tc.chain_supported(r, none)


def test_chain_route_is_deterministic(model):
    """No atomics: two runs give the same words."""
    first = _run(tc.template_chain, *_device_case(model))
    second = _run(tc.template_chain, *_device_case(model))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _device_case(model):
    r = _rotations()
    m = int(model.phase.g.shape[0])
    g = torch.Generator().manual_seed(7)
    up_q = torch.randn(r.shape[0], m, 2, generator=g)
    up_w = torch.randn(r.shape[0], m, generator=g)
    return r.float().cuda(), model, WIDTH, up_q.cuda(), up_w.cuda()

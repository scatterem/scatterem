"""The fused ACOM refine kernel (``acom/_kernel_corr_warp.py``) against torch.

The kernel replaces the dense ``(B, P, M)`` peak-template stage of
``refine._kernel_correlation`` and carries a hand-written backward, so the
value AND both gradients are checked against the dense formula evaluated in
float64. TEETH: a kernel that drops the ``1 / delta^2`` factor of ``G``, or
reads another pattern's peaks, fails the same bounds.
"""

from __future__ import annotations

import pytest
import torch
from _acom_refine_rows import force

from scatterem.reconstruction.crystallography.acom import _kernel_corr_warp as kc
from scatterem.reconstruction.crystallography.acom import refine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused kernel is CUDA only"
)

DELTA = 0.03


def _dense(qt, w_g, qdet, w_m, delta):
    d2 = (qdet[:, :, None, :] - qt[:, None, :, :]).square().sum(-1)
    kern = torch.exp(-d2 / (2.0 * delta**2))
    return (w_m[:, :, None] * w_g[:, None, :] * kern).sum(dim=(1, 2))


def _case(b=7, p=13, m=29, seed=0):
    g = torch.Generator().manual_seed(seed)
    qdet = torch.rand(b, p, 2, generator=g) * 0.4 - 0.2
    qt = qdet[:, torch.randint(0, p, (m,), generator=g)] + 0.02 * torch.randn(
        b, m, 2, generator=g
    )
    w_m = torch.rand(b, p, generator=g)
    w_m[:, -3:] = 0.0  # padded peaks
    w_g = torch.rand(b, m, generator=g)
    return qt, w_g, qdet, w_m


def _grads(fn, qt, w_g, qdet, w_m, upstream):
    qt = qt.clone().requires_grad_(True)
    w_g = w_g.clone().requires_grad_(True)
    num = fn(qt, w_g, qdet, w_m, DELTA)
    (num * upstream).sum().backward()
    return num.detach(), qt.grad, w_g.grad


def _rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


def _compare(fused_fn):
    qt, w_g, qdet, w_m = _case()
    upstream = torch.linspace(0.5, 1.5, qt.shape[0])
    ref = _grads(
        _dense,
        qt.double(),
        w_g.double(),
        qdet.double(),
        w_m.double(),
        upstream.double(),
    )
    dev = [t.cuda() for t in (qt, w_g, qdet, w_m)]
    got = _grads(fused_fn, *dev, upstream.cuda())
    return [_rel(g.cpu(), r) for g, r in zip(got, ref, strict=True)]


def test_fused_value_and_gradients_match_dense_float64():
    errs = _compare(kc.fused_numerator)
    assert max(errs) < 2e-5, errs


def test_teeth_missing_inverse_delta_squared_is_caught(monkeypatch):
    real = kc._sums

    def no_scale(qt, qdet, w_m, delta):
        s, g = real(qt, qdet, w_m, delta)
        return s, g * (delta * delta)

    monkeypatch.setattr(kc, "_sums", no_scale)
    errs = _compare(kc.fused_numerator)
    assert errs[1] > 1e-2, errs  # the qt gradient
    assert max(errs[0], errs[2]) < 2e-5  # value and w_g gradient unaffected


def test_teeth_mixed_patterns_are_caught(monkeypatch):
    real = kc._sums

    def rolled(qt, qdet, w_m, delta):
        return real(qt, qdet.roll(1, dims=0), w_m.roll(1, dims=0), delta)

    monkeypatch.setattr(kc, "_sums", rolled)
    errs = _compare(kc.fused_numerator)
    assert errs[0] > 1e-2, errs


def test_route_is_cuda_float32_with_constant_peaks_only():
    qt, w_g, qdet, w_m = (t.cuda() for t in _case())
    assert kc.peak_sum_supported(qt, w_g, qdet, w_m)
    assert not kc.peak_sum_supported(qt.cpu(), w_g.cpu(), qdet.cpu(), w_m.cpu())
    assert not kc.peak_sum_supported(qt.double(), w_g.double(), qdet.double(), w_m)
    assert not kc.peak_sum_supported(qt, w_g, qdet.requires_grad_(True), w_m)


def test_kernel_correlation_fused_route_equals_its_torch_route(monkeypatch):
    """Through ``refine._kernel_correlation`` on a real plan, gated objective."""
    from test_acom_match import WAVELENGTH, _gold_phase  # noqa: PLC0415

    from scatterem.reconstruction.crystallography.acom.plan import (  # noqa: PLC0415
        build_orientation_plan,
    )
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    plan = build_orientation_plan(_gold_phase(), WAVELENGTH).to("cuda")
    model = plan.model
    q = random_quaternions(16, seed=5).cuda()
    gb = model.beam_frame(refine.quaternion.to_matrix(q))
    qdet = torch.stack([gb[..., 1], gb[..., 0]], -1)[:, :40].contiguous()
    w_m = torch.rand(16, 40, generator=torch.Generator().manual_seed(1)).cuda()
    w = torch.zeros(16, 3, device="cuda", requires_grad=True)

    calls = []
    real = kc._sums

    def spy(*a):
        calls.append(1)
        return real(*a)

    def run():
        w.grad = None
        r = refine._compose(w, q)
        corr, _ = refine._kernel_correlation(
            r, qdet, w_m, model, delta=plan.delta, gate_width=2e-3
        )
        corr.sum().backward()
        return corr.detach(), w.grad.clone()

    monkeypatch.setattr(kc, "_sums", spy)
    fused = run()
    assert calls, "the CUDA float32 call did not take the fused route"
    force(monkeypatch, {"acom_refine_peak_sum": "torch"})
    calls.clear()
    dense = run()
    assert not calls
    torch.testing.assert_close(fused[0], dense[0], rtol=2e-5, atol=0)
    torch.testing.assert_close(fused[1], dense[1], rtol=1e-3, atol=1e-4)


def test_chunk_budget_follows_the_route(monkeypatch):
    """The budget predicts the route ``_kernel_correlation`` takes.

    CUDA float32 takes the fused route and its smaller estimate; float64 seeds
    make the template float64, so the dense route and the dense estimate. A
    row forced to torch gives the dense estimate too.
    """
    from test_acom_match import WAVELENGTH, _gold_phase  # noqa: PLC0415

    from scatterem.reconstruction.crystallography.acom.plan import (  # noqa: PLC0415
        build_orientation_plan,
    )
    from scatterem.rotation.sampling import random_quaternions  # noqa: PLC0415

    model = build_orientation_plan(_gold_phase(), WAVELENGTH).to("cuda").model
    q = random_quaternions(4, seed=5).cuda().float()
    qdet = torch.rand(4, 40, 2, generator=torch.Generator().manual_seed(2)).cuda()
    w_m = torch.rand(4, 40, generator=torch.Generator().manual_seed(3)).cuda()
    assert refine._takes_fused_route(q, qdet, w_m, model)
    assert not refine._takes_fused_route(q.double(), qdet, w_m, model)
    assert not refine._takes_fused_route(q[:0], qdet[:0], w_m[:0], model)
    fused = refine._refine_bytes_per_pattern(qdet, model, fused=True)
    assert fused < refine._refine_bytes_per_pattern(qdet, model) / 10
    force(monkeypatch, {"acom_refine_peak_sum": "torch"})
    assert not refine._takes_fused_route(q, qdet, w_m, model)

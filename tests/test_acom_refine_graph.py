"""The CUDA-graph route of ACOM refinement (``acom/_refine_graph.py``).

The graph route replays the Adam steps of ``refine._refine_chunk`` from one
captured step. It must give the eager loop's result: bit for bit against an
eager loop with ``capturable=True`` Adam, and to float32 rounding against the
default Adam of the eager route. TEETH: a loop that skips the schedule (a
constant step size) or drops one step is far outside that rounding bound.
The row ``acom_refine_graph`` declines an active-set rebuild, another device
and a device whose capture failed; a failed capture runs the block eagerly.
"""

from __future__ import annotations

import contextlib

import pytest
import torch
from _acom_refine_rows import force

from scatterem.reconstruction.crystallography.acom import _refine_graph as rg
from scatterem.reconstruction.crystallography.acom import refine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the graph route is CUDA only"
)

LR, STEPS = 5e-2, 40


def _problem():
    g = torch.Generator().manual_seed(3)
    target = (torch.randn(50, 3, generator=g) * 0.3).cuda()
    scale = (torch.rand(50, 3, generator=g) + 0.2).cuda()

    def loss(w):
        return (scale * (w - target).square()).sum() + (w.sin() * scale).sum()

    return loss


def _eager(loss, *, lr=LR, steps=STEPS, schedule=True, capturable=True):
    w = torch.zeros(50, 3, device="cuda", requires_grad=True)
    if capturable:
        dev_lr = torch.tensor(lr, device="cuda")
        opt = torch.optim.Adam([w], lr=dev_lr, capturable=True)
    else:
        opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad()
        loss(w).backward()
        opt.step()
        if schedule:
            sched.step()
    return w.detach()


def _err(a, b):
    return float((a - b).abs().max())


def test_graph_route_matches_the_eager_loop():
    loss = _problem()
    like = torch.zeros(1, device="cuda")
    got = rg.adam_cosine_graphed(loss, (50, 3), like, lr=LR, steps=STEPS)
    # the replays are the eager capturable loop, bit for bit
    assert torch.equal(got, _eager(loss))
    # capturable Adam computes its bias corrections on the device: float32
    # rounding against the default Adam (measured 5.2e-6 at |w| 0.92)
    assert _err(got, _eager(loss, capturable=False)) < 2e-5
    # TEETH: a missing schedule or a missing step is far outside that bound
    assert _err(_eager(loss, schedule=False), got) > 1e-3
    assert _err(_eager(loss, steps=STEPS - 1), got) > 2e-5


def test_repeated_calls_retain_no_memory():
    # A new side stream per call kept one cuBLAS workspace per call
    from scatterem._full_precision import full_precision_einsum  # noqa: PLC0415

    big = torch.randn(512, 3, 64, device="cuda")

    def loss(w):
        return full_precision_einsum("bim,bi->bm", big, w).square().sum()

    like = torch.zeros(1, device="cuda")
    rg.adam_cosine_graphed(loss, (512, 3), like, lr=LR, steps=10)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    for _ in range(3):
        rg.adam_cosine_graphed(loss, (512, 3), like, lr=LR, steps=10)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before
    # a private pool per capture kept its blocks reserved after ``reset``
    # (+258 MiB per call on the lb_d1 block); one pool per device does not
    assert torch.cuda.memory_reserved() == reserved


def test_an_out_of_memory_capture_is_tried_again_flushed(monkeypatch):
    seen = []
    real = rg.graph_capture

    def capture(graph, stream=None, *, flush, pool=None):
        seen.append(flush)
        if not flush:
            raise torch.OutOfMemoryError("capture (test)")
        return real(graph, stream, flush=flush, pool=pool)

    monkeypatch.setattr(rg, "graph_capture", capture)
    loss = _problem()
    like = torch.zeros(1, device="cuda")
    try:
        out = rg.adam_cosine_graphed(loss, (50, 3), like, lr=LR, steps=STEPS)
        assert seen == [False, True]
        # the second try starts again from w = 0: the eager loop, bit for bit
        assert torch.equal(out, _eager(loss))
        assert rg.refine_graph_supported(like.expand(4, 4), 200, None)
    finally:
        rg.clear_refine_graphs()


def test_route_predicate(monkeypatch):
    q = torch.zeros(4, 4)
    assert not rg.refine_graph_supported(q, 200, None)  # CPU
    qc = q.cuda()
    assert rg.refine_graph_supported(qc, 200, None)
    assert not rg.refine_graph_supported(qc, rg.WARMUP_STEPS + 1, None)
    assert not rg.refine_graph_supported(qc[:0], 200, None)
    assert not rg.refine_graph_supported(qc, 200, 5)  # active-set rebuilds
    with torch.no_grad():
        assert not rg.refine_graph_supported(qc, 200, None)
    # off the current device (mocked: this host may have one GPU)
    monkeypatch.setattr(rg.torch.cuda, "current_device", lambda: qc.get_device() + 1)
    assert not rg.refine_graph_supported(qc, 200, None)


def _scan():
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
        phase, random_quaternions(64, seed=5), noise_q=0.003
    ).to("cuda")
    plan = build_orientation_plan(phase, tm.WAVELENGTH).to("cuda")
    return table, match_orientations(table, [plan]).quats[:, 0], plan


def _spy_graphed(monkeypatch):
    calls = []
    real = rg.adam_cosine_graphed

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(refine, "adam_cosine_graphed", spy)
    return calls


def test_refine_orientations_graph_route_matches_eager(monkeypatch):
    table, q0, plan = _scan()
    calls = _spy_graphed(monkeypatch)
    for normalizer in ("current", "seed"):
        calls.clear()
        q_g, c_g = refine.refine_orientations(
            table, q0, plan, steps=30, normalizer=normalizer
        )
        assert calls == [1]
        with monkeypatch.context() as m:
            force(m, {"acom_refine_graph": "eager"})
            q_e, c_e = refine.refine_orientations(
                table, q0, plan, steps=30, normalizer=normalizer
            )
        assert calls == [1]
        rel = float(((c_g - c_e).abs() / c_e.abs().clamp_min(1e-12)).max())
        assert rel < 2e-6

        def aligned(q):
            return q * torch.where(q[:, :1] < 0, -1.0, 1.0)

        assert _err(aligned(q_g), aligned(q_e)) < 2e-6


def test_active_set_rebuilds_run_the_eager_loop(monkeypatch):
    table, q0, plan = _scan()
    calls = _spy_graphed(monkeypatch)
    refine.refine_orientations(table, q0, plan, steps=12, active_every=4)
    assert calls == []
    refine.refine_orientations(table, q0, plan, steps=12)
    assert calls == [1]


def test_a_failed_capture_runs_eagerly_once(monkeypatch):
    """The block is refined eagerly from the start; the device is then declined."""
    table, q0, plan = _scan()
    force(monkeypatch, {"acom_refine_graph": "eager"})
    q_e, c_e = refine.refine_orientations(table, q0, plan, steps=12)
    monkeypatch.undo()
    attempts = []

    @contextlib.contextmanager
    def failing(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("capture failed (test)")
        yield

    monkeypatch.setattr(rg, "graph_capture", failing)
    try:
        q_f, c_f = refine.refine_orientations(table, q0, plan, steps=12)
        assert attempts == [1]
        assert torch.equal(q_f, q_e) and torch.equal(c_f, c_e)
        assert not rg.refine_graph_supported(q0, 12, None)
        refine.refine_orientations(table, q0, plan, steps=12)
        assert attempts == [1]  # declined, not captured again
    finally:
        rg.clear_refine_graphs()
    assert rg.refine_graph_supported(q0, 12, None)

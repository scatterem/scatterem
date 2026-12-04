"""Forward model and log-likelihood of the point-process refiner."""

import math

import pytest
import torch
from test_acom_refine import _plan, _template_table

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom._pointprocess_core import (
    DetectionModel,
    KinematicIntensity,
    Padded,
    beam_frames,
    loglik,
    pad_table,
)
from scatterem.reconstruction.crystallography.acom._tdist import t_logpdf, t_sf
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions


def test_kinematic_intensity_equals_template_prediction_at_plan_sigma() -> None:
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.02)
    q = random_quaternions(3, seed=0)
    w = torch.zeros(3, 1, 3)
    gb, p = beam_frames(q[:, None], w, plan.model)
    log_sigma = torch.full((3, 1), math.log(0.02))
    j = KinematicIntensity(plan.model)(gb, log_sigma, w)
    qd, it, ex = plan.model.predict(quaternion.to_matrix(q))
    # predict() has omega = 1 and zeroes unexcited reflections.
    assert ex.any()
    assert not ex.all()
    assert j.shape == (3, 1, it.shape[1])
    assert torch.allclose(j[:, 0] * ex, it, rtol=1e-4, atol=1e-9)
    assert torch.allclose(p[:, 0], qd, atol=1e-6)


def test_wider_sigma_raises_off_sphere_intensity_only() -> None:
    for kwargs in ({}, {"precession_deg": 1.0, "n_precession": 12}):
        plan = _plan(sigma_s=0.02, **kwargs)
        model = plan.model
        q = random_quaternions(2, seed=1)
        w = torch.zeros(2, 1, 3)
        gb, _ = beam_frames(q[:, None], w, model)
        if not kwargs:
            # Put reflection 0 on the Ewald sphere: s = 0. The 1e-5 tolerance
            # covers the float32 rounding of the pinned s.
            lam = model.wavelength
            gxy2 = gb[..., 0, 0].square() + gb[..., 0, 1].square()
            gz = (1.0 - torch.sqrt(1.0 - lam**2 * gxy2)) / lam
            gb = gb.clone()
            gb[..., 0, 2] = gz
            assert model._s(gb)[..., 0].abs().max() < 1e-5
        kin = KinematicIntensity(model)
        j_lo = kin(gb, torch.full((2, 1), math.log(0.02)), w)
        j_hi = kin(gb, torch.full((2, 1), math.log(0.04)), w)
        assert (j_hi >= j_lo - 1e-9).all()
        assert (j_hi > j_lo).any()
        if not kwargs:
            assert torch.allclose(j_hi[..., 0], j_lo[..., 0], atol=1e-6)


def test_beam_frames_rotvec_rotates_about_the_seed() -> None:
    model = _plan(sigma_s=0.02).model
    q = random_quaternions(2, seed=2)[:, None]
    theta = math.radians(1.0)
    gb0, p0 = beam_frames(q, torch.zeros(2, 1, 3), model)

    # Rotation about the beam: the detector positions turn by theta.
    wz = torch.tensor([0.0, 0.0, theta]).expand(2, 1, 3)
    gbz, pz = beam_frames(q, wz, model)
    c, s = math.cos(theta), math.sin(theta)
    qy, qx = p0[..., 0], p0[..., 1]
    assert torch.allclose(pz[..., 1], c * qx - s * qy, atol=1e-6)
    assert torch.allclose(pz[..., 0], s * qx + c * qy, atol=1e-6)
    assert torch.allclose(gbz[..., 2], gb0[..., 2], atol=1e-6)

    # Tilt about x: g_z changes, |g| does not.
    wx = torch.tensor([theta, 0.0, 0.0]).expand(2, 1, 3)
    gbx, _ = beam_frames(q, wx, model)
    assert (gbx[..., 2] - gb0[..., 2]).abs().max() > 1e-4
    assert torch.allclose(gbx.norm(dim=-1), gb0.norm(dim=-1), atol=1e-6)


@pytest.mark.parametrize("kwargs", [{}, {"precession_deg": 1.0, "n_precession": 12}])
def test_beam_frames_handles_several_components_and_gradient(kwargs) -> None:
    model = _plan(sigma_s=0.02, **kwargs).model
    q = random_quaternions(6, seed=3).reshape(3, 2, 4)
    w = torch.zeros(3, 2, 3, requires_grad=True)
    gb, p = beam_frames(q, w, model)
    assert gb.shape == (3, 2, model.phase.g.shape[0], 3)
    assert p.shape == (3, 2, model.phase.g.shape[0], 2)
    one, _ = beam_frames(q[:, 1:], torch.zeros(3, 1, 3), model)
    assert torch.allclose(gb[:, 1:], one, atol=1e-6)
    log_sigma = torch.full((3, 2), math.log(0.02), requires_grad=True)
    j = KinematicIntensity(model)(gb, log_sigma, w)
    j.sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert w.grad.abs().sum() > 0
    assert log_sigma.grad is not None and torch.isfinite(log_sigma.grad).all()


def test_precession_underflow_keeps_value_and_gradients_finite() -> None:
    model = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.02).model
    q = random_quaternions(3, seed=4)[:, None]
    w = torch.zeros(3, 1, 3)
    gb, _ = beam_frames(q, w, model)
    gb = gb.detach().requires_grad_()
    log_sigma = torch.full((3, 1), math.log(1e-4), requires_grad=True)
    # Every direction's envelope underflows for most reflections.
    s2 = model._s(gb).square()
    assert (torch.exp(-s2 / (2 * 1e-8)).mean(0) == 0).any()
    j = KinematicIntensity(model)(gb, log_sigma, w)
    assert torch.isfinite(j).all()
    j.sum().backward()
    assert gb.grad is not None and torch.isfinite(gb.grad).all()
    assert log_sigma.grad is not None and torch.isfinite(log_sigma.grad).all()


SIGMA_Q = 0.01
AREA = 50.0
LOG_SIGMA = math.log(0.02)


def _setup(n: int = 8, seed: int = 5):
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.02)
    q = random_quaternions(n, seed=seed)
    padded = pad_table(_template_table(plan, q), plan.model)
    return plan, q, padded


def _args(n: int, log_b: float = -3.0, k: int = 1):
    return dict(
        w=torch.zeros(n, k, 3),
        log_a=torch.zeros(n, k),
        log_sigma=torch.full((n, k), LOG_SIGMA),
        log_b=torch.full((n,), log_b),
    )


def _run(plan, q, padded, det=None, intensity=None, **over):
    a = _args(len(q))
    a.update(over)
    det = det or DetectionModel(log_thr=-20.0, sigma_i=0.5)
    intensity = intensity or KinematicIntensity(plan.model)
    return loglik(
        a["w"],
        a["log_a"],
        a["log_sigma"],
        a["log_b"],
        q[:, None],
        padded,
        plan.model,
        intensity,
        det,
        SIGMA_Q,
        AREA,
    )


def test_loglik_is_maximal_at_the_generating_orientation_on_template_peaks() -> None:
    plan, q, padded = _setup()
    ll0, _ = _run(plan, q, padded)
    g = torch.Generator().manual_seed(0)
    for _ in range(4):
        axis = torch.randn(len(q), 1, 3, generator=g)
        axis = axis / axis.norm(dim=-1, keepdim=True)
        ll1, _ = _run(plan, q, padded, w=axis * math.radians(1.0))
        assert (ll0 > ll1).all()


class _StubIntensity:
    """Fixed reflection intensities: bright, medium, then negligible."""

    def __init__(self, values: dict[int, float]) -> None:
        self.values = values

    def __call__(self, g_beam, log_sigma, w):
        j = torch.full(g_beam.shape[:3], 1e-12)
        for m, v in self.values.items():
            j[..., m] = v
        return j


def test_empty_pattern_loglik_equals_minus_expected_detections() -> None:
    plan, q, _ = _setup(n=2)
    padded = Padded(
        torch.zeros(2, 1, 2), torch.zeros(2, 1), torch.zeros(2, 1, dtype=torch.bool)
    )
    det = DetectionModel(log_thr=-3.0, sigma_i=0.7)
    ll, r = _run(plan, q, padded, det=det)
    gb, _ = beam_frames(q[:, None], torch.zeros(2, 1, 3), plan.model)
    j = KinematicIntensity(plan.model)(
        gb, torch.full((2, 1), LOG_SIGMA), torch.zeros(2, 1, 3)
    )
    log_i = torch.log(j.clamp_min(1e-12))
    d = t_sf((det.log_thr - log_i) / det.sigma_i, det.nu)
    expected = -d.sum((1, 2)) - math.exp(-3.0) * AREA
    assert (d > 1e-3).any()
    assert torch.allclose(ll, expected, atol=1e-5)
    assert (r == 0).all()


def test_undetected_bright_reflection_costs_about_one_nat() -> None:
    plan, q, _ = _setup(n=1)
    stub = _StubIntensity({0: 1.0, 1: 1e-2})
    gb, p = beam_frames(q[:, None], torch.zeros(1, 1, 3), plan.model)
    # One peak matches reflection 0 exactly. Reflection 1 has no peak.
    padded = Padded(
        p[:, 0, :1].clone(), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool)
    )
    kw = dict(sigma_i=0.1)
    # Detection of reflection 1 is certain below log(1e-4), absent above log(0.1).
    ll_lo, _ = _run(
        plan, q, padded, det=DetectionModel(math.log(1e-4), **kw), intensity=stub
    )
    ll_hi, _ = _run(
        plan, q, padded, det=DetectionModel(math.log(0.1), **kw), intensity=stub
    )
    assert float(ll_hi - ll_lo) == pytest.approx(1.0, abs=1e-3)


def test_loglik_matches_the_direct_formula() -> None:
    plan, q, padded = _setup(n=2)
    det = DetectionModel(log_thr=-6.0, sigma_i=0.8)
    log_b = -2.0
    a = _args(2, log_b=log_b)
    a["w"] = torch.tensor([[[0.003, -0.002, 0.004]], [[0.0, 0.001, -0.003]]])
    ll, r = _run(plan, q, padded, det=det, **a)
    gb, p = beam_frames(q[:, None], a["w"], plan.model)
    j = KinematicIntensity(plan.model)(gb, a["log_sigma"], a["w"])
    log_i = torch.log(j.clamp_min(1e-12)).double()
    d = t_sf((det.log_thr - log_i) / det.sigma_i, det.nu)
    for b in range(2):
        total = -d[b].sum() - math.exp(log_b) * AREA
        n_valid = int(padded.valid[b].sum())
        for m in range(n_valid):
            diff = padded.qdet[b, m].double() - p[b, 0].double()
            lp = -diff.square().sum(-1) / (2 * SIGMA_Q**2) - math.log(
                2 * math.pi * SIGMA_Q**2
            )
            z = (padded.log_y[b, m].double() - log_i[b, 0]) / det.sigma_i
            terms = (
                torch.log(d[b, 0]) + lp + t_logpdf(z, det.nu) - math.log(det.sigma_i)
            )
            terms = torch.cat([terms, torch.tensor([log_b], dtype=torch.double)])
            total = total + torch.logsumexp(terms, 0)
            assert float(r[b, m, 0]) == pytest.approx(
                float(torch.softmax(terms, 0)[:-1].sum()), abs=1e-4
            )
        assert float(ll[b]) == pytest.approx(float(total), rel=1e-4, abs=1e-3)


def test_no_excited_reflection_gives_finite_loglik_and_gradient() -> None:
    plan, q, padded = _setup(n=3)
    ls = torch.full((3, 1), math.log(1e-6), requires_grad=True)
    w = torch.zeros(3, 1, 3, requires_grad=True)
    log_a = torch.zeros(3, 1, requires_grad=True)
    log_b = torch.full((3,), -3.0, requires_grad=True)
    gb, _ = beam_frames(q[:, None], w, plan.model)
    assert (KinematicIntensity(plan.model)(gb, ls, w) == 0).all()
    ll, r = _run(plan, q, padded, w=w, log_a=log_a, log_sigma=ls, log_b=log_b)
    assert torch.isfinite(ll).all()
    assert torch.isfinite(r).all()
    ll.sum().backward()
    for t in (w, log_a, ls, log_b):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_nonpositive_intensity_and_direct_beam_are_masked() -> None:
    plan = _plan(precession_deg=1.0, n_precession=12, sigma_s=0.02)
    q = random_quaternions(1, seed=6)
    base = _template_table(plan, q)
    qd = torch.cat([base.qdet, torch.tensor([[0.1, 0.1], [0.2, -0.1], [0.0, 0.0]])])
    inten = torch.cat([base.intensity, torch.tensor([0.0, -1.0, 1e6])])
    rows = torch.zeros(len(qd), dtype=torch.long)
    dirty = BraggPeakTable.from_peak_list(rows, qd, inten, scan_shape=(1, 1))
    pd_dirty, pd_clean = pad_table(dirty, plan.model), pad_table(base, plan.model)
    n = len(base.qdet)
    assert int(pd_dirty.valid.sum()) == n
    assert torch.isfinite(pd_dirty.log_y).all()
    ll_d, r_d = _run(plan, q, pd_dirty)
    ll_c, _ = _run(plan, q, pd_clean)
    assert torch.isfinite(ll_d).all()
    assert torch.allclose(ll_d, ll_c, atol=1e-4)
    assert (r_d[~pd_dirty.valid] == 0).all()


def test_responsibilities_are_consistent_with_the_background_gradient() -> None:
    plan, q, padded = _setup(n=4)
    log_b = torch.full((4,), -3.0, requires_grad=True)
    ll, r = _run(plan, q, padded, log_b=log_b)
    ll.sum().backward()
    assert (r >= 0).all() and (r.sum(-1) <= 1 + 1e-5).all()
    assert (r[~padded.valid] == 0).all()
    r_bg = (padded.valid.float() - r.sum(-1)).sum(-1)
    # d ll / d log_b = sum_m r_bg - exp(log_b) * area
    expected = r_bg - torch.exp(log_b.detach()) * AREA
    assert torch.allclose(log_b.grad, expected, atol=1e-4)
    # Strong background takes every peak; no background takes the matches.
    _, r_hi = _run(plan, q, padded, log_b=torch.full((4,), 30.0))
    _, r_lo = _run(plan, q, padded, log_b=torch.full((4,), -30.0))
    assert r_hi.sum() < 1e-3
    assert r_lo.sum(-1)[padded.valid].min() > 0.99

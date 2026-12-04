"""CUDA pathway: Warp harmonics against the torch reference."""

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table
from test_acom_refine import _perturb, _precession_plan, _template_table

from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom import (
    fit_detection_model,
    refine_orientations_pointprocess,
)
from scatterem.reconstruction.crystallography.acom._harmonics_warp import (
    pattern_harmonics_warp,
    pattern_harmonics_warp_supported,
)
from scatterem.reconstruction.crystallography.acom.harmonics import pattern_harmonics
from scatterem.reconstruction.crystallography.acom.plan import build_orientation_plan
from scatterem.rotation.sampling import random_quaternions

pytestmark = pytest.mark.gpu


def _cuda_table():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    phase = _gold_phase()
    table = _synthetic_table(phase, random_quaternions(64, seed=23))
    return phase, table.to("cuda")


def test_warp_harmonics_match_torch_reference() -> None:
    _, table = _cuda_table()
    q_shells = torch.linspace(0.4, 1.4, 13, device="cuda")
    kw = dict(
        batch_index=table.scan_index_per_peak(),
        qdet=table.qdet,
        intensity=table.intensity,
        n_patterns=64,
        q_shells=q_shells,
        n_harmonics=181,
        delta=0.08,
        omega=0.25,
    )
    assert pattern_harmonics_warp_supported(table.qdet, table.intensity)
    ref = pattern_harmonics(**kw, use_warp=False)
    got = pattern_harmonics(**kw, use_warp=True)  # the kernel + the shared envelope
    assert got.shape == ref.shape == (64, 13, 181) and got.dtype == torch.complex64
    scale = ref.abs().max()
    assert torch.allclose(got, ref, atol=2e-4 * scale, rtol=0), (got - ref).abs().max()
    # the default dispatch picks the kernel on CUDA and agrees too
    auto = pattern_harmonics(**kw)
    assert torch.equal(auto, got)  # same kernel, fixed summation order
    # the raw kernel output is the un-enveloped sum: DC terms agree exactly
    raw = pattern_harmonics_warp(**kw)
    assert torch.allclose(raw[..., 0], ref[..., 0], atol=2e-4 * scale, rtol=0)


def test_warp_harmonics_empty_pattern_is_zero() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    out = pattern_harmonics_warp(
        batch_index=torch.zeros(0, dtype=torch.long, device="cuda"),
        qdet=torch.zeros(0, 2, device="cuda"),
        intensity=torch.zeros(0, device="cuda"),
        n_patterns=2,
        q_shells=torch.tensor([0.5], device="cuda"),
        n_harmonics=8,
        delta=0.08,
        omega=0.25,
    )
    assert out.shape == (2, 1, 8) and (out == 0).all()


def _crowded_peaks(n_patterns: int, per_pattern: int, seed: int):
    """Many peaks on few shells: many terms per output row, so order matters."""
    gen = torch.Generator().manual_seed(seed)
    n = n_patterns * per_pattern
    radius = 0.5 + 0.02 * torch.randn(n, generator=gen)
    phi = 2 * torch.pi * torch.rand(n, generator=gen)
    qdet = torch.stack([radius * torch.sin(phi), radius * torch.cos(phi)], dim=1)
    intensity = 1.0 + 100.0 * torch.rand(n, generator=gen)
    return qdet.cuda(), intensity.cuda()


def test_warp_harmonics_are_deterministic() -> None:
    """Two calls give the same bits, also with peaks not sorted by pattern.

    The kernel used float atomics before, and their order changed from run
    to run: about 1e-6 relative here, enough to move the coarse matches and,
    through them, the point-process refinement by degrees.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n_patterns, per_pattern = 16, 2000
    qdet, intensity = _crowded_peaks(n_patterns, per_pattern, seed=0)
    kw = dict(
        n_patterns=n_patterns,
        q_shells=torch.tensor([0.45, 0.5, 0.55], device="cuda"),
        n_harmonics=181,
        delta=0.08,
        omega=0.25,
    )
    # interleaved: peak i belongs to pattern i % n_patterns
    batch = torch.arange(qdet.shape[0], device="cuda") % n_patterns
    first = pattern_harmonics_warp(
        batch_index=batch, qdet=qdet, intensity=intensity, **kw
    )
    for _ in range(5):
        again = pattern_harmonics_warp(
            batch_index=batch, qdet=qdet, intensity=intensity, **kw
        )
        assert torch.equal(again, first)
    # the same peaks in CSR order, the order within a pattern kept
    order = torch.sort(batch, stable=True).indices
    csr = pattern_harmonics_warp(
        batch_index=batch[order], qdet=qdet[order], intensity=intensity[order], **kw
    )
    assert torch.equal(csr, first)
    # the DC term of the raw kernel output against the torch sum
    ref = pattern_harmonics(
        batch_index=batch, qdet=qdet, intensity=intensity, use_warp=False, **kw
    )
    scale = ref.abs().max()
    assert torch.allclose(first[..., 0], ref[..., 0], atol=2e-4 * scale, rtol=0)


def test_match_and_mixture_refinement_on_cuda_are_reproducible() -> None:
    """Match, detection fit and joint refinement: two runs, the same bits."""
    from scatterem.reconstruction.crystallography.acom.match import match_orientations

    phase, table = _cuda_table()
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=3.0, n_gamma=180)
    plan = plan.to("cuda")

    def run():
        res = match_orientations(table, [plan], num_matches=2)
        det = fit_detection_model(table, res.quats, plan, steps=50)
        out = refine_orientations_pointprocess(
            table, res.quats, plan, detection=det, steps=40
        )
        return res, det, out

    res_a, det_a, out_a = run()
    res_b, det_b, out_b = run()
    assert torch.equal(res_a.quats, res_b.quats)
    assert torch.equal(res_a.corr, res_b.corr)
    assert (det_a.log_thr, det_a.sigma_i, det_a.sigma_s) == (
        det_b.log_thr,
        det_b.sigma_i,
        det_b.sigma_s,
    )
    assert torch.equal(out_a.quats, out_b.quats)
    assert torch.equal(out_a.loglik, out_b.loglik)


def test_full_pipeline_on_cuda_agrees_with_cpu() -> None:
    from scatterem.crystal.orientation import misorientation_deg_sym
    from scatterem.reconstruction.crystallography.acom.match import match_orientations
    from scatterem.reconstruction.crystallography.acom.phase import decompose_phases
    from scatterem.reconstruction.crystallography.acom.plan import (
        build_orientation_plan,
    )
    from scatterem.reconstruction.crystallography.acom.refine import refine_orientations

    phase, table_gpu = _cuda_table()
    table_cpu = table_gpu.to("cpu")
    plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=3.0, n_gamma=180)
    plan_gpu = plan.to("cuda")
    assert plan_gpu.coeffs.is_cuda and plan_gpu.phase.g.is_cuda
    cpu = match_orientations(table_cpu, [plan], num_matches=2)
    gpu = match_orientations(table_gpu, [plan_gpu], num_matches=2)
    assert gpu.quats.is_cuda and gpu.reliability.is_cuda
    ops = plan.laue_ops
    d = misorientation_deg_sym(gpu.quats[:, 0].cpu(), cpu.quats[:, 0], ops)
    assert (d < 0.5).float().mean() >= 0.95, d
    assert torch.allclose(gpu.corr[:, 0].cpu(), cpu.corr[:, 0], rtol=2e-3, atol=1e-4)
    # the second match runs on attenuated peaks, which amplifies float32
    # differences between the Warp recurrence and torch: compare orientations
    d2 = misorientation_deg_sym(gpu.quats[:, 1].cpu(), cpu.quats[:, 1], ops)
    assert (d2 < 1.0).float().mean() >= 0.8, d2
    # refinement and the phase fit run on the device too
    rq, rc = refine_orientations(table_gpu, gpu.quats[:, 0], plan_gpu, steps=10)
    assert rq.is_cuda and rc.shape == (64,)
    dec = decompose_phases(table_gpu, [plan_gpu], refine_steps=5, rounds=1)
    assert dec.weights.is_cuda and dec.weights.shape == (64, 1)
    assert (dec.fractions()[:, 0] == 1).all()


def test_plan_builds_on_the_device_of_its_phase() -> None:
    """A CUDA phase table must build a CUDA plan, not raise.

    ``cluster_shells`` and ``_zone_coefficients`` used to allocate their
    buffers without a device, so every reduction against CUDA reflections
    raised a device mismatch and the only way to a GPU plan was to build it
    on the CPU and call ``OrientationPlan.to``.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    phase = _gold_phase()
    cpu_plan = build_orientation_plan(phase, WAVELENGTH, zone_step_deg=12.0, n_gamma=60)
    gpu_plan = build_orientation_plan(
        phase.to("cuda"), WAVELENGTH, zone_step_deg=12.0, n_gamma=60
    )

    assert gpu_plan.coeffs.is_cuda
    assert gpu_plan.zones.is_cuda
    assert gpu_plan.q_shells.is_cuda
    torch.testing.assert_close(
        gpu_plan.q_shells.cpu(), cpu_plan.q_shells, rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        gpu_plan.coeffs.cpu(), cpu_plan.coeffs, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(
    "kw",
    [{"steps": 60, "lr": 5e-3}, {}],
    ids=["short_lr5e-3", "defaults"],
)
def test_pointprocess_fit_and_refine_on_cuda_agree_with_cpu(kw) -> None:
    """CPU and CUDA agree, on a short run and at the library defaults.

    Measured largest CPU/CUDA difference (RTX A6000): 0.025 deg at the
    defaults, 0.037 deg for 60 steps at ``lr=5e-3``. 60 steps at
    ``lr=1e-3`` gave 0.051 deg, above the bar, so the short case keeps the
    old rate.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    plan = _precession_plan()
    truth = random_quaternions(12, seed=3)
    seeds = _perturb(truth, 0.7, seed=5)[:, None]
    table = _template_table(plan, truth)

    def run(device: str):
        t, s, p = table.to(device), seeds.to(device), plan.to(device)
        det = fit_detection_model(t, s, p, steps=100)
        out = refine_orientations_pointprocess(t, s, p, detection=det, **kw)
        return det, out

    det_c, out_c = run("cpu")
    det_g, out_g = run("cuda")
    assert out_g.quats.device.type == "cuda"
    assert abs(float(det_g.log_thr) - float(det_c.log_thr)) < 2e-2
    assert abs(float(det_g.sigma_i) - float(det_c.sigma_i)) < 2e-2 * float(
        det_c.sigma_i
    )
    drift = misorientation_deg_sym(
        out_g.quats[:, 0].cpu(), out_c.quats[:, 0], laue_group("m-3m")
    )
    assert float(drift.max()) < 0.05, drift
    assert torch.allclose(out_g.loglik.cpu(), out_c.loglik, rtol=2e-2, atol=0.5)


def test_cluster_shells_on_cuda_equal_the_cpu() -> None:
    """Shell radii of a CUDA plan: the same bits as on the CPU, in every run."""
    from scatterem.reconstruction.crystallography.acom.plan import cluster_shells

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gen = torch.Generator().manual_seed(1)
    # many radii per shell, so an atomic mean could change its last bit
    radii = (torch.randint(1, 30, (2 * 10**4,), generator=gen) * 0.05).float()
    radii = radii + 1e-3 * torch.rand(2 * 10**4, generator=gen)
    q_cpu, idx_cpu = cluster_shells(radii, 0.01)
    for _ in range(3):
        q_gpu, idx_gpu = cluster_shells(radii.cuda(), 0.01)
        assert q_gpu.is_cuda
        assert torch.equal(q_gpu.cpu(), q_cpu)
        assert torch.equal(idx_gpu.cpu(), idx_cpu)

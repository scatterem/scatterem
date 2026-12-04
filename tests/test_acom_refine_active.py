"""Active-set refinement (``refine_orientations(active_every=...)``).

Scoring only the reflections whose excitation gate can be non-negligible must
give the full refinement's answer, in the caller's pattern order, while
dropping reflections far from the Ewald sphere.
"""

import math
from dataclasses import replace

import pytest
import torch
from test_acom_match import _gold_phase, _synthetic_table
from test_acom_refine import _fixture, _plan

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.acom import _active as active_mod
from scatterem.reconstruction.crystallography.acom import refine as refine_mod
from scatterem.reconstruction.crystallography.acom.refine import refine_orientations
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions


@pytest.mark.parametrize("chunk", [None, 2, 3])
@pytest.mark.parametrize("every", [1, 4])
@pytest.mark.parametrize(
    ("plan_kw", "kw"),
    [
        ({}, {}),
        ({}, {"normalizer": "seed"}),
        ({"precession_deg": 1.0, "n_precession": 4}, {}),
    ],
)
def test_active_set_equals_full_refinement(chunk, every, plan_kw, kw) -> None:
    table, start = _fixture()
    plan = _plan(**plan_kw)
    q0, c0 = refine_orientations(table, start, plan, steps=20, **kw)
    q1, c1 = refine_orientations(
        table, start, plan, steps=20, active_every=every, pattern_chunk_size=chunk, **kw
    )
    # same answer, in the caller's pattern order, up to the dropped weights
    # (< 2e-9) and reduction order
    torch.testing.assert_close(q1, q0, atol=1e-5, rtol=0)
    torch.testing.assert_close(c1, c0, atol=0, rtol=1e-5)


def test_active_set_drops_only_negligible_gates() -> None:
    plan = _plan(precession_deg=1.0, n_precession=4)
    model = plan.model
    gate_width = 2e-3
    reach = math.radians(1.0)
    seed = random_quaternions(3, seed=4)
    sub = active_mod._active_model(
        model, quaternion.to_matrix(seed), reach_rad=reach, gate_width=gate_width
    )
    assert 0 < sub.phase.g.shape[0] < model.phase.g.shape[0]
    assert sub.direct_beam_radius("cpu") == pytest.approx(
        float(model.direct_beam_radius("cpu"))
    )
    # every dropped reflection keeps a negligible gate anywhere within reach
    kept = {tuple(h) for h in sub.phase.hkl.tolist()}
    dropped = torch.tensor(
        [tuple(h) not in kept for h in model.phase.hkl.tolist()], dtype=torch.bool
    )
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        axis = torch.randn(len(seed), 3, generator=g)
        axis = axis / axis.norm(dim=1, keepdim=True)
        w = axis * reach * torch.rand(len(seed), 1, generator=g)
        r = quaternion.to_matrix(
            quaternion.multiply(quaternion.from_rotation_vector(w), seed)
        )
        gate = refine_mod._excitation_gate(model.beam_frame(r), model, gate_width)
        assert gate[:, dropped].max() < 1e-8


def test_active_blocks_halve_until_they_fit() -> None:
    table, start = _fixture()
    plan = _plan()
    qdet, _, _ = table.to_padded()
    r = quaternion.to_matrix(start)
    order = active_mod._direction_order(r)
    assert sorted(order.tolist()) == list(range(len(start)))
    budget = refine_mod._refine_bytes_per_pattern(qdet, plan.model)
    kw = {"reach_rad": 0.01, "gate_width": 2e-3}
    blocks = active_mod._active_blocks(
        order,
        1024,
        r,
        qdet,
        plan.model,
        max_working_bytes=budget,
        bytes_per_pattern=refine_mod._refine_bytes_per_pattern,
        **kw,
    )
    assert torch.equal(torch.cat(blocks), order)
    assert len(blocks) > 1
    for b in blocks:
        sub = active_mod._active_model(plan.model, r[b], **kw)
        need = b.numel() * refine_mod._refine_bytes_per_pattern(qdet, sub)
        assert need <= budget or b.numel() == 1


def test_active_set_on_a_permuted_table_permutes_the_result() -> None:
    phase = _gold_phase()
    true_q = random_quaternions(5, seed=8)
    perm = torch.tensor([3, 0, 4, 1, 2])
    plan = _plan()
    q_a, _ = refine_orientations(
        _synthetic_table(phase, true_q), true_q, plan, steps=5, active_every=1
    )
    q_b, _ = refine_orientations(
        _synthetic_table(phase, true_q[perm]),
        true_q[perm],
        plan,
        steps=5,
        active_every=1,
    )
    torch.testing.assert_close(q_b, q_a[perm], atol=1e-6, rtol=0)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_active_every_raises(bad) -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="active_every"):
        refine_orientations(table, start, _plan(), steps=1, active_every=bad)


def test_active_every_needs_the_gated_objective() -> None:
    table, start = _fixture(2)
    with pytest.raises(ValueError, match="gated"):
        refine_orientations(
            table, start, _plan(), steps=1, active_every=1, objective="kernel"
        )


def test_active_selection_in_chunks_equals_one_pass() -> None:
    # the (D, B, M) excitation errors of the selection respect the budget
    plan = _plan(precession_deg=1.0, n_precession=4)
    r = quaternion.to_matrix(random_quaternions(9, seed=2))
    kw = {"reach_rad": 0.01, "gate_width": 2e-3}
    one = active_mod._active_model(plan.model, r, **kw)
    tiny = active_mod._active_model(plan.model, r, max_working_bytes=1, **kw)
    assert torch.equal(one.phase.hkl, tiny.phase.hkl)


def test_active_set_on_an_empty_table() -> None:
    table = BraggPeakTable.from_peak_list(
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, 2),
        torch.zeros(0),
        scan_shape=(1, 0),
    )
    start = torch.zeros(0, 4)
    q0, c0 = refine_orientations(table, start, _plan(), steps=3)
    q1, c1 = refine_orientations(table, start, _plan(), steps=3, active_every=1)
    assert q1.shape == q0.shape == (0, 4)
    assert c1.shape == c0.shape == (0,)


@pytest.mark.parametrize("steps", [1, 50, 200, 1000])
def test_active_reach_bounds_every_adam_step(steps) -> None:
    # Cauchy-Schwarz is tight for |g_(t-k)| proportional to (beta1/beta2)^k:
    # Adam's step at t = steps reaches the bound and never exceeds it
    b1, b2 = 0.9, 0.999
    bound = active_mod._active_reach(1.0, 1, steps) / math.sqrt(3.0)
    w = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w], lr=1.0)
    step = 0.0
    for j in range(1, steps + 1):
        w.grad = torch.tensor([(b1 / b2) ** (steps - j)])
        before = w.detach().clone()
        opt.step()
        step = float((w.detach() - before).abs())
        assert step <= bound * (1.0 + 1e-5)  # float32 moment sums
    assert step >= 0.99 * bound


def test_refinement_selections_keep_the_callers_budget(monkeypatch) -> None:
    # every active-set selection inside the refinement, not only the block
    # planning, gets the caller's max_working_bytes
    seen = []
    real = refine_mod._active_model

    def spy(*args, **kwargs):
        seen.append(kwargs.get("max_working_bytes"))
        return real(*args, **kwargs)

    monkeypatch.setattr(refine_mod, "_active_model", spy)
    table, start = _fixture()
    budget = 123_456_789
    refine_orientations(
        table, start, _plan(), steps=4, active_every=2, max_working_bytes=budget
    )
    assert seen and all(b == budget for b in seen)


def test_active_reach_stops_at_the_last_step() -> None:
    # a run shorter than the rebuild interval never rebuilds
    assert active_mod._active_reach(1e-3, 50, 10) == pytest.approx(
        active_mod._active_reach(1e-3, 10, 10)
    )
    assert active_mod._active_reach(1e-3, 5, 0) == 0.0


def test_active_set_of_a_phase_without_reflections() -> None:
    plan = _plan()
    r = quaternion.to_matrix(random_quaternions(3, seed=1))
    kw = {"reach_rad": 0.0, "gate_width": 2e-3}
    far = active_mod._active_model(plan.model, r, **kw)
    ph = far.phase
    keep = torch.zeros(ph.g.shape[0], dtype=torch.bool)
    empty = replace(
        far,
        phase=type(ph)(
            ph.name,
            ph.hkl[keep],
            ph.g[keep],
            ph.U[keep],
            ph.cell,
            ph.q_max,
            ph.sf,
            ph.laue_group,
        ),
    )
    assert active_mod._active_model(empty, r, **kw).phase.g.shape[0] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("every", [1, 4])
def test_active_set_equals_full_refinement_on_cuda(every) -> None:
    # The CUDA twin of the CPU equality test: permutation, the device of the
    # keep mask and the block planning run on the GPU. The tolerance covers
    # float32 reductions in a different order on the two paths.
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    table, start = _fixture()
    table, start, plan = table.to("cuda"), start.to("cuda"), _plan().to("cuda")
    q0, c0 = refine_orientations(table, start, plan, steps=20)
    q1, c1 = refine_orientations(
        table, start, plan, steps=20, active_every=every, pattern_chunk_size=3
    )
    assert q1.is_cuda and c1.is_cuda
    torch.testing.assert_close(q1, q0, atol=1e-4, rtol=0)
    torch.testing.assert_close(c1, c0, atol=0, rtol=1e-4)

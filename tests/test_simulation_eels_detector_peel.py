"""The detector-side matrix after front slices are removed.

``DetectorExitSMatrix`` is built over all slices and then advanced slice by
slice. The reference is a matrix built over the shorter stack.
Slices with ``|T| = 1`` hide a wrong inverse, so these tests use band-limited
and absorbing slices.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scatterem.physics.atom_set import AtomSet
from scatterem.physics.propagation import propagator_kernel
from scatterem.simulation.eels import PrismEelsSimulator
from scatterem.simulation.eels.forward._detector_exit import DetectorExitSMatrix
from scatterem.simulation.eels.forward._detector_walk import _conj_propagate

EDGE = (22, 2, 1)
LOSS = dict(epsilon=5.0, transitions={"wavefunctions": "hydrogenic"})
GOLD = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]


def _simulator(dtype=torch.complex128, cells=8) -> PrismEelsSimulator:
    """Ti at three depths behind and between gold: strong, band-limited slices."""
    gold = [(y, x, (k + d) / cells) for k in range(cells) for y, x, d in GOLD]
    ti = [(0.25, 0.3, 0.05), (0.7, 0.4, 0.45), (0.3, 0.75, 0.95)]
    return PrismEelsSimulator(
        AtomSet(
            np.array([4.08, 4.08, 4.08 * cells]),
            np.array(gold + ti),
            np.array([79] * len(gold) + [22] * len(ti)),
        ),
        eV=200e3,
        semiconvergence_angle=20.0,
        pixels=(32, 32),
        scan=(2, 3),
        num_slices=2 * cells,
        device="cpu",
        dtype=dtype,
    )


@pytest.mark.parametrize(
    ("dtype", "rtol"), [(torch.complex128, 1e-10), (torch.complex64, 2e-4)]
)
def test_map_and_qeels_equal_the_cube_inside_the_aperture(dtype, rtol):
    sim = _simulator(dtype)
    modulus = sim.transmissions().abs()
    assert float(modulus.min()) < 0.95 and float(modulus.max()) > 1.03
    cube = sim.eels_cube(EDGE, **LOSS).data
    beams = sim.qeels(EDGE, detector_mrad=40.0, **LOSS)
    q = torch.as_tensor(beams.q_pixels).long() % 32
    inside = cube[..., q[:, 0], q[:, 1]]
    torch.testing.assert_close(
        beams.data, inside.to(beams.data), rtol=0.0, atol=rtol * float(inside.max())
    )
    total = sim.eels_map(EDGE, detector_mrad=40.0, **LOSS).data
    torch.testing.assert_close(total, inside.sum(-1).to(total), rtol=rtol, atol=0.0)


def _stack(kind: str, dtype, nz=60, n=24):
    """Detector beams, slices and kernel; the slices are of the given ``kind``."""
    y = torch.arange(n, dtype=torch.float64) * 2 * torch.pi / n
    bump = torch.exp(2 * (torch.cos(y[:, None]) + torch.cos(y[None]) - 2))
    phase = torch.stack([0.6 * bump.roll((3 * j, 5 * j), (0, 1)) for j in range(nz)])
    T = torch.polar(torch.ones_like(phase), phase)
    if kind == "band-limited":
        q = torch.fft.fftfreq(n, dtype=torch.float64)
        keep = (q[:, None] ** 2 + q[None] ** 2) <= 0.12**2
        T = torch.fft.ifft2(torch.fft.fft2(T) * keep)
        assert float((T.abs() - 1).abs().max()) > 0.015
    elif kind == "absorbing":
        T = T * torch.exp(-1.2 * bump)
    elif kind == "opaque pixel":
        T[:, 5, 7] = 0
    T[2] = 1  # a slice without atoms
    kernel = propagator_kernel((n, n), (4.8, 4.8), 0.0251, 2.0, dtype=dtype)
    q = torch.fft.fftfreq(n, 1 / n)
    det_idx = torch.nonzero(q[:, None] ** 2 + q[None] ** 2 <= 4.1**2)
    return det_idx, T.to(dtype), kernel


KINDS = ["pure phase", "band-limited", "absorbing", "opaque pixel"]


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("kind", KINDS)
def test_peeled_matrix_equals_the_matrix_of_the_shorter_stack(kind, dtype):
    check_peeled_matrix(DetectorExitSMatrix, kind, dtype)


def check_peeled_matrix(build, kind, dtype):
    """Compare every depth with a matrix that ``build`` makes for ``T[start:]``."""
    det_idx, T, kernel = _stack(kind, dtype)
    s2 = build(det_idx, T, kernel)
    for start in (*range(1, 30, 3), *range(30, 60)):
        s2.peel_to(start)
        exact = build(
            det_idx, T[start:].to(torch.complex128), kernel.to(torch.complex128)
        )
        error = torch.linalg.vector_norm(s2.S - exact.S) / torch.linalg.vector_norm(
            exact.S
        )
        assert float(error) < (1e-4 if dtype == torch.complex64 else 1e-12)


@pytest.mark.parametrize(
    ("kind", "rebuilt"),
    [("pure phase", False), ("band-limited", False), ("absorbing", True)],
)
def test_only_growing_rounding_errors_cost_a_new_walk(kind, rebuilt, monkeypatch):
    walks = []
    walk = DetectorExitSMatrix._from_exit
    monkeypatch.setattr(
        DetectorExitSMatrix,
        "_from_exit",
        lambda self, start: walks.append(start) or walk(self, start),
    )
    s2 = DetectorExitSMatrix(*_stack(kind, torch.complex64))
    for start in range(1, 60):
        s2.peel_to(start)
    assert walks[0] == 0
    assert (len(walks) > 1) == rebuilt
    assert len(walks) < 20


def test_a_pure_phase_stack_keeps_the_conjugate_step_bit_for_bit():
    det_idx, T, kernel = _stack("pure phase", torch.complex64, nz=6)
    s2 = DetectorExitSMatrix(det_idx, T, kernel)
    expected = s2.S
    for j in range(4):
        expected = _conj_propagate(expected * T[j].conj(), kernel)
    s2.peel_to(4)
    assert torch.equal(s2.S, expected)

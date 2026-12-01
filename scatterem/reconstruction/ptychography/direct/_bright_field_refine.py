"""Float64 LBFGS refinement of the bright-field-shift aberration fit.

Used by :func:`.bright_field.fit_aberrations_and_rotation_to_bright_field_shifts`,
which seeds it. The refinement used to run in float32 with 1e-10 stopping
tolerances: the loss is ~1e-4 A^2, so a first step that changed it by less than
float32 rounding ended LBFGS at its seed, and whether it did depended on ~1e-7
differences in the input shifts. In float64, with parameters scaled by their
shift sensitivity, it converges and repeats bit for bit.
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch

graph_capture = None  # unused: the shift fit runs eagerly
from scatterem.utils.transfer import (
    _shift_model_frequencies,
    _shifts_at_frequencies,
    aberrations_to_image_shifts,
)

logger = logging.getLogger(__name__)

#: Index one past the last coefficient of each order (``correct_order``): 0 is
#: C10 only, 1 adds C12a/b, 2 adds C21a/b and C23a/b, 3 adds C30, C32a/b, C34a/b.
ORDER_END = {0: 1, 1: 3, 2: 7, 3: 12}
#: float64 stopping tolerances. The loss is a mean Huber value of order the
#: squared shift residual in Angstrom^2 and the parameters are O(1) in
#: preconditioned units, so 1e-12 is ~1e4x above float64 rounding of either.
_TOLERANCE = 1e-12
#: Per device: the side stream of the shift-fit graph (warm-up and capture).
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
# Devices on which a capture failed; the row declines them from then on.
_FAILED: set[int] = set()


@dataclass(frozen=True)
class ShiftProblem:
    """The fixed data of one shift fit: float64 targets of the included pixels."""

    target: torch.Tensor
    include: torch.Tensor
    k_sampling: np.ndarray
    wavelength: float
    mask: torch.Tensor

    def predict(self, aberrations, rotation):
        """Predicted shifts of the included pixels, shape ``(n, 2)``."""
        shifts = aberrations_to_image_shifts(
            aberrations, rotation, self.k_sampling, self.wavelength, self.mask.shape
        )
        return shifts[self.mask][self.include]

    def loss(self, aberrations, rotation):
        """The fit objective: mean Huber loss of the included shift components."""
        return torch.nn.functional.huber_loss(
            self.predict(aberrations, rotation), self.target
        )


def _precondition_scales(problem: ShiftProblem, rotation) -> torch.Tensor:
    """Per-coefficient scale ``1 / RMS(d shift / d C_i)`` over the included pixels.

    The shift is linear in the coefficients, so column ``i`` is the prediction
    for a unit coefficient ``i``. In these units the Hessian is close to
    isotropic; in Angstrom the columns span about four decades.
    """
    eye = torch.eye(12, dtype=torch.float64, device=problem.mask.device)
    with torch.no_grad():
        rms = torch.stack(
            [problem.predict(e, rotation).square().mean().sqrt() for e in eye]
        )
    return torch.where(rms > 0, 1.0 / rms.clamp_min(1e-300), torch.ones_like(rms))


def refine_shift_fit(
    problem: ShiftProblem,
    seed: torch.Tensor,
    rotation: torch.Tensor,
    free: torch.Tensor,
    fit_rotation: bool,
    max_iter: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimize the shift loss over the ``free`` coefficients (and the rotation).

    Parameters
    ----------
    problem : ShiftProblem
        Targets, include mask and forward-model geometry.
    seed : torch.Tensor
        Initial 12 coefficients, in Angstrom; the frozen ones keep their value.
    rotation : torch.Tensor
        Initial scan rotation in degrees, shape ``(1,)``.
    free : torch.Tensor
        Boolean ``(12,)`` mask of the coefficients that may move.
    fit_rotation : bool
        Whether the rotation is optimized too.
    max_iter : int
        LBFGS iteration cap.
    lr : float
        LBFGS learning rate.

    Returns
    -------
    aberrations : torch.Tensor
        Refined coefficients, float64.
    rotation : torch.Tensor
        Refined rotation in degrees, float64, shape ``(1,)``.
    """
    seed = seed.detach().to(torch.float64)
    rotation = rotation.detach().to(torch.float64).clone()
    scales = _precondition_scales(problem, rotation)[free]
    x = torch.zeros(
        int(free.sum()), dtype=torch.float64, device=seed.device, requires_grad=True
    )
    params = [x]
    if fit_rotation:
        rotation.requires_grad_(True)
        params.append(rotation)

    def unpack():
        ab = seed.clone()
        ab[free] = seed[free] + scales * x
        return ab

    optimizer = _lbfgs(params, lr, max_iter)

    def closure():
        optimizer.zero_grad()
        loss = problem.loss(unpack(), rotation)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return unpack(), rotation.detach()


def _lbfgs(params, lr: float, max_iter: int) -> torch.optim.LBFGS:
    """The LBFGS optimizer of both routes of :func:`refine_shift_fit`."""
    return torch.optim.LBFGS(
        params,
        lr=lr,
        max_iter=max_iter,
        max_eval=None,
        tolerance_grad=_TOLERANCE,
        tolerance_change=_TOLERANCE,
        history_size=50,
        line_search_fn="strong_wolfe",
    )


def clear_bf_fit_graphs() -> None:
    """Drop the side streams of the shift-fit graph and forget failed captures."""
    _SIDE_STREAMS.clear()
    _FAILED.clear()


def bf_fit_graph_supported(
    seed: torch.Tensor, problem: ShiftProblem, fit_rotation: bool
) -> bool:
    """Whether the shift fit may replay its closure from a CUDA graph.

    Parameters
    ----------
    seed : torch.Tensor
        The initial coefficients.
    problem : ShiftProblem
        The fit data.
    fit_rotation : bool
        Whether the rotation is optimized too.

    Returns
    -------
    bool
        True for a held rotation when ``seed`` is on the current CUDA device,
        the problem's tensors are on the same device, no capture is in
        progress and no capture failed on that device before.
    """
    if fit_rotation or not seed.is_cuda:
        return False
    device = seed.device
    return (
        seed.get_device() == torch.cuda.current_device()
        and seed.get_device() not in _FAILED
        and all(
            t.device == device for t in (problem.target, problem.include, problem.mask)
        )
        and not torch.cuda.is_current_stream_capturing()
    )


def _side_stream(index: int) -> torch.cuda.Stream:
    if index not in _SIDE_STREAMS:
        _SIDE_STREAMS[index] = torch.cuda.Stream(index)
    return _SIDE_STREAMS[index]


def _capture(body):
    """Capture one call of ``body`` as a CUDA graph on the current device.

    Returns ``(graph, outputs)``, or None if the capture failed: the device is
    then declined until :func:`clear_bf_fit_graphs`.
    """
    index = torch.cuda.current_device()
    side = _side_stream(index)
    caller = torch.cuda.current_stream(index)
    side.wait_stream(caller)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.enable_grad():
            with torch.cuda.stream(side):
                for _ in range(2):  # autograd buffers, allocator
                    body()
            with graph_capture(graph, stream=side, flush=True):
                outputs = body()
    except RuntimeError:
        logger.warning(
            "shift-fit graph capture failed on cuda:%s; runs eagerly",
            index,
            exc_info=True,
        )
        _FAILED.add(index)
        torch.cuda.synchronize(index)
        del graph
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
        return None
    caller.wait_stream(side)
    return graph, outputs


def _refine_graphed(problem, seed, rotation, free, max_iter, lr):
    """:func:`refine_shift_fit` on CUDA at a held rotation, bit for bit.

    The problem is a few KiB, so each closure call is launch-bound: rebuilding
    the shift field and its autograd graph issues hundreds of small kernels,
    and the two boolean selections sync the host. Here the selections are
    integer gathers (same elements, same order), the rotated frequency grid of
    :func:`~scatterem.utils.transfer.aberrations_to_image_shifts` is built
    once, and one closure body (forward plus ``torch.autograd.grad``) is
    captured once as a CUDA graph. LBFGS
    updates ``x`` in place and copies the flat gradient before it keeps it,
    so each replay reads the current ``x`` and may reuse the static gradient.

    Returns None if the capture failed; the caller then runs the eager closure.
    """
    fidx = free.to(seed.device).nonzero().squeeze(1)
    flat = problem.mask.reshape(-1).nonzero().squeeze(1)
    flat = flat[problem.include.nonzero().squeeze(1)]
    scales = _precondition_scales(problem, rotation)[fidx]
    seed_free = seed[fidx]
    # The held rotation fixes the grid; it is built (host to device) before
    # the capture.
    qy, qx = _shift_model_frequencies(
        rotation,
        problem.k_sampling,
        problem.mask.shape,
        dtype=seed.dtype,
        device=seed.device,
    )
    x = torch.zeros(
        fidx.numel(), dtype=torch.float64, device=seed.device, requires_grad=True
    )

    def body():
        ab = seed.clone()
        ab.index_put_((fidx,), seed_free + scales * x)
        shifts = _shifts_at_frequencies(ab, qy, qx, problem.wavelength)
        loss = torch.nn.functional.huber_loss(
            shifts.reshape(-1, 2)[flat], problem.target
        )
        (grad,) = torch.autograd.grad(loss, x)
        return loss.detach(), grad

    captured = _capture(body)
    if captured is None:
        return None
    graph, (static_loss, static_grad) = captured

    def closure():
        graph.replay()
        x.grad = static_grad
        return static_loss

    _lbfgs([x], lr, max_iter).step(closure)
    with torch.no_grad():
        ab = seed.clone()
        ab.index_put_((fidx,), seed_free + scales * x)
    return ab, rotation

"""Adam steps of ACOM refinement, eager or replayed from one CUDA graph.

At 4096 patterns one refinement step launches about 270 small kernels and is
host-bound (wall 4-6 ms per step against about 2.5 ms of device
time). :func:`adam_cosine_graphed` runs the same steps as the eager loop
:func:`adam_cosine_eager` -- Adam on a rotation vector that starts at zero,
the step size decaying on a cosine over ``steps`` -- but captures one step
(forward, backward, Adam update) in a ``torch.cuda.CUDAGraph`` and replays it
(row ``acom_refine_graph``). The result agrees with the eager
loop to float32 rounding, not bit for bit: Adam runs with ``capturable=True``,
so its bias corrections are computed on the device.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from torch import Tensor

from scatterem.utils._cuda_graph import graph_capture

logger = logging.getLogger(__name__)

# Eager steps before the capture: they create Adam's state and load the Warp
# module of the fused kernel, which a capture must not do.
WARMUP_STEPS = 3

# One side stream per device, kept for the process. cuBLAS keeps a workspace
# for every stream it runs on (16.25 MiB here), so a new stream per call
# retained one more workspace per call when the captured step ran cuBLAS
# (+16.25 MiB per call, up to torch's pool of 32 streams; then the
# template's ``beam_frame`` was a cuBLAS GEMM, now it is elementwise). With
# one stream any per-stream cost is fixed and paid once, so it stays.
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}

# One private memory pool per device, shared by every capture. The graphs are
# captured and replayed one after another, so the next capture reuses the
# blocks of the last one. With a new pool per capture, torch keeps the pool of
# each reset graph reserved until ``empty_cache()`` (measured: +258 MiB of
# ``memory_reserved`` per call at a 4096 x 4096 loss).
_POOLS: dict[int, tuple[int, int]] = {}
# The last captured graph per device. torch refuses a capture into a pool that
# no live graph holds (an internal assert in ``capture_begin``), so the last
# graph is released only after the next capture.
_HELD: dict[int, torch.cuda.CUDAGraph] = {}

# Devices on which a capture failed: the row declines them from then on, so a
# failed capture is paid once (:func:`clear_refine_graphs` forgets them).
_FAILED: set[int] = set()


def clear_refine_graphs() -> None:
    """Drop the side streams and pools and forget every failed capture."""
    _SIDE_STREAMS.clear()
    for graph in _HELD.values():
        graph.reset()
    _HELD.clear()
    _POOLS.clear()
    _FAILED.clear()


def _side_stream(dev: torch.device) -> torch.cuda.Stream:
    index = torch.cuda.current_device() if dev.index is None else dev.index
    if index not in _SIDE_STREAMS:
        _SIDE_STREAMS[index] = torch.cuda.Stream(index)
    return _SIDE_STREAMS[index]


def _pool(index: int) -> tuple[int, int]:
    if index not in _POOLS:
        _POOLS[index] = torch.cuda.graph_pool_handle()
    return _POOLS[index]


def refine_graph_supported(q_seed: Tensor, steps: int, every: int | None) -> bool:
    """Whether a block replays its steps from a graph (row ``acom_refine_graph``).

    Parameters
    ----------
    q_seed : torch.Tensor
        Seed quaternions of the block, ``(B, 4)``.
    steps : int
        Number of Adam steps.
    every : int or None
        The active-set rebuild interval; a rebuild changes the template
        model between steps, which a captured step cannot follow.

    Returns
    -------
    bool
        True on the current CUDA device with at least one pattern, more than
        ``WARMUP_STEPS + 1`` steps, no active-set rebuild, autograd on, not
        inside another capture and no failed capture on this device before.
    """
    return (
        q_seed.is_cuda
        and q_seed.get_device() == torch.cuda.current_device()
        and q_seed.get_device() not in _FAILED
        and q_seed.shape[0] > 0
        and steps > WARMUP_STEPS + 1
        and every is None
        and torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )


def adam_cosine_eager(
    loss: Callable[[Tensor], Tensor],
    like: Tensor,
    *,
    lr: float,
    steps: int,
    before_step: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    """Minimise ``loss(w)`` from ``w = 0`` with Adam on a cosine schedule.

    The eager loop of :func:`refine._refine_chunk`; ``w`` is ``(B, 3)`` with
    ``B = like.shape[0]``. ``before_step(step, w)`` runs before each step
    (the active-set rebuild). Returns ``w`` with its gradient attached.
    """
    w = torch.zeros(
        like.shape[0], 3, dtype=like.dtype, device=like.device, requires_grad=True
    )
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    for step in range(steps):
        if before_step is not None:
            before_step(step, w)
        opt.zero_grad()
        loss(w).backward()
        opt.step()
        sched.step()
    return w


def adam_cosine_graphed(
    loss: Callable[[Tensor], Tensor],
    shape: tuple[int, int],
    like: Tensor,
    *,
    lr: float,
    steps: int,
) -> Tensor | None:
    """Minimise ``loss(w)`` from ``w = 0`` with Adam on a cosine schedule.

    Parameters
    ----------
    loss : callable
        Scalar loss of the unknown ``w``; it must not synchronise with the
        host (it is captured).
    shape : tuple of int
        Shape of ``w``.
    like : torch.Tensor
        CUDA tensor whose dtype and device ``w`` takes.
    lr : float
        Initial Adam step size; it decays to zero on a cosine over ``steps``.
    steps : int
        Number of Adam steps, more than ``WARMUP_STEPS + 1``.

    Returns
    -------
    torch.Tensor or None
        ``w`` after ``steps`` steps, detached; ``None`` if the capture
        failed (the caller then runs the eager loop from the start, and the
        row declines this device from then on). A capture that runs out of
        memory is tried once more from ``w = 0`` with torch's cache flush
        before it counts as failed.
    """
    dev = like.device
    caller = torch.cuda.current_stream(dev)
    side = _side_stream(dev)
    side.wait_stream(caller)
    out = None
    try:
        try:
            out = _graphed_steps(loss, shape, like, side, lr, steps, flush=False)
        except torch.OutOfMemoryError:
            logger.debug("ACOM refine graph capture out of memory; flushing")
            out = _graphed_steps(loss, shape, like, side, lr, steps, flush=True)
    except RuntimeError:
        logger.warning(
            "ACOM refine graph capture failed on %s; runs eagerly", dev, exc_info=True
        )
        _FAILED.add(like.get_device())
    # One host wait per chunk: the replays are done before the caller reads
    # ``out`` (allocated on the side stream).
    side.synchronize()
    caller.wait_stream(side)
    return out


def _hold(index: int, graph: torch.cuda.CUDAGraph, captured: bool) -> None:
    """Keep ``graph`` as the holder of the device's pool, or give it up."""
    if captured:
        last = _HELD.pop(index, None)
        _HELD[index] = graph
        if last is not None:
            last.reset()
        return
    graph.reset()
    if index not in _HELD:
        # no graph holds the pool: the next capture takes a new one
        _POOLS.pop(index, None)


def _graphed_steps(
    loss: Callable[[Tensor], Tensor],
    shape: tuple[int, int],
    like: Tensor,
    side: torch.cuda.Stream,
    lr: float,
    steps: int,
    *,
    flush: bool,
) -> Tensor:
    """Warm up, capture one step and replay it; raises if the capture fails."""
    dev, index = like.device, like.get_device()
    graph = torch.cuda.CUDAGraph()
    captured = False
    with torch.cuda.stream(side):
        w = torch.zeros(shape, dtype=like.dtype, device=dev, requires_grad=True)
        opt = torch.optim.Adam(
            [w], lr=torch.tensor(lr, dtype=like.dtype, device=dev), capturable=True
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        def step() -> None:
            loss(w).backward()
            opt.step()

        for _ in range(WARMUP_STEPS):
            opt.zero_grad(set_to_none=True)
            step()
            sched.step()
        opt.zero_grad(set_to_none=True)
        try:
            with graph_capture(graph, stream=side, flush=flush, pool=_pool(index)):
                step()
            captured = True
            for _ in range(steps - WARMUP_STEPS):
                graph.replay()
                sched.step()
            out = w.detach().clone()
            # The replays must be done before the graph is released.
            side.synchronize()
        finally:
            # The gradient lives in the graph's pool; free it here, or the
            # next capture cannot reuse the pool's blocks.
            opt.zero_grad(set_to_none=True)
            _hold(index, graph, captured)
    return out

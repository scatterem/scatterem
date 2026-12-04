"""Non-flushing CUDA-graph capture, shared by forward models and solvers.

Private: not part of the public API.
"""

from __future__ import annotations

import contextlib

import torch

from scatterem.physics._aten_cmul_order import aten_cmul_imag_swapped


@contextlib.contextmanager
def graph_capture(graph, stream=None, *, flush: bool, pool=None):
    """``torch.cuda.graph(graph, stream=stream)``, optionally without its cache flush.

    ``pool`` is a ``torch.cuda.graph_pool_handle()``. Captures that share one
    handle share one private memory pool. Without it each capture gets a new
    pool, and torch returns the pool of a reset graph to the driver only in
    ``empty_cache()``, so a caller that captures again and again reserves one
    more working set per capture.

    ``torch.cuda.graph.__enter__`` unconditionally runs ``torch.cuda.empty_cache()``
    and ``torch._C._host_emptyCache()`` before ``capture_begin`` -- "free as much
    memory as we can for the graph".  That is the right default for a *one-off*
    capture and the wrong one here, because **these solvers capture on every call**,
    so every call returns the whole process's cached device blocks to the driver and
    then re-``cudaMalloc``s them.  It is the same cost torch's own source comments on
    for ``gc.collect`` ("REALLY expensive, especially for doing multiple cudagraph
    captures in a row"), and unlike ``gc.collect`` it has no opt-out.

    Measured in one process with the stock class as the other arm, the row
    saves more than the capture itself costs, because the flush also makes
    every allocation the rest of the call performs pay a fresh ``cudaMalloc``.

    ``torch.cuda.synchronize()`` is KEPT: a capture must not race work already
    queued.  Only the two cache flushes are dropped, so no kernel, buffer or
    ordering changes and the recorded graph is identical.

    The flushing form is still reachable and is the last rung of the caller's
    fallback ladder, so a capture that genuinely needs the memory freed still gets
    it.  Falls back to the stock wrapper wholesale if torch stops exposing the three
    attributes this drives, rather than reimplementing its internals.
    """
    aten_cmul_imag_swapped(torch.cuda.current_device())  # prime off-capture
    ctx = torch.cuda.graph(graph, pool=pool, stream=stream)
    if flush or not all(
        hasattr(ctx, a) for a in ("stream_ctx", "pool", "capture_error_mode")
    ):
        with ctx:
            yield
        return
    torch.cuda.synchronize()
    ctx.stream_ctx.__enter__()
    try:
        graph.capture_begin(*ctx.pool, capture_error_mode=ctx.capture_error_mode)
        try:
            yield
        finally:
            graph.capture_end()
    finally:
        ctx.stream_ctx.__exit__(None, None, None)

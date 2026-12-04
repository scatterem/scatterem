"""Page-locked host downloads for building Bragg-peak tables off the GPU.

:class:`~scatterem.data.sparse_bragg.BraggPeakTable` is assembled on the host
from peaks that may still be on an accelerator; these helpers make that D2H
copy land in page-locked storage, under a live byte budget, so it can be
issued asynchronously and in one round trip per batch.
"""

from __future__ import annotations

import os
import weakref

import torch
from torch import Tensor


def _default_pinned_host_budget() -> int:
    """Live page-locked bytes this module may hold, derived from physical RAM."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 256 * 1024 * 1024
    return int(min(max(total // 256, 64 * 1024 * 1024), 1024 * 1024 * 1024))


# A pageable D2H is a STAGED copy -- the driver bounces it through its own
# page-locked bounce buffer -- and on this path that measures 5.1-5.8 GB/s.
# DMA-ing straight into a page-locked DESTINATION is worth 1.0719x synced /
# 1.0861x queued on a large peak-merge benchmark.  It has to be the
# destination and not a reused staging slot: every staged form was measured at
# 1.012-1.016x, because the host memcpy-out gives back what the faster DMA wins.
#
# Page-locked storage is a RESOURCE, not a free layout choice: it is
# non-swappable, and a caller that retains one table per scan holds live
# bytes that grow with the number of scans.
# The budget below is therefore a live byte counter, sized from physical RAM
# rather than as a fixed table count, with an AUDITED release side -- every
# pinned destination registers a ``weakref.finalize`` that returns its bytes
# when the tensor dies, and a build that would exceed the cap falls through to
# the pageable body unchanged.  Set to 0 to disable page-locking entirely.
_PINNED_HOST_BUDGET_BYTES = _default_pinned_host_budget()
_pinned_host_live_bytes = 0


def _release_pinned_host(nbytes: int) -> None:
    global _pinned_host_live_bytes
    _pinned_host_live_bytes -= nbytes


def _download_pinned(t: Tensor) -> Tensor:
    """``t.contiguous().cpu()``, into page-locked storage while the budget lasts.

    Byte-identical to the pageable form: the copy is blocking either way and the
    returned tensor is fresh contiguous host storage the table owns, exactly as
    ``.cpu()`` off a CUDA tensor always was.
    """
    global _pinned_host_live_bytes
    t = t.contiguous()
    if not t.is_cuda:
        return t.cpu()
    nbytes = t.numel() * t.element_size()
    if nbytes == 0 or _pinned_host_live_bytes + nbytes > _PINNED_HOST_BUDGET_BYTES:
        return t.cpu()
    try:
        dst = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    except RuntimeError:
        # No CUDA context / host allocation refused -- the pageable body is
        # always correct, so never let the fast path be the only path.
        return t.cpu()
    _pinned_host_live_bytes += nbytes
    weakref.finalize(dst, _release_pinned_host, nbytes)
    dst.copy_(t)
    return dst


def _download_pinned_batch(ts) -> list:
    """``[_download_pinned(t) for t in ts]``, but with ONE host round trip.

    ``_download_pinned`` is *blocking*: ``copy_`` D2H without ``non_blocking``
    issues a ``cudaMemcpyAsync`` and then a ``cudaStreamSynchronize``, so a
    caller that wants k tensors pays k queue drains for one queue.  Into a
    page-locked destination the copy is legal asynchronously, so the batch
    issues every copy first and synchronises once at the end.

    Byte-identical to the per-tensor form: the same bytes land in the same fresh
    page-locked storage, and the single synchronize happens before any caller can
    read them.  Tensors the pinned budget refuses (or host tensors) fall through
    to the same pageable body ``_download_pinned`` uses, which is blocking --
    that is correct, just not folded.
    """
    global _pinned_host_live_bytes
    out = []
    pending = False
    for t in ts:
        t = t.contiguous()
        if not t.is_cuda:
            out.append(t.cpu())
            continue
        nbytes = t.numel() * t.element_size()
        if nbytes == 0 or _pinned_host_live_bytes + nbytes > _PINNED_HOST_BUDGET_BYTES:
            out.append(t.cpu())
            continue
        try:
            dst = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        except RuntimeError:
            out.append(t.cpu())
            continue
        _pinned_host_live_bytes += nbytes
        weakref.finalize(dst, _release_pinned_host, nbytes)
        dst.copy_(t, non_blocking=True)
        out.append(dst)
        pending = True
    if pending:
        torch.cuda.current_stream().synchronize()
    return out

"""The three scatter passes at the end of ``merge_peaks``.

A 1-D host ``scatter_add_`` runs on one thread (5.54 ms at 1 thread against
5.51 ms at 10 on a CPU benchmark), so the three passes were 41 % of
``merge_peaks`` there and left the other cores idle.  They write three different
outputs from read-only inputs.  The row ``merge_concurrent_scatter`` therefore
runs the ``qy`` and ``qx`` passes on two pool workers while the caller's thread
runs ``i_sum``.  Each pass is the same op on the same arguments and still sums
in ascending source order on one thread, so the bits do not change.  The cost:
the two weighted sources are alive together (+N x itemsize).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import Tensor

from scatterem.simulation._backends import MERGE_CONCURRENT_SCATTER
from scatterem.utils.env import resolve_backend

__all__ = ["merge_scatter_concurrent_supported", "merge_sums"]

#: Below this many peak rows a pass costs less than the pool hand-off.
_MERGE_SCATTER_MIN_ROWS = 1 << 18

_MERGE_SCATTER_POOL: ThreadPoolExecutor | None = None
_MERGE_SCATTER_POOL_PID = -1


def _merge_scatter_pool() -> ThreadPoolExecutor:
    """One 2-worker pool per process, keyed on the pid.

    A cached executor does not survive ``fork()``: the child gets the object
    but not its worker threads, so a ``submit`` on it would block forever.
    """
    global _MERGE_SCATTER_POOL, _MERGE_SCATTER_POOL_PID
    pid = os.getpid()
    if _MERGE_SCATTER_POOL is None or pid != _MERGE_SCATTER_POOL_PID:
        _MERGE_SCATTER_POOL = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="merge_scatter"
        )
        _MERGE_SCATTER_POOL_PID = pid
    return _MERGE_SCATTER_POOL


def merge_scatter_concurrent_supported(qdet: Tensor, intensity: Tensor) -> bool:
    """Whether ``merge_peaks`` may run its scatter passes on the pool.

    Host only, at least ``2**18`` peak rows, and only if the caller allows 3 or
    more intra-op threads.  Grad mode and inference mode are THREAD-LOCAL and
    the workers do not inherit them.  So a call that autograd could record, and
    a call in inference mode, keeps the serial route.
    """
    if intensity.device.type != "cpu" or intensity.shape[0] < _MERGE_SCATTER_MIN_ROWS:
        return False
    if torch.get_num_threads() < 3 or torch.is_inference_mode_enabled():
        return False
    grad = qdet.requires_grad or intensity.requires_grad
    return not (torch.is_grad_enabled() and grad)


def merge_sums(
    inverse: Tensor, n: int, qdet: Tensor, intensity: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """``(i_sum, qy, qx)``: the intensity and the weighted ``q`` sums per group.

    ``out[inverse[i]] += src[i]`` with ``scatter_add_`` for ``src`` the
    intensity and the intensity-weighted ``qy`` and ``qx``.  The row
    ``merge_concurrent_scatter`` chooses whether the passes run one after
    another or on the pool; both routes give the same bits.
    """
    route = resolve_backend(MERGE_CONCURRENT_SCATTER, None, qdet, intensity)
    if route == "serial":
        i_sum = torch.zeros(
            n, dtype=intensity.dtype, device=intensity.device
        ).scatter_add_(0, inverse, intensity)
        qy = torch.zeros_like(i_sum).scatter_add_(0, inverse, qdet[:, 0] * intensity)
        qx = torch.zeros_like(i_sum).scatter_add_(0, inverse, qdet[:, 1] * intensity)
        return i_sum, qy, qx
    i_sum = torch.zeros(n, dtype=intensity.dtype, device=intensity.device)
    qy = torch.zeros_like(i_sum)
    qx = torch.zeros_like(i_sum)
    src_y = qdet[:, 0] * intensity
    src_x = qdet[:, 1] * intensity
    pool = _merge_scatter_pool()
    fy = pool.submit(qy.scatter_add_, 0, inverse, src_y)
    fx = pool.submit(qx.scatter_add_, 0, inverse, src_x)
    i_sum.scatter_add_(0, inverse, intensity)
    fy.result()
    fx.result()
    return i_sum, qy, qx

"""Fused Warp kernel for the peak-template stage of ACOM refinement.

:func:`refine._kernel_correlation` scores ``num = sum_{p,m} w_m[p] w_g[m]
k[p, m]`` with the Gaussian kernel ``k = exp(-|qdet_p - qt_m|^2 / (2 delta^2))``.
The torch route builds the dense ``(B, P, M)`` stage, and autograd saves and
replays it at every Adam step. This module computes the same sum with one
thread per ``(b, m)`` and a loop over the peaks, and writes only

    S[b, m]    = sum_p w_m[b, p] k[b, p, m]
    G[b, m, :] = sum_p w_m[b, p] k[b, p, m] (qdet[b, p] - qt[b, m]) / delta^2

so ``num = sum_m w_g S``, ``d num / d w_g = S`` and ``d num / d qt = w_g G``.
The backward is written by hand: the measured peaks ``qdet`` and weights
``w_m`` are constants of the refinement and get no gradient, so the route is
taken only when neither requires one (:func:`peak_sum_supported`, the
predicate of the ``acom_refine_peak_sum`` row in
:mod:`scatterem.reconstruction._backends_acom`). The kernel has no atomics: one
thread sums its own peaks in a fixed order, so it is deterministic.
"""

from __future__ import annotations

import torch
import warp as wp
from torch import Tensor

from scatterem.physics import _warp_interop as wi


@wp.kernel
def _sum_kernel(
    qd: wp.array3d(dtype=wp.float32),  # (B, P, 2) (qy, qx)  # pyright: ignore
    wm: wp.array2d(dtype=wp.float32),  # (B, P)  # pyright: ignore
    qt: wp.array3d(dtype=wp.float32),  # (B, M, 2) (qy, qx)  # pyright: ignore
    inv_two_delta2: wp.float32,
    inv_delta2: wp.float32,
    s_out: wp.array2d(dtype=wp.float32),  # (B, M)  # pyright: ignore
    g_out: wp.array3d(dtype=wp.float32),  # (B, M, 2)  # pyright: ignore
) -> None:
    b, m = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ty = qt[b, m, 0]
    tx = qt[b, m, 1]
    s = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    gy = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    gx = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    for p in range(qd.shape[1]):
        w = wm[b, p]
        if w != 0.0:
            dy = qd[b, p, 0] - ty
            dx = qd[b, p, 1] - tx
            k = w * wp.exp(-(dy * dy + dx * dx) * inv_two_delta2)
            s += k
            gy += k * dy
            gx += k * dx
    s_out[b, m] = s
    g_out[b, m, 0] = gy * inv_delta2
    g_out[b, m, 1] = gx * inv_delta2


def peak_sum_supported(qt: Tensor, w_g: Tensor, qdet: Tensor, w_m: Tensor) -> bool:
    """Whether the kernel takes these operands (row ``acom_refine_peak_sum``).

    Parameters
    ----------
    qt, w_g : torch.Tensor
        Template positions ``(B, M, 2)`` and weights ``(B, M)``.
    qdet, w_m : torch.Tensor
        Measured peaks ``(B, P, 2)`` and their weights ``(B, P)``.

    Returns
    -------
    bool
        True for CUDA float32 operands on one device, with constant peaks
        and peak weights and at least one pattern and one reflection.
    """
    tensors = (qt, w_g, qdet, w_m)
    return (
        qt.device.type == "cuda"
        and all(t.dtype == torch.float32 and t.device == qt.device for t in tensors)
        and not qdet.requires_grad
        and not w_m.requires_grad
        and qt.shape[0] > 0
        and qt.shape[1] > 0
    )


def _sums(qt: Tensor, qdet: Tensor, w_m: Tensor, delta: float) -> tuple[Tensor, Tensor]:
    """``S`` ``(B, M)`` and ``G`` ``(B, M, 2)`` of the module docstring."""
    n_b, n_m = int(qt.shape[0]), int(qt.shape[1])
    s = torch.empty(n_b, n_m, device=qt.device, dtype=torch.float32)
    g = torch.empty(n_b, n_m, 2, device=qt.device, dtype=torch.float32)
    wp.launch(
        _sum_kernel,
        dim=(n_b, n_m),
        inputs=[
            wi.from_torch(qdet.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(w_m.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(qt.contiguous(), dtype=wp.float32, return_ctype=True),
            wp.float32(1.0 / (2.0 * delta * delta)),
            wp.float32(1.0 / (delta * delta)),
        ],
        outputs=[
            wi.from_torch(s, dtype=wp.float32, return_ctype=True),
            wi.from_torch(g, dtype=wp.float32, return_ctype=True),
        ],
        device=wi.device_from_torch(qt.device),
        stream=wi.stream_from_torch(torch.cuda.current_stream(qt.device)),
    )
    return s, g


class _FusedNum(torch.autograd.Function):
    """``num`` ``(B,)`` with the hand-written backward of the module docstring."""

    @staticmethod
    def forward(
        ctx, qt: Tensor, w_g: Tensor, qdet: Tensor, w_m: Tensor, delta: float
    ) -> Tensor:
        s, g = _sums(qt.detach(), qdet, w_m, delta)
        ctx.save_for_backward(w_g, s, g)
        return (w_g * s).sum(dim=1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx, grad_num: Tensor
    ) -> tuple[Tensor, Tensor, None, None, None]:
        w_g, s, g = ctx.saved_tensors
        gn = grad_num[:, None]
        return (gn[..., None] * w_g[..., None] * g, gn * s, None, None, None)


def fused_numerator(
    qt: Tensor, w_g: Tensor, qdet: Tensor, w_m: Tensor, delta: float
) -> Tensor:
    """``sum_{p,m} w_m w_g exp(-|qdet - qt|^2 / (2 delta^2))`` per pattern, ``(B,)``.

    Same value as the dense torch formula, differentiable in ``qt`` and
    ``w_g``; the caller checks :func:`peak_sum_supported` first.
    """
    out = _FusedNum.apply(qt, w_g, qdet, w_m, float(delta))
    assert isinstance(out, Tensor)
    return out

"""Warp kernel for :func:`pattern_harmonics` on CUDA.

One thread per (pattern, shell). The thread walks the peaks of its pattern
in table order and, for each peak near the shell, walks the harmonic index
with a complex rotation recurrence (``e^{-i(k+1)phi} = e^{-ik phi} e^{-i phi}``).
It adds into its own row of the real and imaginary planes of the
``(B, S, K)`` output, so no ``(P, K)`` intermediate is ever materialised.
The recurrence drifts by O(K eps) ~ 1e-5 relative over K = 181, which is
below what the argmax over the correlogram can see; the torch path stays
the reference (and the differentiable one).

Determinism: each output row has one writer and a fixed summation order,
so two calls on the same device and software stack give the same bits. A float atomic add would sum in the order
the threads arrive, and that order changes from run to run. The change is
about 1e-6 relative, but it reaches the coarse matches, and the
point-process refiner (seeded by them) turns a change of one ulp in its
inputs into orientation changes of degrees. That sensitivity stays: a
different GPU, the CPU, or another CUDA, Warp or torch version can still
change the inputs by ulps and the orientations by degrees.
"""

from __future__ import annotations

import torch
import warp as wp
from torch import Tensor

from scatterem.physics import _warp_interop as wi


@wp.kernel
def _harmonics_kernel(
    qdet: wp.array(dtype=wp.float32, ndim=2),  # (P, 2) (qy, qx)  # pyright: ignore
    w: wp.array(dtype=wp.float32, ndim=1),  # (P,) intensity**omega  # pyright: ignore
    offsets: wp.array(dtype=wp.int32, ndim=1),  # (B + 1,) CSR rows  # pyright: ignore
    q_shells: wp.array(dtype=wp.float32, ndim=1),  # (S,)  # pyright: ignore
    inv_two_delta2: wp.float32,  # 1 / (2 sigma^2) with sigma^2 = delta^2 / 2
    n_harm: wp.int32,
    out_re: wp.array(dtype=wp.float32, ndim=3),  # (B, S, K)  # pyright: ignore
    out_im: wp.array(dtype=wp.float32, ndim=3),  # (B, S, K)  # pyright: ignore
) -> None:
    b, s = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    q_s = q_shells[s]
    for p in range(offsets[b], offsets[b + 1]):
        qy = qdet[p, 0]
        qx = qdet[p, 1]
        r = wp.sqrt(qx * qx + qy * qy)
        d = r - q_s
        rad = wp.exp(-d * d * inv_two_delta2)
        if rad > 0.011:  # exp(-d^2/delta^2) > 0.011 is d < ~2.1 delta, as in torch
            a = w[p] * rad
            phi = wp.atan2(qy, qx)
            c0 = wp.cos(phi)
            s0 = -wp.sin(phi)  # e^{-i phi}
            cr = float(1.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
            ci = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
            for k in range(n_harm):
                # This thread is the only writer of row (b, s): no atomics.
                out_re[b, s, k] = out_re[b, s, k] + a * cr
                out_im[b, s, k] = out_im[b, s, k] + a * ci
                t = cr * c0 - ci * s0
                ci = cr * s0 + ci * c0
                cr = t


def pattern_harmonics_warp_supported(qdet: Tensor, intensity: Tensor) -> bool:
    """Host-known predicate: CUDA float inputs with no autograd requirement."""
    return (
        qdet.device.type == "cuda"
        and not qdet.requires_grad
        and not intensity.requires_grad
        and qdet.shape[0] > 0
    )


def pattern_harmonics_warp(
    *,
    batch_index: Tensor,
    qdet: Tensor,
    intensity: Tensor,
    n_patterns: int,
    q_shells: Tensor,
    n_harmonics: int,
    delta: float,
    omega: float,
) -> Tensor:
    """CUDA ``pattern_harmonics``: same contract, Warp kernel, (B,S,K) complex64.

    The result is deterministic: the same inputs on the same device and
    software stack give the same bits.
    """
    dev = qdet.device
    # CSR rows of the peaks of each pattern. Peak tables are already sorted
    # by pattern; other inputs get a stable sort, which keeps the order of
    # the peaks within a pattern and so the summation order.
    batch_index = batch_index.to(device=dev, dtype=torch.int64)
    if batch_index.numel() > 1 and bool((batch_index.diff() < 0).any()):
        batch_index, order = torch.sort(batch_index, stable=True)
        qdet, intensity = qdet[order], intensity[order]
    offsets = torch.searchsorted(
        batch_index, torch.arange(n_patterns + 1, device=dev, dtype=torch.int64)
    )
    n_shells = int(q_shells.numel())
    out = torch.zeros(
        n_patterns, n_shells, n_harmonics, dtype=torch.complex64, device=dev
    )
    # The kernel accumulates straight into the real and imaginary planes of
    # the complex output: strided (B, S, K) float32 views, no copies.
    planes = torch.view_as_real(out)
    out_re, out_im = planes[..., 0], planes[..., 1]
    w = intensity.clamp_min(0.0).pow(omega).to(torch.float32).contiguous()
    wp.launch(
        kernel=_harmonics_kernel,
        dim=(n_patterns, n_shells),
        inputs=[
            wi.from_torch(
                qdet.to(torch.float32).contiguous(), dtype=wp.float32, return_ctype=True
            ),
            wi.from_torch(w, dtype=wp.float32, return_ctype=True),
            wi.from_torch(
                offsets.to(torch.int32).contiguous(), dtype=wp.int32, return_ctype=True
            ),
            wi.from_torch(
                q_shells.to(dev, torch.float32).contiguous(),
                dtype=wp.float32,
                return_ctype=True,
            ),
            wp.float32(1.0 / (delta * delta)),  # sqrt kernel: variance delta^2/2
            wp.int32(n_harmonics),
        ],
        outputs=[
            wi.from_torch(out_re, dtype=wp.float32, return_ctype=True),
            wi.from_torch(out_im, dtype=wp.float32, return_ctype=True),
        ],
        device=wi.device_from_torch(dev),
    )
    return out

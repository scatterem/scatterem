"""The ``"sigma"`` window of ``kinematic_peaks`` as one Warp kernel with an adjoint.

Why this exists
---------------
On CUDA, the eager ``"sigma"`` path is ``excitation_errors`` followed by
``_sigma_intensity``. Each link writes a full ``(B, S, M)`` temporary, and the
backward writes as many again. In a large refinement step (8
precession beams) these two functions held 37 % of the
step's device time. This kernel keeps the chain in registers: one thread per
``(s, m)`` loops over the ``B`` beams and writes ``inten`` once. A second kernel
is the hand-written adjoint.

What stays in torch
-------------------
The cuBLAS product ``g_flat @ z.T`` and ``(z * z).sum(1)`` stay in torch, as in
``kinematic_fused.py``. Their gradients flow through autograd.

Precision
---------
The excitation error ``s_g`` uses the round-to-nearest intrinsics with the
spelling that ``kinematic_fused.py`` measured bit-exact against
``excitation_errors``. So the hard truncation ``|s_g| <= n_sigma sigma`` takes
the same decision as the eager body. The Gaussian, the product and the mean
over ``B`` are float32 like the eager body, but not bit-equal to it. The
adjoint treats the gate as a constant, as autograd does for a bool compare.

A term outside the gate is zero for finite operands, so both kernels skip it.
For a non-finite ``s_g`` or prefactor they add the term times zero, as the
eager ``profile * gate`` does: NaN stays NaN, and finite inputs keep their bits.

Only float32 CUDA tensors with a gradient-free beam set and ``|U|^2`` use this
route; everything else (CPU, float64) keeps the eager body.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from torch import Tensor

from scatterem._full_precision import full_precision_matmul
from scatterem.physics import _warp_interop as wi
from scatterem.physics._warp_rn import fadd_rn as _fadd
from scatterem.physics._warp_rn import fdiv_rn as _fdiv
from scatterem.physics._warp_rn import fmul_rn as _fmul
from scatterem.physics._warp_rn import fsub_rn as _fsub
from scatterem.simulation._backends import MULTISCAN_SIGMA_FUSED
from scatterem.utils.env import resolve_backend

__all__: list[str] = []


@wp.func
def _sg(
    gx: wp.float32,
    gy: wp.float32,
    gz: wp.float32,
    gd: wp.float32,
    nd: wp.float32,
    lam: wp.float32,
    two_lam: wp.float32,
):
    # ``excitation_errors`` with n_hat = z_hat; OUTER PAIR FIRST for |g|^2
    # (see ``kinematic_fused.py``). Returns (s_g, den).
    gsq = _fadd(_fadd(_fmul(gx, gx), _fmul(gz, gz)), _fmul(gy, gy))
    num = _fsub(_fmul(2.0, gd), _fmul(lam, gsq))
    den = _fsub(_fmul(2.0, nd), _fmul(two_lam, gd))
    return _fdiv(num, den), den


@wp.kernel
def _fwd(
    g: wp.array(dtype=wp.float32, ndim=2),  # (S*M, 3)  # pyright: ignore
    gdz: wp.array(dtype=wp.float32, ndim=2),  # (S*M, B)  # pyright: ignore
    ndz: wp.array(dtype=wp.float32, ndim=1),  # (B,)  # pyright: ignore
    th: wp.array(dtype=wp.float32, ndim=1),  # (S,)  # pyright: ignore
    wt: wp.array(dtype=wp.float32, ndim=1),  # (S,)  # pyright: ignore
    u2: wp.array(dtype=wp.float32, ndim=1),  # (M,)  # pyright: ignore
    lam: wp.float32,
    two_lam: wp.float32,
    inv2s2: wp.float32,  # float32(1) / float32(2 sigma^2)
    cut: wp.float32,  # float32(n_sigma * sigma)
    inv_b: wp.float32,
    m_cols: wp.int32,
    inten: wp.array(dtype=wp.float32, ndim=2),  # (S, M) out  # pyright: ignore
) -> None:
    s, m = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    i = s * m_cols + m  # pyright: ignore[reportOperatorIssue]
    t = th[s]
    w = wt[s]
    a = _fmul(_fmul(_fmul(w, w), u2[m]), _fmul(t, t))
    acc = float(0.0)  # noqa: UP018 -- declares a mutable Warp local
    for b in range(gdz.shape[1]):
        sg, den = _sg(g[i, 0], g[i, 1], g[i, 2], gdz[i, b], ndz[b], lam, two_lam)
        if wp.abs(sg) <= cut:
            acc = acc + _fmul(a, wp.exp(_fmul(-_fmul(sg, sg), inv2s2)))
        elif not (wp.isfinite(sg) and wp.isfinite(a)):
            # The eager ``profile * gate``: NaN for a NaN term, as in torch.
            p = _fmul(a, wp.exp(_fmul(-_fmul(sg, sg), inv2s2)))
            acc = acc + _fmul(p, 0.0)
    inten[s, m] = _fmul(acc, inv_b)


@wp.kernel
def _adj(
    g: wp.array(dtype=wp.float32, ndim=2),  # pyright: ignore
    gdz: wp.array(dtype=wp.float32, ndim=2),  # pyright: ignore
    ndz: wp.array(dtype=wp.float32, ndim=1),  # pyright: ignore
    th: wp.array(dtype=wp.float32, ndim=1),  # pyright: ignore
    wt: wp.array(dtype=wp.float32, ndim=1),  # pyright: ignore
    u2: wp.array(dtype=wp.float32, ndim=1),  # pyright: ignore
    gin: wp.array(dtype=wp.float32, ndim=2),  # (S, M) upstream  # pyright: ignore
    lam: wp.float32,
    two_lam: wp.float32,
    inv2s2: wp.float32,
    cut: wp.float32,
    inv_b: wp.float32,
    m_cols: wp.int32,
    d_g: wp.array(dtype=wp.float32, ndim=2),  # (S*M, 3) out  # pyright: ignore
    d_gdz: wp.array(dtype=wp.float32, ndim=2),  # (S*M, B) out  # pyright: ignore
    d_t: wp.array(dtype=wp.float32, ndim=2),  # (S, M) out, summed over m in torch  # pyright: ignore[reportInvalidTypeForm]
    d_w: wp.array(dtype=wp.float32, ndim=2),  # (S, M) out  # pyright: ignore
) -> None:
    s, m = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    i = s * m_cols + m  # pyright: ignore[reportOperatorIssue]
    t = th[s]
    w = wt[s]
    u = u2[m]
    a = w * w * u * t * t
    gb = gin[s, m] * inv_b  # d(mean)/d(term_b) = 1 / B
    gx = g[i, 0]
    gy = g[i, 1]
    gz = g[i, 2]
    psum = float(0.0)  # noqa: UP018 -- sum_b profile_b * gate_b
    dgsq = float(0.0)  # noqa: UP018
    for b in range(gdz.shape[1]):
        sg, den = _sg(gx, gy, gz, gdz[i, b], ndz[b], lam, two_lam)
        dgd = float(0.0)  # noqa: UP018
        if wp.abs(sg) <= cut:
            p = wp.exp(-sg * sg * inv2s2)
            psum = psum + p
            # d term / d s_g = a p (-2 s_g / (2 sigma^2)); d s_g / d gd and d|g|^2
            gs = gb * a * p * (-2.0 * sg * inv2s2)
            dgd = gs * (2.0 + two_lam * sg) / den
            dgsq = dgsq - gs * lam / den
        elif not (wp.isfinite(sg) and wp.isfinite(a) and wp.isfinite(gb)):
            # Gate 0 times a non-finite factor: NaN, as autograd gives it.
            p = wp.exp(-sg * sg * inv2s2) * 0.0
            psum = psum + p
            gs = gb * a * p * (-2.0 * sg * inv2s2)
            dgd = gs * (2.0 + two_lam * sg) / den
            dgsq = dgsq - gs * lam / den
        d_gdz[i, b] = dgd
    d_g[i, 0] = 2.0 * gx * dgsq
    d_g[i, 1] = 2.0 * gy * dgsq
    d_g[i, 2] = 2.0 * gz * dgsq
    d_t[s, m] = gb * psum * w * w * u * 2.0 * t
    d_w[s, m] = gb * psum * 2.0 * w * u * t * t


def _scalars(wavelength: float, sigma_s: float, n_sigma: float, n_beams: int):
    # Each python scalar rounded to float32 the way torch's CUDA kernels do:
    # ``x / c`` with a CPU scalar is ``x * (1 / c)``, a compare casts its scalar.
    inv = np.float32(1.0) / np.float32(2.0 * sigma_s * sigma_s)
    return [
        wp.float32(wavelength),
        wp.float32(2.0 * wavelength),
        wp.float32(inv),  # pyright: ignore[reportArgumentType]
        wp.float32(n_sigma * sigma_s),
        wp.float32(1.0 / n_beams),
    ]


def _arr(x: Tensor):
    return wi.from_torch(x.contiguous(), dtype=wp.float32, return_ctype=True)


def _torch_stream(device: torch.device):
    # Torch's current CUDA stream, so the launch is ordered against torch's
    # work; None on the CPU, where the Warp-CPU build of the kernels runs (the
    # CPU coverage lane drives the host code through it).
    if device.type != "cuda":
        return None
    return wi.stream_from_torch(torch.cuda.current_stream(device))


class _SigmaFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, gdz, ndz, t, w, u2, scal, shape):
        n_rows, m_cols = shape
        g, gdz, ndz, t, w, u2 = (
            x.detach().contiguous() for x in (g, gdz, ndz, t, w, u2)
        )
        out = torch.empty((n_rows, m_cols), dtype=torch.float32, device=g.device)
        wp.launch(
            _fwd,
            dim=(n_rows, m_cols),
            inputs=[
                *(_arr(x) for x in (g, gdz, ndz, t, w, u2)),
                *scal,
                wp.int32(m_cols),
            ],
            outputs=[_arr(out)],
            device=wi.device_from_torch(g.device),
            stream=_torch_stream(g.device),
        )
        ctx.save_for_backward(g, gdz, ndz, t, w, u2)
        ctx.scal, ctx.shape = scal, shape
        return out

    @staticmethod
    def backward(ctx, gin):  # pyright: ignore
        g, gdz, ndz, t, w, u2 = ctx.saved_tensors
        n_rows, m_cols = ctx.shape
        d_g, d_gdz = torch.empty_like(g), torch.empty_like(gdz)
        d_t = torch.empty((n_rows, m_cols), dtype=torch.float32, device=g.device)
        d_w = torch.empty_like(d_t)
        wp.launch(
            _adj,
            dim=(n_rows, m_cols),
            inputs=[
                *(_arr(x) for x in (g, gdz, ndz, t, w, u2, gin)),
                *ctx.scal,
                wp.int32(m_cols),
            ],
            outputs=[_arr(x) for x in (d_g, d_gdz, d_t, d_w)],
            device=wi.device_from_torch(g.device),
            stream=_torch_stream(g.device),
        )
        return d_g, d_gdz, None, d_t.sum(1), d_w.sum(1), None, None, None


def sigma_fused_supported(
    g_lab: Tensor, beam_dirs: Tensor, u2: Tensor, t: Tensor, w: Tensor
) -> bool:
    """Whether the fused route applies; host-known, so it costs no device sync.

    The route runs only when autograd records a gradient to ``g_lab``, ``t`` or
    ``w``. A caller without a gradient keeps the eager body: a caller that
    takes discrete decisions on these intensities stays bit for bit, and a
    float32 rounding change of 1e-7 moved 2 of 3,984 of its scores by up to
    0.09.
    """
    return (
        g_lab.device.type == "cuda"
        and g_lab.dtype == torch.float32
        and not beam_dirs.requires_grad
        and not u2.requires_grad
        and torch.is_grad_enabled()
        and (g_lab.requires_grad or t.requires_grad or w.requires_grad)
    )


def sigma_intensity_fused(
    g_lab: Tensor,
    beam_dirs: Tensor,
    t: Tensor,
    w: Tensor,
    u2: Tensor,
    wavelength: float,
    sigma_s: float,
    n_sigma: float,
) -> Tensor:
    """``(S, M)`` intensity of the ``"sigma"`` window, mean over the ``B`` beams."""
    n_rows, m_cols = g_lab.shape[0], g_lab.shape[1]
    g_flat = g_lab.reshape(-1, 3)
    z = beam_dirs.reshape(-1, 3)
    gdz = full_precision_matmul(g_flat, z.transpose(0, 1))  # (S*M, B), as eager
    ndz = (z * z).sum(dim=1)
    scal = _scalars(float(wavelength), float(sigma_s), float(n_sigma), z.shape[0])
    return _SigmaFused.apply(g_flat, gdz, ndz, t, w, u2, scal, (n_rows, m_cols))


def sigma_peaks_fused(
    excitation_model: str,
    g_lab: Tensor,
    beam_dirs: Tensor,
    u: Tensor,
    thickness: Tensor,
    weight: Tensor,
    intensity_exponent: float,
    wavelength: float,
    sigma_s: float | None,
    n_sigma: float,
) -> tuple[Tensor, Tensor] | None:
    """``(qdet, intensity)`` of ``kinematic_peaks`` by the fused route, or ``None``.

    ``None`` means the eager body must run: the model is not ``"sigma"``, or
    :func:`sigma_fused_supported` declines (CPU, float64, or no gradient), so the
    ``multiscan_sigma_fused`` row chooses ``"torch"``.
    """
    if excitation_model != "sigma":
        return None
    args = (g_lab, beam_dirs, u, thickness, weight)
    if resolve_backend(MULTISCAN_SIGMA_FUSED, None, *args) != "warp":
        return None
    dtype = g_lab.dtype
    u2 = (u.abs() ** 2).to(dtype)
    if float(intensity_exponent) != 1.0:
        u2 = u2.clamp_min(0) ** float(intensity_exponent)
    inten = sigma_intensity_fused(
        g_lab, beam_dirs, thickness.to(dtype), weight.to(dtype), u2,
        float(wavelength), float(sigma_s or 0.0), n_sigma,
    )  # fmt: skip
    return torch.stack([g_lab[..., 1], g_lab[..., 0]], dim=-1), inten

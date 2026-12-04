"""Fused Warp kernels for the axial template chain of ACOM refinement.

At every Adam step :func:`refine._kernel_correlation` turns the rotations
``R`` ``(B, 3, 3)`` into the template positions ``qt`` ``(B, M, 2)`` and
weights ``w_g`` ``(B, M)``:

    gb    = R g_m                                    (beam frame)
    s     = (2 gz - lambda |gb|^2) / (2 - 2 lambda gz)
    w     = |U_m|^(2 omega) exp(-omega s^2 / (2 sigma_s^2))
    gate  = sigmoid((s_cut - |s|) / width)           (only when gated)
    w_g   = w * gate,   qt = (gb_y, gb_x)

The torch route runs this as about 50 small elementwise kernels forward and
backward. This module runs it as one forward kernel (one thread per
``(b, m)``) and one backward kernel (one block of ``_BLOCK`` lanes per ``b``;
lane ``l`` takes ``m = l, l + _BLOCK, ...`` and a tile sum reduces
``dL/dR = sum_m dL/dgb_m g_m^T``). The backward is written by
hand and recomputes the forward from ``R``; it carries the ``|gb|^2`` term of
``s`` as autograd does, although it vanishes for an exact rotation. ``g`` and
``U`` are constants of the refinement and get no gradient.

Only the axial beam is fused (``beam_dirs is None``); a precession plan keeps
the torch route (:func:`chain_supported`, the predicate of the
``acom_refine_chain`` row in :mod:`scatterem.reconstruction._backends_acom`).
Neither kernel uses atomics: the tile sum reduces the lanes in a fixed
order, so the route is deterministic.
"""

from __future__ import annotations

import torch
import warp as wp
from torch import Tensor

from scatterem.physics import _warp_interop as wi

from .template import TemplateModel

# Lanes per pattern in the backward. One thread per pattern left 4096 threads
# for 84 SMs at the d52 size; 64 lanes priced best.
_BLOCK = 64


@wp.func
def _chain_at(
    r: wp.array3d(dtype=wp.float32),  # (B, 3, 3)  # pyright: ignore
    g: wp.array2d(dtype=wp.float32),  # (M, 3)  # pyright: ignore
    b: int,
    m: int,
) -> wp.vec3:
    g0 = g[m, 0]
    g1 = g[m, 1]
    g2 = g[m, 2]
    return wp.vec3(
        r[b, 0, 0] * g0 + r[b, 0, 1] * g1 + r[b, 0, 2] * g2,
        r[b, 1, 0] * g0 + r[b, 1, 1] * g1 + r[b, 1, 2] * g2,
        r[b, 2, 0] * g0 + r[b, 2, 1] * g1 + r[b, 2, 2] * g2,
    )


@wp.kernel
def _forward_kernel(
    r: wp.array3d(dtype=wp.float32),  # (B, 3, 3)  # pyright: ignore
    g: wp.array2d(dtype=wp.float32),  # (M, 3)  # pyright: ignore
    u2w: wp.array1d(dtype=wp.float32),  # (M,) |U|^(2 omega)  # pyright: ignore
    lam: wp.float32,
    neg_omega: wp.float32,
    inv_two_sigma2: wp.float32,
    cut: wp.float32,
    inv_width: wp.float32,
    gated: int,
    qt: wp.array3d(dtype=wp.float32),  # (B, M, 2) (qy, qx)  # pyright: ignore
    w_g: wp.array2d(dtype=wp.float32),  # (B, M)  # pyright: ignore
) -> None:
    b, m = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    gb = _chain_at(r, g, b, m)
    q2 = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2]  # pyright: ignore[reportOperatorIssue]
    s = (2.0 * gb[2] - lam * q2) / (2.0 - 2.0 * lam * gb[2])  # pyright: ignore[reportOperatorIssue]
    w = u2w[m] * wp.exp(neg_omega * (s * s) * inv_two_sigma2)
    if gated != 0:
        w = w * (1.0 / (1.0 + wp.exp(-((cut - wp.abs(s)) * inv_width))))
    w_g[b, m] = w
    qt[b, m, 0] = gb[1]
    qt[b, m, 1] = gb[0]


@wp.kernel
def _backward_kernel(
    r: wp.array3d(dtype=wp.float32),  # (B, 3, 3)  # pyright: ignore
    g: wp.array2d(dtype=wp.float32),  # (M, 3)  # pyright: ignore
    u2w: wp.array1d(dtype=wp.float32),  # (M,)  # pyright: ignore
    lam: wp.float32,
    neg_omega: wp.float32,
    inv_two_sigma2: wp.float32,
    cut: wp.float32,
    inv_width: wp.float32,
    gated: int,
    grad_qt: wp.array3d(dtype=wp.float32),  # (B, M, 2)  # pyright: ignore
    grad_wg: wp.array2d(dtype=wp.float32),  # (B, M)  # pyright: ignore
    grad_r: wp.array3d(dtype=wp.float32),  # (B, 3, 3)  # pyright: ignore
) -> None:
    b, lane = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    acc = wp.mat33(0.0)
    for m in range(lane, g.shape[0], _BLOCK):
        gb = _chain_at(r, g, b, m)
        q2 = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2]  # pyright: ignore[reportOperatorIssue]
        den = 2.0 - 2.0 * lam * gb[2]  # pyright: ignore[reportOperatorIssue]
        s = (2.0 * gb[2] - lam * q2) / den  # pyright: ignore[reportOperatorIssue]
        env = u2w[m] * wp.exp(neg_omega * (s * s) * inv_two_sigma2)
        # d w / d s = w * (-omega s / sigma_s^2) = w * 2 neg_omega s inv_two_sigma2
        dw = env * (2.0 * neg_omega * s * inv_two_sigma2)
        dlds = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
        if gated != 0:
            gate = 1.0 / (1.0 + wp.exp(-((cut - wp.abs(s)) * inv_width)))
            sgn = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
            if s > 0.0:
                sgn = 1.0
            elif s < 0.0:
                sgn = -1.0
            dgate = gate * (1.0 - gate) * (-sgn * inv_width)
            dlds = grad_wg[b, m] * (dw * gate + env * dgate)
        else:
            dlds = grad_wg[b, m] * dw
        # s = N / D: ds/dgz = (2 + 2 lambda s) / D, ds/d|gb|^2 = -lambda / D
        ds_dq2 = -lam / den
        dgb = wp.vec3(
            dlds * ds_dq2 * 2.0 * gb[0] + grad_qt[b, m, 1],
            dlds * ds_dq2 * 2.0 * gb[1] + grad_qt[b, m, 0],
            dlds * (ds_dq2 * 2.0 * gb[2] + (2.0 + 2.0 * lam * s) / den),
        )
        acc += wp.outer(dgb, wp.vec3(g[m, 0], g[m, 1], g[m, 2]))  # pyright: ignore[reportArgumentType]
    for i in range(3):
        for j in range(3):
            tot = wp.tile_extract(wp.tile_sum(wp.tile(acc[i, j])), 0)  # pyright: ignore[reportArgumentType]
            if lane == 0:
                grad_r[b, i, j] = tot


def chain_supported(r: Tensor, model: TemplateModel) -> bool:
    """Whether the kernels take these operands (row ``acom_refine_chain``).

    Parameters
    ----------
    r : torch.Tensor
        Rotations ``(B, 3, 3)``.
    model : TemplateModel
        The template model (or its active set).

    Returns
    -------
    bool
        True for CUDA float32 rotations under an axial (non-precession)
        plan, with at least one pattern and one reflection.
    """
    return (
        model.beam_dirs is None
        and r.device.type == "cuda"
        and r.dtype == torch.float32
        and r.shape[0] > 0
        and int(model.phase.g.shape[0]) > 0
    )


def _constants(
    r: Tensor, model: TemplateModel, gate_width: float | None
) -> tuple[Tensor, Tensor, list]:
    """``g`` ``(M, 3)``, ``|U|^(2 omega)`` ``(M,)`` and the scalar inputs."""
    g = model.phase.g.to(device=r.device, dtype=torch.float32).contiguous()
    u2w = model._u2(g).pow(model.omega).contiguous()
    gated = gate_width is not None
    scalars = [
        wp.float32(model.wavelength),
        wp.float32(-model.omega),
        wp.float32(1.0 / (2.0 * model.sigma_s**2)),
        wp.float32(model.excitation_cutoff_q),
        wp.float32(1.0 / gate_width if gated else 0.0),
        int(gated),
    ]
    return g, u2w, scalars


def _ctype(t: Tensor):
    return wi.from_torch(t, dtype=wp.float32, return_ctype=True)


def _launch(kernel, dim, r: Tensor, inputs: list, outputs: list) -> None:
    wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        outputs=outputs,
        device=wi.device_from_torch(r.device),
        stream=wi.stream_from_torch(torch.cuda.current_stream(r.device)),
    )


def _launch_block() -> int:
    """Block size of the backward launch; must equal the kernel's stride."""
    return _BLOCK


class _Chain(torch.autograd.Function):
    """``(qt, w_g)`` from ``R``, with the hand-written backward above."""

    @staticmethod
    def forward(
        ctx, r: Tensor, model: TemplateModel, gate_width: float | None
    ) -> tuple[Tensor, Tensor]:
        r = r.detach().contiguous()
        g, u2w, scalars = _constants(r, model, gate_width)
        n_b, n_m = int(r.shape[0]), int(g.shape[0])
        qt = torch.empty(n_b, n_m, 2, device=r.device, dtype=torch.float32)
        w_g = torch.empty(n_b, n_m, device=r.device, dtype=torch.float32)
        args = [_ctype(r), _ctype(g), _ctype(u2w), *scalars]
        _launch(_forward_kernel, (n_b, n_m), r, args, [_ctype(qt), _ctype(w_g)])
        ctx.save_for_backward(r, g, u2w)
        ctx.scalars = scalars
        return qt, w_g

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx, grad_qt: Tensor | None, grad_wg: Tensor | None
    ) -> tuple[Tensor, None, None]:
        r, g, u2w = ctx.saved_tensors
        n_b, n_m = int(r.shape[0]), int(g.shape[0])
        if grad_qt is None:
            grad_qt = torch.zeros(n_b, n_m, 2, device=r.device, dtype=torch.float32)
        if grad_wg is None:
            grad_wg = torch.zeros(n_b, n_m, device=r.device, dtype=torch.float32)
        grad_r = torch.empty_like(r)
        args = [_ctype(r), _ctype(g), _ctype(u2w), *ctx.scalars]
        args += [_ctype(grad_qt.contiguous()), _ctype(grad_wg.contiguous())]
        wp.launch_tiled(
            _backward_kernel,
            dim=[n_b],
            inputs=[*args, _ctype(grad_r)],
            block_dim=_launch_block(),
            device=wi.device_from_torch(r.device),
            stream=wi.stream_from_torch(torch.cuda.current_stream(r.device)),
        )
        return grad_r, None, None


def template_chain(
    r: Tensor, model: TemplateModel, gate_width: float | None
) -> tuple[Tensor, Tensor]:
    """``qt`` ``(B, M, 2)`` and ``w_g`` ``(B, M)`` of the module docstring.

    Same values as ``beam_frame`` / ``weights`` / the excitation gate of
    :func:`refine._kernel_correlation` up to float32 rounding, differentiable
    in ``r``; the caller checks :func:`chain_supported` first.
    """
    qt, w_g = _Chain.apply(r, model, gate_width)
    return qt, w_g

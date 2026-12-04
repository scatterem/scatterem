"""Warp kernels for the composed rotation of ACOM refinement.

:func:`refine._compose` forms ``R = to_matrix(from_rotation_vector(w) ⊗ q_seed)``
per pattern at every Adam step. In torch that is about 25 small elementwise
kernels forward and as many backward over ``(B,)`` columns, each one a launch
of a few microseconds. This module does the same with one thread per pattern
each way. The backward is written by hand: the seed gets no gradient, so the
route is taken only when ``q_seed`` does not require one
(:func:`compose_supported`, the predicate of the ``acom_refine_compose`` row
in :mod:`scatterem.reconstruction._backends_acom`). No atomics: each thread
writes its own pattern, so the route is deterministic.

Adjoint, per pattern, with ``t = |w|``, ``h = sin(t / 2) / t`` (``1/2`` at
``t = 0``), ``a = (cos(t / 2), h w)``, ``q = a ⊗ s``, ``n = max(|q|, 1e-12)``
and ``u = q / n``:

- ``dL/du`` from ``dL/dR`` by the product rule on ``to_matrix``;
- ``dL/dq = (dL/du - u (u . dL/du)) / n`` (``dL/du / n`` if ``|q| <= 1e-12``,
  as torch's ``clamp_min`` gives);
- ``dL/da = dL/dq ⊗ conj(s)`` (the Hamilton product is linear in ``a``);
- ``dL/dw = h dv + w (h'(t) / t) (w . dv) - (h / 2) w da_0`` with ``dv`` the
  vector part of ``dL/da``. ``h'(t) / t`` is its Taylor series below
  ``t = 1/2``, where the closed form cancels in float32. At ``w = 0`` this is
  ``dv / 2``, the value torch's ``norm`` and ``sinc`` backward give.
"""

from __future__ import annotations

import torch
import warp as wp
from torch import Tensor

from scatterem.physics import _warp_interop as wi


@wp.func
def _unit_quat(w: wp.vec3, s: wp.vec4):
    """``u = q / max(|q|, 1e-12)``, ``q = a ⊗ s``; returns ``(u, n, |q|, h, t)``."""
    t = wp.length(w)  # pyright: ignore[reportArgumentType, reportCallIssue]
    h = float(0.5)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    if t > 0.0:
        h = wp.sin(0.5 * t) / t
    a0 = wp.cos(0.5 * t)
    a1 = h * w[0]  # pyright: ignore[reportOperatorIssue]
    a2 = h * w[1]  # pyright: ignore[reportOperatorIssue]
    a3 = h * w[2]  # pyright: ignore[reportOperatorIssue]
    q = wp.vec4(
        a0 * s[0] - a1 * s[1] - a2 * s[2] - a3 * s[3],  # pyright: ignore[reportOperatorIssue]
        a0 * s[1] + a1 * s[0] + a2 * s[3] - a3 * s[2],  # pyright: ignore[reportOperatorIssue]
        a0 * s[2] - a1 * s[3] + a2 * s[0] + a3 * s[1],  # pyright: ignore[reportOperatorIssue]
        a0 * s[3] + a1 * s[2] - a2 * s[1] + a3 * s[0],  # pyright: ignore[reportOperatorIssue]
    )
    qlen = wp.length(q)  # pyright: ignore[reportArgumentType, reportCallIssue]
    n = wp.max(qlen, 1.0e-12)
    return q / n, n, qlen, h, t


@wp.kernel
def _forward_kernel(
    w_in: wp.array2d(dtype=wp.float32),  # (B, 3)  # pyright: ignore
    s_in: wp.array2d(dtype=wp.float32),  # (B, 4) seeds (w, x, y, z)  # pyright: ignore
    r_out: wp.array3d(dtype=wp.float32),  # (B, 3, 3)  # pyright: ignore
) -> None:
    b = wp.tid()
    w = wp.vec3(w_in[b, 0], w_in[b, 1], w_in[b, 2])
    s = wp.vec4(s_in[b, 0], s_in[b, 1], s_in[b, 2], s_in[b, 3])
    u, _n, _qlen, _h, _t = _unit_quat(w, s)
    qw = u[0]
    qx = u[1]
    qy = u[2]
    qz = u[3]
    r_out[b, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    r_out[b, 0, 1] = 2.0 * (qx * qy - qw * qz)
    r_out[b, 0, 2] = 2.0 * (qx * qz + qw * qy)
    r_out[b, 1, 0] = 2.0 * (qx * qy + qw * qz)
    r_out[b, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    r_out[b, 1, 2] = 2.0 * (qy * qz - qw * qx)
    r_out[b, 2, 0] = 2.0 * (qx * qz - qw * qy)
    r_out[b, 2, 1] = 2.0 * (qy * qz + qw * qx)
    r_out[b, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)


@wp.kernel
def _backward_kernel(
    w_in: wp.array2d(dtype=wp.float32),  # (B, 3)  # pyright: ignore
    s_in: wp.array2d(dtype=wp.float32),  # (B, 4)  # pyright: ignore
    g: wp.array3d(dtype=wp.float32),  # (B, 3, 3) dL/dR  # pyright: ignore
    grad_w: wp.array2d(dtype=wp.float32),  # (B, 3)  # pyright: ignore
) -> None:
    b = wp.tid()
    w = wp.vec3(w_in[b, 0], w_in[b, 1], w_in[b, 2])
    s = wp.vec4(s_in[b, 0], s_in[b, 1], s_in[b, 2], s_in[b, 3])
    u, n, qlen, h, t = _unit_quat(w, s)
    qw = u[0]
    qx = u[1]
    qy = u[2]
    qz = u[3]
    g00 = g[b, 0, 0]
    g01 = g[b, 0, 1]
    g02 = g[b, 0, 2]
    g10 = g[b, 1, 0]
    g11 = g[b, 1, 1]
    g12 = g[b, 1, 2]
    g20 = g[b, 2, 0]
    g21 = g[b, 2, 1]
    g22 = g[b, 2, 2]
    du = 2.0 * wp.vec4(
        -qz * g01 + qy * g02 + qz * g10 - qx * g12 - qy * g20 + qx * g21,
        qy * g01
        + qz * g02
        + qy * g10
        - 2.0 * qx * g11
        - qw * g12
        + qz * g20
        + qw * g21
        - 2.0 * qx * g22,
        -2.0 * qy * g00
        + qx * g01
        + qw * g02
        + qx * g10
        + qz * g12
        - qw * g20
        + qz * g21
        - 2.0 * qy * g22,
        -2.0 * qz * g00
        - qw * g01
        + qx * g02
        + qw * g10
        - 2.0 * qz * g11
        + qy * g12
        + qx * g20
        + qy * g21,
    )
    d = du / n
    if qlen > 1.0e-12:
        d = (du - u * wp.dot(u, du)) / n
    da0 = d[0] * s[0] + d[1] * s[1] + d[2] * s[2] + d[3] * s[3]
    dv = wp.vec3(
        -d[0] * s[1] + d[1] * s[0] - d[2] * s[3] + d[3] * s[2],
        -d[0] * s[2] + d[1] * s[3] + d[2] * s[0] - d[3] * s[1],
        -d[0] * s[3] - d[1] * s[2] + d[2] * s[1] + d[3] * s[0],
    )
    t2 = t * t
    hp = -1.0 / 24.0 + t2 / 960.0 - t2 * t2 / 107520.0  # h'(t) / t, series
    if t >= 0.5:
        hp = (0.5 * t * wp.cos(0.5 * t) - wp.sin(0.5 * t)) / (t2 * t)
    gw = h * dv + w * (hp * wp.dot(w, dv)) - w * (0.5 * h * da0)  # pyright: ignore[reportArgumentType, reportCallIssue]
    grad_w[b, 0] = gw[0]
    grad_w[b, 1] = gw[1]
    grad_w[b, 2] = gw[2]


def compose_supported(w: Tensor, q_seed: Tensor) -> bool:
    """Whether the kernels take these operands (row ``acom_refine_compose``).

    Parameters
    ----------
    w : torch.Tensor
        Rotation vectors ``(B, 3)``.
    q_seed : torch.Tensor
        Seed quaternions ``(B, 4)``.

    Returns
    -------
    bool
        True for CUDA float32 operands on one device, at least one pattern,
        and a seed that does not require a gradient.
    """
    return (
        w.device.type == "cuda"
        and w.dtype == torch.float32
        and q_seed.dtype == torch.float32
        and q_seed.device == w.device
        and not q_seed.requires_grad
        and w.dim() == 2
        and w.shape[1] == 3
        and q_seed.dim() == 2
        and q_seed.shape[1] == 4
        and w.shape[0] == q_seed.shape[0]
        and w.shape[0] > 0
    )


def _ctype(t: Tensor):
    return wi.from_torch(t, dtype=wp.float32, return_ctype=True)


def _launch(kernel, t: Tensor, inputs: list, outputs: list) -> None:
    wp.launch(
        kernel,
        dim=int(t.shape[0]),
        inputs=inputs,
        outputs=outputs,
        device=wi.device_from_torch(t.device),
        stream=wi.stream_from_torch(torch.cuda.current_stream(t.device)),
    )


class _Compose(torch.autograd.Function):
    """``R`` ``(B, 3, 3)`` from ``w`` and the seed, hand-written backward."""

    @staticmethod
    def forward(ctx, w: Tensor, q_seed: Tensor) -> Tensor:
        w = w.detach().contiguous()
        q_seed = q_seed.contiguous()
        r = torch.empty(w.shape[0], 3, 3, device=w.device, dtype=torch.float32)
        _launch(_forward_kernel, w, [_ctype(w), _ctype(q_seed)], [_ctype(r)])
        ctx.save_for_backward(w, q_seed)
        return r

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx, grad_r: Tensor
    ) -> tuple[Tensor, None]:
        w, q_seed = ctx.saved_tensors
        grad_w = torch.empty_like(w)
        args = [_ctype(w), _ctype(q_seed), _ctype(grad_r.contiguous())]
        _launch(_backward_kernel, w, args, [_ctype(grad_w)])
        return grad_w, None


def compose(w: Tensor, q_seed: Tensor) -> Tensor:
    """``to_matrix(from_rotation_vector(w) ⊗ q_seed)``, ``(B, 3, 3)``.

    Same value as the torch composition up to float32 rounding,
    differentiable in ``w``; the caller checks :func:`compose_supported`.
    """
    out = _Compose.apply(w, q_seed)
    assert isinstance(out, Tensor)
    return out

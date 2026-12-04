"""Small tensor reducers shared by ACOM matching paths."""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.utils._backends import IRFFT_C2R_DIM0
from scatterem.utils.env import resolve_backend

from ._chunking import correlate_coefficients, correlate_unscaled
from .harmonics import two_sided_norm
from .plan import OrientationPlan


def correlate_plan(x: Tensor, plan: OrientationPlan) -> tuple[Tensor, Tensor]:
    """Return normalized direct and mirrored full-zone correlograms."""
    x = x / two_sided_norm(x).clamp_min(1e-20)[:, None, None]
    return correlate_coefficients(x, plan.coeffs.to(x.device), plan.n_gamma)


def correlate_plan_unscaled(x: Tensor, plan: OrientationPlan) -> tuple[Tensor, Tensor]:
    """Return :func:`correlate_plan` before its ``* n_gamma`` scale."""
    x = x / two_sided_norm(x).clamp_min(1e-20)[:, None, None]
    return correlate_unscaled(x, plan.coeffs.to(x.device), plan.n_gamma)


def correlate_plan_gbz(x: Tensor, plan: OrientationPlan) -> tuple[Tensor, Tensor]:
    """Return the scaled correlograms of :func:`correlate_plan` as (G,B,Z).

    One ``bmm`` per harmonic gives a contiguous (K,B,Z) block, and the
    ``irfft`` runs along dim 0. This skips the strided (K,B,Z) -> (B,Z,K) copy
    that the (B,Z,G) layout needs before its ``irfft``. The ``irfft`` uses
    ``norm="forward"``, so it applies no ``1/n_gamma``: its output is the
    ``* n_gamma`` scaled correlogram without an extra elementwise pass.
    The contraction order, the FFT path and the scale differ, so values agree
    only to rounding.
    """
    x = x / two_sided_norm(x).clamp_min(1e-20)[:, None, None]
    return correlate_coefficients_gbz(x, plan.coeffs.to(x.device), plan.n_gamma)


def correlate_coefficients_gbz(
    x: Tensor, coeffs: Tensor, n_gamma: int
) -> tuple[Tensor, Tensor]:
    """Return the scaled (G,B,Z) correlograms of normalized ``x`` and ``coeffs``.

    The contraction of :func:`correlate_plan_gbz`, for one zone block. Each
    ``bmm`` result is a dead temporary, so :func:`_irfft_dim0` may consume it.
    """
    ck = coeffs.permute(2, 1, 0)  # (K,S,Z)
    c = _irfft_dim0(torch.bmm(x.permute(2, 0, 1), ck), n_gamma)
    xm = x.conj().resolve_conj().permute(2, 0, 1)
    cm = _irfft_dim0(torch.bmm(xm, ck), n_gamma)
    return c, cm


def _irfft_dim0(spec: Tensor, n_gamma: int) -> Tensor:
    """``torch.fft.irfft(spec, n=n_gamma, dim=0, norm="forward")``.

    The row ``irfft_c2r_dim0`` chooses the route. ``"direct"`` runs the same
    cuFFT C2R without ATen's input clone and overwrites ``spec``, so the
    caller must not read ``spec`` again. Both routes give
    equal words.
    """
    if resolve_backend(IRFFT_C2R_DIM0, None, spec, n_gamma) == "direct":
        from scatterem.utils._cufft_c2r import irfft_dim0_consume  # noqa: PLC0415

        return irfft_dim0_consume(spec, n_gamma)
    return torch.fft.irfft(spec, n=n_gamma, dim=0, norm="forward")


def parabolic_subbin(c: Tensor, idx: Tensor) -> Tensor:
    """Return a three-point parabolic offset from ``idx`` along the last axis."""
    n = c.shape[-1]
    cm = c.gather(-1, (idx - 1) % n)
    c0 = c.gather(-1, idx)
    cp = c.gather(-1, (idx + 1) % n)
    denominator = (2 * c0 - cm - cp).clamp_min(1e-20)
    return ((cp - cm) / (2.0 * denominator)).clamp(-0.5, 0.5)


def zone_separation_ok(zones: Tensor, best: Tensor, min_sep_deg: float) -> Tensor:
    """Mark zones farther than ``min_sep_deg`` from each pattern's best."""
    cosine = torch.einsum("bj,zj->bz", zones[best], zones).clamp(-1, 1)
    return torch.rad2deg(torch.arccos(cosine)) > min_sep_deg

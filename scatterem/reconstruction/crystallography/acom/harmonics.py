"""Analytic azimuthal Fourier coefficients of sparse peak lists."""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.reconstruction._backends import ACOM_HARMONICS
from scatterem.utils.env import resolve_use_warp


def two_sided_norm(x: Tensor) -> Tensor:
    """L2 norm of one-sided harmonic coefficients (..., S, K) as the full spectrum.

    Real ring functions have a two-sided spectrum with ``X_{-k} = conj X_k``,
    so the inner product ``irfft`` computes counts every ``k > 0`` term twice
    and the DC term once. Norms used to normalise correlograms must count
    the same way: ``|X_0|^2 + 2 sum_{k>0} |X_k|^2`` over all shells.
    """
    w = torch.full((x.shape[-1],), 2.0, dtype=torch.float32, device=x.device)
    w[0] = 1.0
    return (x.abs().square() * w).flatten(-2).sum(-1).sqrt()


def harmonic_envelope(q_shells: Tensor, n_harmonics: int, delta: float) -> Tensor:
    """Azimuthal sqrt-kernel envelope (S,K): exp(-k^2 delta^2 / (4 q_s^2)).

    Applied to BOTH the template and the pattern coefficients, so their
    per-frequency product is the Gaussian azimuthal kernel of width ``delta``
    (in q at radius ``q_s``) and each side's L2 norm is its kernel norm.
    """
    k = torch.arange(n_harmonics, dtype=torch.float32, device=q_shells.device)
    q = q_shells.to(torch.float32).clamp_min(1e-6)
    return torch.exp(-(k[None, :] ** 2) * delta**2 / (4.0 * q[:, None] ** 2))


def pattern_harmonics(
    *,
    batch_index: Tensor,
    qdet: Tensor,
    intensity: Tensor,
    n_patterns: int,
    q_shells: Tensor,
    n_harmonics: int,
    delta: float,
    omega: float,
    use_warp: bool | None = None,
    q_min: float | None = None,
) -> Tensor:
    """Harmonic coefficients X (B,S,K) complex64 of B peak-list patterns.

    X[b,s,k] = env[s,k] sum_m w_m * exp(-(r_m - q_s)^2 / delta^2) * exp(-i k phi_m)
    with w_m = clamp(I_m, 0)^omega, r_m = |qdet_m|, phi_m = atan2(qy, qx) and
    ``env`` the azimuthal envelope of :func:`harmonic_envelope`: the sqrt of
    the Gaussian kernel of width ``delta``, radially and azimuthally, whose
    other half sits on the template (see ``build_orientation_plan``). Exact
    in peak positions -- no polar grid. Peaks enter every shell within ~2
    delta (soft assignment, differentiable). Peaks with ``r < q_min``
    (default half the smallest shell) are dropped: that is the direct beam,
    which detectors report and which is hundreds of times brighter than any
    disk -- at r ~ 0 its azimuth is arbitrary and it would pull the match
    toward whatever zone has the innermost shell. On CUDA, without autograd,
    a Warp kernel (``_harmonics_warp``) does the accumulation with no (P, K)
    intermediate: ``use_warp=None`` (default) asks the ``acom_harmonics``
    backend row, ``True`` prefers Warp where it applies (CUDA, no autograd)
    and ``False`` forces torch.
    """
    if q_min is None:
        q_min = 0.5 * float(q_shells.min()) if q_shells.numel() else 0.0
    if q_min > 0.0:
        far = qdet.norm(dim=1) >= q_min
        if not bool(far.all()):
            batch_index, qdet, intensity = batch_index[far], qdet[far], intensity[far]
    use_warp = resolve_use_warp(ACOM_HARMONICS, use_warp, qdet, intensity)
    env = harmonic_envelope(q_shells.to(qdet.device), n_harmonics, delta)
    if use_warp:
        from ._harmonics_warp import pattern_harmonics_warp

        out = pattern_harmonics_warp(
            batch_index=batch_index,
            qdet=qdet,
            intensity=intensity,
            n_patterns=n_patterns,
            q_shells=q_shells,
            n_harmonics=n_harmonics,
            delta=delta,
            omega=omega,
        )
        return out * env[None].to(out.dtype)
    device = qdet.device
    r = qdet.norm(dim=1)  # (P,)
    phi = torch.atan2(qdet[:, 0], qdet[:, 1])  # qdet = (qy, qx)
    w = intensity.clamp_min(0.0).pow(omega)
    k = torch.arange(n_harmonics, dtype=torch.float32, device=device)
    phase_fac = torch.exp(-1j * k[None, :] * phi[:, None])  # (P,K) complex64
    out = torch.zeros(
        n_patterns, len(q_shells), n_harmonics, dtype=torch.complex64, device=device
    )
    for s, q_s in enumerate(q_shells.tolist()):
        rad = torch.exp(-((r - q_s) ** 2) / (delta**2))  # sqrt kernel: var delta^2/2
        sel = rad > 1.1e-2  # ~2.1 delta cutoff
        if not bool(sel.any()):
            continue
        contrib = (w[sel] * rad[sel]).to(torch.complex64)[:, None] * phase_fac[sel]
        out[:, s, :].index_add_(0, batch_index[sel], contrib)
    return out * env[None].to(out.dtype)


def dense_pattern_harmonics(
    patterns: Tensor,
    *,
    center: tuple[float, float],
    q_pixel: float | tuple[float, float],
    q_shells: Tensor,
    n_gamma: int,
    delta: float,
    omega: float,
    n_radial: int = 9,
) -> Tensor:
    """Harmonic coefficients X (B,S,K) complex64 of B dense diffraction patterns.

    The dense-pattern fallback for low dose, where peak finding is unreliable:
    ``patterns ** omega`` is sampled (bilinear) on ``n_gamma`` azimuths and
    ``n_radial`` radii around every shell, the radii weighted by the same
    sqrt-kernel Gaussian ``exp(-(r - q_s)^2 / delta^2)`` the peak-list path
    uses, and the azimuthal rFFT (times the same envelope) gives
    coefficients with the peak-list convention
    ``X[b,s,k] = sum w exp(-i k phi)``, ``phi = atan2(qy, qx)``. Patterns are
    indexed ``(row, col)`` = ``(qy, qx)``. Scale is not that of the peak-list
    coefficients (a ring integral, not a peak sum), which the matcher does not
    need.

    Parameters
    ----------
    patterns : torch.Tensor
        Diffraction patterns of shape ``(B, H, W)``, intensities.
    center : tuple of float
        Direct-beam position ``(row, col)`` in pixels.
    q_pixel : float or tuple of float
        Reciprocal sampling in 1/Angstrom per pixel, one value or
        ``(row, col)``.
    q_shells : torch.Tensor
        Shell radii in 1/Angstrom, shape ``(S,)`` -- the plan's.
    n_gamma : int
        Azimuthal samples per ring; ``K = n_gamma // 2 + 1``.
    delta : float
        Radial Gaussian width in 1/Angstrom -- the plan's.
    omega : float
        Intensity power law applied before sampling.
    n_radial : int, optional
        Radii per shell across ``+-2 delta``; 9 keeps the spacing (delta/2)
        below the sqrt kernel's width (delta/sqrt 2). Default 9.

    Returns
    -------
    torch.Tensor
        Coefficients of shape ``(B, S, K)``, complex64, on the patterns'
        device.
    """
    b, h, w = patterns.shape
    dev = patterns.device
    dqy, dqx = (q_pixel, q_pixel) if isinstance(q_pixel, int | float) else q_pixel
    phi = torch.arange(n_gamma, dtype=torch.float32, device=dev) * (
        2.0 * torch.pi / n_gamma
    )
    u = torch.linspace(-2.0, 2.0, n_radial, dtype=torch.float32, device=dev)
    wr = torch.exp(-u.square())  # (R,) sqrt-kernel radial weights (var delta^2/2)
    r = q_shells.to(dev).float()[:, None] + delta * u[None, :]  # (S,R) radii, 1/A
    # radii inside half the innermost shell would sample the direct beam
    wr = wr[None, :] * (r >= 0.5 * float(q_shells.min())).float()  # (S,R)
    py = center[0] + r[:, :, None] * torch.sin(phi)[None, None, :] / dqy  # (S,R,G)
    px = center[1] + r[:, :, None] * torch.cos(phi)[None, None, :] / dqx
    # grid_sample wants normalised (x, y) in [-1, 1] with align_corners=True
    grid = torch.stack([2.0 * px / (w - 1) - 1.0, 2.0 * py / (h - 1) - 1.0], dim=-1)
    grid = grid.reshape(1, -1, n_gamma, 2).expand(b, -1, -1, -1)
    img = patterns.clamp_min(0.0).pow(omega).to(torch.float32)[:, None]  # (B,1,H,W)
    samp = torch.nn.functional.grid_sample(
        img, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )  # (B,1,S*R,G)
    samp = samp.reshape(b, len(q_shells), n_radial, n_gamma)
    ring = (samp * wr[None, :, :, None]).sum(dim=2)  # (B,S,G)
    env = harmonic_envelope(q_shells.to(dev), n_gamma // 2 + 1, delta)
    return torch.fft.rfft(ring, dim=-1).to(torch.complex64) * env[None].to(
        torch.complex64
    )

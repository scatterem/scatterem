"""Bragg disk detection: FFT cross-correlation + NMS + subpixel refinement.

Patterns are assumed CENTERED (q = 0 at (H//2, W//2)); q = (pixel - centre)*dk.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from scatterem.physics.masks import circle

__all__ = [
    "detect_peaks_batch",
    "disk_template",
    "fit_pattern_center",
]


def disk_template(
    radius_px: float, size: int | None = None, edge_px: float = 0.5
) -> Tensor:
    """Soft-edged disk, unit sum, centred at (size//2, size//2).

    Parameters
    ----------
    radius_px : float
        Disk radius in pixels.
    size : int, optional
        Side length of the (square) output template; defaults to
        ``2 * ceil(radius_px) + 5``.
    edge_px : float, optional
        Width of the sigmoid soft edge, in pixels, by default 0.5.

    Returns
    -------
    torch.Tensor
        ``(size, size)`` float32 template, normalized to unit sum.
    """
    size = size or int(2 * math.ceil(radius_px) + 5)
    t = circle(
        (size, size), radius_px, edge="logistic", width=edge_px, dtype=torch.float32
    )
    return t / t.sum().clamp_min(1e-12)


def _correlate(patterns: Tensor, template: Tensor) -> tuple[Tensor, Tensor]:
    """Circular cross-correlation of ``(B, H, W)`` patterns with a template.

    ``template`` is ``(h, w)`` or ``(B, h, w)``, centred at ``(h // 2, w // 2)``.
    Returns the ``(B, H, W)`` correlation and the template zero-padded to
    ``(..., H, W)`` and rolled to the origin, on the patterns' device.
    """
    B, H, W = patterns.shape
    if template.dim() == 3 and template.shape[0] != B:
        raise ValueError(f"need one template per pattern: {template.shape[0]} != {B}")
    th, tw = template.shape[-2:]
    tp = torch.zeros(
        *template.shape[:-2], H, W, dtype=patterns.dtype, device=patterns.device
    )
    tp[..., :th, :tw] = template
    tp = torch.roll(tp, (-(th // 2), -(tw // 2)), dims=(-2, -1))
    corr = torch.fft.ifft2(torch.fft.fft2(patterns) * torch.fft.fft2(tp).conj()).real
    return corr, tp


def detect_peaks_batch(
    patterns: Tensor,
    template: Tensor,
    *,
    threshold_rel: float = 0.1,
    exclude_center_px: float | None = None,
    max_peaks: int = 512,
    threshold_sigma: float | None = None,
) -> tuple:
    """Detect disks in (B, H, W) patterns.

    Cross-correlates every pattern with ``template`` in Fourier space, finds
    local maxima above a relative threshold, and refines each peak to
    sub-pixel precision with a parabolic fit.

    Parameters
    ----------
    patterns : torch.Tensor
        Diffraction patterns, shape ``(B, H, W)``.
    template : torch.Tensor
        Disk template to correlate against (see :func:`disk_template`),
        ``(h, w)``, or one template per pattern, ``(B, h, w)`` -- e.g. the
        descan-blurred disks of a precession scan.
        Templates are centred at ``(h // 2, w // 2)``.
    threshold_rel : float, optional
        Peak threshold, relative to each pattern's maximum correlation, by
        default 0.1.
    exclude_center_px : float, optional
        Radius (in pixels) around the pattern centre to exclude from
        detection (e.g. to skip the direct beam), by default None.
    max_peaks : int, optional
        Safety valve: at most ``max_peaks * B`` peaks are kept overall
        (highest correlation first), by default 512.
    threshold_sigma : float, optional
        Noise-adaptive threshold. When given it replaces ``threshold_rel``: a
        maximum counts when its correlation exceeds the map's median by
        ``threshold_sigma`` robust standard deviations (1.4826 times the
        median absolute deviation, which a sparse set of disks does not
        inflate). Unlike a threshold relative to the strongest response it
        does not depend on the brightest feature, so the direct beam can stay
        in the pattern without hiding weak disks, and a faint disk is judged
        against the noise of its own pattern. Typical values are 4 to 6.
        By default None (use ``threshold_rel``).

    Returns
    -------
    tuple of torch.Tensor
        ``(pattern_idx, pos_px, intensity)``: pattern index of each peak
        ``(P,)``, sub-pixel ``(py, px)`` position ``(P, 2)``, and matched-
        filter intensity estimate ``corr / sum(template**2)`` ``(P,)`` --
        exact for disks rendered with the same template shape.
    """
    B, H, W = patterns.shape
    per_pattern = template.dim() == 3
    corr, tp = _correlate(patterns, template)
    mx = F.max_pool2d(corr[:, None], 3, stride=1, padding=1)[:, 0]
    if threshold_sigma is None:
        thr = threshold_rel * corr.amax(dim=(-2, -1), keepdim=True)
    else:
        flat = corr.reshape(B, -1)
        med = flat.median(dim=1).values[:, None]
        mad = (flat - med).abs().median(dim=1).values[:, None]
        thr = (med + threshold_sigma * 1.4826 * mad).reshape(B, 1, 1)
    peak = (corr == mx) & (corr > thr)
    peak[:, 0, :] = peak[:, -1, :] = False
    peak[:, :, 0] = peak[:, :, -1] = False
    if exclude_center_px is not None:
        Y, X = torch.meshgrid(
            torch.arange(H, device=patterns.device),
            torch.arange(W, device=patterns.device),
            indexing="ij",
        )
        center = ((Y - H // 2) ** 2 + (X - W // 2) ** 2) <= exclude_center_px**2
        peak &= ~center[None]
    b, py, px = peak.nonzero(as_tuple=True)
    if b.numel() > max_peaks * B:  # safety valve on pathological inputs
        vals = corr[b, py, px]
        top = vals.argsort(descending=True)[: max_peaks * B]
        b, py, px = b[top], py[top], px[top]
    c0 = corr[b, py, px]
    den_y = (2 * c0 - corr[b, py + 1, px] - corr[b, py - 1, px]).clamp_min(1e-12)
    den_x = (2 * c0 - corr[b, py, px + 1] - corr[b, py, px - 1]).clamp_min(1e-12)
    dy = (0.5 * (corr[b, py + 1, px] - corr[b, py - 1, px]) / den_y).clamp(-0.5, 0.5)
    dx = (0.5 * (corr[b, py, px + 1] - corr[b, py, px - 1]) / den_x).clamp(-0.5, 0.5)
    pos = torch.stack([py.to(corr.dtype) + dy, px.to(corr.dtype) + dx], dim=-1)
    # tp lives on the patterns' device and has the template's sum of squares
    energy = tp.square().sum(dim=(-2, -1)).clamp_min(1e-12)
    intensity = c0 / (energy[b] if per_pattern else energy)
    return b, pos, intensity




def fit_pattern_center(pattern: Tensor, template: Tensor) -> Tensor:
    """Subpixel centre (py, px) of the direct-beam disk in a vacuum pattern.

    Cross-correlates with the probe template and returns the detection
    nearest the geometric centre. Use on a vacuum (or averaged) pattern to
    calibrate the detector centre before ``detect_to_dataset``.

    Parameters
    ----------
    pattern : torch.Tensor
        Vacuum (or averaged) diffraction pattern, shape ``(H, W)``.
    template : torch.Tensor
        Disk template to correlate against (see :func:`disk_template`).

    Returns
    -------
    torch.Tensor
        Sub-pixel ``(py, px)`` position of the direct-beam disk.

    Raises
    ------
    ValueError
        If no disk is detected in ``pattern``.
    """
    H, W = pattern.shape
    _, pos, _ = detect_peaks_batch(pattern[None], template, threshold_rel=0.5)
    if pos.shape[0] == 0:
        raise ValueError("no disk found in the calibration pattern")
    center = torch.tensor([H // 2, W // 2], dtype=pos.dtype, device=pos.device)
    return pos[(pos - center).norm(dim=1).argmin()]

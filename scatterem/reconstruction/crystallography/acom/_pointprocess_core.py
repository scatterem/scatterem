"""Core of the point-process orientation refiner.

This module holds the forward model: the beam-frame reflections of one or
several orientation components per pixel, and their kinematic intensities
with a free excitation width. It also holds the marked point-process
log-likelihood of a measured peak list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from scatterem.rotation import quaternion

from ._tdist import t_logpdf, t_sf
from .template import TemplateModel

__all__ = [
    "DetectionModel",
    "KinematicIntensity",
    "Padded",
    "beam_frames",
    "loglik",
    "pad_table",
]

_FLOOR = 1e-12


def beam_frames(
    q_seed: Tensor, w: Tensor, model: TemplateModel
) -> tuple[Tensor, Tensor]:
    """Beam-frame reflections of ``exp([w]_x) R_seed`` for each component.

    Parameters
    ----------
    q_seed : torch.Tensor
        Seed quaternions, ``(B, K, 4)``.
    w : torch.Tensor
        Rotation vectors in radians, ``(B, K, 3)``. The rotation acts in the
        lab frame, on the left of the seed.
    model : TemplateModel
        Template model that gives the reflections.

    Returns
    -------
    g_beam : torch.Tensor
        Reflections in the beam frame, ``(B, K, M, 3)``. Differentiable in
        ``w``.
    p : torch.Tensor
        Detector positions ``(qy, qx)`` in 1/Angstrom, ``(B, K, M, 2)``.
    """
    b, k = w.shape[:2]
    composed = quaternion.multiply(
        quaternion.from_rotation_vector(w.reshape(b * k, 3)), q_seed.reshape(b * k, 4)
    )
    g_beam = model.beam_frame(quaternion.to_matrix(composed)).reshape(b, k, -1, 3)
    p = torch.stack([g_beam[..., 1], g_beam[..., 0]], dim=-1)
    return g_beam, p


class IntensityModel(Protocol):
    """Callable ``(g_beam, log_sigma, w) -> log intensity`` of the reflections."""

    def __call__(self, g_beam: Tensor, log_sigma: Tensor, w: Tensor) -> Tensor: ...


class KinematicIntensity:
    """Kinematic reflection intensity ``|U_g|^2 * env`` with a free width.

    ``env`` is the mean over the precession quadrature (one axial beam
    without precession) of ``exp(-s^2 / 2 sigma^2)``. The code computes it as
    a log-mean-exp, so it stays finite and differentiable where single terms
    underflow.

    Parameters
    ----------
    model : TemplateModel
        Template model that gives ``|U_g|^2``, the wavelength and the
        quadrature. Its own ``sigma_s`` is not used.
    """

    def __init__(self, model: TemplateModel) -> None:
        self.model = model

    def __call__(self, g_beam: Tensor, log_sigma: Tensor, w: Tensor) -> Tensor:
        """Intensities ``J`` of shape ``(B, K, M)``.

        Parameters
        ----------
        g_beam : torch.Tensor
            Reflections in the beam frame, ``(B, K, M, 3)``.
        log_sigma : torch.Tensor
            Logarithm of the excitation width in 1/Angstrom, ``(B, K)``.
        w : torch.Tensor
            Rotation vectors, ``(B, K, 3)``. The kinematic model ignores
            them.
        """
        s2 = self.model._s(g_beam).square()  # (B, K, M) or (D, B, K, M)
        inv = 0.5 * torch.exp(-2.0 * log_sigma)[..., None]
        if self.model.beam_dirs is None:
            log_env = -s2 * inv
        else:
            # (B, K, D, M): the (D, M) block of each component is contiguous,
            # so the backward sums it into d/d(log_sigma) in the same order
            # whatever B is. In (D, B, K, M) it coalesced to one run only for
            # B = K = 1, and chunked refinement moved by a few ulps. With more
            # than one torch thread, B = K = 1 and D * M > 32768, torch still
            # splits that one-output sum across threads.
            s2 = s2.movedim(0, -2).contiguous()
            log_env = torch.logsumexp(-s2 * inv[..., None], dim=-2)
            log_env = log_env - math.log(s2.shape[-2])
        return self.model._u2(g_beam) * torch.exp(log_env)


@dataclass(frozen=True)
class DetectionModel:
    """Detection threshold and intensity noise of the peak finder.

    Parameters
    ----------
    log_thr : float
        Logarithm of the detection threshold intensity.
    sigma_i : float
        Scale of the log-intensity noise.
    nu : float
        Degrees of freedom of the Student-t noise: ``4.0`` or ``math.inf``.
    sigma_s : float, optional
        Excitation width of the scan in 1/Angstrom, as
        :func:`fit_detection_model` fits it. The refiner centres the width
        range of each component on it. ``None`` means not fitted; the
        refiner then falls back to ``plan.sigma_s``.
    """

    log_thr: float | Tensor
    sigma_i: float | Tensor
    nu: float = 4.0
    sigma_s: float | None = None


@dataclass(frozen=True)
class Padded:
    """Dense peak lists.

    Parameters
    ----------
    qdet : torch.Tensor
        Peak positions ``(qy, qx)``, ``(B, P, 2)``.
    log_y : torch.Tensor
        Log intensities, ``(B, P)``. Zero where ``valid`` is false.
    valid : torch.Tensor
        Bool mask, ``(B, P)``, of peaks the likelihood scores.
    """

    qdet: Tensor
    log_y: Tensor
    valid: Tensor


def pad_table(table, model: TemplateModel) -> Padded:
    """Pad a peak table. Padding, ``y <= 0`` and the direct beam are invalid.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peaks.
    model : TemplateModel
        Template model that locates the direct beam.
    """
    qdet, y, valid = table.to_padded()
    valid = valid & (y > 0) & model.scored_peaks(qdet)
    log_y = torch.where(valid, torch.log(y.clamp_min(_FLOOR)), torch.zeros_like(y))
    return Padded(qdet, log_y, valid)


def loglik(
    w: Tensor,
    log_a: Tensor,
    log_sigma: Tensor,
    log_b: Tensor,
    q_seed: Tensor,
    padded: Padded,
    model: TemplateModel,
    intensity: IntensityModel,
    detection: DetectionModel,
    sigma_q: float,
    area: float,
) -> tuple[Tensor, Tensor]:
    """Marked point-process log-likelihood of each peak list.

    Each predicted reflection ``(k, g)`` is detected with probability ``d``.
    A measured peak is either a detected reflection, with a normal position
    error and a Student-t log-intensity error, or a background peak. The
    code subtracts the expected number of detections and background peaks.

    Parameters
    ----------
    w : torch.Tensor
        Rotation vectors, ``(B, K, 3)``.
    log_a : torch.Tensor
        Log intensity scale per component, ``(B, K)``.
    log_sigma : torch.Tensor
        Log excitation width per component, ``(B, K)``.
    log_b : torch.Tensor
        Log background density per pattern, ``(B,)``.
    q_seed : torch.Tensor
        Seed quaternions, ``(B, K, 4)``.
    padded : Padded
        Measured peaks.
    model : TemplateModel
        Template model.
    intensity : IntensityModel
        Intensity model, called as ``intensity(g_beam, log_sigma, w)``.
    detection : DetectionModel
        Detection threshold and noise.
    sigma_q : float
        Position error in 1/Angstrom.
    area : float
        Detector area times log-intensity range. ``exp(log_b) * area`` is the
        expected number of background peaks.

    Returns
    -------
    ll : torch.Tensor
        Log-likelihood, ``(B,)``.
    r : torch.Tensor
        Responsibility of each component for each peak, ``(B, P, K)``. It is
        zero on invalid peaks and carries no gradient.
    """
    g_beam, p = beam_frames(q_seed, w, model)
    j = intensity(g_beam, log_sigma, w)
    log_i = torch.log((torch.exp(log_a)[..., None] * j).clamp_min(_FLOOR))
    det = t_sf((detection.log_thr - log_i) / detection.sigma_i, detection.nu)
    det = det.clamp_min(_FLOOR)
    b, k, m = log_i.shape

    # The only large tensor is (B, P, K, M), in float32.
    p32, li32 = p.float(), log_i.float()
    diff = padded.qdet.float()[:, :, None, None, :] - p32[:, None]
    log_pos = -diff.square().sum(-1) / (2.0 * sigma_q**2)
    log_pos = log_pos - math.log(2.0 * math.pi * sigma_q**2)
    z = (padded.log_y.float()[:, :, None, None] - li32[:, None]) / detection.sigma_i
    sigma_i = detection.sigma_i
    log_sigma_i = (
        torch.log(sigma_i) if isinstance(sigma_i, Tensor) else math.log(sigma_i)
    )
    log_int = t_logpdf(z, detection.nu) - log_sigma_i
    terms = torch.log(det).float()[:, None] + log_pos + log_int
    terms = terms.reshape(b, -1, k * m)
    bg = log_b.float()[:, None, None].expand(b, terms.shape[1], 1)
    terms = torch.cat([terms, bg], dim=-1)
    lse = torch.logsumexp(terms, dim=-1)

    score = torch.where(padded.valid, lse, torch.zeros_like(lse)).sum(-1)
    ll = score - det.sum((1, 2)) - torch.exp(log_b) * area

    with torch.no_grad():
        post = torch.exp(terms.detach() - lse.detach()[..., None])[..., :-1]
        r = post.reshape(b, -1, k, m).sum(-1) * padded.valid[..., None]
    return ll, r

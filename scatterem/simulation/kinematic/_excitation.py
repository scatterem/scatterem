"""Excitation windows of :func:`~scatterem.simulation.kinematic.kinematics.kinematic_peaks`.

The relrod gate (hard or sigmoid cutoff in excitation error) and the
thickness-independent Gaussian ``"sigma"`` window, split out of
``kinematics.py`` for the module-size gate.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__: list[str] = []


def _check_excitation(excitation_model: str, sigma_s: float | None) -> None:
    if excitation_model not in ("relrod", "sigma"):
        raise ValueError(f"unknown excitation_model {excitation_model!r}")
    if excitation_model == "sigma" and not (sigma_s and sigma_s > 0):
        raise ValueError("excitation_model='sigma' requires a positive sigma_s")


def _sigma_intensity(s, t, w2, U2, sig: float, n_sigma: float):
    """Thickness-independent Gaussian excitation window (the ACOM bank's model):
    ``w^2 (|U|^2)^omega t^2 exp(-s^2 / 2 sigma^2)``, truncated at ``n_sigma sigma``.
    """
    profile = torch.exp(-(s**2) / (2.0 * sig * sig))
    gate = (s.abs() <= n_sigma * sig).to(t.dtype)
    return (w2 * U2[None, :] * t**2 * profile * gate).mean(dim=0)


def _relrod_gate(
    s: Tensor,
    g_lab: Tensor,
    t: Tensor,
    semiconvergence_angle: float,
    s_cutoff_scale: float,
    soft: bool,
    soft_tau_scale: float,
) -> Tensor:
    """Relrod gate ``(B, S, M)`` of ``kinematic_peaks``: hard or sigmoid cutoff at
    ``|s| <= s_cutoff_scale / t + semiconvergence_angle * |g_perp|``.
    """
    dtype = t.dtype
    if semiconvergence_angle == 0.0:
        # g_perp enters ONLY as ``semiconvergence_angle * g_perp``, so at the default semiconvergence_angle
        # == 0 that term is exactly zero and the (S, M) norm below is dead work.  It
        # is not cheap dead work: ``einsum`` hands back g_lab as a permuted view with
        # strides (3M, 1, M), so reducing over its last axis is an unvectorised
        # stride-M gather -- 159 ms per call at S=7325, M=180 on an RTX A6000 host,
        # against 0.7 ms for the same numbers off the contiguous (S, M) planes, and
        # 75 % of the whole CPU forward.  Leaving s_max as (S, 1) is bit-identical:
        # both consumers below broadcast it against (B, S, M), and x + 0.0 * g_perp
        # == x for finite g_perp.
        s_max = s_cutoff_scale / t
    else:
        g_perp = g_lab[..., :2].norm(dim=-1)  # (S, M)
        s_max = s_cutoff_scale / t + semiconvergence_angle * g_perp
    if soft:
        gate = torch.sigmoid((s_max - s.abs()) / (soft_tau_scale * s_max))
    else:
        gate = (s.abs() <= s_max).to(dtype)
    return gate

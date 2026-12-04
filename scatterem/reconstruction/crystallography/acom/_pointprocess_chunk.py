"""One block of patterns of the point-process refiner: model setup and Adam.

:func:`~.pointprocess_refine.refine_orientations_pointprocess` cuts the scan
into blocks of patterns; this module holds what runs on one block: the width
range of the kinematic model, the intensity factory of each block, and the
Adam loop with its warm-up and annealing schedule.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import Tensor


from ._pointprocess_core import (
    DetectionModel,
    IntensityModel,
    KinematicIntensity,
    Padded,
    loglik,
)
from .pointprocess import _WIDTH_FLOOR

_LOG_SIGMA_RANGE = math.log(3.0)
_NOISE_ANNEAL = 0.5


def _log_sigma(u: Tensor, centre: float, half_range: float) -> Tensor:
    """Log width ``centre`` plus ``half_range * tanh(u)``: always in range."""
    return centre + half_range * torch.tanh(u)


def _width_range(width: float) -> tuple[float, float]:
    """``(centre, half_range)`` of the log width about the scan width.

    The range is ``[width / 3, 3 width]``, with the floor ``_WIDTH_FLOOR``
    on the lower end. When the floor clamps (``width < 3 _WIDTH_FLOOR``) the
    centre moves up: each grain then starts at ``sqrt(3 _WIDTH_FLOOR width)``
    instead of ``width`` (0.0017 for 0.001). No benchmark case reached it
    (smallest fitted width 0.0037).
    """
    if not math.isfinite(width) or width < _WIDTH_FLOOR:
        raise ValueError(
            f"width must be at least {_WIDTH_FLOOR:g} 1/Angstrom, got {width!r}"
        )
    lo = max(math.log(width) - _LOG_SIGMA_RANGE, math.log(_WIDTH_FLOOR))
    hi = math.log(width) + _LOG_SIGMA_RANGE
    return 0.5 * (lo + hi), 0.5 * (hi - lo)




def _intensity_setup(intensity_model, q_seed: Tensor, model, width: float):
    """Intensity factory per block, width range and start width of a model.

    The width range is ``(centre, half_range)`` of the log width. The
    kinematic model centres it on the scan width ``width``. The start width
    is the centre.
    """
    kinematic = KinematicIntensity(model)
    centre, half = _width_range(width)
    return lambda _block: kinematic, (centre, half), centre


def _make_optimizer(
    w: Tensor, log_a: Tensor, u: Tensor, log_b: Tensor, lr: float, lr_scalars: float
) -> torch.optim.Adam:
    """Adam with one learning rate for the rotations and one for the scalars."""
    return torch.optim.Adam(
        [
            {"params": [w], "lr": lr},
            {"params": [log_a, u, log_b], "lr": lr_scalars},
        ]
    )


def _warm_up_scalars(evaluate, keep_best, log_a, log_b, active, lr, steps) -> None:
    """Fit the scales and the background at the seed before the joint steps.

    Warm-up: fit the intensity scales and the background at the seed
    orientation on the cold likelihood before the rotation moves. The start
    values are rough (a median residual and a far-peak count). The width
    stays out of the warm-up: fitted at a seed 1 deg off, it shrinks onto
    the few matching peaks and the rotation then drifts (noisy relrod
    plant: median drift 0.37 -> 0.63 deg with the width in the warm-up,
    0.35 without). Measured gain on the layered benchmark: kinematic
    L2 s0 0.782 -> 0.787, L4 s0 0.515 -> 0.522 on 4096 patterns; L1, L5
    unchanged; about 25 % more refine time at 200 steps (about 12 % at
    the 400-step default).
    """
    warm = torch.optim.Adam([log_a, log_b], lr=lr)
    for _ in range(steps):
        warm.zero_grad()
        ll, _ = evaluate()
        (-(ll * active).sum()).backward()
        warm.step()
    with torch.no_grad():
        keep_best(evaluate()[0])


def _annealed(
    step: int, n_anneal: int, sigma_q: float, hi: float, sigma_i: float, hi_i: float
) -> tuple[float, float]:
    """Position error and noise scale of ``step`` on the geometric schedule."""
    if step >= n_anneal:
        return sigma_q, sigma_i
    frac = 1.0 - step / n_anneal
    return sigma_q * (hi / sigma_q) ** frac, sigma_i * (hi_i / sigma_i) ** frac


def _refine_pp_chunk(
    q_seed: Tensor,
    padded: Padded,
    active: Tensor,
    log_a0: Tensor,
    log_b0: Tensor,
    plan,
    intensity: IntensityModel,
    detection: DetectionModel,
    sigma_q: float,
    area: float,
    sigma_range: tuple[float, float],
    *,
    steps: int,
    lr: float,
    lr_scalars: float,
    anneal: bool,
    warmup_steps: int,
) -> tuple[Tensor, ...]:
    """Adam refinement of one block of independent patterns.

    Returns the best state per pattern: ``w``, ``log_a``, ``u``, ``log_b``,
    the log-likelihood there and at the seeds, and the responsibilities.
    """
    b, k = q_seed.shape[:2]
    dtype, dev = q_seed.dtype, q_seed.device
    w = torch.zeros(b, k, 3, dtype=dtype, device=dev, requires_grad=True)
    log_a = log_a0.to(dtype).clone().requires_grad_(True)
    u = torch.zeros(b, k, dtype=dtype, device=dev, requires_grad=True)
    log_b = log_b0.to(dtype).clone().requires_grad_(True)
    opt = _make_optimizer(w, log_a, u, log_b, lr, lr_scalars)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))

    def evaluate(sigma: float = sigma_q, noise: float | None = None):
        det = detection if noise is None else replace(detection, sigma_i=noise)
        return loglik(
            w, log_a, _log_sigma(u, *sigma_range), log_b, q_seed, padded, plan.model,
            intensity, det, sigma, area,
        )  # fmt: skip

    with torch.no_grad():
        ll_seed, _ = evaluate()
    best = [t.detach().clone() for t in (w, log_a, u, log_b)]
    best_ll = ll_seed.clone()

    def keep_best(ll: Tensor) -> None:
        nonlocal best_ll
        better = active & (ll.detach() > best_ll)
        best_ll = torch.where(better, ll.detach(), best_ll)
        for old, new in zip(best, (w, log_a, u, log_b), strict=True):
            shape = (-1,) + (1,) * (old.ndim - 1)
            old.copy_(torch.where(better.reshape(shape), new.detach(), old))

    if warmup_steps > 0 and steps > 0:
        _warm_up_scalars(
            evaluate, keep_best, log_a, log_b, active, lr_scalars, warmup_steps
        )

    # Anneal the position error from ``hi`` to ``sigma_q`` and the intensity
    # noise from ``hi_i`` to its value over the first half of the steps, so
    # that peaks far from a seed still pull on it. Only iterates on the final
    # objective compete for the best, and ``ll_seed``, ``ll_best`` use it.
    hi = max(plan.delta, sigma_q)
    sigma_i = float(detection.sigma_i)
    hi_i = max(_NOISE_ANNEAL, sigma_i)
    n_anneal = steps // 2 if anneal and steps >= 2 else 0
    for step in range(steps):
        sigma, noise = _annealed(step, n_anneal, sigma_q, hi, sigma_i, hi_i)
        opt.zero_grad()
        ll, _ = evaluate(sigma, noise)
        if step >= n_anneal:
            keep_best(ll)
        (-(ll * active).sum()).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        keep_best(evaluate()[0])
        for var, val in zip((w, log_a, u, log_b), best, strict=True):
            var.copy_(val)
        ll_best, r = evaluate()
    return (*best, ll_best, ll_seed, r.sum(1))

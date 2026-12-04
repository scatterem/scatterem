"""Point-process orientation refiner: Adam on the marked log-likelihood."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.rotation import quaternion

from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    validate_chunk_size,
    validate_working_bytes,
)
from ._pointprocess_chunk import (
    _intensity_setup,
    _log_sigma,
    _refine_pp_chunk,
)
from ._pointprocess_core import (
    DetectionModel,
    KinematicIntensity,
    Padded,
    loglik,
    pad_table,
)
from .match import OrientationResult
from .pointprocess import (
    _detector_area,
    _initial_state,
    _pattern_blocks,
    _resolve_sigma_q,
    fit_detection_model,
)

__all__ = ["PointProcessResult", "refine_orientations_pointprocess"]


@dataclass(frozen=True)
class PointProcessResult:
    """Result of :func:`refine_orientations_pointprocess`.

    Parameters
    ----------
    quats : torch.Tensor
        Refined orientations ``(w, x, y, z)``, ``(N, K, 4)``.
    log_scale : torch.Tensor
        Logarithm of the intensity scale of each component, ``(N, K)``.
    sigma_s : torch.Tensor
        Fitted excitation width of each component in 1/Angstrom, ``(N, K)``.
    background : torch.Tensor
        Fitted background density of each pattern, ``(N,)``, in peaks per
        unit of detector area times log intensity.
    loglik : torch.Tensor
        Log-likelihood of each pattern at the returned state, ``(N,)``.
    loglik_gain : torch.Tensor
        Log-likelihood minus its value at the seeds, ``(N,)``. It is never
        negative, and zero for skipped patterns.
    explained : torch.Tensor
        Sum over the measured peaks of the responsibility of each component,
        ``(N, K)``. It is zero for skipped patterns.
    detections : tuple of DetectionModel
        Detection model of each round, in order. With ``rounds = 1`` it holds
        the given model only. ``loglik`` and ``loglik_gain`` use the last one.
    """

    quats: Tensor
    log_scale: Tensor
    sigma_s: Tensor
    background: Tensor
    loglik: Tensor
    loglik_gain: Tensor
    explained: Tensor
    detections: tuple[DetectionModel, ...] = ()


def _run_round(
    q_seed: Tensor,
    padded: Padded,
    active: Tensor,
    plan,
    intensity_model,
    detection: DetectionModel,
    sigma_q: float,
    area: float,
    width: float,
    blocks: list[slice],
    **kw,
) -> tuple[Tensor, ...]:
    """One refinement pass from ``q_seed``.

    Returns the refined quaternions, ``log_a``, the log width, ``log_b``,
    the log-likelihood at the result and at the seeds, the responsibilities,
    and the start scalars ``log_a0``, ``log_b0`` and the start log width.
    """
    n, k = q_seed.shape[:2]
    model = plan.model
    make_intensity, sigma_range, log_sigma0 = _intensity_setup(
        intensity_model, q_seed, model, width
    )
    outs, starts = [], []
    for block in blocks:
        intensity = make_intensity(block)
        sub = Padded(padded.qdet[block], padded.log_y[block], padded.valid[block])
        with torch.no_grad():
            log_a0, log_b0 = _initial_state(
                sub, q_seed[block], plan, intensity, sigma_q, area, log_sigma0
            )
        starts.append((log_a0, log_b0))
        outs.append(
            _refine_pp_chunk(
                q_seed[block], sub, active[block], log_a0, log_b0, plan, intensity,
                detection, sigma_q, area, sigma_range, **kw,
            )
        )  # fmt: skip
    w, log_a, u, log_b, ll, ll_seed, explained = (
        torch.cat([o[i] for o in outs]) for i in range(7)
    )
    refined = quaternion.multiply(
        quaternion.from_rotation_vector(w.reshape(-1, 3)), q_seed.reshape(-1, 4)
    ).reshape(n, k, 4)
    log_a0 = torch.cat([st[0] for st in starts]).to(log_a)
    log_b0 = torch.cat([st[1] for st in starts]).to(log_b)
    log_sigma = _log_sigma(u, *sigma_range)
    start_log_sigma = torch.full_like(log_sigma, log_sigma0)
    return (
        refined,
        log_a,
        log_sigma,
        log_b,
        ll,
        ll_seed,
        explained,
        log_a0,
        log_b0,
        start_log_sigma,
    )


def _score_state(
    quats: Tensor,
    log_a: Tensor,
    log_sigma: Tensor,
    log_b: Tensor,
    padded: Padded,
    plan,
    detection: DetectionModel,
    sigma_q: float,
    area: float,
    blocks: list[slice],
) -> tuple[Tensor, Tensor]:
    """Log-likelihood ``(N,)`` and responsibility sums ``(N, K)`` of a state.

    The state is evaluated at its own orientations (``w = 0``) with the
    kinematic intensity under ``detection``.
    """
    intensity = KinematicIntensity(plan.model)
    lls, rs = [], []
    for block in blocks:
        sub = Padded(padded.qdet[block], padded.log_y[block], padded.valid[block])
        q = quats[block]
        w = torch.zeros(q.shape[0], q.shape[1], 3, dtype=q.dtype, device=q.device)
        with torch.no_grad():
            ll, r = loglik(
                w, log_a[block], log_sigma[block], log_b[block], q, sub, plan.model,
                intensity, detection, sigma_q, area,
            )  # fmt: skip
        lls.append(ll)
        rs.append(r.sum(1))
    return torch.cat(lls), torch.cat(rs)


def _pick_best(states: list[tuple[Tensor, ...]], scores: list[Tensor], active: Tensor):
    """Per pattern the state with the highest score; inactive keep the first."""
    stacked = torch.stack(scores)  # (S, N)
    best = stacked.argmax(0)
    best = torch.where(active, best, torch.zeros_like(best))
    out = []
    for i in range(len(states[0])):
        cands = torch.stack([st[i] for st in states])  # (S, N, ...)
        idx = best.reshape((-1,) + (1,) * (cands.ndim - 2)).expand_as(cands[0])[None]
        out.append(torch.gather(cands, 0, idx)[0])
    return out, torch.gather(stacked, 0, best[None])[0]


def _check_arguments(
    intensity_model,
    steps: int,
    warmup_steps: int,
    rounds: int,
    lr: float,
    lr_scalars: float,
) -> None:
    """Raise ``ValueError`` for an invalid model, step count, round count or rate."""
    if intensity_model != "kinematic":
        raise ValueError(f"intensity_model must be 'kinematic', got {intensity_model!r}")
    if steps < 0:
        raise ValueError(f"steps must not be negative, got {steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must not be negative, got {warmup_steps}")
    if rounds < 1:
        raise ValueError(f"rounds must be at least 1, got {rounds}")
    for name, value in (("lr", lr), ("lr_scalars", lr_scalars)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite, got {value!r}")


def _alternate_rounds(
    table: BraggPeakTable,
    plan,
    padded: Padded,
    active: Tensor,
    intensity_model,
    sigma_q: float,
    area: float,
    blocks: list[slice],
    round_width,
    kw: dict,
    rounds: int,
    fit_kwargs: Mapping[str, Any] | None,
    detections: list[DetectionModel],
    seed_state: tuple[Tensor, ...],
    first: tuple[Tensor, ...],
) -> PointProcessResult:
    """Rounds 2 and later of :func:`refine_orientations_pointprocess`.

    Alternation: refit the detection model at the refined orientations and
    refine again from the last result. The seed state and every round's
    result then compete per pattern under the final detection model.
    """
    states = [seed_state, first]
    refined = first[0]
    fit_kw = dict(fit_kwargs or {})
    if "sigma_q" in fit_kw:
        raise ValueError("fit_kwargs must not set sigma_q; the refiner passes its own")
    for _ in range(rounds - 1):
        det = fit_detection_model(table, refined, plan, sigma_q=sigma_q, **fit_kw)
        detections.append(det)
        out = _run_round(
            refined, padded, active, plan, intensity_model, det, sigma_q, area,
            round_width(det), blocks, **kw,
        )  # fmt: skip
        refined, log_a, log_sigma, log_b = out[:4]
        states.append((refined, log_a, log_sigma, log_b))
    final = detections[-1]
    scored = [
        _score_state(q, a, ls, lb, padded, plan, final, sigma_q, area, blocks)
        for q, a, ls, lb in states
    ]
    best, ll = _pick_best(states, [sc[0] for sc in scored], active)
    explained = _pick_best(
        [(sc[1],) for sc in scored], [sc[0] for sc in scored], active
    )[0][0]
    gain = torch.where(active, ll - scored[0][0], torch.zeros_like(ll))
    return PointProcessResult(
        quats=best[0],
        log_scale=best[1],
        sigma_s=torch.exp(best[2]),
        background=torch.exp(best[3]),
        loglik=ll,
        loglik_gain=gain,
        explained=explained * active[:, None],
        detections=tuple(detections),
    )


def refine_orientations_pointprocess(
    table: BraggPeakTable,
    seeds: Tensor | OrientationResult,
    plan,
    *,
    detection: DetectionModel,
    sigma_q: float | None = None,
    intensity_model: str = "kinematic",
    steps: int = 400,
    lr: float = 1e-3,
    lr_scalars: float = 5e-2,
    anneal: bool = True,
    warmup_steps: int = 50,
    width: float | None = None,
    rounds: int = 1,
    fit_kwargs: Mapping[str, Any] | None = None,
    pattern_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> PointProcessResult:
    """Refine the orientations of several components per pattern.

    The refiner maximises the marked point-process log-likelihood of each
    peak list (see :func:`fit_detection_model` for the detection model).
    Each pattern is an independent problem. The unknowns of each component
    are a rotation vector about its seed, a log intensity scale and an
    excitation width, and each pattern has one background density. Adam
    first fits the scalars at the seed orientation (``warmup_steps``), then
    runs on all unknowns with two learning rates and a cosine decay, and the
    best iterate of each pattern is kept. The excitation width of each component
    stays within a factor of 3 of the scan width (see ``width``), and above
    ``1e-3`` 1/Angstrom.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peaks of the scan, one list per pattern.
    seeds : torch.Tensor or OrientationResult
        Start orientations ``(w, x, y, z)``, ``(N, K, 4)``. An
        :class:`OrientationResult` gives its ``quats``, with
        ``K = seeds.quats.shape[1]``.
    plan : OrientationPlan
        Plan that gives the template model and ``delta``. Its ``sigma_s`` is
        the fallback scan width.
    detection : DetectionModel
        Threshold, noise and scan width of the peak finder, for example from
        :func:`fit_detection_model`.
    sigma_q : float, optional
        Position error in 1/Angstrom. ``None`` uses the radial scatter of
        the table, but not less than ``1e-3``. A value above half the
        smallest shell gap is clamped to 0.99 of the half gap, with a
        logged warning. This clamp applies after the ``1e-3`` floor, so
        a small gap gives a value below ``1e-3``.
    intensity_model : str, optional
        Intensity model. ``"kinematic"`` (model A, the kinematic intensity)
        is the only value. Default ``"kinematic"``.
    steps : int, optional
        Number of Adam steps. ``0`` returns the seeds. Default 400 (see
        ``lr``).
    lr : float, optional
        Initial learning rate of the rotation vectors, in radians. Default
        ``1e-3`` with 400 steps (before: ``5e-3`` with 200). With the larger
        rate, slots jump to other orientations in the annealed half of the
        run, and the result then depends on float rounding: one float32 ulp
        of the detection threshold moved 34.8 % of the simulated patterns by
        more than 0.5 deg; at the defaults 6.4 % (``5e-4`` with 200 steps:
        0 %, but a lower likelihood). Layered benchmark (L = 1 to 5, Bloch
        and kinematic, 3 fit seeds): recovered 63.4 -> 69.2 %, spurious
        36.6 -> 30.8 %, likelihood 33.8 -> 34.9 per pattern. In return, the
        median error on the grains that both settings recover rises from
        0.49 to 0.53 deg, and the refine time is about 1.8 times the old
        one. ``1e-3`` with 200 steps is as fast as before (ulp score 2 %)
        but reaches a lower likelihood (29.9).
    lr_scalars : float, optional
        Initial learning rate of the intensity scale, the excitation width
        and the background. Default ``5e-2``.
    anneal : bool, optional
        Soften the likelihood over the first ``steps // 2`` steps. The
        position error goes from ``max(plan.delta, sigma_q)`` to ``sigma_q``,
        and the intensity noise from ``max(0.5, sigma_i)`` to ``sigma_i``,
        both geometrically. The cold likelihood at the measured ``sigma_q``
        is needle-sharp, so a seed 1 degree off has almost no gradient. Only
        steps on the final likelihood compete for the best iterate. With
        ``anneal=False``, or with fewer than 2 steps, the run starts cold on
        the final likelihood. ``loglik`` and ``loglik_gain`` always use the
        final likelihood, the seeds included. Default ``True``.
    warmup_steps : int, optional
        Adam steps on the intensity scales and the background alone, at the
        seed orientation and on the final likelihood, before the joint
        steps. The start scalars are rough, and the annealed joint steps
        otherwise move the rotation while the scalars are still wrong. The
        width is not part of the warm-up (see the code note). ``0`` disables
        it; ``steps = 0`` skips it. Default 50. It adds about 12 % to the
        refine time.
    width : float, optional
        Scan width in 1/Angstrom that centres the width range of the
        kinematic model. ``None`` takes ``detection.sigma_s``, or
        ``plan.sigma_s`` when the detection model holds no width. The plan
        value is a template-matching parameter and can be 30 times the
        width of the data, so pass a fitted detection model or a width.
        With ``rounds > 1`` a given width holds in every round. Default
        ``None``.
    rounds : int, optional
        Number of alternations between the detection fit and the refiner.
        Round 1 refines from the seeds under ``detection``. Each later round
        refits the detection model with :func:`fit_detection_model` at the
        refined orientations of the round before, and refines again from
        that round's result. The scan-level width fitted at the seeds is
        biased upward by the seed error (seeds 1 to 2 deg off widen the
        excitation Gaussian to cover the misfit); the refit at the refined
        orientations removes most of that bias. At the end every pattern
        keeps the best of its seed state and its round results, scored
        under the detection model of the last round. Default 1.
    fit_kwargs : mapping, optional
        Keyword arguments of :func:`fit_detection_model` for the refits of
        rounds 2 and later, such as ``subsample``, ``seed`` or
        ``threshold``. ``sigma_q`` is the refiner's value; setting it here
        raises. The refits take ``pattern_chunk_size`` and
        ``max_working_bytes`` of the refiner unless set here. Default
        ``None``.
    pattern_chunk_size : int, optional
        Process at most this many patterns at a time. ``None`` derives the
        size from ``max_working_bytes``. On the CPU at one torch thread
        (tested), chunking does not change the result, bit for bit. With
        more threads a block of one pattern with one candidate can differ in
        the last bits: its detection sum (``K * M`` terms) and its width
        gradient (``D * M`` terms under precession) are one-output sums, and
        torch splits such a sum across threads above 32768 terms. Adam can
        carry such a difference into the result.
    max_working_bytes : int, optional
        Working-set budget of the dense stage in bytes. Default 2e9.

    Returns
    -------
    PointProcessResult
        Refined state of every pattern. A pattern with fewer valid peaks than
        components is skipped: it keeps its seeds, its ``loglik_gain`` and
        ``explained`` are zero, and its ``loglik`` is the value at the seeds.

    Raises
    ------
    ValueError
        If ``intensity_model`` is not ``"kinematic"``, ``steps`` or
        ``warmup_steps`` is negative, ``rounds`` is below 1,
        ``fit_kwargs`` sets ``sigma_q``,
        ``lr`` or ``lr_scalars`` is not positive, ``seeds`` does not have
        shape ``(N, K, 4)`` with ``N = len(table)``, the width is below
        ``1e-3`` 1/Angstrom, or a chunk argument is not a positive integer.
    """
    _check_arguments(intensity_model, steps, warmup_steps, rounds, lr, lr_scalars)
    chunk = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    max_working_bytes = validate_working_bytes(max_working_bytes)
    quats = seeds.quats if isinstance(seeds, OrientationResult) else seeds
    n = len(table)
    if quats.ndim != 3 or quats.shape[0] != n or quats.shape[-1] != 4:
        raise ValueError(f"seeds must have shape ({n}, K, 4), got {tuple(quats.shape)}")
    sigma_q = _resolve_sigma_q(table, plan, sigma_q)

    def round_width(det: DetectionModel) -> float:
        if width is not None:
            return width
        return plan.sigma_s if det.sigma_s is None else det.sigma_s

    padded = pad_table(table, plan.model)
    dev = padded.qdet.device
    model = plan.model.to(dev)
    q_seed = quats.to(dev).detach()
    q_seed = q_seed / q_seed.norm(dim=-1, keepdim=True)
    k = q_seed.shape[1]
    active = padded.valid.sum(-1) >= k
    area = _detector_area(padded) if bool(active.any()) else 1.0
    blocks = _pattern_blocks(padded, model, k, chunk, max_working_bytes)
    kw = {
        "steps": steps, "lr": lr, "lr_scalars": lr_scalars, "anneal": anneal,
        "warmup_steps": warmup_steps,
    }  # fmt: skip

    detections = [detection]
    out = _run_round(
        q_seed, padded, active, plan, intensity_model, detection, sigma_q, area,
        round_width(detection), blocks, **kw,
    )  # fmt: skip
    refined, log_a, log_sigma, log_b, ll, ll_seed, explained, log_a0, log_b0, ls0 = out
    if rounds == 1:
        gain = torch.where(active, ll - ll_seed, torch.zeros_like(ll))
        return PointProcessResult(
            quats=refined,
            log_scale=log_a,
            sigma_s=torch.exp(log_sigma),
            background=torch.exp(log_b),
            loglik=ll,
            loglik_gain=gain,
            explained=explained * active[:, None],
            detections=tuple(detections),
        )

    return _alternate_rounds(
        table, plan, padded, active, intensity_model, sigma_q, area, blocks,
        round_width, kw, rounds,
        {"pattern_chunk_size": chunk, "max_working_bytes": max_working_bytes,
         **(fit_kwargs or {})},
        detections,
        (q_seed, log_a0, ls0, log_b0), (refined, log_a, log_sigma, log_b),
    )  # fmt: skip

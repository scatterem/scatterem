"""Gradient-based sub-grid orientation refinement on sparse peak lists."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction._backends_acom import (
    ACOM_REFINE_CHAIN,
    ACOM_REFINE_COMPOSE,
    ACOM_REFINE_GRAPH,
    ACOM_REFINE_PEAK_SUM,
)
from scatterem.rotation import quaternion
from scatterem.utils.env import resolve_backend

from ._active import (
    _active_model,
    _active_reach,
    _direction_blocks,
    _unpermute,
    _validate_active_every,
)
from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    balanced_blocks,
    rows_for_budget,
    validate_chunk_size,
    validate_working_bytes,
)
from ._compose_warp import compose
from ._kernel_corr_warp import fused_numerator
from ._refine_budget import _refine_bytes_per_pattern, _takes_fused_route
from ._refine_graph import adam_cosine_eager, adam_cosine_graphed
from ._template_chain_warp import template_chain
from .plan import OrientationPlan
from .template import TemplateModel

_OBJECTIVES = ("gated", "kernel")


# Private alias kept for one release; the function moved to
# scatterem.rotation.quaternion.from_rotation_vector.
_rotvec_to_quaternion = quaternion.from_rotation_vector


def _compose(w: Tensor, q_seed: Tensor) -> Tensor:
    """``exp([w]_x) R_seed`` as ``(B, 3, 3)``, composed in quaternion space.

    A Hamilton product and :func:`quaternion.to_matrix` are elementwise, so
    the composed rotation does not pass through a float32 GEMM and is the
    same under every ``torch.set_float32_matmul_precision`` setting
    (``TemplateModel.beam_frame`` is elementwise for the same reason).
    CUDA float32 takes one Warp kernel each way (row ``acom_refine_compose``).
    """
    if resolve_backend(ACOM_REFINE_COMPOSE, None, w, q_seed) == "warp":
        return compose(w, q_seed)
    return quaternion.to_matrix(quaternion.multiply(_rotvec_to_quaternion(w), q_seed))


def _excitation_gate(gb: Tensor, model: TemplateModel, width: float) -> Tensor:
    """Smooth version of ``model.excited``, ``(B, M)`` in ``[0, 1]``.

    ``sigmoid((s_cut - |s|_min) / width)`` with ``|s|_min`` the smallest
    excitation error over the precession quadrature (the axial one without
    precession): the support the coarse match's templates and the measured
    peak list share, with a gradient.
    """
    s = model._s(gb).abs()
    s_min = s if model.beam_dirs is None else s.amin(dim=0)
    return torch.sigmoid((model.excitation_cutoff_q - s_min) / width)


def _kernel_correlation(
    r: Tensor,
    qdet: Tensor,
    w_m: Tensor,
    model: TemplateModel,
    *,
    delta: float,
    denom: Tensor | None = None,
    gate_width: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Normalized Gaussian kernel correlation and its denominator, each (B,).

    ``r`` are crystal-to-lab rotations ``(B, 3, 3)``. The template weights
    are ``model.weights``, the plan's own excitation envelope
    (precession-averaged for a precession plan), evaluated at ``r``. With
    ``gate_width`` they are multiplied by the smooth excitation gate
    :func:`_excitation_gate`. With ``denom`` given it replaces the
    orientation-dependent ``sqrt(sum_g w_g^2)`` (the ``"seed"`` normalizer).
    """
    if resolve_backend(ACOM_REFINE_CHAIN, None, r, model) == "warp":
        # one Warp kernel each way instead of ~50 elementwise torch kernels
        qt, w_g = template_chain(r, model, gate_width)
    else:
        # beam frame == lab frame here; template reflections in the lab:
        gb = model.beam_frame(r)  # (B,M,3)
        w_g = model.weights(gb)
        if gate_width is not None:
            w_g = w_g * _excitation_gate(gb, model, gate_width)
        qt = torch.stack([gb[..., 1], gb[..., 0]], dim=-1)  # (qy,qx)
    if resolve_backend(ACOM_REFINE_PEAK_SUM, None, qt, w_g, qdet, w_m) == "warp":
        # same sum, no (B,P,M) stage saved for the backward
        num = fused_numerator(qt, w_g, qdet, w_m, delta)
    else:
        d2 = (qdet[:, :, None, :] - qt[:, None, :, :]).square().sum(-1)  # (B,P,M)
        kern = torch.exp(-d2 / (2.0 * delta**2))
        num = (w_m[:, :, None] * w_g[:, None, :] * kern).sum(dim=(1, 2))
    if denom is None:
        denom = w_g.square().sum(dim=1).clamp_min(1e-12).sqrt()
    return num / denom, denom


def _refine_chunk(
    q_seed: Tensor,
    qdet: Tensor,
    w_m: Tensor,
    model: TemplateModel,
    *,
    steps: int,
    lr: float,
    delta: float,
    normalizer: str,
    gate_width: float | None,
    active_every: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> tuple[Tensor, Tensor]:
    """Adam refinement of one block of independent patterns.

    The unknown of each pattern is a rotation vector ``w`` (radians, lab
    frame) applied to its seed, ``R = exp([w]_x) R_seed``: two tilts and the
    rotation about the beam, each in the same unit, so Adam's per-coordinate
    step balances the weak tilt gradient against the strong in-plane one. The
    step size decays to zero on a cosine, so the last steps settle instead of
    jittering at the size Adam gives any non-zero gradient.

    With ``active_every`` (gated objective only) the reflections are
    restricted to an active set (:func:`_active_model`) rebuilt from the
    current orientations every ``active_every`` steps, with a reach that
    covers the largest rotation Adam can make in that many steps; the final
    score uses an active set rebuilt at the refined orientation. The
    selection's own ``(directions, reflections)`` pass stays within
    ``max_working_bytes``; the dense stage of a block was sized against its
    active set at the seed orientations (:func:`_active_blocks`) and is not
    checked again when a rebuild grows the set.

    On CUDA without ``active_every`` the steps replay from one CUDA graph
    (row ``acom_refine_graph``, :mod:`._refine_graph`).
    """
    # refine_orientations admits active_every with the gated objective only;
    # select is not called without the gate
    every = active_every if gate_width is not None else None
    select = partial(
        _active_model,
        model,
        gate_width=gate_width or 0.0,
        max_working_bytes=max_working_bytes,
    )
    if every is not None:
        model = select(
            quaternion.to_matrix(q_seed), reach_rad=_active_reach(lr, every, steps)
        )
    frozen = None
    if normalizer == "seed":
        with torch.no_grad():
            _, frozen = _kernel_correlation(
                quaternion.to_matrix(q_seed),
                qdet,
                w_m,
                model,
                delta=delta,
                gate_width=gate_width,
            )

    def loss(w: Tensor) -> Tensor:
        corr, _ = _kernel_correlation(
            _compose(w, q_seed),
            qdet,
            w_m,
            model,
            delta=delta,
            denom=frozen,
            gate_width=gate_width,
        )
        return -corr.sum()

    def rebuild(step: int, w: Tensor) -> None:
        nonlocal model
        if every is not None and step > 0 and step % every == 0:
            with torch.no_grad():
                r_now = _compose(w, q_seed)
            model = select(r_now, reach_rad=_active_reach(lr, every, steps))

    w = None
    if resolve_backend(ACOM_REFINE_GRAPH, None, q_seed, steps, every) == "graph":
        w = adam_cosine_graphed(loss, (q_seed.shape[0], 3), q_seed, lr=lr, steps=steps)
    if w is None:  # the eager loop, or a failed capture
        w = adam_cosine_eager(loss, q_seed, lr=lr, steps=steps, before_step=rebuild)
    with torch.no_grad():
        refined = quaternion.multiply(_rotvec_to_quaternion(w), q_seed)
        if every is not None:
            model = select(quaternion.to_matrix(refined), reach_rad=0.0)
        corr, _ = _kernel_correlation(
            quaternion.to_matrix(refined),
            qdet,
            w_m,
            model,
            delta=delta,
            denom=frozen,
            gate_width=gate_width,
        )
    return refined, corr


def refine_orientations(
    table: BraggPeakTable,
    quats: Tensor,
    plan: OrientationPlan,
    *,
    steps: int = 200,
    lr: float = 5e-3,
    delta: float | None = None,
    normalizer: str = "current",
    objective: str = "gated",
    gate_width: float = 2e-3,
    pattern_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
    active_every: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Refine coarse orientations by gradient ascent on the kernel correlation.

    The score is the normalized Gaussian kernel correlation the coarse match
    ranked, built from the plan's own template model (``plan.model``): its
    excitation envelope ``sigma_s``, intensity power ``omega``, wavelength,
    precession quadrature and direct-beam radius. By default
    (``objective="gated"``) the template weights carry the plan's excitation
    cutoff as a smooth gate, so the refinement scores the same set of
    reflections the coarse templates and the measured peak list contain.
    Patterns are independent problems: the loss is a sum of per-pattern
    terms, so joint optimisation equals a per-pattern one and chunking
    (``pattern_chunk_size``) does not change the result. This holds for
    ``active_every=None`` only: the active set is shared by a block, so with
    ``active_every`` a pattern's result depends on its block (see there).

    Parameters
    ----------
    table : BraggPeakTable
        Peak lists of one scan, detector coordinates ``(qy, qx)`` in
        1/Angstrom in the beam frame.
    quats : torch.Tensor
        Starting orientations ``(w, x, y, z)``, crystal to lab, of shape
        ``(N, 4)`` -- typically :attr:`OrientationResult.quats` ``[:, 0]``.
    plan : OrientationPlan
        Template bank of the phase to refine against; only its
        :attr:`~OrientationPlan.model` and ``delta`` are used.
    steps : int, optional
        Number of Adam steps. Default 200.
    lr : float, optional
        Initial Adam step size on the rotation vector about the seed, in
        radians (5e-3 is about 0.3 degree); it decays to zero on a cosine
        over ``steps``. Default 5e-3.
    delta : float or None, optional
        Gaussian kernel width between measured and template peaks, in
        1/Angstrom. ``None`` (default) uses ``plan.delta``, the width the
        coarse match scored with.
    normalizer : {"current", "seed"}, optional
        Denominator ``sqrt(sum_g w_g^2)`` of the correlation. ``"current"``
        (default) re-evaluates it at every step; ``"seed"`` computes it once
        at the starting orientation and holds it fixed (no gradient); the
        returned ``corr`` is then evaluated with that same fixed denominator.
    objective : {"gated", "kernel"}, optional
        ``"gated"`` (default): template weights times the smooth excitation
        gate ``sigmoid((s_cut - |s|_min) / gate_width)``, with ``s_cut`` the
        plan's excitation cutoff and ``|s|_min`` the smallest excitation
        error over its precession quadrature. ``"kernel"``: the ungated
        weights of earlier releases (see Notes).
    gate_width : float, optional
        Width of the excitation gate in 1/Angstrom. Default 2e-3, the value
        validated on the 01_acom2d simulation benchmark. Ignored for
        ``objective="kernel"``.
    pattern_chunk_size : int or None, optional
        Process at most this many patterns at a time. The dense
        ``(patterns, peaks, reflections)`` array otherwise needs memory
        proportional to the scan size times the phase size (about 250 GB for
        1e5 patterns of a ~9000-reflection phase). Adam is elementwise, so
        without ``active_every`` chunked and unchunked runs agree bit for bit
        on the CPU at one torch thread (tested), and to the last ulp of a
        reduction on CUDA. With more CPU threads they can differ in the last
        bits: a block of one pattern sums its ``peaks * reflections``
        correlation terms into one output, and torch splits such a sum across
        threads above 32768 terms. With
        ``active_every`` they agree only to the active-set tolerance: the
        active set is the union over a block, so a pattern's result depends
        on which patterns share its block. ``None`` (default) derives the
        chunk from ``max_working_bytes``.
    max_working_bytes : int, optional
        Working-set budget of the dense stage, in bytes, forward and
        backward. Without ``active_every`` an explicit ``pattern_chunk_size``
        wins; with it, an explicit chunk is halved until the block fits (see
        ``active_every``). Default 2e9.
    active_every : int or None, optional
        Gated objective only. Score only an active set of reflections,
        rebuilt from the current orientations every ``active_every`` steps:
        those whose excitation gate can exceed 2e-9 anywhere within the
        largest rotation Adam can make before the next rebuild (a
        Cauchy-Schwarz bound on the Adam step, which grows with ``steps``). On CPU the
        result equals the full refinement up to those dropped weights; on
        GPU, non-deterministic reductions add a run-to-run spread on top,
        which was not separated from the active-set effect. The cost
        falls from all reflections of the phase to the active ones -- for a
        large cell (Sb2Se3 to 2 1/A: 20904 reflections) the difference
        between hours and minutes per scan. The patterns are then processed
        in order of their beam direction, in blocks of ``pattern_chunk_size``
        (default 1024) halved until the block's dense stage fits
        ``max_working_bytes``. The check uses the active set at the seed
        orientations; a rebuild during the refinement can grow the set as
        the orientations move, and the budget is not checked again, so leave
        headroom when a scan's orientations change a lot. ``None`` (default)
        scores every reflection.

    Returns
    -------
    refined : torch.Tensor
        Refined orientations ``(w, x, y, z)`` of shape ``(N, 4)``.
    corr : torch.Tensor
        Final kernel correlation of each pattern, shape ``(N,)``, evaluated
        with the chosen normalizer and objective.

    Raises
    ------
    ValueError
        If ``normalizer`` is not ``"current"`` or ``"seed"``, ``objective``
        is not ``"gated"`` or ``"kernel"``, ``gate_width`` is not positive,
        ``pattern_chunk_size`` is not a positive integer or ``None``,
        ``max_working_bytes`` is not a positive integer, or ``active_every``
        is not a positive integer or ``None`` or is given with
        ``objective="kernel"``.

    Notes
    -----
    The template weights are ``(|U_g|^2 env(s_g))^omega`` with the plan's
    envelope; for a precession plan ``env`` is the intensity average over its
    quadrature, evaluated as a log-mean-exp so that it stays differentiable
    where every direction's envelope underflows.

    The unknown is a rotation vector about the seed (radians, lab frame):
    two tilts and the rotation about the beam in one unit, so Adam's
    per-coordinate step balances the weak tilt gradient against the strong
    in-plane one; the cosine decay lets the last steps settle. (Earlier
    releases optimised the six-dimensional rotation representation for 60
    steps, which converged slowly in tilt and jittered at the optimum.)

    Why the gate. Without it the weights have no excitation cutoff, and
    ``omega < 1`` lifts their tails: a reflection at ``|s| = 2 sigma_s``
    keeps ``exp(-2)^0.25 = 0.6`` of its weight although no peak can be
    measured there. The normalized score then rises when a tilt de-excites
    these unobserved reflections, so ``objective="kernel"`` walks off the
    truth even on peaks the template itself generated. Planted single-grain
    Au orientations (64, 1 degree precession, delta 0.03, sigma_s 0.02,
    omega 0.25), refined from the truth, median / maximum error: peaks of
    the plan's template 0.09 / 0.29 deg gated, 0.22 / 1.72 deg kernel.

    What the gate needs. It acts at ``plan.excitation_cutoff_q``, which
    :func:`build_orientation_plan` sets to ``delta`` unless given. It helps
    when that cutoff follows the support of the detected peaks, as the
    ``delta`` of :func:`select_plan_parameters` does on detected peak lists:
    on the 01_acom2d layered-Voronoi benchmark (Au, 10 nm grains, one grain
    per column, detected peaks, delta 0.02-0.03, 3 seeds) the gated
    refinement recovers 99.0 % (kinematic forward model) and 93.9 %
    (Bloch-wave) of the grains within 2 deg, against 85.6 % and 81.0 % for
    ``"kernel"`` with the same optimizer and 99.1 % and 97.4 % for the
    unrefined coarse match; the median error of recovered grains falls from
    0.64 to 0.45 deg and from 0.63 to 0.49 deg. At the library's default plan
    (cutoff 0.08 = 4 sigma_s) the gate removes only weights below
    ``exp(-8)^omega`` and changes nothing: on relrod peaks thresholded at
    30 %, truth-seeded, both objectives end 1.0-1.2 deg from the truth. With
    a cutoff narrower than the data's support it can hurt: on exact kinematic
    sinc^2 relrod peaks (10 nm, 1 degree precession, every peak above 1e-3 of
    the strongest) at delta 0.03, gated ends 0.57 deg (median) from the truth
    and kernel 0.38 deg.

    Limits. Tilt is constrained by excitation only (a tilt moves the
    zero-order spots at second order), so it rests on the plan's intensity
    model, and where the measured intensities follow another profile the
    refined tilt is biased (the relrod numbers above). With several
    overlapping grains per column, refining each match against all peaks
    recovers fewer grains than the coarse match: 2.8 (L = 2) to 17.7 (L = 4)
    percentage points fewer on the Bloch-wave benchmark; for multi-grain
    maps prefer the coarse match or :func:`refine_orientation_mixtures`.

    Cost. The defaults take about 3.3 times longer than the earlier 60
    steps: 200 steps, and the gate evaluates the excitation errors a second
    time at every step.
    """
    if normalizer not in ("current", "seed"):
        raise ValueError(f"normalizer must be 'current' or 'seed', got {normalizer!r}")
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}, got {objective!r}")
    _validate_active_every(active_every, objective)
    gate_width = float(gate_width)
    if not math.isfinite(gate_width) or gate_width <= 0.0:
        raise ValueError(f"gate_width must be positive and finite, got {gate_width!r}")
    chunk = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    max_working_bytes = validate_working_bytes(max_working_bytes)
    width = plan.delta if delta is None else float(delta)
    qdet, inten, valid = table.to_padded()
    dev = qdet.device
    model = plan.model.to(dev)
    w_m = inten.clamp_min(0.0).pow(model.omega) * valid.float()
    # the direct beam is not in the kinematic table and must not enter the
    # correlation
    w_m = w_m * model.scored_peaks(qdet).float()
    q_seed = quats.to(dev).detach()
    q_seed = q_seed / q_seed.norm(dim=-1, keepdim=True)
    n = q_seed.shape[0]
    order = None
    if active_every is not None:
        order, blocks = _direction_blocks(
            q_seed,
            qdet,
            model,
            rows=chunk,
            reach_rad=_active_reach(lr, active_every, steps),
            gate_width=gate_width,
            max_working_bytes=max_working_bytes,
            bytes_per_pattern=_refine_bytes_per_pattern,
        )
    elif chunk is None:
        per = _refine_bytes_per_pattern(
            qdet,
            model,
            gated=objective == "gated",
            fused=_takes_fused_route(q_seed, qdet, w_m, model),
        )
        fit = rows_for_budget(n, per, max_working_bytes)
        blocks = balanced_blocks(n, n if fit is None else fit)
    else:
        blocks = [slice(i, i + chunk) for i in range(0, max(n, 1), chunk)]
    outs = [
        _refine_chunk(
            q_seed[block],
            qdet[block],
            w_m[block],
            model,
            steps=steps,
            lr=lr,
            delta=width,
            normalizer=normalizer,
            gate_width=gate_width if objective == "gated" else None,
            active_every=active_every,
            max_working_bytes=max_working_bytes,
        )
        for block in blocks
    ]
    refined = torch.cat([o[0] for o in outs])
    corr = torch.cat([o[1] for o in outs])
    if order is not None:
        refined, corr = _unpermute(order, refined, corr)
    return refined, corr

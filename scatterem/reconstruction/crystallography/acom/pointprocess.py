"""Point-process orientation refiner: scan-level detection model.

The peak finder keeps a reflection only above a threshold, and it adds noise
to the log intensity. This module fits both from a subsample of a scan.
:mod:`.pointprocess_refine` then refines the orientations.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable

from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    balanced_blocks,
    rows_for_budget,
    validate_chunk_size,
    validate_working_bytes,
)
from ._pointprocess_core import (
    _FLOOR,
    DetectionModel,
    IntensityModel,
    KinematicIntensity,
    Padded,
    beam_frames,
    loglik,
    pad_table,
)
from .delta import radial_scatter

__all__ = ["DetectionModel", "fit_detection_model"]

logger = logging.getLogger(__name__)

_MIN_PEAKS = 50
_SIGMA_I0 = 0.7
# Upper bound of the noise scale. Above 1 the Student-t detection law is flat
# over a factor e^3 of intensity, so a higher threshold and a wider noise
# scale describe the same data: the pair runs away (threshold 42707 counts
# at Bloch L4 s1 for a detector threshold of 50). The bound blocks that
# direction; the fit parametrises sigma_i = _SIGMA_I_MAX * sigmoid(v).
_SIGMA_I_MAX = 1.0
# Bounds of the scan-level excitation width in 1/Angstrom. The floor is the
# relrod half-width of a 1000 Angstrom crystal; below it the Gaussian is
# narrower than the position error and the width no longer changes the fit.
_WIDTH_FLOOR = 1e-3
_WIDTH_CEIL = 1.0
# Default step count of the fit, and the optional convergence stop. The
# default is 200 steps without a stop: on the benchmark the
# fit at the coarse seeds measures the seed error, and the converged value
# (step 700 and later on kinematic L4_s0, width 0.020 1/A) is wider than
# the 200-step value (0.015) and costs recovered grains (L3 -0.021, L5
# -0.012 against the 200-step fit). With ``tol`` set, the fit stops once the
# loss per pattern changes by less than ``tol`` nats over the last
# ``_CHECK_EVERY * 2`` steps; 0.1 fires near step 750 on L4_s0.
_DEFAULT_STEPS = 200
_CHECK_EVERY = 50
# A position error above half the smallest shell gap is clamped to this
# fraction of the half gap (the value the 01_acom2d paper scripts used).
_HALF_GAP_FRACTION = 0.99


def _subsample_table(table: BraggPeakTable, index: Tensor) -> BraggPeakTable:
    """Table of the scan positions in ``index``, renumbered from zero."""
    rows, qs, ints = [], [], []
    for row, i in enumerate(index.tolist()):
        q, y = table.peaks_at(i // table.scan_shape[1], i % table.scan_shape[1])
        rows.append(torch.full((len(y),), row, dtype=torch.long))
        qs.append(q)
        ints.append(y)
    return BraggPeakTable.from_peak_list(
        torch.cat(rows), torch.cat(qs), torch.cat(ints), (1, len(index))
    )


def _initial_scales(
    padded: Padded,
    q_seed: Tensor,
    plan,
    intensity: IntensityModel,
    log_sigma0: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Start value of ``log_a`` ``(B, K)`` and the peak distances ``(B, P, K)``.

    The distance is that of each peak to the nearest reflection of each seed.
    The width parameter starts at ``log_sigma0``, by default
    ``log(plan.sigma_s)``.
    """
    if log_sigma0 is None:
        log_sigma0 = math.log(plan.sigma_s)
    b, k = q_seed.shape[:2]
    w = torch.zeros(b, k, 3, dtype=q_seed.dtype, device=q_seed.device)
    g_beam, p = beam_frames(q_seed, w, plan.model)
    log_sigma = torch.full((b, k), log_sigma0, dtype=q_seed.dtype, device=q_seed.device)
    j = intensity(g_beam, log_sigma, w)
    # dist[b, p, k, m]: distance of peak p to reflection m of component k.
    dist = (padded.qdet[:, :, None, None, :] - p[:, None].to(padded.qdet)).norm(dim=-1)
    near, nearest = dist.min(dim=-1)  # (B, P, K)
    log_j = torch.log(j.clamp_min(_FLOOR))  # (B, K, M)
    log_j_hit = torch.gather(
        log_j[:, None].expand(-1, near.shape[1], -1, -1), 3, nearest[..., None]
    )[..., 0]
    resid = padded.log_y[..., None] - log_j_hit  # (B, P, K)
    hit = padded.valid[..., None] & (near < plan.delta)
    resid = torch.where(hit, resid, torch.full_like(resid, float("nan")))
    log_a = torch.nanmedian(resid, dim=1).values  # (B, K)
    log_a = torch.nan_to_num(log_a, nan=0.0)
    return log_a, near


def _resolve_sigma_q(table: BraggPeakTable, plan, sigma_q: float | None) -> float:
    """Position error: the given value or the radial scatter, clamped.

    A value above half the smallest shell gap makes the shells ambiguous. The
    function then clamps it to ``_HALF_GAP_FRACTION`` of the half gap and logs
    a warning.
    """
    shells = torch.unique(plan.q_shells.double().flatten())
    if sigma_q is None:
        sigma_q = radial_scatter(table, plan.phase)
        sigma_q = 1e-3 if math.isnan(sigma_q) else max(sigma_q, 1e-3)
    if shells.numel() > 1:
        half_gap = 0.5 * float(shells.diff().min())
        if sigma_q > half_gap:
            clamped = _HALF_GAP_FRACTION * half_gap
            logger.warning(
                "sigma_q = %.4g exceeds half the smallest shell gap, %.4g "
                "1/Angstrom; clamped to %.4g",
                sigma_q,
                half_gap,
                clamped,
            )
            sigma_q = clamped
    return sigma_q


def _pattern_blocks(
    padded: Padded, model, k: int, chunk: int | None, max_bytes: int
) -> list[slice]:
    """Blocks of patterns, from the chunk size or the working-set budget."""
    n = int(padded.qdet.shape[0])
    if chunk is not None:
        return [slice(i, i + chunk) for i in range(0, max(n, 1), chunk)]
    peaks, reflections = int(padded.qdet.shape[1]), int(model.phase.g.shape[0])
    directions = 1 if model.beam_dirs is None else int(model.beam_dirs.shape[0])
    per_pattern = 4 * peaks * k * reflections * 10 + 4 * k * reflections * (
        12 * directions + 6
    )
    fit = rows_for_budget(n, per_pattern, max_bytes)
    return balanced_blocks(n, n if fit is None else fit)


def _block(padded: Padded, block: slice) -> Padded:
    """Rows ``block`` of a padded table."""
    return Padded(padded.qdet[block], padded.log_y[block], padded.valid[block])


def _detector_area(padded: Padded) -> float:
    """Detector area times log-intensity range of the valid peaks."""
    log_y = padded.log_y[padded.valid]
    q_max = float(padded.qdet[padded.valid].norm(dim=-1).max())
    return math.pi * q_max**2 * float(log_y.max() - log_y.min() + 1.0)


def _initial_state(
    padded: Padded,
    q_seed: Tensor,
    plan,
    intensity: IntensityModel,
    sigma_q: float,
    area: float,
    log_sigma0: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Start values of ``log_a`` ``(B, K)`` and ``log_b`` ``(B,)``."""
    log_a0, near = _initial_scales(padded, q_seed, plan, intensity, log_sigma0)
    far = padded.valid & (near.min(dim=-1).values > 3.0 * sigma_q)
    n_far = far.sum(-1).double().clamp_min(0.5)
    return log_a0, torch.log(n_far / area)


def _check_fit_arguments(
    tol: float | None,
    threshold: float | None,
    width: float | None,
    seeds: Tensor,
    n: int,
) -> float:
    """Validate the fit arguments; return ``tol`` with ``None`` as ``0.0``."""
    if tol is None:
        tol = 0.0
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"tol must be finite and not negative, got {tol!r}")
    if threshold is not None and not (math.isfinite(threshold) and threshold > 0.0):
        raise ValueError(f"threshold must be positive and finite, got {threshold!r}")
    if width is not None and not (_WIDTH_FLOOR <= width <= _WIDTH_CEIL):
        raise ValueError(
            f"width must be within [{_WIDTH_FLOOR:g}, {_WIDTH_CEIL:g}] 1/Angstrom, "
            f"got {width!r}"
        )
    if seeds.ndim != 3 or seeds.shape[0] != n or seeds.shape[-1] != 4:
        raise ValueError(f"seeds must have shape ({n}, K, 4), got {tuple(seeds.shape)}")
    return tol


def _scan_parameters(
    log_thr0: float,
    log_width0: float,
    fit_threshold: bool,
    fit_width: bool,
    dtype: torch.dtype,
    dev: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Start tensors of the scan-level unknowns: log threshold, noise, log width.

    A pinned threshold or width is a tensor without a gradient. The noise
    scale is ``_SIGMA_I_MAX * sigmoid(v)``; ``v`` starts at the value for
    ``_SIGMA_I0``.
    """
    log_thr = torch.tensor(
        log_thr0, dtype=dtype, device=dev, requires_grad=fit_threshold
    )
    v_sigma_i = torch.tensor(
        math.log(_SIGMA_I0 / (_SIGMA_I_MAX - _SIGMA_I0)),
        dtype=dtype,
        device=dev,
        requires_grad=True,
    )
    log_width = torch.tensor(
        log_width0, dtype=dtype, device=dev, requires_grad=fit_width
    )
    return log_thr, v_sigma_i, log_width


def _fit_steps(
    opt: torch.optim.Optimizer,
    loss_and_backward,
    log_width: Tensor,
    steps: int,
    tol: float,
    n_patterns: int,
) -> None:
    """Adam steps with the width clamped to its bounds.

    ``loss_and_backward`` accumulates the gradient of the negative
    log-likelihood and returns its value. With ``tol > 0`` the loop stops once
    the mean loss per pattern changes by less than ``tol`` over
    ``2 * _CHECK_EVERY`` steps.
    """
    log_lo, log_hi = math.log(_WIDTH_FLOOR), math.log(_WIDTH_CEIL)
    history: list[float] = []  # mean loss per pattern, every _CHECK_EVERY steps
    for step in range(steps):
        opt.zero_grad()
        loss = loss_and_backward()
        opt.step()
        with torch.no_grad():
            log_width.clamp_(log_lo, log_hi)
        if tol > 0.0 and (step + 1) % _CHECK_EVERY == 0:
            history.append(loss / n_patterns)
            if len(history) >= 3 and abs(history[-1] - history[-3]) < tol:
                break


def _block_start(
    padded: Padded,
    q_seed: Tensor,
    plan,
    intensity: IntensityModel,
    sigma_q: float,
    area: float,
    log_width0: float,
    blocks: list[slice],
) -> tuple[Tensor, Tensor]:
    """Start values of ``log_a`` ``(B, K)`` and ``log_b`` ``(B,)``, per block."""
    starts = []
    with torch.no_grad():
        for block in blocks:
            starts.append(
                _initial_state(
                    _block(padded, block), q_seed[block], plan, intensity,
                    sigma_q, area, log_width0,
                )
            )  # fmt: skip
    return torch.cat([st[0] for st in starts]), torch.cat([st[1] for st in starts])


def _fitted_width(width: float | None, log_width: Tensor) -> float:
    """Scan width: the pinned value, or the fit clamped in the linear domain.

    The fit clamps ``log_width`` in its own dtype; in float32 ``exp`` of the
    clamped floor is ``9.99999904e-4``, below ``_WIDTH_FLOOR``. The linear
    clamp returns the floor exactly.
    """
    if width is not None:
        return width
    return min(max(math.exp(log_width.item()), _WIDTH_FLOOR), _WIDTH_CEIL)


def fit_detection_model(
    table: BraggPeakTable,
    seeds: Tensor,
    plan,
    *,
    sigma_q: float | None = None,
    subsample: int = 512,
    seed: int = 0,
    steps: int = _DEFAULT_STEPS,
    tol: float | None = None,
    lr: float = 5e-2,
    nu: float = 4.0,
    width: float | None = None,
    threshold: float | None = None,
    pattern_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> DetectionModel:
    """Fit the detection threshold, intensity noise and width of a scan.

    The fit draws ``subsample`` patterns and holds their orientations at the
    seeds (``w = 0``). Adam minimises the negative log-likelihood over the
    threshold, the noise scale and the excitation width of the scan, and
    over an intensity scale per component and a background density per
    pattern. The width is one value for the scan here; the refiner then
    frees it per component within a factor of 3 of this value.

    Parameters
    ----------
    table : BraggPeakTable
        Measured peaks of the scan.
    seeds : torch.Tensor
        Seed quaternions, ``(N, K, 4)``, one row per scan position.
    plan : OrientationPlan
        Plan that gives the template model, ``delta``, ``sigma_s``, the phase
        and the shell radii.
    sigma_q : float, optional
        Position error in 1/Angstrom. ``None`` uses the radial scatter of the
        table, but not less than ``1e-3``. The shell-gap clamp (see Notes)
        applies after this floor and can give a value below ``1e-3``.
    subsample : int, optional
        Number of patterns in the fit. Default 512.
    seed : int, optional
        Seed of the random draw. Default 0.
    steps : int, optional
        Number of Adam steps, or the ceiling when ``tol`` is set. Default
        200. The 200-step fit is not converged on the benchmark (10 nats
        per pattern short at kinematic L = 4), and that is the measured
        best: the width fitted at coarse seeds 1 to 2 deg off is an
        annealing width, not a sample property, and the converged fit
        (``steps=1000, tol=0.1``) lands wider (0.020 against 0.015 1/A at
        L = 4) and loses recovered grains (L = 3: -0.021, L = 5: -0.012).
        The 200-step width of 0.010 to 0.015 is the compromise between
        convergence from 1.4 deg off (wide) and accuracy (narrow).
    tol : float, optional
        A convergence stop in nats per pattern, opt-in. Every 50 steps the fit
        compares the mean negative log-likelihood with its value 100 steps
        earlier and stops when the change is below ``tol``; ``steps`` is
        then the ceiling. ``None`` (the default) or ``0`` runs all
        ``steps``. ``tol=0.1`` with ``steps=1000`` is the converged fit of
        the v3 experiment.
    lr : float, optional
        Adam learning rate for all parameters. Default ``5e-2``.
    nu : float, optional
        Degrees of freedom of the Student-t noise: ``4.0`` or ``math.inf``.
    width : float, optional
        Excitation width in 1/Angstrom. ``None`` fits it, starting from
        ``plan.sigma_s`` and bounded to ``[1e-3, 1]``. A value pins it.
    threshold : float, optional
        Detection threshold in counts. ``None`` fits it (the default: on
        real data the effective threshold varies with the background). A
        value pins ``log_thr`` to its logarithm, for example when the peak
        finder reports its threshold.
    pattern_chunk_size : int, optional
        Patterns per block of the likelihood. ``None`` derives the block size
        from ``max_working_bytes``. The fit sums the gradient over the
        blocks before each Adam step, so chunking changes the result only by
        float rounding.
    max_working_bytes : int, optional
        Working-set budget in bytes when ``pattern_chunk_size`` is ``None``.
        Default 2 GB, as in the refiner.

    Returns
    -------
    DetectionModel
        Fitted threshold, noise scale and width. The noise scale is bounded
        to ``(0, 1]``, see the module note. Noise-free data, such as template
        peaks, give a very small ``sigma_i``, and the likelihood of the
        refiner then becomes needle-sharp. Build a new
        :class:`DetectionModel` with a floor on ``sigma_i`` in that case (the
        tests floor it at 0.05).

    Raises
    ------
    ValueError
        If the subsample holds fewer than 50 valid peaks, if ``width`` is
        outside ``[1e-3, 1]``, if ``threshold`` is not positive, if ``tol``
        is negative, if a chunk argument is not a positive integer, or if the
        fitted threshold exceeds the largest valid peak intensity.

    Notes
    -----
    A ``sigma_q`` above half the smallest shell gap makes the shells
    ambiguous. The fit then clamps it to 0.99 of the half gap and logs a
    warning. The clamp applies to a given and to a measured ``sigma_q``.
    When the half gap is small, the clamped value is below ``1e-3``.
    """
    n = len(table)
    tol = _check_fit_arguments(tol, threshold, width, seeds, n)
    chunk = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    max_working_bytes = validate_working_bytes(max_working_bytes)
    sigma_q = _resolve_sigma_q(table, plan, sigma_q)

    gen = torch.Generator().manual_seed(seed)
    index = torch.randperm(n, generator=gen)[: min(subsample, n)].sort().values
    padded = pad_table(_subsample_table(table, index), plan.model)
    n_valid = int(padded.valid.sum())
    if n_valid < _MIN_PEAKS:
        raise ValueError(
            f"the subsample holds {n_valid} valid peaks; the fit needs {_MIN_PEAKS}"
        )
    log_y = padded.log_y[padded.valid]
    area = _detector_area(padded)

    q_seed = seeds[index]
    b, k = q_seed.shape[:2]
    intensity = KinematicIntensity(plan.model)
    log_width0 = math.log(plan.sigma_s if width is None else width)
    blocks = _pattern_blocks(padded, plan.model, k, chunk, max_working_bytes)
    log_a0, log_b0 = _block_start(
        padded, q_seed, plan, intensity, sigma_q, area, log_width0, blocks
    )

    log_thr0 = float(log_y.min()) if threshold is None else math.log(threshold)
    log_thr, v_sigma_i, log_width = _scan_parameters(
        log_thr0, log_width0, threshold is None, width is None, q_seed.dtype,
        q_seed.device,
    )  # fmt: skip
    log_a = log_a0.to(q_seed.dtype).clone().requires_grad_(True)
    log_b = log_b0.to(q_seed.dtype).clone().requires_grad_(True)
    w = torch.zeros(b, k, 3, dtype=q_seed.dtype, device=q_seed.device)
    params = [v_sigma_i, log_a, log_b, log_thr, log_width]
    opt = torch.optim.Adam([p for p in params if p.requires_grad], lr=lr)

    def loss_and_backward() -> float:
        # The objective is a sum over patterns: each block runs its own
        # backward pass, so only one block's graph is alive at a time.
        total = 0.0
        for block in blocks:
            det = DetectionModel(log_thr, _SIGMA_I_MAX * torch.sigmoid(v_sigma_i), nu)
            ll, _ = loglik(
                w[block], log_a[block], log_width.expand(b, k)[block], log_b[block],
                q_seed[block], _block(padded, block), plan.model, intensity, det,
                sigma_q, area,
            )  # fmt: skip
            loss = -ll.sum()
            loss.backward()
            total += float(loss.detach())
        return total

    _fit_steps(opt, loss_and_backward, log_width, steps, tol, b)

    thr = log_thr0 if threshold is not None else log_thr.item()
    if thr > float(log_y.max()):
        raise ValueError(
            f"the fitted threshold {math.exp(thr):.4g} exceeds every peak intensity"
        )
    sigma_s = _fitted_width(width, log_width)
    sigma_i = _SIGMA_I_MAX * float(torch.sigmoid(v_sigma_i.detach()))
    return DetectionModel(thr, sigma_i, nu, sigma_s=sigma_s)

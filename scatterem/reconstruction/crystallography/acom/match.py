"""Batched harmonic orientation matching on sparse peak lists."""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction._backends import ACOM_ZONE_SCORE
from scatterem.utils.env import BackendUnavailable, resolve_backend

from ._attenuation import attenuate_matched_peaks as _attenuate_matched_peaks
from ._chunking import (
    DEFAULT_MAX_WORKING_BYTES,
    balanced_blocks,
    correlate_bytes_per_pair,
    first_argmax,
    rows_for_budget,
    validate_chunk_size,
    validate_working_bytes,
)
from ._harmonic_match import (
    _match_harmonics,
    _table_harmonics,
)
from ._result import OrientationResult
from .harmonics import dense_pattern_harmonics
from .plan import OrientationPlan

logger = logging.getLogger(__name__)


def _match_one_plan(
    table: BraggPeakTable,
    plan: OrientationPlan,
    *,
    min_zone_sep_deg: float,
    zone_chunk_size: int | None = None,
    pattern_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
    backend: str = "torch",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Best (quat (N,4), corr (N,), reliability (N,), mirror (N,)) for one plan.

    ``backend`` is a resolved ``acom_zone_score`` implementation.
    """
    return _match_harmonics(
        _table_harmonics(table, plan),
        plan,
        min_zone_sep_deg=min_zone_sep_deg,
        zone_chunk_size=zone_chunk_size,
        pattern_chunk_size=pattern_chunk_size,
        max_working_bytes=max_working_bytes,
    )


def _match_sparse_batch(
    table: BraggPeakTable,
    plans: list[OrientationPlan],
    *,
    min_zone_sep_deg: float,
    num_matches: int,
    tol_delete: float | None,
    zone_chunk_size: int | None,
    pattern_chunk_size: int | None,
    max_working_bytes: int,
    backend: str = "torch",
) -> OrientationResult:
    """Match one batch without emitting a progress message.

    ``pattern_chunk_size`` is the caller's explicit table chunk (or None);
    it bounds the correlate blocks, which the budget may not enlarge.
    """
    n = len(table)
    work = table
    per_match: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    reliability0: Tensor | None = None
    kw = {
        "min_zone_sep_deg": min_zone_sep_deg,
        "zone_chunk_size": zone_chunk_size,
        "pattern_chunk_size": pattern_chunk_size,
        "max_working_bytes": max_working_bytes,
    }
    for k in range(num_matches):
        parts = [_match_one_plan(work, p, backend=backend, **kw) for p in plans]
        all_q, all_c, all_r, all_m = (list(v) for v in zip(*parts, strict=True))
        corr = torch.stack(all_c, dim=1)
        best_phase = first_argmax(corr)
        bidx = torch.arange(n, device=corr.device)
        q_best = torch.stack(all_q, dim=1)[bidx, best_phase]
        per_match.append(
            (
                q_best,
                corr[bidx, best_phase],
                torch.stack(all_r, dim=1)[bidx, best_phase],
                best_phase,
                torch.stack(all_m, dim=1)[bidx, best_phase],
            )
        )
        if reliability0 is None:
            reliability0 = per_match[0][2]
        if k + 1 < num_matches:
            # each pattern loses the peaks of the phase that won it
            for j, plan in enumerate(plans):
                won = best_phase == j
                if not bool(won.any()):
                    continue
                td = plan.delta / 2.0 if tol_delete is None else tol_delete
                work = _attenuate_matched_peaks(
                    work, q_best, plan, tol_delete=td, mask=won
                )
    return OrientationResult(
        quats=torch.stack([p[0] for p in per_match], dim=1),
        corr=torch.stack([p[1] for p in per_match], dim=1),
        reliability=(
            reliability0
            if reliability0 is not None
            else torch.zeros(n, device=table.qdet.device)
        ),
        phase_id=torch.stack([p[3] for p in per_match], dim=1),
        mirror=torch.stack([p[4] for p in per_match], dim=1),
        scan_shape=table.scan_shape,
    )


def _match_sparse_chunks(
    table: BraggPeakTable,
    plans: list[OrientationPlan],
    chunk_size: int,
    *,
    min_zone_sep_deg: float,
    num_matches: int,
    tol_delete: float | None,
    zone_chunk_size: int | None,
    max_working_bytes: int,
    backend: str = "torch",
) -> OrientationResult:
    """Run complete matching passes on contiguous pattern chunks."""
    chunks = []
    for i0 in range(0, len(table), chunk_size):
        chunks.append(
            _match_sparse_batch(
                table.slice_scans(i0, min(i0 + chunk_size, len(table))),
                plans,
                min_zone_sep_deg=min_zone_sep_deg,
                num_matches=num_matches,
                tol_delete=tol_delete,
                zone_chunk_size=zone_chunk_size,
                pattern_chunk_size=chunk_size,
                max_working_bytes=max_working_bytes,
                backend=backend,
            )
        )
    return _concatenate_results(chunks, table.scan_shape)


def match_orientations(
    table: BraggPeakTable,
    plans: list[OrientationPlan],
    *,
    min_zone_sep_deg: float = 5.0,
    num_matches: int = 1,
    tol_delete: float | None = None,
    pattern_chunk_size: int | None = None,
    zone_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
    backend: str | None = None,
) -> OrientationResult:
    """Match every pattern in a peak table against one or more phase plans.

    With ``num_matches > 1`` the peaks explained by each match are attenuated
    and the remainder re-matched (iterative peak deletion). The reliability
    is that of the FIRST pass, so it stays comparable across settings.

    Known limitation: Friedel's law makes the zero-order-Laue-zone positions
    of an orientation and of its 180-degree rotation about the beam
    identical, so the two are told apart only by the Laue-circle intensity
    asymmetry. On kinematic fcc test patterns (20 A thick, no HOLZ) the
    coarse match takes the wrong one for roughly one random orientation in
    seven (errors of ~37 or ~58 degrees after cubic reduction), and the
    refined kernel score of the two candidates is equal to within noise, so
    refinement cannot repair it either. Thicker or HOLZ-bearing data carry
    more asymmetry; flat 2D flakes (a zone with a 2-fold axis) have none to
    lose.

    Parameters
    ----------
    table : BraggPeakTable
        Peak lists of one scan, detector coordinates ``(qy, qx)`` in
        1/Angstrom in the beam frame.
    plans : list of OrientationPlan
        One template bank per candidate phase.
    min_zone_sep_deg : float, optional
        Zones closer than this to the best zone are excluded from the
        reliability's second-best score, in degrees. Default 5.0.
    num_matches : int, optional
        Number of orientations to extract per pattern. Default 1.
    tol_delete : float or None, optional
        Distance in 1/Angstrom below which a peak counts as explained by a
        match and is removed before the next pass; ``None`` uses half the
        ``delta`` of the plan whose phase won that pattern's match. Peaks are
        always deleted with the winning phase's templates. Default None.
    pattern_chunk_size : int or None, optional
        Maximum patterns processed together, every matching pass included.
        It is an upper bound: when such a block with every zone exceeds
        ``max_working_bytes`` the correlate takes smaller pattern blocks,
        the zones still whole. ``None`` derives the correlate's pattern
        blocks from ``max_working_bytes``. Default None.
    zone_chunk_size : int or None, optional
        Maximum template zones correlated together; ``None`` keeps all zones
        together unless one pattern with every zone exceeds
        ``max_working_bytes``. Default None.
    max_working_bytes : int, optional
        Working-set budget of the correlate step, in bytes; an explicit
        ``zone_chunk_size`` wins over it. Pattern blocks change a match only
        by float reassociation in the batched contraction (the last ulp);
        a run that fits the budget unchunked is unchanged. Default 2e9.
    backend : {None, "torch", "triton", "auto"}, optional
        Zone-scoring implementation (backend row ``acom_zone_score``).
        ``None``, ``"torch"`` and ``"auto"`` give the torch correlate. This
        package has no Triton zone screen, so ``"triton"`` raises. Default
        None.

    Returns
    -------
    OrientationResult
        Per-pattern matches, scores, reliability and phase indices.

    Raises
    ------
    ValueError
        If ``backend`` is not one of the names above.
    scatterem.utils.env.BackendUnavailable
        If ``backend="triton"``.
    """
    pattern_chunk_size = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    zone_chunk_size = validate_chunk_size(zone_chunk_size, "zone_chunk_size")
    max_working_bytes = validate_working_bytes(max_working_bytes)
    impl = _resolve_zone_score(backend, table)
    n = len(table)
    if pattern_chunk_size is not None and n > 0:
        result = _match_sparse_chunks(
            table,
            plans,
            pattern_chunk_size,
            min_zone_sep_deg=min_zone_sep_deg,
            num_matches=num_matches,
            tol_delete=tol_delete,
            zone_chunk_size=zone_chunk_size,
            max_working_bytes=max_working_bytes,
            backend=impl,
        )
    else:
        result = _match_sparse_batch(
            table,
            plans,
            min_zone_sep_deg=min_zone_sep_deg,
            num_matches=num_matches,
            tol_delete=tol_delete,
            zone_chunk_size=zone_chunk_size,
            pattern_chunk_size=None,
            max_working_bytes=max_working_bytes,
            backend=impl,
        )
    logger.info(
        "matched %d patterns, %d match(es), %d phase plan(s), %s zone scoring",
        n,
        num_matches,
        len(plans),
        impl,
    )
    return result


def _resolve_zone_score(backend: str | None, table: BraggPeakTable) -> str:
    """The ``acom_zone_score`` implementation for ``backend`` on this table."""
    if backend not in (None, "auto", "torch", "triton"):
        raise ValueError(
            f"backend must be None, 'torch', 'triton' or 'auto'; got {backend!r}"
        )
    if backend == "triton":
        raise BackendUnavailable("backend='triton' needs the Triton zone screen")
    return resolve_backend(ACOM_ZONE_SCORE, backend, table.qdet, table.intensity)


def _concatenate_results(
    results: list[OrientationResult], scan_shape: tuple[int, int]
) -> OrientationResult:
    """Concatenate pattern batches in input order and restore the scan shape."""
    reliabilities = [result.reliability for result in results]
    reliability = (
        None
        if any(value is None for value in reliabilities)
        else torch.cat([value for value in reliabilities if value is not None])
    )
    return OrientationResult(
        quats=torch.cat([result.quats for result in results], dim=0),
        corr=torch.cat([result.corr for result in results], dim=0),
        reliability=reliability,
        phase_id=torch.cat([result.phase_id for result in results], dim=0),
        mirror=torch.cat([result.mirror for result in results], dim=0),
        scan_shape=scan_shape,
        valid=torch.cat([result.valid for result in results], dim=0),
    )


def _dense_bytes_per_pattern(
    patterns: Tensor, plan: OrientationPlan, n_radial: int
) -> int:
    """Estimated working bytes of one dense pattern against one plan.

    The ring sampling holds the powered image, the ``(S * R, G)`` bilinear
    samples twice (the samples and their radially weighted copy) and the
    ``(S, G)`` ring with its rFFT, in float32; the correlate adds every zone
    (:func:`~._chunking.correlate_bytes_per_pair`).
    """
    h, w = int(patterns.shape[-2]), int(patterns.shape[-1])
    s, g = int(plan.q_shells.numel()), int(plan.n_gamma)
    sampling = 4 * (h * w + 2 * s * n_radial * g + 2 * s * g)
    zones = int(plan.coeffs.shape[0])
    return sampling + zones * correlate_bytes_per_pair(g, torch.complex64)


def match_dense_patterns(
    patterns: Tensor,
    plans: list[OrientationPlan],
    *,
    center: tuple[float, float],
    q_pixel: float | tuple[float, float],
    scan_shape: tuple[int, int] | None = None,
    min_zone_sep_deg: float = 5.0,
    n_radial: int = 9,
    pattern_chunk_size: int | None = None,
    zone_chunk_size: int | None = None,
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES,
) -> OrientationResult:
    """Match dense diffraction patterns without peak finding.

    The low-dose fallback: each pattern's azimuthal harmonics are taken
    directly from the image on the plans' shells
    (:func:`~scatterem.reconstruction.crystallography.acom.harmonics.dense_pattern_harmonics`)
    and fed to the same correlator as the peak-list path. Single match per
    pattern (peak deletion needs a peak list).

    Parameters
    ----------
    patterns : torch.Tensor
        Diffraction patterns of shape ``(B, H, W)``, intensities, indexed
        ``(row, col)`` = ``(qy, qx)``.
    plans : list of OrientationPlan
        One template bank per candidate phase.
    center : tuple of float
        Direct-beam position ``(row, col)`` in pixels.
    q_pixel : float or tuple of float
        Reciprocal sampling in 1/Angstrom per pixel, one value or
        ``(row, col)``.
    scan_shape : tuple of int or None, optional
        Raster shape ``(ny, nx)`` with ``ny * nx == B``; ``None`` means
        ``(1, B)``. Default None.
    min_zone_sep_deg : float, optional
        Reliability ratio-test zone separation in degrees. Default 5.0.
    n_radial : int, optional
        Radii sampled per shell. Default 9.
    pattern_chunk_size : int or None, optional
        Maximum patterns processed together; within such a block the
        correlate takes smaller pattern blocks, the zones still whole, when
        the block with every zone exceeds ``max_working_bytes``. ``None``
        derives it from ``max_working_bytes`` (ring sampling plus
        correlate). Default None.
    zone_chunk_size : int or None, optional
        Maximum template zones correlated together; ``None`` keeps all zones
        together unless one pattern with every zone exceeds
        ``max_working_bytes``. Default None.
    max_working_bytes : int, optional
        Working-set budget in bytes; an explicit ``zone_chunk_size`` wins
        over it. Pattern blocks change a match only by float reassociation
        in the batched contraction (the last ulp); a run that fits the
        budget unchunked is unchanged. Default 2e9.

    Returns
    -------
    OrientationResult
        Per-pattern best match, score, reliability and phase index.
    """
    pattern_chunk_size = validate_chunk_size(pattern_chunk_size, "pattern_chunk_size")
    zone_chunk_size = validate_chunk_size(zone_chunk_size, "zone_chunk_size")
    max_working_bytes = validate_working_bytes(max_working_bytes)
    n = int(patterns.shape[0])
    shape = (1, n) if scan_shape is None else (int(scan_shape[0]), int(scan_shape[1]))
    rows = pattern_chunk_size
    if rows is None and plans:
        per = max(_dense_bytes_per_pattern(patterns, plan, n_radial) for plan in plans)
        rows = rows_for_budget(n, per, max_working_bytes)
    kwargs = {
        "center": center,
        "q_pixel": q_pixel,
        "min_zone_sep_deg": min_zone_sep_deg,
        "n_radial": n_radial,
        "zone_chunk_size": zone_chunk_size,
        "pattern_chunk_size": rows,
        "max_working_bytes": max_working_bytes,
    }
    if rows is not None and n > 0:
        # An explicit chunk is a fixed stride; a derived one is balanced.
        blocks = (
            [slice(i0, i0 + rows) for i0 in range(0, n, rows)]
            if pattern_chunk_size is not None
            else balanced_blocks(n, rows)
        )
        chunks = [_match_dense_block(patterns[b], plans, **kwargs) for b in blocks]
        result = _concatenate_results(chunks, shape)
    else:
        result = _match_dense_block(patterns, plans, **kwargs)
        result.scan_shape = shape
    logger.info("matched %d dense patterns against %d phase plan(s)", n, len(plans))
    return result


def _match_dense_block(
    patterns: Tensor,
    plans: list[OrientationPlan],
    *,
    center: tuple[float, float],
    q_pixel: float | tuple[float, float],
    min_zone_sep_deg: float,
    n_radial: int,
    zone_chunk_size: int | None,
    pattern_chunk_size: int | None,
    max_working_bytes: int,
) -> OrientationResult:
    """Match one block of dense patterns; the scan shape is ``(1, B)``."""
    n = int(patterns.shape[0])
    all_q, all_c, all_r, all_m = [], [], [], []
    for plan in plans:
        x = dense_pattern_harmonics(
            patterns,
            center=center,
            q_pixel=q_pixel,
            q_shells=plan.q_shells,
            n_gamma=plan.n_gamma,
            delta=plan.delta,
            omega=plan.omega,
            n_radial=n_radial,
        )
        q, c, r, m = _match_harmonics(
            x,
            plan,
            min_zone_sep_deg=min_zone_sep_deg,
            zone_chunk_size=zone_chunk_size,
            pattern_chunk_size=pattern_chunk_size,
            max_working_bytes=max_working_bytes,
        )
        all_q.append(q)
        all_c.append(c)
        all_r.append(r)
        all_m.append(m)
    corr = torch.stack(all_c, dim=1)
    best_phase = first_argmax(corr)
    bidx = torch.arange(n, device=corr.device)
    return OrientationResult(
        quats=torch.stack(all_q, dim=1)[bidx, best_phase][:, None, :],
        corr=corr[bidx, best_phase][:, None],
        reliability=torch.stack(all_r, dim=1)[bidx, best_phase],
        phase_id=best_phase[:, None],
        mirror=torch.stack(all_m, dim=1)[bidx, best_phase][:, None],
        scan_shape=(1, n),
    )

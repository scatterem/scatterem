"""Private bounded-memory reducers for ACOM matching."""

from __future__ import annotations

from numbers import Integral

import torch
from torch import Tensor

from .harmonics import two_sided_norm
from .plan import OrientationPlan

# Two scores that agree to within this relative slack are a TIE, and every
# tie in this module resolves to the lowest index: the lowest zone, the
# lowest phase, the lowest gamma bin, and the unmirrored branch. Chunking
# contracts the same sums in differently shaped einsums, which agree only to
# the last few ulps, so an exact comparison would let the chunk size -- not
# the physics -- decide which of two equal candidates comes back.
TIE_RTOL = 32.0 * torch.finfo(torch.float32).eps

# The working-set budget every bounded ACOM stage defaults to, in bytes.
DEFAULT_MAX_WORKING_BYTES = 2_000_000_000


def tie_tolerance(scores: Tensor) -> Tensor:
    """Per-row absolute slack below which two scores along ``dim=-1`` tie."""
    return TIE_RTOL * scores.abs().amax(dim=-1, keepdim=True)


def first_argmax(scores: Tensor) -> Tensor:
    """Argmax along ``dim=-1`` resolving near-ties to the lowest index.

    ``torch.argmax`` promises no particular winner among equal entries, and
    the entries here are only equal to within float noise anyway. This picks
    the lowest index whose score is within :func:`tie_tolerance` of the
    maximum, which is stable under any reassociation of the contraction.
    """
    within = scores >= scores.amax(dim=-1, keepdim=True) - tie_tolerance(scores)
    idx = torch.arange(scores.shape[-1], device=scores.device).expand_as(scores)
    return torch.where(within, idx, torch.full_like(idx, scores.shape[-1])).amin(dim=-1)


def validate_chunk_size(value: int | None, name: str) -> int | None:
    """Validate one optional positive chunk-size argument."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer or None")
    return value


def validate_working_bytes(value: int) -> int:
    """Validate a ``max_working_bytes`` budget: a positive integer."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError("max_working_bytes must be a positive integer")
    return int(value)


def rows_for_budget(n: int, bytes_per_row: int, max_working_bytes: int) -> int | None:
    """Largest balanced row block that keeps ``rows * bytes_per_row`` in the budget.

    ``None`` when all ``n`` rows fit at once (the unchunked path); otherwise
    iterate the rows with :func:`balanced_blocks` of the returned size.
    """
    per = max(int(bytes_per_row), 1)
    if n * per <= max_working_bytes:
        return None
    return balanced_chunk(n, max_working_bytes // per)


def correlate_bytes_per_pair(n_gamma: int, dtype: torch.dtype) -> int:
    """Estimated working bytes of one (pattern, zone) pair in the correlate step.

    Per pair the full-zone path holds the direct and mirrored correlograms
    ``c`` and ``cm`` and their stacked copy (``4 G`` reals), one ``irfft``
    output before its scaling (``G``), and the complex contractions ``ct``
    and ``ctm`` (``2 * 2K`` reals, ``K = G // 2 + 1``), all in the real dtype
    of the coefficients ``dtype``.
    """
    real = torch.empty((), dtype=dtype).real.dtype
    itemsize = torch.empty((), dtype=real).element_size()
    return (5 * n_gamma + 4 * (n_gamma // 2 + 1)) * itemsize


def balanced_chunk(n: int, fit: int) -> int:
    """Largest block of :func:`balanced_blocks` ``(n, fit)``: ``ceil(n / blocks)``.

    ``blocks = ceil(n / fit)`` is the fewest blocks of ``<= fit`` rows, so the
    result never exceeds ``fit`` (nor ``max(n, 1)``).
    """
    fit = max(int(fit), 1)
    blocks = -(-n // fit)
    return max(-(-n // max(blocks, 1)), 1)


def balanced_blocks(n: int, fit: int) -> list[slice]:
    """Cover ``range(n)`` with the fewest contiguous blocks of ``<= fit`` rows.

    The ``ceil(n / fit)`` blocks have ``floor`` or ``ceil`` of ``n / blocks``
    rows each, the larger ones first (the :func:`torch.tensor_split` layout),
    so no block is more than one row smaller than another: a contraction over
    one or two rows can take a different BLAS kernel than over many (and so
    differ in the last ulp). At least one block, empty for ``n == 0``, so a
    caller's concatenation always has a part.
    """
    fit = max(int(fit), 1)
    blocks = max(-(-n // fit), 1)
    size, extra = divmod(n, blocks)
    starts = [i * size + min(i, extra) for i in range(blocks + 1)]
    return [slice(a, b) for a, b in zip(starts[:-1], starts[1:], strict=True)]


def correlate_chunks(
    n_patterns: int,
    n_zones: int,
    bytes_per_pair: int,
    max_working_bytes: int,
    *,
    pattern_chunk_size: int | None = None,
    zone_chunk_size: int | None = None,
) -> tuple[int | None, int | None]:
    """Resolve ``(pattern_chunk, zone_chunk)`` for one correlate; ``None`` = all.

    ``None`` sizes are derived so that ``patterns * zones * bytes_per_pair``
    fits ``max_working_bytes``. The zones stay whole (the unchunked
    contraction) and the largest pattern block that fits is taken; the zones
    are streamed, one pattern at a time, only when even one pattern with
    every zone does not fit, or when ``zone_chunk_size`` is given. An
    explicit ``zone_chunk_size`` is returned unchanged; an explicit
    ``pattern_chunk_size`` is an upper bound: it is returned when that block
    with every zone fits, and otherwise replaced by a smaller derived block,
    the zones still whole. A derived pattern size is :func:`balanced_chunk`,
    to be iterated with :func:`balanced_blocks`.

    Pattern blocks change a result only by float reassociation in the
    batched contraction (the last ulp); zone streaming chooses the winner
    over all zones with the same :data:`TIE_RTOL` rule. Unchunked runs are
    unchanged, so this is a memory decision only.
    """
    budget = max(int(max_working_bytes), 1)
    per = max(int(bytes_per_pair), 1)
    n, z = max(int(n_patterns), 1), max(int(n_zones), 1)
    if pattern_chunk_size is not None and zone_chunk_size is not None:
        return pattern_chunk_size, zone_chunk_size
    if zone_chunk_size is not None:
        fit = budget // (min(zone_chunk_size, z) * per)
        return (None if fit >= n else balanced_chunk(n, fit)), zone_chunk_size
    if pattern_chunk_size is not None:
        if min(pattern_chunk_size, n) * z * per <= budget:
            return pattern_chunk_size, None
        # The explicit block is too large for the budget: fall through to a
        # smaller derived pattern block (it is < pattern_chunk_size here).
    if n * z * per <= budget:
        return None, None
    if z * per <= budget:
        return balanced_chunk(n, budget // (z * per)), None
    return 1, max(budget // per, 1)


def correlate_unscaled(
    x: Tensor, coeffs: Tensor, n_gamma: int
) -> tuple[Tensor, Tensor]:
    """Return the correlograms of :func:`correlate_coefficients` before the scale.

    Here ``irfft`` applies ``1/n_gamma``. Rounding is monotone, so a maximum
    taken here and then multiplied by ``n_gamma`` equals, bit for bit, the
    maximum of that product.
    """
    ct = torch.einsum("zsk,bsk->bzk", coeffs, x)
    c = torch.fft.irfft(ct, n=n_gamma, dim=-1)
    ctm = torch.einsum("zsk,bsk->bzk", coeffs, torch.conj(x))
    cm = torch.fft.irfft(ctm, n=n_gamma, dim=-1)
    return c, cm


def correlate_coefficients(
    x: Tensor, coeffs: Tensor, n_gamma: int
) -> tuple[Tensor, Tensor]:
    """Correlate normalized pattern harmonics with one contiguous zone block.

    The ``irfft`` uses ``norm="forward"`` (no ``1/n_gamma``), the same scale as
    :func:`._matching_math.correlate_coefficients_gbz` of the unchunked match.
    With a ``1/n_gamma`` and then ``* n_gamma`` the values differ by rounding,
    and on some CPUs a proposal then is not bit-equal to the legacy match.
    """
    ct = torch.einsum("zsk,bsk->bzk", coeffs, x)
    c = torch.fft.irfft(ct, n=n_gamma, dim=-1, norm="forward")
    ctm = torch.einsum("zsk,bsk->bzk", coeffs, torch.conj(x))
    cm = torch.fft.irfft(ctm, n=n_gamma, dim=-1, norm="forward")
    return c, cm


def stream_zone_correlations(
    x: Tensor, plan: OrientationPlan, zone_chunk_size: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return per-zone scores and the winning angle trace using zone blocks.

    The zone blocks only fill the per-zone scores. The winner is then chosen
    over all zones at once with :func:`first_argmax`, the same rule as the
    unchunked path. A running comparison block by block is not the same:
    near-equality is not transitive, so with chained near-ties the winner
    would depend on ``zone_chunk_size``. The angle trace of the winning zone
    is then correlated again, one zone per pattern.
    """
    x = x / two_sided_norm(x).clamp_min(1e-20)[:, None, None]
    coeffs = plan.coeffs.to(x.device)
    n, n_zones = x.shape[0], coeffs.shape[0]
    direct = torch.empty(n, n_zones, dtype=x.real.dtype, device=x.device)
    mirror = torch.empty_like(direct)
    for z0 in range(0, n_zones, zone_chunk_size):
        z1 = min(z0 + zone_chunk_size, n_zones)
        c, cm = correlate_coefficients(x, coeffs[z0:z1], plan.n_gamma)
        direct[:, z0:z1] = c.amax(dim=-1)
        mirror[:, z0:z1] = cm.amax(dim=-1)
    per_zone = torch.maximum(direct, mirror)
    best_zone = first_argmax(per_zone)
    bidx = torch.arange(n, device=x.device)
    best_mirror = first_argmax(
        torch.stack([direct[bidx, best_zone], mirror[bidx, best_zone]], dim=-1)
    )
    # one zone per pattern: (B, S, K) against (B, S, K), the same size as x
    zone_coeffs = coeffs[best_zone]
    trace_x = torch.where(best_mirror.bool()[:, None, None], torch.conj(x), x)
    ct = torch.einsum("bsk,bsk->bk", zone_coeffs, trace_x)
    best_cg = torch.fft.irfft(ct, n=plan.n_gamma, dim=-1, norm="forward")
    return per_zone, best_zone, best_mirror, best_cg

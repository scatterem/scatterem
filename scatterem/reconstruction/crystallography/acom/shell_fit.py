"""Re-read every shell of a reciprocal pixel-size fit against its phase.

:func:`check_shell_calibration` reads the strongest ring. When that shell has a
close neighbour (fcc 111 and 200 are 15% apart) its window is narrower than a
broad measured ring, and the check is inconclusive and fails closed.
:func:`check_shell_fit` reads every shell that :func:`fit_pixel_size` used in
the same way. The fit's own residuals cannot serve: its scale is fitted to
them, so they only test how well the shell ratios agree. The re-read judges
only shells whose ring leaves room in its window, and adds the fraction of
disks that no used shell explains, which is what a scale alias that drops some
rings leaves behind. Broad rings give no room on any shell, and the check is
then inconclusive too.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .alignment import PixelSizeFit
from .calibration import _read_ring

__all__ = ["ShellFitCheck", "check_shell_fit"]


@dataclass(frozen=True)
class ShellFitCheck:
    """Every shell of a pixel-size fit, read again in its own window.

    Parameters
    ----------
    shells : tuple of float
        Theoretical radii, in 1/Angstrom, of the shells the fit used.
    relative_errors : tuple of float
        ``median / theoretical - 1`` per shell, read at the fitted scale in a
        window of half the gap to the nearest candidate shell (at most 8% of
        the radius); ``nan`` when the window holds too few disks.
    room : tuple of float
        Largest fractional error each shell can show (``max_detectable`` of
        :class:`CalibrationCheck`); ``nan`` where nothing was read.
    unexplained : float
        Fraction of the disks between the innermost candidate shell and the
        outermost used shell that no used shell's window holds. The range
        starts low enough to hold the innermost ring under the alias that maps
        the second shell onto the first (Au: 200 onto 111).
    tolerance : float
        Largest accepted absolute relative error.
    conclusive : bool
        Whether the check has a verdict: at least ``min_shells`` shells have
        ``room > tolerance``, or the check failed (a shell with that room is
        off by more than ``tolerance``, or ``unexplained`` is above
        ``max_unexplained``). A failure needs no quorum of shells.
    ok : bool
        ``conclusive``, every readable shell within ``tolerance``, and
        ``unexplained`` at most ``max_unexplained``. Inconclusive fails closed.
    """

    shells: tuple[float, ...]
    relative_errors: tuple[float, ...]
    room: tuple[float, ...]
    unexplained: float
    tolerance: float
    conclusive: bool
    ok: bool


def _half_widths(shells: np.ndarray) -> np.ndarray:
    """Read half-window of every sorted shell: half the nearest gap, at most 8%."""
    gap = np.full(len(shells), np.inf)
    if len(shells) > 1:
        d = np.diff(shells)
        gap[:-1] = d
        gap[1:] = np.minimum(gap[1:], d)
    return np.minimum(0.5 * gap, 0.08 * shells)


def check_shell_fit(
    fit: PixelSizeFit,
    radii_px: Any,
    shell_radii: Sequence[float],
    *,
    tolerance: float = 0.01,
    min_shells: int = 3,
    max_unexplained: float = 0.25,
    min_disks: int = 50,
) -> ShellFitCheck:
    """Re-read every shell of a pixel-size fit and test what the fit cannot.

    :func:`fit_pixel_size` reports the median radius of each used shell, but
    its scale is the least-squares fit to those same medians, read in windows
    narrower than a broad ring: a uniform scale error is absorbed, and the
    residuals only say how well the shell *ratios* agree. This check reads
    each shell again in an independent window (as :func:`check_shell_calibration`
    does for one shell) and judges a shell only when its ring leaves room in
    that window to show an error of ``tolerance``. It also counts the disks
    that no used shell explains: a scale alias maps some strong rings onto
    other shells and leaves the rest (for Au at ``2/sqrt(3)``, the 111 ring)
    between shells, where the fit simply drops them.

    Parameters
    ----------
    fit : PixelSizeFit
        From :func:`fit_pixel_size`.
    radii_px : array_like
        The disk radii in pixels that were passed to :func:`fit_pixel_size`.
    shell_radii : sequence of float
        The candidate shell radii (1/Angstrom) passed to :func:`fit_pixel_size`.
    tolerance : float, optional
        Largest accepted ``|median / theoretical - 1|``. Default 0.01.
    min_shells : int, optional
        Shells with room to show ``tolerance`` needed for a verdict. Default 3.
    max_unexplained : float, optional
        Largest accepted fraction of unexplained disks. Default 0.25: on the
        Au film of record the fitted scale leaves 0.12 unexplained and the
        ``2/sqrt(3)`` alias 0.39.
    min_disks : int, optional
        Disks a shell's window must hold to be read. Default 50.

    Returns
    -------
    ShellFitCheck
        Per-shell readings and the verdict.

    Raises
    ------
    ValueError
        If ``tolerance`` is not positive and finite, ``max_unexplained`` is
        outside ``[0, 1]``, or ``shell_radii`` is empty.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(f"tolerance must be positive and finite, got {tolerance!r}")
    if not 0.0 <= max_unexplained <= 1.0:
        raise ValueError(f"max_unexplained must be in [0, 1], got {max_unexplained}")
    candidates = np.unique(np.asarray(list(shell_radii), dtype=np.float64))
    candidates = candidates[candidates > 0]
    if candidates.size == 0:
        raise ValueError("shell_radii is empty")
    half_all = _half_widths(candidates)
    q = np.asarray(radii_px, dtype=np.float64).ravel() * fit.dk
    used = np.asarray(fit.shells, dtype=np.float64)
    half = half_all[np.abs(candidates[None, :] - used[:, None]).argmin(axis=1)]
    errors: list[float] = []
    room: list[float] = []
    for shell, hw in zip(used, half, strict=True):
        ring = q[np.abs(q - shell) < hw]
        if ring.size < min_disks:
            errors.append(math.nan)
            room.append(math.nan)
            continue
        scale, _, detectable = _read_ring(
            torch.as_tensor(ring), shell_q=float(shell), half_width=float(hw)
        )
        errors.append(scale - 1.0)
        room.append(detectable)
    readable = [e for e, r in zip(errors, room, strict=True) if r > tolerance]
    unexplained = math.nan
    if used.size:
        lo = candidates[0] - half_all[0]
        if candidates.size > 1:
            # under the alias that maps the second shell onto the first, the
            # first ring sits at candidates[0] ** 2 / candidates[1]: count it
            lo *= candidates[0] / candidates[1]
        hi = used[-1] + half[-1]
        inside = q[(q >= lo) & (q < hi)]
        if inside.size:
            near = (np.abs(inside[:, None] - used[None, :]) < half[None, :]).any(axis=1)
            unexplained = float(1.0 - near.mean())
    # one readable shell off by more than tolerance, or too many unexplained
    # disks, is a failure whatever the number of readable shells
    failed = any(abs(e) > tolerance for e in readable) or unexplained > max_unexplained
    conclusive = failed or len(readable) >= min_shells
    ok = conclusive and not failed and unexplained <= max_unexplained
    return ShellFitCheck(
        shells=tuple(float(v) for v in used),
        relative_errors=tuple(errors),
        room=tuple(room),
        unexplained=unexplained,
        tolerance=float(tolerance),
        conclusive=conclusive,
        ok=ok,
    )

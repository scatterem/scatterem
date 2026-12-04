"""Pole figures of ACOM results.

:func:`plot_pole_figure` draws the density of one direction family in the
sample frame, seen down sample ``z`` (the beam) on the Lambert equal-area
projection, in m.r.d. on a log colour scale. The density comes from
:func:`scatterem.crystal.pole_figure.pole_figure`; this module selects the
orientations of a match result and draws them with matplotlib.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from scatterem.crystal.pole_figure import pole_figure
from scatterem.crystal.symmetry import laue_group

from .ipf import _bool_numpy, _matched, _new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from scatterem.reconstruction.crystallography.acom._result import (
        OrientationResult,
    )

__all__ = ["plot_pole_figure"]


def _family_name(direction, point_group: str) -> str:
    """``<111>`` for integer components of a cubic group, else the vector.

    Cartesian components equal Miller indices only in a cubic cell.
    """
    d = [float(c) for c in torch.as_tensor(direction).reshape(-1).tolist()]
    cubic = point_group in ("m-3", "m-3m")
    if cubic and all(c == round(c) for c in d) and all(abs(c) < 10 for c in d):
        return "<" + "".join(f"{int(c)}" if c >= 0 else f"-{int(-c)}" for c in d) + ">"
    return "(" + ", ".join(f"{c:g}" for c in d) + ") Cartesian"


def _phase_keep(orientations: Any, phase: int | None) -> np.ndarray | None:
    """Positions of one phase; refuse a silent mix of phases."""
    if not hasattr(orientations, "phase_id"):
        if phase is not None:
            raise ValueError("phase applies to a match result only")
        return None
    pid = orientations.phase_id
    pid = (pid[:, 0] if pid.ndim == 2 else pid).detach().cpu().numpy()
    if phase is not None:
        return pid == phase
    if len(np.unique(pid[pid >= 0])) > 1:
        raise ValueError(
            "the match result holds several phases; pass phase= to choose one"
        )
    return None


def _selected(
    orientations: Any, mask: Any, min_corr: float, phase: int | None, weights: Any
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Best-match quaternions ``(N, 4)`` of the trusted positions, with weights."""
    if hasattr(orientations, "quats") and hasattr(orientations, "scan_shape"):
        q = orientations.quats
        q = q[:, 0] if q.ndim == 3 else q
    else:
        q = torch.as_tensor(orientations).reshape(-1, 4)
    keep = _matched(orientations, min_corr)
    one = _phase_keep(orientations, phase)
    if one is not None:
        keep = one if keep is None else keep & one
    if mask is not None:
        user = _bool_numpy(mask).reshape(-1)
        if user.shape[0] != q.shape[0]:
            raise ValueError(
                f"mask has {user.shape[0]} positions, the orientations {q.shape[0]}"
            )
        keep = user if keep is None else keep & user
    w = None
    if weights is not None:
        w = torch.as_tensor(weights, dtype=torch.float64).reshape(-1)
        if w.shape[0] != q.shape[0]:
            raise ValueError(
                f"weights has {w.shape[0]} positions, the orientations {q.shape[0]}"
            )
    if keep is not None:
        sel = torch.as_tensor(keep)
        q = q[sel.to(q.device)]
        w = None if w is None else w[sel]
    if q.shape[0] == 0:
        raise ValueError("no orientation is left after the mask and min_corr")
    return q, w


def _draw_frame(ax: Axes, circles_deg) -> None:
    """Hemisphere outline, sample axes and circles of constant polar angle."""
    t = np.linspace(0.0, 2.0 * np.pi, 400)
    r0 = math.sqrt(2.0)
    ax.plot(r0 * np.cos(t), r0 * np.sin(t), color="k", lw=0.8)
    for chi in circles_deg:
        r = 2.0 * math.sin(math.radians(chi) / 2.0)
        ax.plot(r * np.cos(t), r * np.sin(t), color="w", lw=0.6, ls="--")
        ax.text(
            0.0, -r - 0.04, f"{chi:g}°", color="w", ha="center", va="top", fontsize=7
        )
    ax.text(r0 + 0.05, 0.0, "X", ha="left", va="center")
    ax.text(0.0, r0 + 0.05, "Y", ha="center", va="bottom")
    ax.set_xlim(-r0 - 0.2, r0 + 0.2)
    ax.set_ylim(-r0 - 0.2, r0 + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_pole_figure(
    orientations: OrientationResult | Any,
    point_group: str,
    direction=(1.0, 1.0, 1.0),
    *,
    mask: Any = None,
    min_corr: float = 0.0,
    phase: int | None = None,
    weights: Any = None,
    n_bins: int = 181,
    sigma_deg: float = 1.0,
    circles_deg=(),
    vmin: float = 0.1,
    vmax: float | None = None,
    log: bool = True,
    cmap: str = "viridis",
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Plot the pole figure of a direction family, with its m.r.d. colour bar.

    Parameters
    ----------
    orientations : OrientationResult or array_like
        A match result (its best match per pattern is used) or quaternions
        ``(w, x, y, z)``, crystal to sample, of shape ``(..., 4)``.
    point_group : str
        Laue group of the phase, as for
        :func:`~scatterem.crystal.symmetry.laue_group`.
    direction : sequence of float, optional
        One member of the family, Cartesian crystal frame; for planes of a
        non-cubic phase pass the plane normal. Default ``(1, 1, 1)``.
    mask : array_like of bool, optional
        ``True`` where the orientation is trusted, one value per position.
        For a match result it is combined with the vacuum mask below.
    min_corr : float, optional
        For a match result only: positions whose best correlation is not
        above this, or whose phase index is negative, are left out, as in
        :func:`plot_orientation_map`. Default 0.0.
    phase : int, optional
        For a match result only: keep the positions whose best match is this
        phase index (into the plan list). Required when the result holds more
        than one phase, so that one Laue group is not applied to several.
    weights : array_like, optional
        Weight per position (all positions, before any selection), for
        example its area. Default: equal.
    n_bins : int, optional
        Cells per axis, as for
        :func:`~scatterem.crystal.pole_figure.pole_figure`. Default 181.
    sigma_deg : float, optional
        Gaussian smoothing in degrees; 0 for the plain histogram. Default 1.0.
    circles_deg : sequence of float, optional
        Polar angles from sample ``z`` to mark with dashed circles, for
        example ``(70.53,)`` for the second ring of a ``<111>`` fibre.
    vmin, vmax : float, optional
        Colour range in m.r.d.; ``vmax`` defaults to the maximum. Densities
        below ``vmin`` are drawn at ``vmin``. Default ``vmin`` 0.1.
    log : bool, optional
        Logarithmic colour scale. Default True.
    cmap : str, optional
        Matplotlib colour map. Default ``"viridis"``.
    title : str, optional
        Axes title; default ``"<uvw> pole figure"`` for a cubic group, else
        the Cartesian components.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is made when omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure holding the pole figure and its colour bar.

    Raises
    ------
    ValueError
        If ``mask`` or ``weights`` does not have one value per position,
        a match result holds several phases and ``phase`` is not given,
        ``phase`` is given for plain quaternions, nothing is left after the
        selection, or an argument of
        :func:`~scatterem.crystal.pole_figure.pole_figure` is invalid.
    """
    from matplotlib.colors import LogNorm, Normalize

    q, w = _selected(orientations, mask, min_corr, phase, weights)
    ops = laue_group(point_group).to(q.device)
    pf = pole_figure(q, direction, ops, n_bins=n_bins, sigma_deg=sigma_deg, weights=w)
    mrd = pf.mrd.cpu().numpy()
    top = float(np.nanmax(mrd)) if vmax is None else vmax
    shown = np.ma.masked_invalid(np.clip(mrd, vmin, None))
    norm = LogNorm(vmin, max(top, vmin * 1.01)) if log else Normalize(vmin, top)
    if ax is None:
        ax = _new_axes((4.2, 3.6))
    c = pf.centers.cpu().numpy()
    im = ax.pcolormesh(
        c, c, shown, norm=norm, cmap=cmap, shading="auto", rasterized=True
    )
    _draw_frame(ax, circles_deg)
    ax.set_title(title or f"{_family_name(direction, point_group)} pole figure")
    fig = ax.get_figure(root=True)
    assert fig is not None  # an Axes drawn into always belongs to a figure
    fig.colorbar(im, ax=ax, shrink=0.8, label="m.r.d.")
    return fig

"""Default figure and frames for ACOM orientation results (scatterem.vis.show)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from scatterem.crystal.ipf import ipf_colors
from scatterem.reconstruction.crystallography.acom.ipf import (
    _matched,
    plot_orientation_map,
)
from scatterem.vis._display_input import _to_numpy
from scatterem.vis.show import FigureContext, FrameSource, Panel
from scatterem.vis.show import _panels as P
from scatterem.vis.show._animate import check_axis

HINT = 'pass point_group= (for example "m-3m") to draw the IPF map'
DIRECTIONS = {"IPF-X": (1, 0, 0), "IPF-Y": (0, 1, 0), "IPF-Z": (0, 0, 1)}


def _shrink_key_text(ax) -> None:
    """Paper style: the IPF key's fixed 8-9 pt text becomes 6-7 pt."""
    for key in ax.child_axes:
        key.title.set_fontsize(7.0)
        for text in key.texts:
            text.set_fontsize(6.0)


def _ipf_panel(result: Any, ctx: FigureContext) -> Panel:
    group = ctx.opts.get("point_group")
    if group is None:
        warnings.warn(HINT, UserWarning, stacklevel=2)
        return Panel("ipf", lambda ax, c: P.note(ax, HINT, ctx=c), "")
    paper = ctx.style == "paper"

    def draw(ax, c):
        plot_orientation_map(result, group, ax=ax, title="IPF-Z")
        ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
        if paper:
            ax.set_title("")
            _shrink_key_text(ax)

    return Panel("ipf", draw, "IPF-Z")


def _sampling(result: Any, ctx: FigureContext):
    """``sampling=`` if given, else the scan step the run's provenance kept."""
    explicit = ctx.opts.get("sampling")
    if explicit is not None:
        return explicit
    meta = getattr(getattr(result, "provenance", None), "meta", None)
    return P.real_space_sampling(meta)


def panels(result: Any, ctx: FigureContext) -> list[Panel]:
    """IPF-Z map with key, reliability (or correlation), phase map, valid mask."""
    ny, nx = result.scan_shape
    sampling = _sampling(result, ctx)
    if result.reliability is not None:
        quality, quality_title = result.reliability_map(), "reliability"
    else:
        quality, quality_title = result.corr_map(), "correlation"
    phase = _to_numpy(result.phase_id[:, 0]).reshape(ny, nx)
    valid = _to_numpy(result.valid[:, 0]).reshape(ny, nx).astype(float)

    def image(array, role):
        return lambda ax, c: P.image(ax, array, ctx=c, role=role, sampling=sampling)

    return [
        _ipf_panel(result, ctx),
        Panel("quality", image(quality, "uncertainty"), quality_title),
        Panel("phase", image(phase, "labels"), "phase"),
        Panel("valid", image(valid, "labels"), "valid"),
    ]


def frames(result: Any, axis: str | None, ctx: FigureContext) -> FrameSource:
    """IPF colour maps along X, Y and Z, black where no match was kept.

    The mask is the static map's (``plot_orientation_map`` with
    ``min_corr=0``): vacuum and padded positions do not get a colour.
    """
    name = check_axis(axis, ("IPF direction",))
    group = ctx.opts.get("point_group")
    if group is None:
        raise TypeError(HINT)
    ny, nx = result.scan_shape
    quats = _to_numpy(result.quats[:, 0])
    keep = _matched(result, 0.0)
    maps = []
    for d in DIRECTIONS.values():
        rgb = np.array(ipf_colors(quats, group, d)).reshape(ny, nx, 3)
        if keep is not None:
            rgb[~keep.reshape(ny, nx)] = 0.0
        maps.append(rgb)
    return FrameSource(
        maps,
        axis=name,
        role=None,
        sampling=_sampling(result, ctx),
        labels=list(DIRECTIONS),
    )

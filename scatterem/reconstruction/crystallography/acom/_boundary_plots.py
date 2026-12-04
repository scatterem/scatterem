"""Plots of grain boundaries: the boundary map and length-weighted distributions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from scatterem.crystal.ipf import ipf_colors

from .ipf import _new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .grain_boundaries import BoundaryTable

_COLUMNS = {
    "misorientation": ("misorientation_deg", "misorientation (deg)"),
    "twist": ("twist_deg", "twist about the fibre (deg)"),
    "axis_angle": ("axis_angle_deg", "fibre-axis angle (deg)"),
}


def _edge_segments(lab: NDArray) -> tuple[NDArray, NDArray]:
    """Pixel-edge segments between different labels and their label pairs."""
    segs, pairs = [], []
    for axis in (1, 0):  # neighbours along x, then along y
        a = lab[:, :-1] if axis == 1 else lab[:-1, :]
        b = lab[:, 1:] if axis == 1 else lab[1:, :]
        m = (a != b) & (a >= 0) & (b >= 0)
        y, x = np.nonzero(m)
        if axis == 1:  # vertical edge at x + 0.5
            s = np.stack(
                [np.stack([x + 0.5, y - 0.5], 1), np.stack([x + 0.5, y + 0.5], 1)], 1
            )
        else:  # horizontal edge at y + 0.5
            s = np.stack(
                [np.stack([x - 0.5, y + 0.5], 1), np.stack([x + 0.5, y + 0.5], 1)], 1
            )
        segs.append(s)
        pairs.append(np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 1))
    return np.concatenate(segs), np.concatenate(pairs).astype(np.int64)


def _row_values(table: BoundaryTable, values: str | Any) -> tuple[NDArray, str]:
    if isinstance(values, str):
        if values not in _COLUMNS:
            raise ValueError(f"values must be one of {sorted(_COLUMNS)} or an array")
        attr, label = _COLUMNS[values]
        col = getattr(table, attr)
        if col is None:
            raise ValueError(f"the table has no {attr}: build it with a FibreBoundary")
        return np.asarray(col, np.float64), label
    v = np.asarray(values, np.float64).ravel()
    if v.shape != (len(table.pairs),):
        raise ValueError(
            f"values must have one entry per boundary ({len(table.pairs)})"
        )
    return v, "value"


def plot_boundary_map(
    labels: NDArray[np.integer],
    table: BoundaryTable,
    values: str | Any = "misorientation",
    *,
    orientations: Any = None,
    point_group: str | None = None,
    cmap: str = "plasma",
    vmin: float | None = None,
    vmax: float | None = None,
    linewidth: float = 1.5,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Draw the grain boundaries of a label map, coloured by a boundary value.

    Boundaries in ``table`` are coloured by ``values``; other label changes
    (for example next to grains below ``min_area``) and non-finite values
    (twists across polarities) are drawn thin and grey. The background is
    the IPF-Z map (dimmed) when ``orientations`` and ``point_group`` are
    given, else the grains in light grey.

    Parameters
    ----------
    labels : numpy.ndarray
        Grain labels, shape ``(ny, nx)``; negative is background.
    table : BoundaryTable
        From :func:`boundary_table` on the same labels.
    values : str or array_like, optional
        ``"misorientation"``, ``"twist"``, ``"axis_angle"`` or one value per
        row of ``table``. Default ``"misorientation"``.
    orientations : array_like, optional
        Quaternions ``(ny, nx, 4)`` or ``(ny * nx, 4)`` for the background.
    point_group : str, optional
        Laue group for the IPF background.
    cmap : str, optional
        Colour map of the boundary values. Default ``"plasma"``.
    vmin, vmax : float, optional
        Colour range; defaults to the finite range of the values.
    linewidth : float, optional
        Width of the coloured boundaries. Default 1.5.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is made when omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure holding the map and the colour bar.

    Raises
    ------
    ValueError
        If ``values`` names a column the table does not have or does not
        have one entry per boundary.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    lab = np.asarray(labels)
    v, label = _row_values(table, values)
    segs, seg_pairs = _edge_segments(lab)
    ny, nx = lab.shape
    key = table.pairs[:, 0] * (int(lab.max()) + 1) + table.pairs[:, 1]
    skey = seg_pairs[:, 0] * (int(lab.max()) + 1) + seg_pairs[:, 1]
    pos = np.clip(np.searchsorted(key, skey), 0, max(len(key) - 1, 0))
    found = (key[pos] == skey) if len(key) else np.zeros(len(skey), bool)
    sv = np.where(found, v[pos] if len(v) else np.nan, np.nan)
    good = np.isfinite(sv)
    if ax is None:
        ax = _new_axes((7.0, 6.0 * ny / max(nx, 1) + 0.5))
    if orientations is not None and point_group is not None:
        q = torch.as_tensor(orientations).reshape(-1, 4)
        rgb = np.asarray(ipf_colors(q, point_group, (0.0, 0.0, 1.0))).reshape(ny, nx, 3)
        rgb[lab < 0] = 0.0
        ax.imshow(rgb, interpolation="nearest", alpha=0.45)  # dimmed under the lines
    else:
        ax.imshow(
            np.where(lab >= 0, 0.85, 1.0),
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
    ax.add_collection(
        LineCollection(list(segs[~good]), colors="0.5", linewidths=0.3 * linewidth)
    )
    fin = sv[good]
    lo = vmin if vmin is not None else (float(fin.min()) if fin.size else 0.0)
    hi = vmax if vmax is not None else (float(fin.max()) if fin.size else 1.0)
    lc = LineCollection(
        list(segs[good]),
        cmap=cmap,
        norm=Normalize(lo, max(hi, lo + 1e-9)),
        linewidths=linewidth,
    )
    lc.set_array(fin)
    ax.add_collection(lc)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(ny - 0.5, -0.5)
    ax.set_axis_off()
    ax.set_title(title or "grain boundaries")
    fig = ax.get_figure(root=True)
    assert fig is not None  # an Axes drawn into always belongs to a figure
    fig.colorbar(lc, ax=ax, shrink=0.8, label=label)
    return fig


def plot_boundary_distribution(
    values,
    *,
    value_range: tuple[float, float],
    bin_width: float = 2.0,
    weights=None,
    reference=None,
    reference_weights=None,
    markers: dict[str, float] | None = None,
    label: str = "measured",
    xlabel: str = "angle (deg)",
    ax: Axes | None = None,
) -> Figure:
    """Distribution of a boundary angle relative to uniform, 1 = uniform.

    The histogram is a density relative to the uniform distribution over
    ``value_range``, so a flat line at 1 means no preference. The range is
    half-open, ``(lo, hi]``, as in :func:`coincidence_excess`; values outside
    it and non-finite values are left out.

    Parameters
    ----------
    values : array_like
        Angles per boundary, for example ``BoundaryTable.twist_deg``.
    value_range : tuple of float
        ``(lo, hi)`` of the histogram.
    bin_width : float, optional
        Bin width; the last bin ends at ``hi``. Default 2.
    weights : array_like, optional
        Weight per value, for example ``BoundaryTable.length``. Default:
        each value counts once.
    reference, reference_weights : array_like, optional
        A second distribution drawn dashed, for example from
        :func:`shuffled_boundary_table`. ``reference_weights`` must be given
        exactly when ``weights`` is, so both curves are weighted alike.
    markers : dict of str to float, optional
        Named angles drawn as vertical lines, for example coincidence twists.
    label : str, optional
        Legend entry of ``values``. Default ``"measured"``.
    xlabel : str, optional
        Label of the x axis.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is made when omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure holding the distribution.

    Raises
    ------
    ValueError
        If the range is empty, ``bin_width`` is not positive, no weighted
        value lies in the range, or only one of ``weights`` and
        ``reference_weights`` is given for a reference.
    """
    lo, hi = float(value_range[0]), float(value_range[1])
    if not (hi > lo and bin_width > 0):
        raise ValueError("value_range must be (lo, hi) with lo < hi, and bin_width > 0")
    if reference is not None and (weights is None) != (reference_weights is None):
        raise ValueError(
            "give weights and reference_weights together, or neither, so that "
            "the measured and reference curves are weighted alike"
        )
    edges = np.arange(lo, hi + 1e-9, bin_width)
    if edges[-1] < hi:
        edges = np.append(edges, hi)

    def density(v, w) -> NDArray:
        v = np.asarray(v, np.float64).ravel()
        w = np.ones_like(v) if w is None else np.asarray(w, np.float64).ravel()
        ok = np.isfinite(v) & (v > lo)  # (lo, hi]: hi is kept by histogram
        h, _ = np.histogram(v[ok], edges, weights=w[ok])
        if not h.sum() > 0:
            raise ValueError("no weighted value lies in value_range")
        return h / h.sum() / np.diff(edges) * (hi - lo)

    if ax is None:
        ax = _new_axes((6.0, 3.5))
    ax.stairs(density(values, weights), edges, lw=1.8, label=label)
    if reference is not None:
        ax.stairs(
            density(reference, reference_weights),
            edges,
            lw=1.2,
            ls="--",
            color="0.4",
            label="reference",
        )
    ax.axhline(1.0, color="0.7", lw=0.8)
    for name, x in (markers or {}).items():
        ax.axvline(x, color="#C0392B", ls=":", lw=1.0)
        ax.text(
            x, 1.01, name, color="#C0392B", ha="center", va="bottom", fontsize=8,
            transform=ax.get_xaxis_transform(),
        )  # fmt: skip
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel)
    kind = "frequency" if weights is None else "weighted frequency"
    ax.set_ylabel(f"{kind} (1 = uniform)")
    ax.legend(frameon=False, fontsize=8)
    fig = ax.get_figure(root=True)
    assert fig is not None  # an Axes drawn into always belongs to a figure
    return fig

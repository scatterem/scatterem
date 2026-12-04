"""Inverse-pole-figure (IPF) orientation maps of ACOM results, with their colour key.

An orientation map is only readable next to the key that says which crystal
direction each colour stands for, so :func:`plot_orientation_map` always draws
the key; there is no switch to turn it off.

The colours, the sector of each Laue group and the key image come from
:mod:`scatterem.crystal.ipf` and :mod:`scatterem.crystal.fundamental`; this
module draws them with matplotlib.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

# The private aliases keep the drawing code below unchanged while the colour
# code lives in ``scatterem.crystal``; the plotting moves to ``vis`` later.
from scatterem.crystal.fundamental import sector_boundary as _boundary
from scatterem.crystal.fundamental import sector_corners as _corners
from scatterem.crystal.fundamental import sector_key as _canonical
from scatterem.crystal.ipf import corner_labels as _corner_labels
from scatterem.crystal.ipf import ipf_colors, ipf_key
from scatterem.rotation.sphere import stereographic as _stereo
from scatterem.utils.lazy_plotting import plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from scatterem.reconstruction.crystallography.acom._result import (
        OrientationResult,
    )

__all__ = ["plot_ipf_key", "plot_orientation_map"]


def plot_ipf_key(
    point_group: str,
    ax: Axes | None = None,
    *,
    gamma: float = 1.0,
    direction_name: str = "Z",
) -> Axes:
    """Draw the IPF colour key: the coloured fundamental region with its corners.

    Parameters
    ----------
    point_group : str
        Laue group, as for :func:`~scatterem.crystal.ipf.ipf_colors`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is made when omitted.
    gamma : float, optional
        Must match the ``gamma`` the map was coloured with. Default 1.0.
    direction_name : str, optional
        Sample-direction name for the title, for example ``"Z"``. Default
        ``"Z"``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the key.
    """
    key = _canonical(point_group)
    if ax is None:
        ax = _new_axes((3.2, 3.2))
    img, ext = ipf_key(key, gamma=gamma)
    ax.imshow(img, extent=ext, origin="lower", interpolation="bilinear")
    for arc in _boundary(key):
        p = _stereo(arc)
        ax.plot(p[:, 0], p[:, 1], color="k", lw=0.8)
    corners = _corners(key)
    if corners is not None:
        for c, lab in zip(corners, _corner_labels(key), strict=True):
            x, y = _stereo(c)
            ax.annotate(
                lab,
                (x, y),
                xytext=(0, -9 if c[2] > 0.99 else 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    else:
        x, y = _stereo(np.array([0.0, 0.0, 1.0]))
        ax.annotate(
            "[001]",
            (x, y),
            xytext=(0, -9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"IPF-{direction_name}  ({key})", fontsize=9, pad=16)
    return ax


def _new_axes(figsize: tuple[float, float]) -> Axes:
    """Axes of a new figure."""
    _, ax = plt.subplots(figsize=figsize)
    return ax


def _bool_numpy(x: Any) -> NDArray[np.bool_]:
    """A boolean array from any array_like, including GPU or grad tensors."""
    return torch.as_tensor(x).detach().cpu().numpy().astype(bool)


def _matched(orientations: Any, min_corr: float) -> NDArray[np.bool_] | None:
    """Positions of a match result that are not vacuum, flat; ``None`` for arrays.

    Vacuum is a best correlation not above ``min_corr``, or a negative phase
    index.
    """
    if not (hasattr(orientations, "corr") and hasattr(orientations, "phase_id")):
        return None
    corr, phase = orientations.corr, orientations.phase_id
    corr = corr[:, 0] if corr.ndim == 2 else corr
    phase = phase[:, 0] if phase.ndim == 2 else phase
    return _bool_numpy(corr > min_corr) & _bool_numpy(phase >= 0)


def _as_quats_and_shape(
    orientations: Any, scan_shape: tuple[int, int] | None
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Resolve an ``OrientationResult`` or a quaternion array to ``(N, 4)`` + shape."""
    if hasattr(orientations, "quats") and hasattr(orientations, "scan_shape"):
        q = orientations.quats
        q = q[:, 0] if q.ndim == 3 else q
        ny, nx = orientations.scan_shape
        return q, (int(ny), int(nx))
    q = torch.as_tensor(orientations)
    if q.ndim == 3 and scan_shape is None:  # (ny, nx, 4)
        return q.reshape(-1, 4), (q.shape[0], q.shape[1])
    if scan_shape is None:
        raise ValueError("scan_shape is required for a flat (N, 4) quaternion array")
    return q.reshape(-1, 4), (int(scan_shape[0]), int(scan_shape[1]))


def _direction_name(direction: tuple[float, float, float]) -> str:
    """``"X"``/``"Y"``/``"Z"`` for a lab axis, else the components."""
    axes = {(1.0, 0.0, 0.0): "X", (0.0, 1.0, 0.0): "Y", (0.0, 0.0, 1.0): "Z"}
    d = (float(direction[0]), float(direction[1]), float(direction[2]))
    return axes.get(d, "[" + ",".join(f"{c:g}" for c in d) + "]")


def plot_orientation_map(
    orientations: OrientationResult | Any,
    point_group: str,
    *,
    scan_shape: tuple[int, int] | None = None,
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    mask: Any = None,
    min_corr: float = 0.0,
    gamma: float = 1.0,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Plot an IPF-coloured orientation map **together with its colour key**.

    Parameters
    ----------
    orientations : OrientationResult or array_like
        A match result (its best match per pattern is used), quaternions of
        shape ``(ny, nx, 4)``, or ``(N, 4)`` with ``scan_shape``.
    point_group : str
        Laue group of the phase.
    scan_shape : tuple of int, optional
        ``(ny, nx)``; required only for a flat ``(N, 4)`` array.
    direction : tuple of float, optional
        Sample direction to colour by. Default ``(0, 0, 1)``.
    mask : array_like of bool, optional
        ``True`` where the orientation is trusted, in the scan shape or
        flattened; other positions are drawn black. For a match result it is
        combined with the vacuum mask below.
    min_corr : float, optional
        For a match result only: positions whose best correlation is not above
        this, or whose phase index is negative, are vacuum and drawn black.
        Default 0.0.
    gamma : float, optional
        Exponent on the corner weights, shared by map and key. Default 1.0.
    title : str, optional
        Title of the map axes.
    ax : matplotlib.axes.Axes, optional
        Axes for the map. The key is drawn in an inset of it, so a map always
        carries its key.

    Returns
    -------
    matplotlib.figure.Figure
        The figure holding the map and the key.
    """
    q, shape = _as_quats_and_shape(orientations, scan_shape)
    rgb = ipf_colors(q, point_group, direction, gamma=gamma).reshape(*shape, 3)
    keep = _matched(orientations, min_corr)
    if mask is not None:
        user = _bool_numpy(mask).reshape(-1)
        keep = user if keep is None else keep & user
    if keep is not None:
        rgb[~keep.reshape(shape)] = 0.0
    if ax is None:
        ax = _new_axes((7.5, 6.5))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(title or "IPF orientation map")
    name = _direction_name(direction)
    inset = ax.inset_axes((1.02, 0.0, 0.42, 0.42))
    plot_ipf_key(point_group, inset, gamma=gamma, direction_name=name)
    fig = ax.get_figure(root=True)
    assert fig is not None  # an Axes drawn into always belongs to a figure
    return fig

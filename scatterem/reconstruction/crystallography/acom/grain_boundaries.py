"""Grain and grain-boundary statistics of a labelled 2D orientation map.

Built on a label map from
:func:`~scatterem.reconstruction.crystallography.acom.segment_orientation_map`:

- :func:`grain_table`: one representative orientation per grain (its
  best-scoring position, or the position nearest its centroid), with its
  area and equivalent circle diameter;
- :func:`boundary_table`: one row per pair of adjacent grains, with the
  shared length, the misorientation and, for a fibre texture, whether both
  grains are on the fibre, their twist difference about it and the angle
  between their fibre axes;
- :func:`shuffled_boundary_table`: the same boundaries with each second
  grain replaced by a random grain of the map. This keeps the texture and
  the boundary lengths and removes the correlation between neighbours, so
  it is the reference for "are boundaries special?";
- :func:`coincidence_excess`: the weighted share of values inside windows
  around given angles (for example coincidence-site-lattice twists),
  relative to a uniform distribution.

The plots are :func:`plot_boundary_map` and
:func:`plot_boundary_distribution`. Orientations are ``(w, x, y, z)``
quaternions, crystal to sample (:mod:`scatterem.rotation.quaternion`);
operators are Laue-group proper rotations
(:func:`scatterem.crystal.symmetry.laue_group`). Angles are in degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from scatterem.crystal.fibre import _angle_deg, fibre_tilt, twist_difference

from ._boundary_plots import plot_boundary_distribution, plot_boundary_map
from .grain_map import _misorientation, _unit_vector, boundary_lengths

__all__ = [
    "BoundaryTable",
    "FibreBoundary",
    "GrainTable",
    "boundary_table",
    "coincidence_excess",
    "grain_table",
    "plot_boundary_distribution",
    "plot_boundary_map",
    "shuffled_boundary_table",
]


@dataclass(frozen=True)
class GrainTable:
    """One representative orientation per grain.

    Parameters
    ----------
    area : numpy.ndarray
        Number of scan positions of each grain ``0 .. K-1``, shape ``(K,)``.
    position : numpy.ndarray
        Flat (row-major) index of each grain's representative position,
        shape ``(K,)``; -1 for a label with no positions.
    quats : torch.Tensor
        Orientation of each representative position, shape ``(K, 4)``; NaN
        for a label with no positions.
    """

    area: NDArray[np.int64]
    position: NDArray[np.int64]
    quats: Tensor

    @property
    def ecd(self) -> NDArray[np.float64]:
        """Equivalent circle diameter in scan steps, shape ``(K,)``."""
        return 2.0 * np.sqrt(self.area / math.pi)


@dataclass(frozen=True)
class FibreBoundary:
    """Fibre description of boundaries: which family, and how near is "on".

    Parameters
    ----------
    direction : tuple of float
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    reference : tuple of float
        A crystal direction perpendicular to ``direction``, for the twist.
    max_tilt_deg : float, optional
        A grain is on the fibre when its tilt is below this. Default 15.

    Raises
    ------
    ValueError
        If ``direction`` or ``reference`` is not a finite, non-zero 3-vector,
        they are not perpendicular, or ``max_tilt_deg`` is not in (0, 90].
    """

    direction: tuple[float, float, float]
    reference: tuple[float, float, float]
    max_tilt_deg: float = 15.0

    def __post_init__(self) -> None:
        try:
            d = _unit_vector(self.direction, "direction")
            r = _unit_vector(self.reference, "reference")
        except ValueError as err:
            raise ValueError(str(err).replace("TwistLink", "FibreBoundary")) from None
        if abs(float(d @ r)) > 1e-6:
            raise ValueError(
                "FibreBoundary: reference must be perpendicular to direction"
            )
        t = float(self.max_tilt_deg)
        if not (math.isfinite(t) and 0.0 < t <= 90.0):
            raise ValueError(f"FibreBoundary: max_tilt_deg must be in (0, 90]; got {t}")


@dataclass(frozen=True)
class BoundaryTable:
    """One row per pair of adjacent grains.

    Parameters
    ----------
    pairs : numpy.ndarray
        Grain labels ``(i, j)``, ``i < j``, shape ``(B, 2)``, sorted.
    length : numpy.ndarray
        Shared boundary length in 4-connected pixel edges, shape ``(B,)``.
    misorientation_deg : numpy.ndarray
        Misorientation of the two representatives, shape ``(B,)``.
    on_fibre : numpy.ndarray or None
        Both grains within ``max_tilt_deg`` of the fibre, shape ``(B,)``;
        None without a :class:`FibreBoundary`.
    twist_deg : numpy.ndarray or None
        Twist difference about the fibre
        (:func:`~scatterem.crystal.fibre.twist_difference`), shape ``(B,)``;
        ``inf`` across polarities; None without a :class:`FibreBoundary`.
    axis_angle_deg : numpy.ndarray or None
        Angle between the two grains' nearest fibre members in the sample
        frame (the tilt across the boundary), shape ``(B,)``; None without a
        :class:`FibreBoundary`.
    """

    pairs: NDArray[np.int64]
    length: NDArray[np.int64]
    misorientation_deg: NDArray[np.float64]
    on_fibre: NDArray[np.bool_] | None = None
    twist_deg: NDArray[np.float64] | None = None
    axis_angle_deg: NDArray[np.float64] | None = None


def grain_table(
    labels: NDArray[np.integer], q: Tensor, score: NDArray | Tensor | None = None
) -> GrainTable:
    """Representative orientation, area and position of every grain.

    Parameters
    ----------
    labels : numpy.ndarray
        Grain labels ``0 .. K-1``, shape ``(ny, nx)``; negative is background.
    q : torch.Tensor
        Orientations, shape ``(ny, nx, 4)`` or ``(ny * nx, 4)``.
    score : array_like, optional
        Quality per position, shape ``(ny, nx)`` or flat (for example the
        match correlation); the best-scoring position represents the grain,
        the first one on ties. Default: the position nearest the grain's
        centroid.

    Returns
    -------
    GrainTable
        Areas, representative positions and orientations.

    Raises
    ------
    ValueError
        If the shapes of ``labels``, ``q`` or ``score`` do not match.
    """
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"labels must be 2-D (ny, nx), got shape {lab.shape}")
    _check_map_shape("q", tuple(q.shape), lab.shape, 4)
    flat_q = q.reshape(-1, 4)
    f = lab.ravel()
    k = int(f.max()) + 1 if (f >= 0).any() else 0
    idx = np.flatnonzero(f >= 0)
    if score is None:
        yy, xx = np.divmod(idx, lab.shape[1])
        n = np.bincount(f[idx], minlength=k)
        cy = np.bincount(f[idx], yy, minlength=k) / np.maximum(n, 1)
        cx = np.bincount(f[idx], xx, minlength=k) / np.maximum(n, 1)
        key = -((yy - cy[f[idx]]) ** 2 + (xx - cx[f[idx]]) ** 2)
    else:
        s = np.asarray(torch.as_tensor(score).detach().cpu(), dtype=np.float64)
        _check_map_shape("score", s.shape, lab.shape, None)
        key = s.ravel()[idx]
    order = np.lexsort((idx, -key, f[idx]))  # by grain, best key, then first
    grains, first = np.unique(f[idx][order], return_index=True)
    position = np.full(k, -1, np.int64)
    position[grains] = idx[order][first]
    area = np.bincount(f[idx], minlength=k).astype(np.int64)
    pos_t = torch.from_numpy(np.maximum(position, 0)).to(flat_q.device)
    quats = flat_q[pos_t].clone()
    quats[torch.from_numpy(position < 0).to(quats.device)] = float("nan")
    return GrainTable(area, position, quats)


def _check_map_shape(
    name: str, shape: tuple[int, ...], map_shape: tuple[int, ...], last: int | None
) -> None:
    """Require ``map_shape (+ (last,))`` or the flat ``(ny * nx (, last))``."""
    tail = () if last is None else (last,)
    n = map_shape[0] * map_shape[1]
    if shape not in (tuple(map_shape) + tail, (n, *tail)):
        want = f"{tuple(map_shape) + tail} or {(n, *tail)}"
        raise ValueError(f"{name} must have shape {want} to match labels, got {shape}")


def _fibre_columns(
    qa: Tensor, qb: Tensor, ops: Tensor, fibre: FibreBoundary, beam_flip: bool
) -> tuple[NDArray, NDArray, NDArray]:
    ta, tb = fibre_tilt(qa, fibre.direction, ops), fibre_tilt(qb, fibre.direction, ops)
    on = (ta.beta_deg < fibre.max_tilt_deg) & (tb.beta_deg < fibre.max_tilt_deg)
    tw = twist_difference(
        qa, qb, fibre.direction, fibre.reference, ops, beam_flip=beam_flip
    )
    ang = _angle_deg(ta.sample, tb.sample)
    if beam_flip:  # the flip turns a tilt direction by 180 deg about z
        flipped = tb.sample * tb.sample.new_tensor([-1.0, -1.0, 1.0])
        ang = torch.minimum(ang, _angle_deg(ta.sample, flipped))
    return on.cpu().numpy(), tw.cpu().numpy(), ang.cpu().numpy()


def _describe(
    pairs: NDArray,
    length: NDArray,
    qa: Tensor,
    qb: Tensor,
    ops: Tensor,
    beam_flip: bool,
    fibre: FibreBoundary | None,
) -> BoundaryTable:
    ops = ops.to(qa.device, torch.float64)
    mis = _misorientation(qa, qb, ops, beam_flip).cpu().numpy()
    if fibre is None:
        return BoundaryTable(pairs, length, mis)
    return BoundaryTable(
        pairs, length, mis, *_fibre_columns(qa, qb, ops, fibre, beam_flip)
    )


def _kept_pairs(
    labels: NDArray, grains: GrainTable, min_area: int
) -> tuple[NDArray, NDArray]:
    if not (isinstance(min_area, (int, np.integer)) and min_area >= 1):
        raise ValueError(f"min_area must be an integer >= 1, got {min_area!r}")
    pairs, length = boundary_lengths(labels)
    big = grains.area >= min_area
    keep = big[pairs[:, 0]] & big[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
    return pairs[keep], length[keep]


def boundary_table(
    labels: NDArray[np.integer],
    q: Tensor,
    ops: Tensor,
    *,
    score: NDArray | Tensor | None = None,
    min_area: int = 1,
    beam_flip: bool = False,
    fibre: FibreBoundary | None = None,
) -> BoundaryTable:
    """Describe every boundary between adjacent grains.

    Each grain is represented by the orientation :func:`grain_table` picks.

    Parameters
    ----------
    labels : numpy.ndarray
        Grain labels ``0 .. K-1``, shape ``(ny, nx)``; negative is background.
    q : torch.Tensor
        Orientations, shape ``(ny, nx, 4)`` or ``(ny * nx, 4)``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    score : array_like, optional
        Quality per position, as for :func:`grain_table`.
    min_area : int, optional
        Only boundaries between grains of at least this many positions
        (an integer >= 1). Default 1.
    beam_flip : bool, optional
        Treat a 180 deg rotation about sample ``z`` as no change (ZOLZ
        patterns), as in :func:`segment_orientation_map`. Default False.
    fibre : FibreBoundary, optional
        Add the fibre columns of :class:`BoundaryTable`.

    Returns
    -------
    BoundaryTable
        One row per adjacent pair of kept grains.

    Raises
    ------
    ValueError
        If the shapes of ``labels``, ``q`` or ``score`` do not match, or
        ``min_area`` is not an integer >= 1.
    """
    grains = grain_table(labels, q, score)
    pairs, length = _kept_pairs(np.asarray(labels), grains, min_area)
    gq = grains.quats.to(torch.float64)
    ia = torch.from_numpy(pairs[:, 0]).to(gq.device)
    ib = torch.from_numpy(pairs[:, 1]).to(gq.device)
    return _describe(pairs, length, gq[ia], gq[ib], ops, beam_flip, fibre)


def shuffled_boundary_table(
    labels: NDArray[np.integer],
    q: Tensor,
    ops: Tensor,
    *,
    seed: int = 0,
    score: NDArray | Tensor | None = None,
    min_area: int = 1,
    beam_flip: bool = False,
    fibre: FibreBoundary | None = None,
) -> BoundaryTable:
    """The boundaries of :func:`boundary_table` with shuffled partners.

    The grains of at least ``min_area`` positions are permuted at random,
    and each boundary's second grain takes the orientation of its image
    under the permutation. Pairs and lengths are kept. The result has the
    texture of the map without its neighbour correlations.

    Parameters
    ----------
    labels : numpy.ndarray
        Grain labels ``0 .. K-1``, shape ``(ny, nx)``; negative is background.
    q : torch.Tensor
        Orientations, shape ``(ny, nx, 4)`` or ``(ny * nx, 4)``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    seed : int, optional
        Seed of the permutation (``numpy.random.default_rng``). Default 0.
    score : array_like, optional
        Quality per position, as for :func:`grain_table`.
    min_area : int, optional
        As for :func:`boundary_table`. Default 1.
    beam_flip : bool, optional
        As for :func:`boundary_table`. Default False.
    fibre : FibreBoundary, optional
        As for :func:`boundary_table`.

    Returns
    -------
    BoundaryTable
        The same pairs and lengths, described with shuffled partners.

    Raises
    ------
    ValueError
        If the shapes of ``labels``, ``q`` or ``score`` do not match, or
        ``min_area`` is not an integer >= 1.
    """
    grains = grain_table(labels, q, score)
    pairs, length = _kept_pairs(np.asarray(labels), grains, min_area)
    big = np.flatnonzero(grains.area >= min_area)
    image = np.arange(len(grains.area))
    image[big] = big[np.random.default_rng(seed).permutation(len(big))]
    gq = grains.quats.to(torch.float64)
    ia = torch.from_numpy(pairs[:, 0]).to(gq.device)
    ib = torch.from_numpy(image[pairs[:, 1]]).to(gq.device)
    return _describe(pairs, length, gq[ia], gq[ib], ops, beam_flip, fibre)


def coincidence_excess(
    values,
    centres_deg,
    *,
    half_width_deg: float,
    value_range: tuple[float, float],
    weights=None,
) -> NDArray[np.float64]:
    """Weighted share of values near given angles, relative to uniform.

    For each centre ``c`` this is the weighted fraction of the values in
    ``value_range`` that lie within ``half_width_deg`` of ``c``, divided by
    the fraction a uniform distribution over ``value_range`` puts there.
    1 means no excess. Windows are clipped to the range, which is half-open,
    ``(lo, hi]``, so an exact ``lo`` (for example a zero twist) is left out.
    The centres must lie in the same folded range as the values: with
    beam-flip twists in ``(0, 30]``, a coincidence twist of 38.21 deg is
    ``60 - 38.21 = 21.79`` deg.

    Parameters
    ----------
    values : array_like
        Angles, shape ``(B,)``, for example ``BoundaryTable.twist_deg``.
    centres_deg : array_like
        Window centres, shape ``(C,)``.
    half_width_deg : float
        Half width of each window, > 0.
    value_range : tuple of float
        ``(lo, hi)``; values outside are left out of the count and of the
        reference.
    weights : array_like, optional
        Weight per value (for example the boundary length). Default: equal.

    Returns
    -------
    numpy.ndarray
        Excess per centre, shape ``(C,)``.

    Raises
    ------
    ValueError
        If ``half_width_deg`` is not positive, the range is empty, the weights
        do not match the values, no value lies in the range, or a window
        does not overlap the range.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.ones_like(v) if weights is None else np.asarray(weights, np.float64).ravel()
    lo, hi = float(value_range[0]), float(value_range[1])
    if not half_width_deg > 0 or not hi > lo:
        raise ValueError(
            "half_width_deg must be > 0 and value_range must be (lo, hi), lo < hi"
        )
    if w.shape != v.shape:
        raise ValueError(f"weights must match values ({v.size}), got {w.size}")
    m = (v > lo) & (v <= hi)
    total = w[m].sum()
    if not total > 0:
        raise ValueError("no weighted value lies in value_range")
    out = []
    for c in np.asarray(centres_deg, dtype=np.float64).ravel():
        span = min(hi, c + half_width_deg) - max(lo, c - half_width_deg)
        if not span > 0:
            raise ValueError(
                f"the window around {c} deg does not overlap value_range "
                f"({lo}, {hi}]; fold the centres into the range of the values"
            )
        win = m & (np.abs(v - c) < half_width_deg)
        out.append(w[win].sum() / total / (span / (hi - lo)))
    return np.asarray(out)

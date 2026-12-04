"""Grains and grain boundaries of a 2D orientation map.

:func:`segment_orientation_map` joins 4-connected scan positions whose
misorientation is below a threshold and labels the connected components.
Two options cover what zero-order Laue zone (ZOLZ) patterns of thin films
cannot resolve:

- ``beam_flip=True`` treats an orientation and its 180 deg rotation about
  the beam (sample ``z``) as equal: a ZOLZ pattern does not tell up from
  down.
- ``twist_link`` (a :class:`TwistLink`) also joins neighbours that are both
  close to a fibre and differ little in their twist about it. In a
  fibre-textured film the in-plane rotation is measured precisely while the
  out-of-plane tilt is not, so a misorientation threshold alone breaks
  grains into tilt-noise fragments.

:func:`boundary_lengths` lists the adjacent label pairs and their shared
boundary length in pixel edges. Orientations are ``(w, x, y, z)``
quaternions, crystal to sample (:mod:`scatterem.rotation.quaternion`);
operators are Laue-group proper rotations
(:func:`scatterem.crystal.symmetry.laue_group`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from scatterem.crystal.fibre import fibre_tilt, twist_difference
from scatterem.crystal.orientation import misorientation_deg_sym
from scatterem.rotation import quaternion

__all__ = ["TwistLink", "boundary_lengths", "segment_orientation_map"]

# 180 deg about sample z, applied on the sample side
_FLIP_Z = (0.0, 0.0, 0.0, 1.0)
# neighbour pairs per batch: the misorientation needs (pairs, G, 3, 3) float64
_CHUNK = 1 << 16


@dataclass(frozen=True)
class TwistLink:
    """Join near-fibre neighbours by their twist about the fibre axis.

    Parameters
    ----------
    direction : tuple of float
        One member ``[uvw]`` of the fibre family, Cartesian crystal frame.
    reference : tuple of float
        A crystal direction perpendicular to ``direction``.
    max_twist_deg : float
        Largest twist difference that joins two neighbours.
    max_tilt_deg : float
        Both neighbours must be within this tilt of the fibre axis.

    Raises
    ------
    ValueError
        If ``direction`` or ``reference`` is not a finite, non-zero 3-vector,
        they are not perpendicular, or a threshold is not finite and positive.
    """

    direction: tuple[float, float, float]
    reference: tuple[float, float, float]
    max_twist_deg: float = 1.0
    max_tilt_deg: float = 20.0

    def __post_init__(self) -> None:
        d = _unit_vector(self.direction, "direction")
        r = _unit_vector(self.reference, "reference")
        if abs(float(d @ r)) > 1e-6:
            raise ValueError("TwistLink: reference must be perpendicular to direction")
        for name in ("max_twist_deg", "max_tilt_deg"):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val > 0):
                raise ValueError(f"TwistLink: {name} must be finite and > 0; got {val}")


def _unit_vector(v, name: str) -> Tensor:
    t = torch.as_tensor(v, dtype=torch.float64)
    if t.shape != (3,) or not bool(torch.isfinite(t).all()) or float(t.norm()) == 0:
        raise ValueError(f"TwistLink: {name} must be 3 finite numbers, not all 0")
    return t / t.norm()


def _neighbour_pairs(valid: NDArray[np.bool_]) -> tuple[NDArray, NDArray]:
    """Flat indices of 4-connected pairs where both positions are valid."""
    ny, nx = valid.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    a = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    b = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    flat = valid.ravel()
    keep = flat[a] & flat[b]
    return a[keep], b[keep]


def _misorientation(qa: Tensor, qb: Tensor, ops: Tensor, beam_flip: bool) -> Tensor:
    m = misorientation_deg_sym(qa, qb, ops)
    if beam_flip:
        flip = torch.tensor(_FLIP_Z, dtype=qa.dtype, device=qa.device).expand_as(qa)
        m = torch.minimum(
            m, misorientation_deg_sym(quaternion.multiply(flip, qa), qb, ops)
        )
    return m


def _near_fibre(
    flat: Tensor, mask: NDArray[np.bool_], ops: Tensor, link: TwistLink
) -> Tensor:
    """Per position: valid and within ``link.max_tilt_deg`` of the fibre."""
    near = torch.zeros(len(flat), dtype=torch.bool, device=flat.device)
    idx = torch.from_numpy(np.flatnonzero(mask.ravel())).to(flat.device)
    for c in idx.split(_CHUNK):
        near[c] = fibre_tilt(flat[c], link.direction, ops).beta_deg < link.max_tilt_deg
    return near


def _joined(
    qa: Tensor,
    qb: Tensor,
    ops: Tensor,
    threshold_deg: float,
    beam_flip: bool,
    link: TwistLink | None,
    near: Tensor | None,
) -> Tensor:
    """Join flags for one batch of neighbour pairs.

    ``near`` holds the near-fibre flags of both ends, shape ``(2, P)``. Only
    pairs that are near the fibre and not joined yet get a twist test.
    """
    join = _misorientation(qa, qb, ops, beam_flip) < threshold_deg
    if link is None or near is None:
        return join
    test = ~join & near[0] & near[1]
    if bool(test.any()):
        tw = twist_difference(
            qa[test], qb[test], link.direction, link.reference, ops,
            beam_flip=beam_flip,
        )  # fmt: skip
        join[test] = tw < link.max_twist_deg
    return join


def segment_orientation_map(
    q: Tensor,
    valid: NDArray[np.bool_] | Tensor,
    ops: Tensor,
    threshold_deg: float = 5.0,
    *,
    beam_flip: bool = False,
    twist_link: TwistLink | None = None,
) -> NDArray[np.int64]:
    """Label the grains of a 2D orientation map.

    Parameters
    ----------
    q : torch.Tensor
        Orientations ``(w, x, y, z)``, crystal to sample, shape ``(ny, nx, 4)``.
    valid : numpy.ndarray or torch.Tensor
        Boolean mask of indexed scan positions, shape ``(ny, nx)``.
    ops : torch.Tensor
        Proper rotations of the Laue group, shape ``(G, 3, 3)``.
    threshold_deg : float, optional
        Neighbours with a smaller misorientation join. Default is 5.
    beam_flip : bool, optional
        Treat a 180 deg rotation about the beam as no change (ZOLZ patterns).
    twist_link : TwistLink or None, optional
        Also join near-fibre neighbours with a small twist difference.

    Returns
    -------
    numpy.ndarray
        Grain labels ``0 .. K-1``, shape ``(ny, nx)``, ``-1`` where not valid.
        Labels follow the first appearance in row-major order. Neighbour
        pairs are processed in batches, so the memory does not grow with the
        map size beyond ``O(ny * nx)``.

    Raises
    ------
    ValueError
        If the shapes of ``q`` and ``valid`` do not match.
    """
    mask = np.asarray(torch.as_tensor(valid).cpu(), dtype=bool)
    if q.ndim != 3 or q.shape[-1] != 4 or tuple(q.shape[:2]) != mask.shape:
        raise ValueError(
            f"q must be (ny, nx, 4) matching valid {mask.shape}; got {tuple(q.shape)}"
        )
    ny, nx = mask.shape
    a, b = _neighbour_pairs(mask)
    flat = q.reshape(-1, 4).to(torch.float64)
    near = None if twist_link is None else _near_fibre(flat, mask, ops, twist_link)
    keep = np.zeros(len(a), dtype=bool)
    for s in range(0, len(a), _CHUNK):
        ia = torch.from_numpy(a[s : s + _CHUNK]).to(flat.device)
        ib = torch.from_numpy(b[s : s + _CHUNK]).to(flat.device)
        nab = None if near is None else torch.stack([near[ia], near[ib]])
        join = _joined(
            flat[ia], flat[ib], ops, threshold_deg, beam_flip, twist_link, nab
        )
        keep[s : s + _CHUNK] = join.cpu().numpy()
    n = ny * nx
    graph = coo_matrix((np.ones(int(keep.sum())), (a[keep], b[keep])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    lab = -np.ones(n, np.int64)
    _, first, inverse = np.unique(
        comp[mask.ravel()], return_index=True, return_inverse=True
    )
    lab[mask.ravel()] = np.argsort(np.argsort(first))[inverse]
    return lab.reshape(ny, nx)


def boundary_lengths(labels: NDArray[np.integer]) -> tuple[NDArray, NDArray]:
    """Adjacent label pairs and their shared boundary length.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer labels, shape ``(ny, nx)``; negative values are background.

    Returns
    -------
    pairs : numpy.ndarray
        Label pairs ``(i, j)`` with ``i < j``, shape ``(M, 2)``, int64, sorted.
    lengths : numpy.ndarray
        Number of 4-connected pixel edges between each pair, shape ``(M,)``.

    Raises
    ------
    ValueError
        If ``labels`` is not 2-D.
    """
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"labels must be 2-D (ny, nx), got shape {lab.shape}")
    a = np.concatenate([lab[:, :-1].ravel(), lab[:-1, :].ravel()])
    b = np.concatenate([lab[:, 1:].ravel(), lab[1:, :].ravel()])
    m = (a != b) & (a >= 0) & (b >= 0)
    pairs = np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 1).astype(
        np.int64
    )
    if len(pairs) == 0:
        return np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)
    return uniq, counts.astype(np.int64)

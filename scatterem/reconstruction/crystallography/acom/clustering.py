"""Seeded similarity clustering of scan positions ("marching squares").

Implements the unsupervised clustering of Lee, Ribet, McCray, Barnum, Dionne and
Ophus, "Unsupervised clustering algorithm for efficient processing of 4D-STEM and
5D-STEM data" (arXiv:2601.17262): neighbouring probe positions whose diffraction
patterns are similar are grown into spatially connected clusters, and every cluster
is replaced by the mean of its patterns. A cluster mean holds the counts of all its
members, so its Bragg disks rise far above the noise of one sparse pattern, and
orientation matching runs once per cluster instead of once per position.

The pipeline:

1. :func:`~.similarity.neighbour_similarity` -- the cosine similarity between every
   pattern and each of its 8 neighbours, after an optional Gaussian blur, detector
   mask and sum-binning (paper Sec. 2.2-2.3), streamed one scan row at a time
   (module ``similarity``, which also gives :func:`~.similarity.pattern_features`).
2. :func:`real_space_mask` -- triangle threshold of a real-space image to drop
   vacuum or low-signal positions (Sec. 2.3).
3. :func:`grow_clusters` -- seeded region growing: the unassigned position with
   the highest mean similarity seeds a cluster, which takes in every unassigned
   8-neighbour whose similarity to an accepted member reaches the threshold, until
   no neighbour qualifies; then the next seed (Sec. 2.4). Clusters below a minimum
   size are discarded (Sec. 2.5). :func:`select_growth_threshold` picks the lowest
   threshold at which the clusters do not percolate across grain boundaries.
   Optionally (not in the paper) a candidate must also resemble the cluster's
   running mean, which stops chains drifting across gradual transitions.
4. :func:`~.cluster_means.cluster_average` -- the mean pattern of every cluster,
   streamed, and :func:`~.cluster_means.expand_to_scan` -- broadcast per-cluster
   values (orientations, scores) back onto the scan (module ``cluster_means``).

The paper's growth criterion uses a masked directional similarity ``S'(x, y, D)``
without defining it; here it is the similarity between the accepted member at
``(x, y)`` and its neighbour at offset ``D``, with masked positions never joined.
The paper's optional correlative prefilter (Sec. 2.6) is not implemented:
:func:`~scatterem.reconstruction.crystallography.acom.nlstem_average` plays that
role and can feed this module.

Assumption, as in the paper: one crystal dominates each pattern. Overlapping
grains give intermediate similarities and unstable boundaries.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from skimage.filters import threshold_triangle

from .similarity import NEIGHBOUR_OFFSETS, NeighbourSimilarity

__all__ = [
    "ClusterResult",
    "grow_clusters",
    "real_space_mask",
    "select_growth_threshold",
]


@dataclass(frozen=True)
class ClusterResult:
    """Clusters of scan positions.

    Parameters
    ----------
    labels : numpy.ndarray
        ``(ny, nx)`` int64 cluster index of every position, ``-1`` for positions
        that are masked or fell into a cluster below the minimum size.
    sizes : numpy.ndarray
        ``(n_clusters,)`` int64 number of positions per cluster.
    seeds : numpy.ndarray
        ``(n_clusters, 2)`` int64 ``(row, col)`` of the position each cluster grew
        from.
    """

    labels: np.ndarray
    sizes: np.ndarray
    seeds: np.ndarray

    @property
    def n_clusters(self) -> int:
        """Number of clusters kept."""
        return int(self.sizes.shape[0])

    @property
    def coverage(self) -> float:
        """Fraction of scan positions assigned to a cluster."""
        return float((self.labels >= 0).mean())


def real_space_mask(image: Any) -> np.ndarray:
    """Select the positions above the triangle threshold of a real-space image.

    Parameters
    ----------
    image : array_like
        ``(ny, nx)`` image whose low tail is background, e.g. the mean similarity
        or a virtual dark-field image. Non-finite values count as background.

    Returns
    -------
    numpy.ndarray
        ``(ny, nx)`` bool, ``True`` where the position is kept.
    """
    img = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(img)
    if not finite.any():
        return np.zeros(img.shape, dtype=bool)
    thr = threshold_triangle(img[finite])
    return finite & (img > thr)


def _as_features(features: Any, n: int) -> np.ndarray:
    """Return ``features`` as a float32 ``(n, D)`` array, copying only if needed."""
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().float().numpy()
    feat = np.asarray(features, dtype=np.float32)
    if feat.ndim != 2 or feat.shape[0] != n:
        raise ValueError(f"features must be ({n}, D), got {feat.shape}")
    return feat


def grow_clusters(
    similarity: NeighbourSimilarity,
    threshold: float,
    *,
    mask: Any = None,
    min_size: int = 1,
    features: Any = None,
    mean_threshold: float | None = None,
) -> ClusterResult:
    """Seeded region growing of scan positions over their neighbour similarities.

    The unassigned, unmasked position with the highest mean similarity seeds a
    cluster. A neighbour joins when it is unassigned, unmasked, and its similarity
    to the accepted member being expanded is at least ``threshold``; each new member
    is expanded in turn, in the order it joined (breadth first, so that the
    running mean below grows evenly around the seed). When nothing more joins,
    the next seed starts a new cluster. Clusters smaller than ``min_size`` are dropped (their positions get
    ``-1`` and are not regrown).

    That rule (the paper's) compares a candidate only with the member it touches,
    so a chain of pairwise-similar neighbours can drift from one crystal into
    another where patterns change gradually (overlapping grains, bending). With
    ``features`` a candidate must in addition be similar to the cluster's running
    mean feature (at least ``mean_threshold``), which stops such chains.

    Parameters
    ----------
    similarity : NeighbourSimilarity
        From :func:`neighbour_similarity`.
    threshold : float
        Minimum cosine similarity for a neighbour to join (paper example: 0.9).
    mask : array_like of bool, optional
        ``(ny, nx)``; ``False`` positions are never assigned.
    min_size : int, optional
        Smallest cluster kept. Default 1 (keep all).
    features : array_like, optional
        ``(ny * nx, D)`` L2-normalised pattern features, e.g. from
        :func:`pattern_features`. ``None`` (default) is the paper's rule.
    mean_threshold : float, optional
        Minimum similarity of a candidate's feature to the normalised running mean
        of the cluster's features; defaults to ``threshold``. Only used with
        ``features``.

    Returns
    -------
    ClusterResult
        Labels, sizes and seeds; cluster indices ordered by seeding.

    Raises
    ------
    ValueError
        If ``mask`` or ``features`` has the wrong shape, or ``min_size`` is below 1.
    """
    sim = similarity.directional.numpy()
    ny, nx = sim.shape[:2]
    if min_size < 1:
        raise ValueError(f"min_size must be at least 1, got {min_size}")
    keep = np.ones((ny, nx), bool) if mask is None else np.asarray(mask, dtype=bool)
    if keep.shape != (ny, nx):
        raise ValueError(f"mask must have shape {(ny, nx)}, got {keep.shape}")
    feat = None if features is None else _as_features(features, ny * nx)
    mean_thr = threshold if mean_threshold is None else float(mean_threshold)
    accept = np.nan_to_num(sim, nan=-np.inf) >= threshold  # (ny, nx, 8)
    mean = np.nan_to_num(similarity.mean.numpy().astype(np.float64), nan=-np.inf)
    # seeds in descending mean similarity; masked positions last (skipped below)
    order = np.argsort(-np.where(keep, mean, -np.inf).ravel(), kind="stable")
    labels = np.full(ny * nx, -1, np.int64)
    keep_flat = keep.ravel()
    acc = accept.reshape(ny * nx, 8)
    steps = [dy * nx + dx for dy, dx in NEIGHBOUR_OFFSETS]
    sizes: list[int] = []
    seeds: list[int] = []
    for seed in order:
        if labels[seed] >= 0 or not keep_flat[seed]:
            continue
        lab = len(sizes)
        labels[seed] = lab
        queue, n = deque([int(seed)]), 1
        total = None if feat is None else feat[seed].astype(np.float64)
        while queue:
            p = queue.popleft()  # breadth first: the cluster grows evenly
            py, px = divmod(p, nx)
            for k, (dy, dx) in enumerate(NEIGHBOUR_OFFSETS):
                qy, qx = py + dy, px + dx
                if not (0 <= qy < ny and 0 <= qx < nx) or not acc[p, k]:
                    continue
                q = p + steps[k]
                if labels[q] >= 0 or not keep_flat[q]:
                    continue
                if feat is not None and total is not None:
                    norm = float(np.linalg.norm(total))
                    # written as "not (... >= ...)" so that nan rejects
                    if not (norm > 0 and float(feat[q] @ total) / norm >= mean_thr):
                        continue
                    total += feat[q]
                labels[q] = lab
                queue.append(q)
                n += 1
        sizes.append(n)
        seeds.append(int(seed))
    sizes_arr = np.asarray(sizes, np.int64)
    kept = np.flatnonzero(sizes_arr >= min_size)
    remap = np.full(len(sizes) + 1, -1, np.int64)
    remap[kept] = np.arange(kept.size)
    labels = remap[labels]  # -1 indexes the trailing -1
    seeds_arr = np.asarray(seeds, np.int64)[kept]
    return ClusterResult(
        labels=labels.reshape(ny, nx),
        sizes=sizes_arr[kept],
        seeds=np.stack([seeds_arr // nx, seeds_arr % nx], axis=1)
        if kept.size
        else np.zeros((0, 2), np.int64),
    )


def select_growth_threshold(
    similarity: NeighbourSimilarity,
    thresholds: Any,
    *,
    mask: Any = None,
    min_size: int = 1,
    max_fraction: float = 0.02,
    features: Any = None,
) -> tuple[float, ClusterResult]:
    """Lowest growth threshold whose largest cluster stays below a size bound.

    Region growing links positions through single similar pairs, so below a
    critical threshold one path across each grain boundary suffices and the
    clusters percolate into one scan-sized region. Prefiltering (NLSTEM, the
    paper's correlative filter) raises all similarities, which moves that critical
    threshold, so a fixed value does not transfer between datasets. This returns
    the lowest threshold (the most coverage) at which no cluster exceeds
    ``max_fraction`` of the scan positions.

    Parameters
    ----------
    similarity : NeighbourSimilarity
        From :func:`neighbour_similarity`.
    thresholds : array_like
        Candidate thresholds, tried in ascending order.
    mask : array_like of bool, optional
        As for :func:`grow_clusters`.
    min_size : int, optional
        As for :func:`grow_clusters`. Default 1.
    max_fraction : float, optional
        Largest accepted cluster as a fraction of all scan positions, e.g. the
        area of the largest expected grain. Default 0.02.
    features : array_like, optional
        As for :func:`grow_clusters`; with them each candidate threshold is used for
        both the neighbour and the running-mean criterion.

    Returns
    -------
    threshold : float
        The selected threshold.
    clusters : ClusterResult
        The clusters grown with it.

    Raises
    ------
    ValueError
        If ``max_fraction`` is not in ``(0, 1]``, ``thresholds`` is empty or not
        finite, or every candidate percolates.
    """
    if not 0 < max_fraction <= 1:
        raise ValueError(f"max_fraction must be in (0, 1], got {max_fraction}")
    candidates = np.sort(np.asarray(thresholds, dtype=np.float64).ravel())
    if candidates.size == 0:
        raise ValueError("thresholds is empty")
    if not np.isfinite(candidates).all():
        raise ValueError(f"thresholds must be finite, got {candidates}")
    n_positions = similarity.mean.numel()
    if features is not None:  # convert once, not once per candidate
        features = _as_features(features, n_positions)
    for t in candidates:
        clusters = grow_clusters(
            similarity, float(t), mask=mask, min_size=min_size, features=features
        )
        largest = int(clusters.sizes.max()) if clusters.n_clusters else 0
        if largest <= max_fraction * n_positions:
            return float(t), clusters
    raise ValueError(
        f"every threshold up to {candidates[-1]:g} gives a cluster above "
        f"{max_fraction:g} of the scan; raise the thresholds or max_fraction"
    )

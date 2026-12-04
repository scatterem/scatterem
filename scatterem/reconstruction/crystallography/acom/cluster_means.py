"""Apply clusters of scan positions to data: cluster-mean patterns and per-position values.

Companion of :mod:`.clustering`, which finds the clusters: :func:`cluster_average`
sums the patterns of every cluster into one mean pattern (matched once per cluster),
and :func:`expand_to_scan` broadcasts per-cluster results back onto the scan.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .clustering import ClusterResult
from .similarity import _check_source

__all__ = ["cluster_average", "expand_to_scan"]


def cluster_average(
    patterns: Any,
    clusters: ClusterResult,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor]:
    """Mean pattern of every cluster, streamed one scan row at a time.

    Parameters
    ----------
    patterns : array_like
        ``(ny * nx, H, W)`` in row-major scan order, as for
        :func:`neighbour_similarity`.
    clusters : ClusterResult
        From :func:`grow_clusters`; positions labelled ``-1`` are ignored.
    device : str or torch.device, optional
        Where the ``(n_clusters, H, W)`` sums are accumulated. Default ``"cpu"``.

    Returns
    -------
    means : torch.Tensor
        ``(n_clusters, H, W)`` float32 cluster means.
    counts : torch.Tensor
        ``(n_clusters,)`` float32 patterns per cluster.
    """
    ny, nx = clusters.labels.shape
    _, _, h, w = _check_source(patterns, (ny, nx))
    n = clusters.n_clusters
    sums = torch.zeros((n, h, w), dtype=torch.float32, device=device)
    counts = torch.zeros(n, dtype=torch.float32, device=device)
    labels = torch.as_tensor(np.asarray(clusters.labels), device=device).long()
    for r in range(ny):
        lab = labels[r]
        sel = lab >= 0
        if not bool(sel.any()):
            continue
        frames = torch.as_tensor(
            np.asarray(patterns[r * nx : (r + 1) * nx]), device=device
        ).float()
        sums.index_add_(0, lab[sel], frames[sel])
        counts.index_add_(0, lab[sel], counts.new_ones(int(sel.sum())))
    return sums / counts.clamp_min(1.0)[:, None, None], counts


def expand_to_scan(
    values: Any, clusters: ClusterResult, fill: float = math.nan
) -> np.ndarray:
    """Broadcast per-cluster values onto the scan.

    Parameters
    ----------
    values : array_like
        ``(n_clusters, ...)`` one entry per cluster; a torch tensor may be on any
        device.
    clusters : ClusterResult
        The clusters the values belong to.
    fill : float, optional
        Value at unassigned positions. Default ``nan``.

    Returns
    -------
    numpy.ndarray
        ``(ny, nx, ...)``. When ``values`` or ``fill`` is floating point, the
        promoted float dtype (float64 for the default ``nan``); else the input
        dtype with ``fill`` cast to it.

    Raises
    ------
    ValueError
        If ``values`` does not have one entry per cluster, or ``fill`` does not fit
        the integer or bool dtype of ``values``.
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    vals = np.asarray(values)
    if vals.shape[0] != clusters.n_clusters:
        raise ValueError(f"need {clusters.n_clusters} values, got {vals.shape[0]}")
    fill_arr = np.asarray(fill)
    if vals.dtype.kind in "fc" or fill_arr.dtype.kind in "fc":
        dtype = np.result_type(vals.dtype, fill_arr.dtype)
    else:
        dtype = vals.dtype
        if fill_arr.astype(dtype) != fill_arr:
            raise ValueError(f"fill {fill!r} does not fit dtype {dtype}")
    lab = clusters.labels
    out = np.empty(lab.shape + vals.shape[1:], dtype=dtype)
    out[...] = fill_arr.astype(dtype)
    sel = lab >= 0
    out[sel] = vals[lab[sel]]
    return out

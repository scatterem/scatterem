"""Noise of the real-space smoothing and the one threshold rule of every method."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter, gaussian_filter1d

__all__ = ["smoothing_sumw2", "threshold", "var_factor"]


def smoothing_sumw2(sigma: float) -> float:
    """Return the sum of the squared weights of the 2-D Gaussian smoothing.

    Parameters
    ----------
    sigma : float
        Standard deviation of the Gaussian in probe pitches.

    Returns
    -------
    float
        ``sum(w ** 2)`` of the kernel away from the scan edges: the variance of
        a smoothed field of independent unit-variance values.
    """
    h = max(20, int(4.0 * sigma + 0.5) + 1)  # the kernel radius is 4 sigma
    w = np.zeros((2 * h + 1, 2 * h + 1))
    w[h, h] = 1
    return float((gaussian_filter(w, sigma) ** 2).sum())


def _smooth2(a: NDArray, sigma: float) -> NDArray:
    """Smooth the two leading (scan) axes, ``mode="nearest"``."""
    return gaussian_filter(a, (sigma, sigma) + (0,) * (a.ndim - 2), mode="nearest")


def _wmat(n: int, sigma: float) -> NDArray[np.float64]:
    """Return the effective weights ``M[x, s]`` of the 1-D filter of :func:`_smooth2`.

    With ``mode="nearest"`` the weights outside the scan fall on the edge pixel.
    """
    if not sigma:
        return np.eye(n)
    return gaussian_filter1d(np.eye(n), sigma, axis=0, mode="nearest")


def var_factor(
    shape: tuple[int, ...], sigma: float, exact: bool = True
) -> NDArray[np.float64] | float:
    """Return the variance factor of the real-space smoothing per scan position.

    Parameters
    ----------
    shape : tuple of int
        Scan shape; only the first two entries are used.
    sigma : float
        Smoothing in probe pitches (0 = none).
    exact : bool, optional
        If True (default), evaluate the sum of the squared effective weights
        at every position. ``mode="nearest"`` repeats the edge pattern, so the
        factor rises to 1.95x (edge) and 3.81x (corner) of the interior value
        for ``sigma = 1``. If False, return the interior value everywhere, as
        in the published analysis, where the 1-px rim then collects most false
        alarms.

    Returns
    -------
    numpy.ndarray or float
        Array of shape ``shape[:2]``, or the scalar interior value if
        ``exact`` is False.
    """
    if not exact:
        return smoothing_sumw2(sigma)
    ry = (_wmat(shape[0], sigma) ** 2).sum(1)
    rx = (_wmat(shape[1], sigma) ** 2).sum(1)
    return ry[:, None] * rx[None, :]


def threshold(score_control: ArrayLike, fa: float = 0.01) -> float:
    """Return the detection threshold from a reflection-free control band.

    Parameters
    ----------
    score_control : array_like
        Scores of one method in a control band of the same dataset.
    fa : float, optional
        False-alarm rate. Default is 0.01.

    Returns
    -------
    float
        The ``1 - fa`` quantile of the finite control-band scores. Every method
        uses this rule, so methods are compared at equal false alarms.

    Raises
    ------
    ValueError
        If no control-band score is finite.
    """
    s = np.asarray(score_control)
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError("no finite control-band score to set the threshold")
    return float(np.quantile(s, 1 - fa))

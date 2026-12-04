"""Private Student-t and normal log density, cdf and survival function.

The point-process refiner uses the Student-t law with four degrees of
freedom and the normal law. Both laws have location 0 and scale 1. The
functions are plain elementwise torch code for float32 or float64 input.
They run on any device and differentiate with autograd. Only ``nu`` equal
to 4 and ``math.inf`` (the normal law) are supported.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

_SUPPORTED_NU = (4.0, math.inf)


def _check_nu(nu: float) -> None:
    """Raise ``ValueError`` unless ``nu`` is 4 or ``math.inf``."""
    if nu not in _SUPPORTED_NU:
        raise ValueError(f"nu must be 4.0 or math.inf, got {nu!r}")


def _t4_tail(a: Tensor) -> Tensor:
    """Upper tail ``P(T > a)`` of the Student-t law with four degrees of freedom.

    ``a`` is non-negative. With ``s = sqrt(1 + a^2 / 4)`` and ``u = a / s``,
    the factor ``2 - u`` is computed as ``4 / (s (2 s + a))``. The direct
    difference cancels for large ``a``. This form keeps the tail accurate.
    """
    s = torch.sqrt(1.0 + a.square() / 4.0)
    two_minus_u = 4.0 / (s * (2.0 * s + a))
    return two_minus_u.square() * (a / s + 4.0) / 32.0


def t_logpdf(z: Tensor, nu: float) -> Tensor:
    """Log density of the standard Student-t law.

    Parameters
    ----------
    z : Tensor
        Points at which to evaluate the density.
    nu : float
        Degrees of freedom, ``4.0``, or ``math.inf`` for the standard normal.

    Returns
    -------
    Tensor
        Log density, with the shape and dtype of ``z``.
    """
    _check_nu(nu)
    if nu == math.inf:
        return -0.5 * z.square() - 0.5 * math.log(2.0 * math.pi)
    return math.log(3.0 / 8.0) - 2.5 * torch.log1p(z.square() / 4.0)


def t_cdf(z: Tensor, nu: float) -> Tensor:
    """Cumulative distribution function of the standard Student-t law.

    Parameters
    ----------
    z : Tensor
        Points at which to evaluate the cdf.
    nu : float
        Degrees of freedom, ``4.0``, or ``math.inf`` for the standard normal.

    Returns
    -------
    Tensor
        Cdf value in ``[0, 1]``, with the shape and dtype of ``z``.
    """
    _check_nu(nu)
    if nu == math.inf:
        return 0.5 * torch.erfc(-z / math.sqrt(2.0))
    # The branch picks the sign of z, so each side has its own derivative at 0.
    a = torch.where(z < 0, -z, z)
    tail = _t4_tail(a)
    return torch.where(z < 0, tail, 1.0 - tail)


def t_sf(z: Tensor, nu: float) -> Tensor:
    """Survival function ``1 - cdf`` of the standard Student-t law.

    The upper tail keeps its relative precision near zero, which a
    detection probability needs. Parameters and return value as for
    :func:`t_cdf`.
    """
    _check_nu(nu)
    if nu == math.inf:
        return 0.5 * torch.erfc(z / math.sqrt(2.0))
    a = torch.where(z > 0, z, -z)
    tail = _t4_tail(a)
    return torch.where(z > 0, tail, 1.0 - tail)

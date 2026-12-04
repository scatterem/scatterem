"""Thermal-diffuse-scattering absorptive form factors (Einstein model).

Written from the published physics, not adapted from another implementation.
In the Einstein model with isotropic Debye-Waller factors the absorptive
potential from thermal diffuse scattering has the atomic form factor (Hall and Hirsch, Proc. R.
Soc. A 286 (1965) 158-177, doi:10.1098/rspa.1965.0136; Bird and King, Acta
Cryst. A46 (1990) 202-208, doi:10.1107/S0108767389011906, Eqs. 5-6;
Weickenmeier and Kohl, Acta Cryst. A47 (1991) 590-597,
doi:10.1107/S0108767391004804, Eq. 6)::

    f_abs(q) = (h / 2 m0 v) INT d^2q' f(|q'|) f(|q - q'|)
               [DWF(q) - DWF(q') DWF(|q - q'|)],     DWF(x) = exp(-B x^2 / 4)

with q, q' crystallographic (1/Angstrom, no 2 pi), f the Lobato and Van Dyck
elastic amplitude (Angstrom) and h / 2 m0 v = gamma lambda / 2. f_abs includes
the Debye-Waller factor of the reflection, so the absorptive Fourier
coefficient is U'_g = (gamma / pi V) sum_a f_abs,a(|g|) exp(-2 pi i g.r_a), the
prefactor of the elastic U_g. Peng, Ren, Dudarev and Whelan, Acta Cryst. A52
(1996) 456-470, doi:10.1107/S010876739600089X, tabulate f_abs / DWF(q) for
elemental crystals.

The integral runs over all angles in polar coordinates centred on q/2,
q' = q/2 + p: Gauss-Legendre in |p| on [0, q/2 + 4] and in 1/|p| on
[q/2 + 4, q_max], and Gauss-Legendre in the angle on [0, pi] (the integrand is
even in the angle). Bird and King find q_max = 60 1/Angstrom (s = 30) enough.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from scatterem.physics.atom_amplitudes import born_amplitude, gamma_wavelength

__all__ = [
    "absorptive_table",
    "absorptive_table_slope",
    "catmull_rom",
    "tds_absorptive_form_factor",
]

_INNER_MARGIN = 4.0  # 1/Angstrom past |p| = q/2 before the 1/|p| map starts


def frequency_of_square(gsq: Tensor) -> Tensor:
    """``|g| = sqrt(gsq)`` with a finite gradient at ``gsq = 0``.

    ``born_amplitude`` takes ``|g|``, not ``|g|^2``. ``torch.sqrt`` has an
    infinite derivative at 0, and the chain rule then gives ``inf * 0 = nan``
    for the g = 0 beam. That beam has ``gsq = 0`` for every lattice, so its
    exact gradient is 0; the two ``where`` calls give that value.
    """
    positive = gsq > 0
    root = torch.sqrt(torch.where(positive, gsq, torch.ones_like(gsq)))
    return torch.where(positive, root, torch.zeros_like(gsq))


def _gauss_legendre(n: int, device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre nodes and weights on ``[-1, 1]``, ``(n,)`` each."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return (
        torch.as_tensor(x, dtype=dtype, device=device),
        torch.as_tensor(w, dtype=dtype, device=device),
    )


def tds_absorptive_form_factor(
    z: int,
    q: Tensor,
    *,
    B: float,
    eV: float,
    q_max: float = 60.0,
    n_radial: int = 256,
    n_angle: int = 48,
    chunk: int = 16,
    derivative_in_b: bool = False,
) -> Tensor:
    """Einstein-model TDS absorptive form factor ``f_abs(q)`` in Angstrom.

    Parameters
    ----------
    z : int
        Atomic number (Lobato table, 1..103).
    q : Tensor
        Any shape, real floating dtype; ``|g|`` in 1/Angstrom
        (crystallographic, no 2 pi).
    B : float
        Debye parameter ``8 pi^2 <u^2>`` in Angstrom^2.
    eV : float
        Beam energy in eV (sets ``h / 2 m0 v``).
    q_max : float, optional
        Upper limit of ``|q' - q/2|`` in 1/Angstrom. Default 60.
    n_radial, n_angle : int, optional
        Gauss-Legendre nodes: ``n_radial`` in ``|p|`` (a quarter of them on the
        ``1/|p|`` tail) and ``n_angle`` in the angle. Defaults 256 and 48
        converge to 1e-5 relative.
    chunk : int, optional
        Output points per batch (caps memory at ``chunk * n_radial * n_angle``).
    derivative_in_b : bool, optional
        Return ``d f_abs / d B`` instead: the same quadrature with the bracket
        replaced by its exact ``B`` derivative
        ``-(q^2/4) DWF(q) + ((|q/2+p|^2 + |q/2-p|^2)/4) DWF(q') DWF(|q-q'|)``.
        Default False.

    Returns
    -------
    Tensor
        ``f_abs`` with the shape, device and dtype of ``q``, including
        ``DWF(q)``, or ``d f_abs / d B`` [Angstrom / Angstrom^2] with
        ``derivative_in_b``. Differentiable in ``q``.

    Raises
    ------
    ValueError
        If ``q_max <= max(q)/2 + 4``, ``n_radial < 8``, ``n_angle < 8`` or
        ``chunk < 1``.
    """
    flat = q.reshape(-1)
    if int(n_radial) < 8 or int(n_angle) < 8:
        raise ValueError(
            f"n_radial and n_angle must be >= 8; got {n_radial}, {n_angle}"
        )
    if int(chunk) < 1:
        raise ValueError(f"chunk must be >= 1; got {chunk}")
    if flat.numel() and not float(q_max) > 0.5 * float(flat.max()) + _INNER_MARGIN:
        raise ValueError(f"q_max = {q_max} must exceed max(q)/2 + {_INNER_MARGIN}")
    if not flat.numel():
        return torch.zeros_like(q)
    device, dtype = q.device, q.dtype
    pref = 0.5 * gamma_wavelength(float(eV))  # h / 2 m0 v [Angstrom]
    a = 0.25 * float(B)
    n_out = max(4, int(n_radial) // 4)
    xi, wi = _gauss_legendre(int(n_radial) - n_out, device, dtype)
    xo, wo = _gauss_legendre(n_out, device, dtype)
    xa, wa = _gauss_legendre(int(n_angle), device, dtype)
    cos_phi = torch.cos(0.5 * math.pi * (xa + 1.0))
    w_phi = 0.5 * math.pi * wa
    out = []
    for lo in range(0, flat.numel(), int(chunk)):
        qc = flat[lo : lo + int(chunk), None]  # (c, 1)
        r_a = 0.5 * qc + _INNER_MARGIN
        r_in = 0.5 * r_a * (xi[None] + 1.0)
        w_in = 0.5 * r_a * wi[None]
        u_lo, u_hi = 1.0 / float(q_max), 1.0 / r_a
        u = u_lo + 0.5 * (u_hi - u_lo) * (xo[None] + 1.0)
        w_out = 0.5 * (u_hi - u_lo) * wo[None] / (u * u)
        r = torch.cat([r_in, 1.0 / u], dim=1)  # (c, n_r)
        w_r = torch.cat([w_in, w_out], dim=1)
        q2 = (0.25 * qc * qc)[:, :, None]
        cross = (qc[:, :, None] * r[:, :, None]) * cos_phi[None, None, :]
        plus = q2 + (r * r)[:, :, None] + cross  # |q/2 + p|^2
        minus = q2 + (r * r)[:, :, None] - cross  # |q/2 - p|^2
        f_p = born_amplitude(frequency_of_square(plus), z)
        f_m = born_amplitude(frequency_of_square(minus), z)
        if derivative_in_b:  # d/dB with a = B/4
            bracket = 0.25 * (plus + minus) * torch.exp(-a * (plus + minus))
            bracket = bracket - q2 * torch.exp(-a * 4.0 * q2)
        else:
            bracket = torch.exp(-a * 4.0 * q2) - torch.exp(-a * (plus + minus))
        angular = (f_p * f_m * bracket * w_phi).sum(dim=-1)  # (c, n_r)
        out.append(2.0 * (angular * r * w_r).sum(dim=-1))
    return (pref * torch.cat(out)).reshape(q.shape)


def absorptive_table(
    z: int,
    q_hi: float,
    *,
    B: float,
    eV: float,
    q_max: float,
    n_radial: int,
    n_nodes: int = 1025,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, float]:
    """``f_abs`` on ``n_nodes`` uniform nodes over ``[0, q_hi]`` and their spacing.

    Parameters
    ----------
    z : int
        Atomic number.
    q_hi : float
        Last node [1/Angstrom], > 0.
    B, eV, q_max, n_radial :
        As for :func:`tds_absorptive_form_factor`.
    n_nodes : int, optional
        Number of nodes, >= 4 (default 1025).
    device : torch.device or str, optional
        Device of the table.
    dtype : torch.dtype, optional
        Real dtype of the table (default float64).

    Returns
    -------
    values : Tensor
        ``(n_nodes,)`` ``f_abs`` [Angstrom] on ``device`` in ``dtype``; not
        differentiable in ``B`` (:func:`absorptive_table_slope` gives the slope).
    spacing : float
        Node spacing [1/Angstrom].

    Raises
    ------
    ValueError
        If ``q_hi <= 0`` or ``n_nodes < 4``; or as
        :func:`tds_absorptive_form_factor`.
    """
    if not float(q_hi) > 0.0 or int(n_nodes) < 4:
        raise ValueError(f"need q_hi > 0 and n_nodes >= 4; got {q_hi}, {n_nodes}")
    nodes = torch.linspace(0.0, float(q_hi), int(n_nodes), dtype=dtype, device=device)
    values = tds_absorptive_form_factor(
        z, nodes, B=B, eV=eV, q_max=q_max, n_radial=n_radial
    )
    return values, float(q_hi) / (int(n_nodes) - 1)


def absorptive_table_slope(
    z: int,
    q_hi: float,
    *,
    B: float,
    eV: float,
    q_max: float,
    n_radial: int,
    n_nodes: int = 1025,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """``d f_abs / d B`` on the nodes of :func:`absorptive_table`.

    Parameters
    ----------
    z, q_hi, B, eV, q_max, n_radial, n_nodes, device, dtype
        As for :func:`absorptive_table`.

    Returns
    -------
    Tensor
        ``(n_nodes,)`` slope [Angstrom / Angstrom^2], the quadrature of
        :func:`tds_absorptive_form_factor` with ``derivative_in_b=True``.
    """
    nodes = torch.linspace(0.0, float(q_hi), int(n_nodes), dtype=dtype, device=device)
    return tds_absorptive_form_factor(
        z, nodes, B=B, eV=eV, q_max=q_max, n_radial=n_radial, derivative_in_b=True
    )


def catmull_rom(values: Tensor, spacing: float, x: Tensor) -> Tensor:
    """Cubic (Catmull-Rom) interpolation of ``values`` on nodes ``k * spacing``.

    The function is taken even about 0 (ghost node ``values[1]`` at ``-spacing``)
    and linear past the last node (ghost ``2 v[-1] - v[-2]``).

    Parameters
    ----------
    values : Tensor
        ``(n,)`` real table, ``n >= 2``, at nodes ``0, spacing, ...``.
    spacing : float
        Node spacing [1/Angstrom], > 0.
    x : Tensor
        Any shape; evaluation points in ``[0, (n - 1) spacing]``, same device
        and dtype as ``values``.

    Returns
    -------
    Tensor
        Interpolated values with the shape of ``x``. Differentiable in ``x``
        and ``values``.

    Raises
    ------
    ValueError
        If any ``x`` is negative or beyond the last node, or the table has
        fewer than 2 nodes or a non-positive spacing.
    """
    n = values.shape[0]
    if n < 2 or not float(spacing) > 0.0:
        raise ValueError(f"need >= 2 nodes and spacing > 0; got {n}, {spacing}")
    top = (n - 1) * float(spacing)
    xd = x.detach()
    if xd.numel() and (float(xd.min()) < 0.0 or float(xd.max()) > top * (1.0 + 1e-12)):
        raise ValueError(f"x beyond the table [0, {top:.6g}] 1/A")
    u = (x / float(spacing)).clamp(0.0, n - 1.0)
    i = u.detach().floor().long().clamp(0, n - 2)
    s = u - i.to(u.dtype)
    ext = torch.cat([values[1:2], values, 2.0 * values[-1:] - values[-2:-1]])
    p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * (
        2.0 * p1
        + (p2 - p0) * s
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * s * s
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * s * s * s
    )

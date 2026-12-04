"""The elastic and absorptive channels of the Bloch structure factors.

Both sum over atoms with the phase ``exp(-2 pi i g.r_a)`` (see
:mod:`.structure_factors`). The inputs come from
:func:`._structure_overrides.atom_table` and
:func:`._structure_overrides.voltage_terms`, so positions, occupancies,
``<u^2>``, the anisotropic tensor and the beam energy may carry gradients.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from scatterem.physics._debye import element_debye_b
from scatterem.physics.atom_amplitudes import born_amplitude

from ._absorption import (
    absorptive_table,
    absorptive_table_slope,
    catmull_rom,
    frequency_of_square,
)
from ._structure_overrides import AtomTable, VoltageTerms, anisotropic_exponent

__all__ = ["absorptive_channel", "elastic_channel"]

_TABLE_MARGIN = 1.06  # f_abs table reaches 6 % past k_max (room for a deformation)
# f_abs node spacing [1/A]: Catmull-Rom error ~ h^3, measured 2e-7 of f_abs(0) at
# 0.01 (Li, O, Si, Ge, Au; B 0.2-1.5), 50 x below the quadrature bar (6e-6 at 0.03).
_TABLE_SPACING = 0.01
_TABLE_MIN_NODES = 33


def _prefactor(volt: VoltageTerms, values: Tensor, volume: Tensor) -> Tensor:
    """``values * gamma / (pi V)``, with the same bytes for a tensor energy.

    A tensor ``gamma`` divided by the volume rounds differently from the
    float path (``float / Tensor`` multiplies by the reciprocal), so the float
    value is used and the derivative rides on a factor of value exactly 1.
    """
    gamma = volt.gamma
    if not torch.is_tensor(gamma):
        return values * (gamma / (math.pi * volume))
    rel = gamma / float(gamma.detach())
    return (
        values
        * (float(gamma.detach()) / (math.pi * volume))
        * (1.0 + (rel - rel.detach()))
    )


def elastic_channel(
    phase: Tensor,
    atoms: AtomTable,
    weights: Tensor,
    gsq: Tensor,
    g_cart: Tensor,
    *,
    volt: VoltageTerms,
    volume: Tensor,
) -> Tensor:
    """Elastic ``U_g`` of the in-sphere rows, ``(M,)`` complex [1/Angstrom^2].

    ``U_g = (gamma / (pi V)) sum_a w_a occ_a f_e(|g|) DWF_a(g) exp(phase_a)``
    with ``DWF_a = exp(-2 pi^2 <u^2>_a |g|^2)``, or
    ``exp(-2 pi^2 g^T U_a g)`` when ``atoms.U`` is set (``g_cart`` rows).
    """
    U_el = torch.zeros_like(phase[:, 0])
    fe_cache: dict[int, Tensor] = {}
    for a in range(phase.shape[1]):
        za = int(atoms.Z[a])
        if za not in fe_cache:
            fe_cache[za] = born_amplitude(frequency_of_square(gsq), za)
        if atoms.U is None:
            dwf = torch.exp(-2.0 * math.pi**2 * atoms.u2[a] * gsq)  # exp(-B|g|^2/4)
        else:
            dwf = torch.exp(
                -2.0 * math.pi**2 * anisotropic_exponent(g_cart, atoms.U[a])
            )
        amp = weights[a] * atoms.occ[a] * fe_cache[za] * dwf  # (M,) real
        U_el = U_el + amp.to(phase.dtype) * phase[:, a]
    return _prefactor(volt, U_el, volume)


def _element_b(atoms: AtomTable, za: int) -> tuple[float, Tensor | None]:
    """Element ``B`` as the float of the default path and, if needed, a tensor.

    The tensor ``8 pi^2 sum(occ <u^2>) / sum(occ)`` (the plain mean when all
    occupancies are zero) is built only when occupancy or ``<u^2>`` require
    grad; its value is not used, only its derivative.
    """
    b = element_debye_b(
        atoms.Z.cpu(), atoms.occ.detach().cpu(), atoms.u2.detach().cpu(), za
    )
    if not (atoms.occ.requires_grad or atoms.u2.requires_grad):
        return b, None
    sel = atoms.Z == za
    occ, u2 = atoms.occ[sel], atoms.u2[sel]
    if float(occ.detach().sum()) <= 0.0:
        occ = torch.ones_like(occ)
    return b, 8.0 * math.pi**2 * (occ * u2).sum() / occ.sum()


def absorptive_channel(
    phase: Tensor,
    atoms: AtomTable,
    weights: Tensor,
    glen: Tensor,
    *,
    volt: VoltageTerms,
    volume: Tensor,
    k_max: float,
    q_max: float,
    n_radial: int,
) -> Tensor:
    """Absorptive Fourier coefficients ``U'_g`` of the in-sphere rows, ``(M,)`` complex.

    ``U'_g = (gamma / (pi V)) sum_a w_a occ_a f_abs,a(|g|) exp(phase_a)`` with
    the all-angle Einstein-model form factor of :mod:`._absorption`, tabulated
    once per element on nodes ``_TABLE_SPACING`` apart (at least
    ``_TABLE_MIN_NODES``) and interpolated (Catmull-Rom, error O(spacing^3))
    at ``|g|``. Each element uses its occupancy-weighted ``<u^2>``
    (:func:`~scatterem.physics._debye.element_debye_b`; ``trace(U) / 3`` for
    an anisotropic atom), exact when all atoms of an element share one
    ``<u^2>``. With occupancy or ``<u^2>`` requiring grad, the table gets the
    first-order term ``(B - B.detach()) d f_abs / d B`` (zero in value).
    """
    q_hi = _TABLE_MARGIN * max(float(k_max), 1e-3)
    n_nodes = max(_TABLE_MIN_NODES, math.ceil(q_hi / _TABLE_SPACING) + 1)
    out = torch.zeros_like(phase[:, 0])
    per_element: dict[int, Tensor] = {}
    for a in range(phase.shape[1]):
        za = int(atoms.Z[a])
        if za not in per_element:
            b, b_t = _element_b(atoms, za)
            values, spacing = absorptive_table(
                za,
                q_hi,
                B=b,
                eV=volt.eV,
                q_max=q_max,
                n_radial=n_radial,
                n_nodes=n_nodes,
                device=glen.device,
                dtype=glen.dtype,
            )
            if b_t is not None:
                slope = absorptive_table_slope(
                    za,
                    q_hi,
                    B=b,
                    eV=volt.eV,
                    q_max=q_max,
                    n_radial=n_radial,
                    n_nodes=n_nodes,
                    device=glen.device,
                    dtype=glen.dtype,
                )
                values = values + (b_t - b_t.detach()) * slope
            per_element[za] = catmull_rom(values * volt.abs_factor, spacing, glen)
        amp = weights[a] * atoms.occ[a] * per_element[za]  # (M,) real
        out = out + amp.to(phase.dtype) * phase[:, a]
    return _prefactor(volt, out, volume)

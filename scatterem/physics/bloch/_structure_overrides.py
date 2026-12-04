"""Tensor inputs of the Bloch structure factors: atoms, thermal tensors, voltage.

:func:`atom_table` returns the per-atom tensors that
:func:`~scatterem.physics.bloch.dynamical_structure_factors` sums over.
Each per-atom array of an ``AtomSet`` or ``Phase`` can be replaced by a tensor (positions,
occupancy, ``<u^2>``), and an anisotropic displacement tensor ``U`` can be
given. An override that equals the table gives the same bytes, so the gradient
path and the default forward are one computation.

:func:`voltage_terms` turns a float or tensor beam energy into the float
values that the default path uses and, for a tensor, a gradient path with the
same value bit for bit (``value + (t - t.detach())`` terms: the added term is
exactly zero in the forward and carries the exact first derivative).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from scatterem.physics.constants import (
    DERIVED_ELECTRON_REST_EV,
    debroglie_at,
    gamma_at,
)

from ._lattice import displacement_tensors, fractional_positions

__all__ = [
    "AtomTable",
    "VoltageTerms",
    "anisotropic_exponent",
    "atom_table",
    "voltage_terms",
]

_SYMMETRY_TOL = 1e-10  # relative asymmetry of U refused above this
_EIGEN_TOL = 1e-12  # A^2; an eigenvalue of U below -this is refused


@dataclass
class AtomTable:
    """Per-atom inputs of the structure-factor sums.

    Attributes
    ----------
    frac : Tensor
        ``(N, 3)`` fractional positions.
    Z : Tensor
        ``(N,)`` int64 atomic numbers.
    occ : Tensor
        ``(N,)`` occupancies.
    u2 : Tensor
        ``(N,)`` isotropic ``<u^2>`` [A^2]; ``trace(U) / 3`` when ``U`` is set.
    U : Tensor or None
        ``(N, 3, 3)`` Cartesian displacement tensors [A^2], or None.
    """

    frac: Tensor
    Z: Tensor
    occ: Tensor
    u2: Tensor
    U: Tensor | None


def _real(name: str, x, shape: tuple[int, ...], device, dtype) -> Tensor:
    """``x`` as a real ``dtype`` tensor of ``shape`` on ``device``; refuses the rest."""
    t = torch.as_tensor(x)
    if t.is_complex():
        raise ValueError(f"{name} must be real")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}; got {tuple(t.shape)}")
    if not bool(torch.isfinite(t.detach()).all()):
        raise ValueError(f"{name} must be finite")
    return t.to(device=device, dtype=dtype)


def _check_tensor(u: Tensor) -> None:
    """Refuse a non-symmetric ``U`` or one with a negative eigenvalue."""
    ud = u.detach()
    scale = ud.abs().amax().clamp_min(1e-30)
    if float((ud - ud.transpose(-1, -2)).abs().amax()) > _SYMMETRY_TOL * float(scale):
        raise ValueError("u_aniso must be symmetric")
    if ud.numel() and float(torch.linalg.eigvalsh(ud).min()) < -_EIGEN_TOL:
        raise ValueError("u_aniso has a negative eigenvalue")


def _effective_u2(
    Z: Tensor, u2: Tensor, thermal_sigma: float | dict[int, float] | None
) -> Tensor:
    """Per-atom <u^2> [Angstrom^2], optionally overridden by ``thermal_sigma`` (=<u>)."""
    if thermal_sigma is None:
        return u2
    if isinstance(thermal_sigma, dict):
        out = u2.clone()
        for z, sig in thermal_sigma.items():
            out[Z == int(z)] = float(sig) ** 2
        return out
    return torch.full_like(u2, float(thermal_sigma) ** 2)


def atom_table(
    structure,
    *,
    positions=None,
    occupancy=None,
    u2=None,
    u_aniso=None,
    thermal_sigma: float | dict[int, float] | None = None,
    deformation=None,
    device=None,
    dtype: torch.dtype = torch.float64,
) -> AtomTable:
    """Per-atom tensors of ``structure`` with the given overrides.

    Parameters
    ----------
    structure : AtomSet or Phase
        Atoms as read by ``fractional_positions``; the optional ``(N, 3, 3)``
        tensors (``.adp`` of the ``AtomSet`` or ``Phase``) [A^2] are used when
        ``u_aniso`` is None and ``thermal_sigma`` is None.
    positions, occupancy, u2, u_aniso : Tensor or None, optional
        ``(N, 3)`` fractional, ``(N,)`` >= 0, ``(N,)`` [A^2] >= 0 and
        ``(N, 3, 3)`` [A^2] symmetric positive semi-definite, Cartesian in the
        frame of the cell rows. Each replaces its column for every purpose.
        With ``u_aniso``, ``thermal_sigma`` and ``u2`` all None, the
        structure's own ``.adp`` (if any) is used; a ``u2`` override
        replaces it too (the atoms are then isotropic).
    thermal_sigma : float or dict or None, optional
        As in ``dynamical_structure_factors``; refused with ``u2`` or ``u_aniso``.
    deformation : Tensor or None, optional
        ``(3, 3)`` ``F``; the structure's own tensor becomes ``F U F^T``. An
        explicit ``u_aniso`` is taken as given (frame of the deformed cell).
    device : torch.device or str or None, optional
        Device of the result.
    dtype : torch.dtype, optional
        Real dtype of the result.

    Returns
    -------
    AtomTable
        The tensors; overrides keep their autograd graph.

    Raises
    ------
    ValueError
        For a wrong shape, a complex or non-finite value, a negative
        occupancy or ``u2``, a non-symmetric ``u_aniso`` or one with a negative
        eigenvalue, or ``thermal_sigma`` with ``u2`` or ``u_aniso``.
    """
    if thermal_sigma is not None and (u2 is not None or u_aniso is not None):
        raise ValueError("thermal_sigma cannot be combined with u2 or u_aniso")
    frac, Z, occ, msd = fractional_positions(structure)
    n = frac.shape[0]
    if positions is not None:
        frac = _real("positions", positions, (n, 3), device, dtype)
    if occupancy is not None:
        occ = _real("occupancy", occupancy, (n,), device, dtype)
        if bool((occ.detach() < 0).any()):
            raise ValueError("occupancy must be >= 0")
    if u2 is not None and u_aniso is not None:  # trace(U) / 3 would drop u2
        raise ValueError("give u2 or u_aniso, not both")
    if u2 is not None:
        msd = _real("u2", u2, (n,), device, dtype)
        if bool((msd.detach() < 0).any()):
            raise ValueError("u2 must be >= 0")
    implicit = u_aniso is None and thermal_sigma is None and u2 is None
    if implicit:  # a u2 override replaces the structure's tensor as well
        u_aniso = displacement_tensors(structure)
    U = None
    if u_aniso is not None:
        U = _real("u_aniso", u_aniso, (n, 3, 3), device, dtype)
        _check_tensor(U)
        if implicit and deformation is not None:  # the tensor follows x' = F x
            f = torch.as_tensor(deformation, dtype=dtype, device=device)
            U = f @ U @ f.transpose(0, 1)
        msd = torch.diagonal(U, dim1=-2, dim2=-1).sum(-1) / 3.0
    frac = frac.to(device=device, dtype=dtype)
    occ = occ.to(device=device, dtype=dtype)
    msd = _effective_u2(Z, msd, thermal_sigma).to(device=device, dtype=dtype)
    return AtomTable(frac=frac, Z=Z.to(device=device), occ=occ, u2=msd, U=U)


def anisotropic_exponent(g_cart: Tensor, U: Tensor) -> Tensor:
    """``g^T U g`` per row of ``g_cart`` (``(M, 3)``) for one ``(3, 3)`` tensor."""
    return ((g_cart @ U) * g_cart).sum(dim=-1)


@dataclass
class VoltageTerms:
    """Float beam-energy terms and their gradient factors.

    Attributes
    ----------
    eV : float
        Beam energy [eV] as a float.
    gamma : float or Tensor
        Relativistic factor; a 0-d tensor (value equal to the float) for a
        tensor energy.
    wavelength : float or Tensor
        Electron wavelength [A]; a 0-d tensor for a tensor energy.
    abs_factor : float or Tensor
        ``1.0``, or a 0-d tensor of value exactly 1 that carries
        ``d ln(gamma lambda) / d eV`` (the factor ``h / 2 m0 v`` of ``f_abs``).
    """

    eV: float
    gamma: float | Tensor
    wavelength: float | Tensor
    abs_factor: float | Tensor

    @property
    def wavelength_float(self) -> float:
        """The wavelength [A] as a float (the default path's value)."""
        lam = self.wavelength
        return float(lam.detach()) if torch.is_tensor(lam) else lam


def voltage_terms(eV: float | Tensor) -> VoltageTerms:
    """Beam-energy terms for a float or a 0-d tensor ``eV``.

    Parameters
    ----------
    eV : float or Tensor
        Beam energy [eV] (``> 0``); a tensor must be real and 0-d.

    Returns
    -------
    VoltageTerms
        For a float, the float values of the default path. For a tensor, the
        same values bit for bit with the exact first derivatives
        ``d gamma / d eV = 1 / E0`` and
        ``d ln lambda / d eV = -(1 + eV / E0) / (2 eV (1 + eV / (2 E0)))``.

    Raises
    ------
    ValueError
        For a tensor that is not 0-d or is complex.
    """
    if not torch.is_tensor(eV):
        e = float(eV)
        return VoltageTerms(e, gamma_at(e), debroglie_at(e), 1.0)
    if eV.dim() != 0 or eV.is_complex():
        raise ValueError(
            f"eV must be a float or a real 0-d tensor; got {tuple(eV.shape)}"
        )
    eV = eV.to(torch.float64)  # a float32 energy would round the derived terms
    e = float(eV.detach())
    gamma_f, lam_f = gamma_at(e), debroglie_at(e)
    delta = eV - eV.detach()  # exactly 0, carries d/d eV
    gamma = gamma_f + delta / DERIVED_ELECTRON_REST_EV
    p2 = eV * (1.0 + eV / (2.0 * DERIVED_ELECTRON_REST_EV))  # lambda ~ p2**-0.5
    p2_f = e * (1.0 + e / (2.0 * DERIVED_ELECTRON_REST_EV))
    lam_rel = (p2 / p2_f) ** -0.5
    lam = lam_f + lam_f * (lam_rel - lam_rel.detach())
    gl_rel = (gamma / gamma_f) * lam_rel
    abs_factor = 1.0 + (gl_rel - gl_rel.detach())
    return VoltageTerms(e, gamma, lam, abs_factor)

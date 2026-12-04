"""Complex dynamical structure factors ``U_g`` for Bloch-wave diffraction.

``U_g`` are the relativistically corrected Fourier coefficients of the (complex,
absorptive) crystal potential, units 1/Angstrom^2:

    U_g = (gamma_rel / (pi * V_cell))
          * sum_a w_a occ_a f_e(|g|, Z_a) DWF_a(g) exp(-2*pi*i (h x_a + k y_a + l z_a))
        + i * absorption_scale * (gamma_rel / (pi * V_cell))
          * sum_a w_a occ_a f_abs(|g|, Z_a) exp(-2*pi*i (h x_a + k y_a + l z_a))

Sign convention: the waves are ``exp(+2 pi i k.r)`` and the solver propagates
``exp(+2 pi i gamma t)``, so ``U_g`` is the coefficient of ``exp(+2 pi i g.r)``
in ``U(r)`` and carries ``exp(-2 pi i g.r_a)``.

* **Elastic** (real) part: the Lobato & Van Dyck (2014) electron scattering
  amplitude ``f_e`` (reused from :mod:`scatterem.physics.atom_amplitudes`,
  ``units="A"``), attenuated by the Debye-Waller amplitude factor
  ``DWF(g) = exp(-B|g|^2/4) = exp(-2 pi^2 <u^2> |g|^2)``.
* **Absorptive** (imaginary) part: the Einstein-model TDS form factor ``f_abs``
  of :mod:`._absorption`, integrated over all angles, with the elastic
  prefactor ``gamma/(pi V)``. ``absorption_scale = 1`` is the physical value
  (tested against Bird & King 1990, Weickenmeier & Kohl 1991 and Peng et al.
  1996). Plasmon and core losses, which
  mainly raise the mean absorption ``U'_0`` (Weickenmeier & Kohl 1991,
  p. 592), are not included.

The whole computation is torch and differentiable; thread a per-atom ``weights``
leaf tensor to get ``dU_g / d w_a``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from scatterem.crystal.lattice import as_basis, reciprocal_basis, reciprocal_vectors

from ._channels import absorptive_channel, elastic_channel
from ._lattice import _hkl_box
from ._structure_overrides import atom_table, voltage_terms

__all__ = ["StructureFactors", "dynamical_structure_factors"]

_TWO_PI = 2.0 * math.pi


def _in_sphere_lengths(gsq: Tensor) -> Tensor:
    """``|g|`` from ``|g|^2`` with a finite gradient at ``g = 0``.

    Equal to ``gsq.clamp_min(0).sqrt()`` bit for bit; the gradient at
    ``gsq <= 0`` is 0 instead of ``inf`` (which made the 000 row NaN).

    Parameters
    ----------
    gsq : Tensor
        ``|g|^2`` [1/Angstrom^2], any shape, real.

    Returns
    -------
    Tensor
        ``|g|`` [1/Angstrom], the shape, dtype and device of ``gsq``.
    """
    pos = gsq > 0
    root = torch.sqrt(torch.where(pos, gsq, torch.ones_like(gsq)))
    return torch.where(pos, root, torch.zeros_like(gsq))


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if real_dtype == torch.float64 else torch.complex64


@dataclass
class StructureFactors:
    """A dense, differentiable lookup table of ``U_g`` over an hkl box.

    ``grid[h + n, k + n, l + n] == U_{hkl}`` with ``n = offset``; entries with
    ``|g| > k_max`` are zero. ``__call__`` / :meth:`offdiagonal` gather from it
    so the dynamical matrix stays differentiable in the underlying potential.

    Parameters
    ----------
    grid : Tensor
        Dense structure-factor box, shape ``(2n+1, 2n+1, 2n+1)``, complex.
    offset : int
        Box half-width ``n``; index ``n`` corresponds to ``hkl = 0``.
    cell : Tensor
        Real-space unit cell, shape ``(3, 3)``.
    lat_inv : Tensor
        Reciprocal lattice matrix, shape ``(3, 3)``.
    volume : Tensor
        Unit cell volume (scalar).
    wavelength : float
        Electron wavelength [Angstrom] for the beam energy used to build
        the table.
    k_max : float
        Maximum ``|g|`` [1/Angstrom] tabulated in ``grid``.
    wavelength_grad : Tensor or None
        For a tensor beam energy, the wavelength as a 0-d tensor (value equal
        to ``wavelength``) that carries ``d / d eV``. None (default)
        otherwise.
    """

    grid: Tensor  # (2n+1, 2n+1, 2n+1) complex
    offset: int  # n
    cell: Tensor  # (3, 3) real
    lat_inv: Tensor  # (3, 3) real
    volume: Tensor  # scalar
    wavelength: float
    k_max: float
    wavelength_grad: Tensor | None = None

    @property
    def U000(self) -> Tensor:
        """Return the mean inner potential ``U_{000}`` (the ``g=0`` entry)."""
        n = self.offset
        return self.grid[n, n, n]

    def __call__(self, dhkl: Tensor) -> Tensor:
        """Gather ``U`` for integer index triples ``dhkl`` (..., 3). Out-of-box -> 0."""
        n = self.offset
        idx = dhkl.long() + n
        sz = self.grid.shape[0]
        valid = ((idx >= 0) & (idx < sz)).all(dim=-1)
        idx_c = idx.clamp(0, sz - 1)
        vals = self.grid[idx_c[..., 0], idx_c[..., 1], idx_c[..., 2]]
        return vals * valid.to(vals.dtype)

    def offdiagonal(self, hkl: Tensor) -> Tensor:
        """Off-diagonal structure matrix block ``A_off[j, m] = U_{hkl_j - hkl_m}``.

        Parameters
        ----------
        hkl : Tensor
            Integer Miller indices of the beams, shape ``(n_beams, 3)``.

        Returns
        -------
        Tensor
            Off-diagonal coupling block, shape ``(n_beams, n_beams)``, complex.
        """
        diff = hkl[:, None, :] - hkl[None, :, :]
        return self(diff)


def _sphere_rows(
    lat_inv: Tensor, k_max: float, device: torch.device | str | None, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Rows of the hkl cube with ``|g| <= k_max``.

    An oblique cell's cube can be ~1e3x larger than the sphere, so the caller
    computes ``U`` only on these rows and scatters it into a zero cube.

    Parameters
    ----------
    lat_inv : Tensor
        Reciprocal basis rows [1/Angstrom], shape ``(3, 3)``.
    k_max : float
        Maximum ``|g|`` [1/Angstrom].
    device : torch.device or str or None
        Device of the returned tensors.
    dtype : torch.dtype
        Real dtype of ``hkl_f`` and ``gsq``.

    Returns
    -------
    hkl_f : Tensor
        In-sphere indices as ``dtype``, shape ``(M, 3)``, in cube order.
    gsq : Tensor
        ``|g|**2`` [1/Angstrom^2] of those rows, shape ``(M,)``.
    g_cart : Tensor
        Their Cartesian ``g`` [1/Angstrom], shape ``(M, 3)``.
    inside : Tensor
        Their flat positions in the cube, shape ``(M,)``, int64.
    n_box : int
        Number of cube entries, ``(2 n + 1)**3``.
    """
    hkl = _hkl_box(lat_inv, k_max).to(device=device)
    g_cart = reciprocal_vectors(hkl.to(dtype), lat_inv, full_precision=False)
    gsq = (g_cart * g_cart).sum(dim=1)
    inside = (gsq.clamp_min(0).sqrt() <= k_max).nonzero()[:, 0]
    return hkl[inside].to(dtype), gsq[inside], g_cart[inside], inside, hkl.shape[0]


def _atom_weights(
    weights: Tensor | None, n_atoms: int, device, dtype: torch.dtype
) -> Tensor:
    """Per-atom multipliers (ones if ``weights`` is None), on ``device`` in ``dtype``."""
    if weights is None:
        return torch.ones(n_atoms, dtype=dtype, device=device)
    return weights.to(device=device, dtype=dtype)


def _fold(
    U: Tensor, glen: Tensor, k_max: float, tol: float, inside: Tensor, n_box: int
) -> tuple[Tensor, int]:
    """Zero couplings beyond ``k_max`` / below ``tol`` and fill the dense box.

    Returns the ``(sz, sz, sz)`` complex grid and its half-width ``n``.
    """
    keep = glen <= k_max
    if tol > 0.0:
        keep = keep & (U.abs() >= tol)
    U = U * keep.to(U.dtype)
    grid = torch.zeros(n_box, dtype=U.dtype, device=U.device).index_put((inside,), U)
    sz = int(round(n_box ** (1.0 / 3.0)))  # n_box == sz**3 exactly
    return grid.reshape(sz, sz, sz), (sz - 1) // 2


def _deformed_cell(structure, deformation, device, dtype: torch.dtype) -> Tensor:
    """Cell rows ``a_i' = F a_i`` (the plain cell for ``deformation`` None)."""
    cell = as_basis(structure).to(device=device, dtype=dtype)
    if deformation is None:
        return cell
    f = torch.as_tensor(deformation, dtype=dtype, device=device)
    if tuple(f.shape) != (3, 3):
        raise ValueError(f"deformation must be (3, 3); got {tuple(f.shape)}")
    if float(torch.linalg.det(f.detach())) <= 0.0:
        raise ValueError("deformation must have a positive determinant")
    return cell @ f.transpose(0, 1)  # rows a_i' = F a_i


def dynamical_structure_factors(
    structure,
    *,
    eV: float | Tensor,
    k_max: float,
    method: str = "tds",
    thermal_sigma: float | dict[int, float] | None = None,
    weights: Tensor | None = None,
    deformation: Tensor | None = None,
    absorption_scale: float = 1.0,
    absorption_qmax: float = 60.0,
    absorption_n_radial: int = 256,
    tol_structure_factor: float = 0.0,
    device=None,
    dtype: torch.dtype = torch.float64,
    positions: Tensor | None = None,
    occupancy: Tensor | None = None,
    u2: Tensor | None = None,
    u_aniso: Tensor | None = None,
) -> StructureFactors:
    """Build the complex ``U_g`` table for a crystal.

    Parameters
    ----------
    structure : AtomSet or Phase
        Crystal: an :class:`~scatterem.physics.atom_set.AtomSet` or a
        :class:`~scatterem.crystal.phase.Phase` (``fi`` fractional along cell
        edge ``i``; see ``_lattice.fractional_positions``).
    eV : float or Tensor
        Beam energy [eV]. A real 0-d tensor gives the float result bit for
        bit and carries ``d/d eV`` through ``gamma``, the ``h / 2 m0 v`` of
        ``f_abs`` and ``wavelength_grad``.
    k_max : float
        Maximum ``|g|`` [1/Angstrom] for which to tabulate ``U_g``. For a Bloch
        simulation with beams out to ``k_beam`` use ``k_max = 2 * k_beam`` so every
        beam-pair difference ``g - h`` is represented.
    method : str
        One of ``"tds"``, ``"lobato"`` or ``"lobato-absorptive"``.
        ``"lobato"`` -> real (elastic-only) ``U_g``; ``"lobato-absorptive"`` ->
        ``U_g (1 + 0.1 i)`` (crude); ``"tds"`` (default) -> Lobato elastic +
        ``i`` * the all-angle Einstein-model TDS absorptive potential.
    thermal_sigma : float or dict, optional
        RMS displacement <u> [Angstrom] (a dict maps ``Z`` to the value);
        overrides the per-atom ``<u^2>`` carried
        by the structure when given.
    weights : Tensor, optional
        Shape ``(n_atoms,)``.
        Per-atom multiplier (leaf tensor for autograd).
    deformation : Tensor, optional
        Shape ``(3, 3)``. Homogeneous deformation gradient ``F`` in the
        crystal Cartesian frame (``x' = F x``): the cell rows become
        ``a_i' = F a_i``, reciprocal vectors ``F^-T g``, the volume
        ``det(F) V``; fractional positions are unchanged. The table and the
        returned ``cell``, ``lat_inv`` and ``volume`` are differentiable in
        ``F``. Default None (no
        deformation). ``ValueError`` for another shape or ``det F <= 0``.
    absorption_scale : float
        Factor on the absorptive channel (default 1.0, the physical value).
    absorption_qmax, absorption_n_radial : float, int
        Upper limit [1/Angstrom] of the all-angle integral (default 60, Bird &
        King's s = 30) and the number of radial Gauss-Legendre nodes of
        :func:`~scatterem.physics.bloch._absorption.tds_absorptive_form_factor`
        (default 256, >= 8; a quarter of them, at least 4, on the ``1/|p|``
        tail; the angle has 48 nodes). ``absorption_qmax`` must be positive.
    tol_structure_factor : float
        Weak-beam threshold [1/Angstrom^2]; reflections with ``|U_g| < tol`` are
        zeroed (no coupling). Default 0.0 keeps every in-sphere reflection.
    device : torch.device or str, optional
        Device the computation runs on.
    dtype : torch.dtype
        Real floating dtype used for the computation; the complex table's
        dtype is derived from it (``complex128`` for ``float64``, else
        ``complex64``).
    positions : Tensor, optional
        ``(n_atoms, 3)`` fractional positions; replace ``structure.fractional``.
    occupancy : Tensor, optional
        ``(n_atoms,)`` occupancies >= 0; replace ``structure.site_fraction``.
    u2 : Tensor, optional
        ``(n_atoms,)`` isotropic ``<u^2>`` [Angstrom^2] >= 0; replaces
        the structure's ``<u^2>``. Not together with ``u_aniso``.
    u_aniso : Tensor, optional
        ``(n_atoms, 3, 3)`` symmetric positive semi-definite displacement
        tensors ``U`` [Angstrom^2], Cartesian in the frame of the cell rows
        (of the deformed cell when ``deformation`` is given). The elastic
        Debye-Waller factor becomes ``exp(-2 pi^2 g^T U g)``; the absorptive
        channel uses ``trace(U) / 3``. None uses the structure's tensors
        (``.adp`` of the ``AtomSet`` or ``Phase``) if it has them, turned to ``F U F^T`` by ``deformation``, unless
        ``thermal_sigma`` or ``u2`` is given (a ``u2`` override makes every
        atom isotropic).

    Returns
    -------
    StructureFactors
        Dense lookup table of ``U_g`` over the hkl box out to ``k_max``.

    Raises
    ------
    ValueError
        If ``method`` is unknown, ``absorption_qmax`` is None or not positive,
        ``deformation`` is not ``(3, 3)`` or has ``det F <= 0``, or an
        override is refused (``_structure_overrides.atom_table``).

    Notes
    -----
    The ``"tds"`` absorptive channel is the Einstein-model (Hall-Hirsch) TDS
    absorptive potential ``U'_g = (gamma / (pi V)) sum_a w_a occ_a f_abs,a(|g|)
    exp(-2 pi i g.r_a)``, with the prefactor of the elastic ``U_g`` and
    ``f_abs`` integrated over all angles up to ``absorption_qmax``
    (:mod:`scatterem.physics.bloch._absorption`). ``absorption_scale = 1``
    is the physical value, checked against
    Bird & King (1990), Weickenmeier & Kohl (1991) and Peng et al. (1996). The
    channel holds no plasmon or core loss. Each element takes one ``<u^2>``,
    the occupancy-weighted mean over its atoms; ``<u^2>`` that differs between
    atoms of one element is not resolved. ``f_abs`` is not differentiable in
    ``<u^2>`` (the tables are built from floats).
    """
    method = method.lower()
    if method not in ("tds", "lobato", "lobato-absorptive"):
        raise ValueError(f"unknown method {method!r}")
    if absorption_qmax is None or not float(absorption_qmax) > 0.0:
        raise ValueError(
            f"absorption_qmax must be a positive float [1/A]; got {absorption_qmax!r}"
        )

    cdtype = _complex_dtype(dtype)
    cell = _deformed_cell(structure, deformation, device, dtype)
    lat_inv, volume = reciprocal_basis(cell)

    ov: dict[str, Any] = dict(positions=positions, occupancy=occupancy, u2=u2)
    ov.update(u_aniso=u_aniso, thermal_sigma=thermal_sigma, deformation=deformation)
    atoms = atom_table(structure, device=device, dtype=dtype, **ov)
    weights = _atom_weights(weights, atoms.frac.shape[0], device, dtype)
    volt = voltage_terms(eV)

    # In-sphere rows of the hkl box covering |g| <= k_max.
    hkl_f, gsq, g_cart, inside, n_box = _sphere_rows(lat_inv, k_max, device, dtype)
    glen = _in_sphere_lengths(gsq)

    # Phase factor exp(2*pi*i hkl.r_a) for every reflection & atom: (M, n_atoms).
    # U_g is the coefficient of exp(+2 pi i g.r) in U(r): the waves are
    # exp(+2 pi i k.r) and propagate as exp(+2 pi i gamma t), so the
    # atom at r_a contributes exp(-2 pi i g.r_a).
    phase = torch.exp(-1j * _TWO_PI * (hkl_f @ atoms.frac.transpose(0, 1)).to(cdtype))

    U = elastic_channel(phase, atoms, weights, gsq, g_cart, volt=volt, volume=volume)
    if method == "lobato-absorptive":
        U = U * (1.0 + 0.1j)
    elif method == "tds":
        U = U + 1j * absorption_scale * absorptive_channel(
            phase,
            atoms,
            weights,
            glen,
            volt=volt,
            volume=volume,
            k_max=k_max,
            q_max=float(absorption_qmax),
            n_radial=int(absorption_n_radial),
        )

    grid, n = _fold(U, glen, k_max, tol_structure_factor, inside, n_box)
    return StructureFactors(
        grid=grid,
        offset=n,
        cell=cell,
        lat_inv=lat_inv,
        volume=volume,
        wavelength=volt.wavelength_float,
        wavelength_grad=volt.wavelength if torch.is_tensor(volt.wavelength) else None,
        k_max=float(k_max),
    )

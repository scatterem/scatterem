"""Reciprocal-lattice geometry for Bloch-wave dynamical diffraction.

Pure-torch (differentiable) helpers that turn a crystal cell + orientation into
the quantities the dynamical solver needs: a list of reflections (beams) and
per-beam excitation errors. The lattice geometry they build on (the reciprocal
basis, the zone-axis frame, the cell as a (3, 3) basis) is in
:mod:`scatterem.crystal.lattice`.

Conventions:

* Crystallographic reciprocal vectors ``g = 1/d_hkl`` [1/Angstrom], **no** 2*pi
  in ``g`` (the 2*pi lives in phase factors ``exp(2*pi*i g.r)``).
* ``cell`` is a (3, 3) tensor whose **rows** are the real-space lattice vectors
  [Angstrom]; ``lat_inv`` rows are the reciprocal basis, ``a_i . b_j = delta_ij``.
* ``g_cart = hkl @ lat_inv`` (row-vector convention).
* Orientation matrix ``R = [x_hat | y_hat | z_hat]`` (columns); ``z_hat`` is the
  beam / zone-axis direction. Lattice -> Cartesian is ``v_cart = cell^T @ v``.

The excitation error is written purely with rotation-invariant dot products
(De Graef, curved-Ewald form with foil-normal correction):

    s_g = (2 (g . z_hat) - lambda |g|^2) / (2 (n_hat . z_hat) - 2 lambda (g . n_hat))

so tilting the beam is just supplying a new ``z_hat`` -- no rotation matrix is
needed for ``s_g`` itself (only for projecting reflections onto the detector).

"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from scatterem._full_precision import full_precision_matmul
from scatterem.crystal.lattice import (
    reciprocal_basis,
    reciprocal_vectors,
    zone_axis_frame,
)
from scatterem.crystal.phase import Phase
from scatterem.physics.atom_set import AtomSet




def fractional_positions(structure) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per-atom (fractional position, Z, occupancy, mean-square displacement).

    ``structure`` is an :class:`~scatterem.physics.atom_set.AtomSet` or a
    :class:`~scatterem.crystal.phase.Phase` (else ``TypeError``); both give
    ``fractional`` (``[:, i]`` the fraction of cell edge ``i``), ``element_z``,
    ``site_fraction`` and ``msd`` [Angstrom^2]. The Bloch code puts edge ``i``
    along its Cartesian axis ``i``; multislice reads the same axes as
    ``(y, x, depth)``.
    """
    _check_structure(structure)
    f64 = torch.float64
    frac = torch.as_tensor(np.array(structure.fractional), dtype=f64)
    Z = torch.as_tensor(np.array(structure.element_z, dtype=np.int64))
    occ = torch.as_tensor(np.array(structure.site_fraction), dtype=f64)
    u2 = torch.as_tensor(np.array(structure.msd), dtype=f64)
    return frac, Z, occ, u2


def displacement_tensors(structure):
    """``structure.adp`` of an ``AtomSet`` or a ``Phase``: (N, 3, 3) or None."""
    _check_structure(structure)
    return structure.adp


def _check_structure(structure) -> None:
    if not isinstance(structure, (AtomSet, Phase)):
        raise TypeError(
            f"structure must be an AtomSet or a Phase; got {type(structure).__name__}"
        )


def _hkl_box(lat_inv: Tensor, k_max: float) -> Tensor:
    """All integer (h, k, l) triples in a cube that holds every ``|g| <= k_max``.

    With real-space rows ``a_i`` and ``g = sum_j h_j a*_j``, the index is
    ``h_i = g . a_i``. So ``|h_i| <= k_max |a_i|`` holds for any cell, reduced
    or not. The cube half-width is ``n = max_i ceil(k_max |a_i|)``.

    Parameters
    ----------
    lat_inv : Tensor
        Shape ``(3, 3)``. Reciprocal basis rows [1/Angstrom], no 2*pi,
        ``cell @ lat_inv.T = I`` (see :func:`scatterem.crystal.lattice.reciprocal_basis`).
    k_max : float
        Maximum reciprocal-space radius [1/Angstrom].

    Returns
    -------
    Tensor
        Integer triples, shape ``((2 n + 1)**3, 3)``, in ``meshgrid`` ``"ij"``
        order (h slowest). Callers reshape the cube into a dense grid.
    """
    cell = torch.linalg.inv(lat_inv.detach().to(torch.float64)).transpose(0, 1)
    n = int(math.ceil(k_max * float(cell.norm(dim=1).max())))
    rng = torch.arange(-n, n + 1, device=lat_inv.device)
    H, K, L = torch.meshgrid(rng, rng, rng, indexing="ij")
    return torch.stack([H.reshape(-1), K.reshape(-1), L.reshape(-1)], dim=1)  # (M, 3)


def enumerate_beams(
    cell: Tensor,
    *,
    k_max: float,
    zone_axis: Sequence[float] | None = None,
    foil_normal: Sequence[float] | None = None,
    wavelength: float | None = None,
    s_max: float | None = None,
    lattice: bool = True,
) -> tuple[Tensor, Tensor]:
    """Enumerate reflections within ``|g| <= k_max``, optionally near the Ewald sphere.

    Parameters
    ----------
    cell : torch.Tensor
        (3, 3) real-space lattice vectors (rows), in Angstrom.
    k_max : float
        Maximum reciprocal-space radius, in 1/Angstrom.
    zone_axis : sequence of float, optional
        Zone-axis direction; required together with ``wavelength`` when
        ``s_max`` is given. Default is None.
    foil_normal : sequence of float, optional
        Foil-normal direction, forwarded to
        :func:`~scatterem.crystal.lattice.zone_axis_frame`.
        Default is None (uses ``zone_axis``).
    wavelength : float, optional
        Electron wavelength, in Angstrom; required together with
        ``zone_axis`` when ``s_max`` is given. Default is None.
    s_max : float, optional
        If given, further restrict reflections to excitation error
        ``|s_g| <= s_max`` (the excited beams of a Laue zone).
        Default is None (no excitation-error restriction).
    lattice : bool, optional
        Forwarded to :func:`~scatterem.crystal.lattice.zone_axis_frame` when
        ``s_max`` is given.
        Default is True.

    Returns
    -------
    hkl : torch.Tensor
        Integer Miller indices, shape (N, 3), with the central beam
        ``(0, 0, 0)`` first.
    g_cart : torch.Tensor
        Cartesian reciprocal-space vectors, shape (N, 3), in 1/Angstrom.
    """
    lat_inv, _ = reciprocal_basis(cell)
    hkl = _hkl_box(lat_inv, k_max)
    g_cart = reciprocal_vectors(hkl.to(cell.dtype), lat_inv, full_precision=False)
    glen = g_cart.norm(dim=1)
    keep = glen <= k_max
    if s_max is not None:
        if zone_axis is None or wavelength is None:
            raise ValueError("s_max requires zone_axis and wavelength.")
        _, z_hat, n_hat = zone_axis_frame(
            cell, zone_axis, foil_normal=foil_normal, lattice=lattice
        )
        s = excitation_errors(g_cart, wavelength, z_hat, n_hat).reshape(-1)
        keep = keep & (s.abs() <= s_max)
    hkl, g_cart = hkl[keep], g_cart[keep]

    # Put (0, 0, 0) first.
    central = (hkl.abs().sum(dim=1) == 0).nonzero(as_tuple=True)[0]
    if central.numel() == 0:
        zero = torch.zeros(1, 3, dtype=hkl.dtype, device=hkl.device)
        hkl = torch.cat([zero, hkl], dim=0)
        g_cart = torch.cat(
            [torch.zeros(1, 3, dtype=g_cart.dtype, device=g_cart.device), g_cart], dim=0
        )
    else:
        i0 = int(central[0])
        # Build the reorder index with torch.arange rather than from a python
        # list: with a single surviving reflection the "everything but i0" list
        # is empty, and an empty torch.tensor([]) defaults to float32, which
        # promotes the whole concatenated index to float and makes the gather
        # below raise (indices must be an integer dtype).
        idx = torch.arange(hkl.shape[0], device=hkl.device)
        order = torch.cat([idx[i0 : i0 + 1], idx[idx != i0]])
        hkl, g_cart = hkl[order], g_cart[order]
    return hkl, g_cart


def excitation_errors(
    g_cart: Tensor,
    wavelength: float | Tensor,
    z_hat: Tensor,
    n_hat: Tensor,
) -> Tensor:
    """Excitation (deviation) errors ``s_g`` [1/Angstrom].

    Curved-Ewald form with foil-normal correction, written with rotation-
    invariant dot products::

        s_g = (2 (g . z_hat) - lambda |g|^2)
              / (2 (n_hat . z_hat) - 2 lambda (g . n_hat))

    Parameters
    ----------
    g_cart : Tensor
        Shape ``(N, 3)``.
        Cartesian reciprocal vectors of the reflections [1/Angstrom].
    wavelength : float or Tensor
        Electron wavelength lambda [Angstrom] (a 0-d tensor carries its gradient).
    z_hat : Tensor
        Shape ``(3,)`` or ``(B, 3)``.
        Beam direction unit vector(s). A batch dimension B sweeps tilts.
    n_hat : Tensor
        Shape ``(3,)`` or ``(B, 3)``.
        Foil-normal unit vector(s).

    Returns
    -------
    s_g : Tensor
        Shape ``(B, N)``.
        Excitation errors (B = 1 if ``z_hat`` is a single vector).

    Notes
    -----
    The denominator ``2 (n_hat . z_hat) - 2 lambda (g . n_hat)`` is well away from
    zero in the near-axis regime this is used in, but can vanish at grazing
    geometry (``g`` nearly perpendicular to the foil normal); guard or clamp if
    extending to extreme tilts.
    """
    lam = wavelength if torch.is_tensor(wavelength) else float(wavelength)
    z = z_hat.reshape(-1, 3).to(g_cart.dtype)
    n = n_hat.reshape(-1, 3).to(g_cart.dtype)
    if n.shape[0] == 1 and z.shape[0] > 1:
        n = n.expand_as(z)

    gsq = (g_cart * g_cart).sum(dim=1)  # (N,)
    g_dot_z = full_precision_matmul(g_cart, z.transpose(0, 1))  # (N, B)
    # ``kinematic_peaks`` passes ``beam_dirs`` as BOTH the beam direction and the foil
    # normal, so on that forward this was the identical
    # (N, 3) @ (3, B) matmul computed twice: one redundant full read of g_cart plus one
    # redundant (N, B) allocation.  Reuse is bitwise rather than approximate -- same
    # kernel on the same values -- and the ``n = n.expand_as(z)`` branch above cannot
    # have fired, since identical objects have identical shapes.  Identity, not
    # ``torch.equal``, deliberately: a value comparison would cost a device sync.
    g_dot_n = (
        g_dot_z if n_hat is z_hat else full_precision_matmul(g_cart, n.transpose(0, 1))
    )  # (N, B)
    n_dot_z = (n * z).sum(dim=1)  # (B,)

    num = 2.0 * g_dot_z - lam * gsq[:, None]  # (N, B)
    den = 2.0 * n_dot_z[None, :] - 2.0 * lam * g_dot_n  # (N, B)
    s = num / den
    return s.transpose(0, 1).contiguous()  # (B, N)













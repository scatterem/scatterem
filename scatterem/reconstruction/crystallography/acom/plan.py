"""Orientation plan: harmonic-space kinematical template bank."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from functools import cached_property

import torch
from torch import Tensor

from scatterem.crystal.fundamental import fundamental_directions
from scatterem.crystal.symmetry import detect_laue_group, laue_group
from scatterem.simulation.kinematic.phases import PhaseTable

from ._validation import finite_scalar
from .harmonics import harmonic_envelope, two_sided_norm
from .sampling import zone_rotations
from .template import TemplateModel


def cluster_shells(radii: Tensor, tol: float) -> tuple[Tensor, Tensor]:
    """Cluster reflection radii into shells within tol (1/A).

    Returns (q_shells (S,) ascending, shell_index (M,) into q_shells).
    """
    order = torch.argsort(radii)
    sorted_r = radii[order]
    breaks = torch.ones(len(sorted_r), dtype=torch.bool, device=radii.device)
    breaks[1:] = (sorted_r[1:] - sorted_r[:-1]) > tol
    group = torch.cumsum(breaks.long(), dim=0) - 1
    n_shells = int(group[-1].item()) + 1
    # The shell means on the CPU: scatter_reduce_ on CUDA adds with float
    # atomics, so the radii could change by one ulp from run to run.
    q_shells = torch.zeros(n_shells, dtype=radii.dtype)
    q_shells.scatter_reduce_(
        0, group.cpu(), sorted_r.cpu(), reduce="mean", include_self=False
    )
    q_shells = q_shells.to(radii.device)
    shell_index = torch.empty_like(group)
    shell_index[order] = group
    return q_shells, shell_index


def grid_shells(radii: Tensor, spacing: float) -> tuple[Tensor, Tensor]:
    """Assign reflection radii to a uniform radial grid (1/A).

    Every reflection goes to its nearest grid centre ``k * spacing``, so its
    radius is off by at most ``spacing / 2`` and a shell can never be wider
    than ``spacing``. Unlike :func:`cluster_shells` (single linkage) this
    cannot chain: with dense ``|g|`` (large or low-symmetry cells) neighbouring
    radii differ by less than the tolerance almost everywhere, and single
    linkage then merges them into a few very wide shells.

    Parameters
    ----------
    radii : torch.Tensor
        Reflection radii ``|g|`` of shape ``(M,)``, in 1/Angstrom.
    spacing : float
        Grid spacing in 1/Angstrom; must be finite and positive.

    Returns
    -------
    q_shells : torch.Tensor
        Occupied grid centres in ascending order, shape ``(S,)``, dtype of
        ``radii``.
    shell_index : torch.Tensor
        Shell of every reflection, shape ``(M,)``, int64, indexing
        ``q_shells``.
    """
    if not math.isfinite(float(spacing)) or float(spacing) <= 0.0:
        raise ValueError("spacing must be finite and positive")
    cell = torch.round(radii.double() / float(spacing)).long()
    cells, shell_index = torch.unique(cell, return_inverse=True)
    q_shells = (cells.double() * float(spacing)).to(radii.dtype)
    return q_shells, shell_index


class DenseShellWarning(UserWarning):
    """Radial shells are too coarse for the phase's ``|g|`` density."""


_SHELL_MODES = ("cluster", "grid")


def _warn_wide_shells(radii: Tensor, shell_index: Tensor, delta: float) -> None:
    """Warn when a clustered shell spans more than ``delta`` in radius."""
    n = int(shell_index.max().item()) + 1
    lo = torch.full((n,), float("inf"), dtype=radii.dtype, device=radii.device)
    hi = torch.full((n,), -float("inf"), dtype=radii.dtype, device=radii.device)
    lo.scatter_reduce_(0, shell_index, radii, reduce="amin")
    hi.scatter_reduce_(0, shell_index, radii, reduce="amax")
    widest = float((hi - lo).max().item())
    if widest > delta:
        warnings.warn(
            f"radial shells are chained: the widest spans {widest:.3f} 1/A, "
            f"more than delta={delta:g} 1/A, so the harmonic representation "
            "loses radial information. This happens for dense |g| (large or "
            'low-symmetry cells); pass shells="grid" or a smaller shell_tol.',
            DenseShellWarning,
            stacklevel=4,
        )


def _make_shells(
    radii: Tensor, shells: str, shell_tol: float, delta: float
) -> tuple[Tensor, Tensor]:
    """Group ``radii`` by mode ``shells``; warn on chained cluster shells."""
    if shells == "grid":
        return grid_shells(radii, spacing=shell_tol)
    q_shells, shell_index = cluster_shells(radii, tol=shell_tol)
    if radii.numel():
        _warn_wide_shells(radii, shell_index, delta)
    return q_shells, shell_index


def _precession_dirs(precession_deg: float, n_precession: int) -> Tensor | None:
    """Beam-direction quadrature for the plan, ``None`` for the axial beam."""
    if precession_deg <= 0.0:
        return None
    from scatterem.simulation.kinematic.kinematics import precession_beam_dirs

    return precession_beam_dirs(precession_deg, n_precession, dtype=torch.float32)


@dataclass
class OrientationPlan:
    """Precomputed harmonic template bank for one phase.

    Parameters
    ----------
    zones : torch.Tensor
        Crystal-frame unit zone axes of shape ``(Z, 3)``, float64.
    rotations : torch.Tensor
        Zone rotations ``R0`` of shape ``(Z, 3, 3)``, float64, with
        ``R0 @ zone = +z`` (the beam axis).
    q_shells : torch.Tensor
        Radial shell centres in 1/Angstrom, shape ``(S,)``, float32.
    coeffs : torch.Tensor
        Conjugated, envelope-weighted, per-zone L2-normalised azimuthal
        Fourier coefficients of shape ``(Z, S, K)``, complex64.
    n_gamma : int
        Number of in-plane angle samples; ``K = n_gamma // 2 + 1``.
    delta : float
        Correlation kernel size in 1/Angstrom.
    sigma_s : float
        Excitation-error envelope width in 1/Angstrom.
    omega : float
        Intensity power law applied to the template weights.
    excitation_cutoff_q : float
        Absolute excitation-error cutoff in 1/Angstrom: a reflection enters a
        template when ``|s| <`` this.
    wavelength : float
        Electron wavelength in Angstrom.
    phase : PhaseTable
        Reflection table the bank was built from.
    point_group : str
        Laue group symbol the zone sampling was derived from.
    laue_ops : torch.Tensor
        Proper rotations of that Laue group, shape ``(M, 3, 3)``, float64 --
        what :func:`~scatterem.crystal.orientation.misorientation_deg_sym`
        needs to compare matches.
    precession_deg : float, optional
        Precession semi-angle the template intensities were averaged over;
        0 for an axial beam. Default 0.0.
    beam_dirs : torch.Tensor or None, optional
        The ``(P, 3)`` incident-direction quadrature behind that average,
        ``None`` for the axial beam. Default None.

    Notes
    -----
    The plan owns these parameters; :attr:`model` is the
    :class:`~.template.TemplateModel` built from them, which every stage
    that predicts a pattern (refinement, phase and mixture fits, peak
    deletion) scores against.
    """

    zones: Tensor
    rotations: Tensor
    q_shells: Tensor
    coeffs: Tensor
    n_gamma: int
    delta: float
    sigma_s: float
    omega: float
    excitation_cutoff_q: float
    wavelength: float
    phase: PhaseTable
    point_group: str
    laue_ops: Tensor
    precession_deg: float = 0.0
    beam_dirs: Tensor | None = None

    def __post_init__(self) -> None:
        """Validate the excitation cutoff."""
        _validate_positive_scales(excitation_cutoff_q=self.excitation_cutoff_q)
        self.excitation_cutoff_q = float(self.excitation_cutoff_q)

    @cached_property
    def model(self) -> TemplateModel:
        """The kinematical template model these parameters define.

        Returns
        -------
        TemplateModel
            Built once per plan from ``phase``, ``wavelength``, ``sigma_s``,
            ``excitation_cutoff_q``, ``omega`` and ``beam_dirs``.
        """
        return TemplateModel(
            phase=self.phase,
            wavelength=self.wavelength,
            sigma_s=self.sigma_s,
            excitation_cutoff_q=self.excitation_cutoff_q,
            omega=self.omega,
            beam_dirs=self.beam_dirs,
        )

    def to(self, device) -> OrientationPlan:
        """Return a copy with every tensor (and the phase table) on ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device.

        Returns
        -------
        OrientationPlan
            The moved plan; scalars are shared.
        """
        return replace(
            self,
            zones=self.zones.to(device),
            rotations=self.rotations.to(device),
            q_shells=self.q_shells.to(device),
            coeffs=self.coeffs.to(device),
            laue_ops=self.laue_ops.to(device),
            beam_dirs=None if self.beam_dirs is None else self.beam_dirs.to(device),
            phase=self.phase.to(device),
        )


def _zone_coefficients(
    g_beam: Tensor,
    u2: Tensor,
    shell_index: Tensor,
    q_shells: Tensor,
    *,
    model: TemplateModel,
    delta: float,
    radial_power: float,
    n_harmonics: int,
) -> Tensor:
    """Harmonic coefficients (S,K) for one zone's rotated reflections.

    Which reflections enter, and their envelope, come from ``model`` (under
    precession the envelope is the quadrature mean); the weights are
    ``(|U|^2 * envelope)^omega``.
    """
    env = model.envelope(g_beam)
    keep = model.excited(g_beam)
    if not bool(keep.any()):
        return torch.zeros(
            len(q_shells), n_harmonics, dtype=torch.complex64, device=g_beam.device
        )
    gb = g_beam[keep]
    w = (u2[keep] * env[keep]).pow(model.omega)
    w = w * q_shells[shell_index[keep]].pow(radial_power)
    psi = torch.atan2(gb[:, 1], gb[:, 0])  # azimuth = atan2(qy, qx)
    k = torch.arange(n_harmonics, dtype=psi.dtype, device=psi.device)
    phase_fac = torch.exp(-1j * k[None, :] * psi[:, None])  # (Mk,K)
    # sqrt-kernel radial spread: every reflection enters every shell with
    # exp(-(|g| - q_s)^2 / delta^2) (variance delta^2/2); the pattern side
    # does the same, so the correlation is the Gaussian kernel of width delta
    # and the L2 norm of either side is its kernel norm -- see build_orientation_plan
    r = gb[:, :2].norm(dim=1)
    rad = torch.exp(-((r[:, None] - q_shells[None, :]) ** 2) / (delta**2))  # (Mk,S)
    out = rad.t().to(phase_fac.dtype) @ (w.to(phase_fac.dtype)[:, None] * phase_fac)
    return out.to(torch.complex64)


def _enveloped_and_normalized(
    coeffs: Tensor, q_shells: Tensor, n_harmonics: int, delta: float
) -> Tensor:
    """Apply the azimuthal sqrt-kernel envelope and normalize each template.

    The envelope has variance ``delta^2/2`` in q at radius ``q_s``. The
    pattern side carries the same factor (``pattern_harmonics``), so the
    per-frequency product is the Gaussian kernel of width ``delta`` and the
    L2 norm of each side is its kernel norm. Normalising BOTH sides makes the
    correlogram a normalised kernel correlation in ``[0, 1]``: a template that
    fills many neighbouring shells no longer out-scores the right sparse one
    by soaking up the pattern's radial smear (seen on 2H-WS2, whose
    c = 12.5 A gives 43 shells 0.02-0.04 1/A apart).
    """
    env = harmonic_envelope(q_shells, n_harmonics, delta)
    coeffs = coeffs * env[None].to(coeffs.dtype)
    norms = two_sided_norm(coeffs).clamp_min(1e-20)
    return torch.conj(coeffs / norms[:, None, None])


def _coefficient_bank(
    rots: Tensor,
    g: Tensor,
    u2: Tensor,
    shell_index: Tensor,
    q_shells: Tensor,
    *,
    device: torch.device,
    n_harmonics: int,
    **kwargs,
) -> Tensor:
    """Fill the ``(Z, S, K)`` harmonic bank, one zone at a time."""
    coeffs = torch.zeros(
        len(rots), len(q_shells), n_harmonics, dtype=torch.complex64, device=device
    )
    g_all = torch.einsum("zij,mj->zmi", rots, g)  # (Z,M,3) beam frame
    for z in range(len(rots)):
        coeffs[z] = _zone_coefficients(
            g_all[z].float(),
            u2.float(),
            shell_index,
            q_shells,
            n_harmonics=n_harmonics,
            **kwargs,
        )
    return coeffs


def build_orientation_plan(
    phase: PhaseTable,
    wavelength: float,
    *,
    point_group: str | None = None,
    zone_step_deg: float = 2.0,
    n_gamma: int = 360,
    delta: float = 0.08,
    sigma_s: float = 0.02,
    omega: float = 0.25,
    radial_power: float = 1.0,
    shells: str = "cluster",
    shell_tol: float = 0.01,
    excitation_cutoff_q: float | None = None,
    precession_deg: float = 0.0,
    n_precession: int = 12,
) -> OrientationPlan:
    """Build the harmonic template bank for one phase.

    Zone axes are sampled over the Laue group's fundamental domain (derived
    from its operators, see
    :func:`~scatterem.crystal.fundamental.fundamental_directions`); for each
    zone the excited reflections of ``phase`` are encoded as azimuthal
    Fourier coefficients on the crystal's radial shells.

    Parameters
    ----------
    phase : PhaseTable
        Reflection table (crystal-frame ``g`` in 1/Angstrom, structure
        factors ``U``).
    wavelength : float
        Electron wavelength in Angstrom.
    point_group : str or None, optional
        Laue group symbol (see :func:`~scatterem.crystal.symmetry.laue_group`)
        whose fundamental domain the zone axes sample. ``None`` (default) uses
        ``phase.laue_group``, the group detected from (or set on) the phase;
        an explicit symbol wins.
    zone_step_deg : float, optional
        Angular spacing of the zone-axis grid in degrees. Default 2.0.
    n_gamma : int, optional
        Number of in-plane angle samples in the correlogram. Default 360.
    delta : float, optional
        Detector-position correlation kernel size in 1/Angstrom. Default 0.08.
    sigma_s : float, optional
        Excitation-error envelope width in 1/Angstrom. Default 0.02.
    omega : float, optional
        Intensity power law on the template weights. Default 0.25.
    radial_power : float, optional
        Exponent of the ``|g|`` weighting of each shell. Default 1.0.
    shells : {"cluster", "grid"}, optional
        How reflections are grouped into radial shells. ``"cluster"`` merges
        reflections whose sorted radii differ by at most ``shell_tol``
        (single linkage, :func:`cluster_shells`). ``"grid"`` puts each
        reflection on the nearest point of a uniform radial grid of spacing
        ``shell_tol`` (:func:`grid_shells`), so no shell is wider than
        ``shell_tol``. Use ``"grid"`` for dense ``|g|`` (large or
        low-symmetry cells, e.g. orthorhombic Sb2Se3), where single linkage
        chains reflections into very wide shells; ``"cluster"`` warns
        (:class:`DenseShellWarning`) when a shell is wider than ``delta``.
        Well-separated shells (fcc metals) are unaffected by the choice.
        Default ``"cluster"``.
    shell_tol : float, optional
        Radius tolerance of ``"cluster"`` or grid spacing of ``"grid"``, in
        1/Angstrom. Default 0.01.
    excitation_cutoff_q : float or None, optional
        Absolute excitation-error cutoff for a reflection to enter a template,
        in 1/Angstrom. ``None`` (default) uses ``delta``.
    precession_deg : float, optional
        Precession semi-angle in degrees. The excitation envelope of every
        template reflection is averaged over a cone of incident directions
        at this angle, which brings in the reflections precession excites
        (HOLZ, off-Laue-circle) with their averaged weight. Default 0.0.
    n_precession : int, optional
        Number of azimuths in the precession quadrature. Default 12.

    Returns
    -------
    OrientationPlan
        The ``(Z, S, K)`` template bank with its sampling and parameters.
    """
    if shells not in _SHELL_MODES:
        raise ValueError(f"shells must be one of {_SHELL_MODES}, got {shells!r}")
    _validate_positive_scales(delta=delta, sigma_s=sigma_s, shell_tol=shell_tol)
    cutoff = delta if excitation_cutoff_q is None else excitation_cutoff_q
    _validate_positive_scales(excitation_cutoff_q=cutoff)
    delta = float(delta)
    sigma_s = float(sigma_s)
    shell_tol = float(shell_tol)
    cutoff = float(cutoff)

    # the bank follows the phase's device. The zone grid is a small
    # device-independent construction, so it is built on the CPU and moved
    # once, rather than being made device-aware throughout sampling.py
    device = phase.g.device
    if point_group is None:
        # PhaseTable fills laue_group on construction; detect for a table
        # whose field was cleared afterwards
        point_group = phase.laue_group or detect_laue_group(
            phase.hkl, phase.g, phase.U, phase.q_max, name=phase.name
        )
    ops = laue_group(point_group)
    zones = fundamental_directions(ops, zone_step_deg).to(device)
    rots = zone_rotations(zones)
    g = phase.g.to(torch.float64)  # (M,3) crystal frame
    u2 = phase.U.abs().square().to(torch.float64)
    radii = g.norm(dim=1).float()
    q_shells, shell_index = _make_shells(radii, shells, shell_tol, delta)
    n_harm = n_gamma // 2 + 1
    beam_dirs = _precession_dirs(precession_deg, n_precession)
    if beam_dirs is not None:
        beam_dirs = beam_dirs.to(device)
    model = TemplateModel(phase, wavelength, sigma_s, cutoff, omega, beam_dirs)
    coeffs = _coefficient_bank(
        rots,
        g,
        u2,
        shell_index,
        q_shells,
        device=device,
        model=model,
        delta=delta,
        radial_power=radial_power,
        n_harmonics=n_harm,
    )
    coeffs = _enveloped_and_normalized(coeffs, q_shells, n_harm, delta)
    return OrientationPlan(
        zones=zones,
        rotations=rots,
        q_shells=q_shells,
        coeffs=coeffs,
        n_gamma=n_gamma,
        delta=delta,
        sigma_s=sigma_s,
        excitation_cutoff_q=cutoff,
        omega=omega,
        wavelength=wavelength,
        phase=phase,
        point_group=point_group,
        laue_ops=ops,
        precession_deg=precession_deg,
        beam_dirs=beam_dirs,
    )


def _validate_positive_scales(**values: float) -> None:
    """Validate positive finite scalar settings by their public names."""
    for name, value in values.items():
        finite_scalar(name, value)

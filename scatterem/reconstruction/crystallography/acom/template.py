"""The one kinematical template model every ACOM stage scores against.

Which reflections a candidate orientation excites, and how bright they are,
used to be computed in several ways: the template bank, the refinement, the
phase and mixture fits and the peak deletion each
had their own (a Gaussian excitation envelope at two different default
widths, or the 3D simulator's ``sinc^2`` relrod at a hard-coded 20 A). A
refinement whose objective is not built from the template's operator does not
have its optimum at the truth, so they now share :class:`TemplateModel`, built
from an :class:`~.plan.OrientationPlan` by ``plan.model``.

The model: a reflection ``g`` at excitation error ``s_g`` (beam frame, beam
``+z``) is EXCITED when ``|s_g| < excitation_cutoff_q`` -- for a precession
quadrature, when that holds for ANY incident direction -- and has intensity
``|U_g|^2 * env(s_g)`` with ``env = exp(-s^2 / 2 sigma_s^2)``, averaged over
the quadrature under precession.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from scatterem.simulation.kinematic.phases import PhaseTable

__all__ = ["TemplateModel", "excitation_error", "scored_by_any"]


def excitation_error(
    g_beam: Tensor, wavelength: float, beam_dirs: Tensor | None = None
) -> Tensor:
    """Excitation error s (1/A) for reflections in the beam frame (beam +z).

    ``s_g = (2 g.z - lambda |g|^2) / (2 - 2 lambda g.z)`` with ``z`` the
    incident direction: the curved-Ewald form of
    :func:`scatterem.physics.bloch.excitation_errors` with beam
    direction and foil normal equal, i.e. the same sign convention
    ``kinematic_peaks`` uses to generate patterns. With ``beam_dirs`` of
    shape ``(P, 3)`` (a precession quadrature, see
    :func:`~scatterem.simulation.kinematic.kinematics.precession_beam_dirs`)
    the result gains a leading axis ``(P, ...)``; ``None`` is the axial beam.
    ``g.z`` is written out elementwise, like :meth:`TemplateModel.beam_frame`,
    so an element does not depend on the TF32 setting (the former float32
    GEMM was rounded to TF32 under ``"medium"`` on CUDA) or, by
    construction, on the batch around it.
    """
    g2 = g_beam.square().sum(-1)
    if beam_dirs is None:
        gz = g_beam[..., 2]
    else:
        z = beam_dirs.to(g_beam.dtype).reshape(-1, *([1] * (g_beam.dim() - 1)), 3)
        gz = (
            z[..., 0] * g_beam[..., 0]
            + z[..., 1] * g_beam[..., 1]
            + z[..., 2] * g_beam[..., 2]
        )
        g2 = g2[None]
    return (2.0 * gz - wavelength * g2) / (2.0 - 2.0 * wavelength * gz)


@dataclass(frozen=True)
class TemplateModel:
    """Kinematical template: excited reflections and their intensities.

    Parameters
    ----------
    phase : PhaseTable
        Reflection table (crystal-frame ``g`` in 1/Angstrom, structure
        factors ``U``).
    wavelength : float
        Electron wavelength in Angstrom.
    sigma_s : float
        Width of the excitation envelope ``exp(-s^2 / 2 sigma_s^2)``, in
        1/Angstrom.
    excitation_cutoff_q : float
        A reflection is excited when ``|s| <`` this, in 1/Angstrom.
    omega : float
        Intensity power law of the correlation weights (:meth:`weights`).
    beam_dirs : torch.Tensor or None, optional
        ``(P, 3)`` precession quadrature of incident directions; ``None``
        (default) is the axial beam.
    q_min : float or None, optional
        Radius in 1/Angstrom inside which a measured peak is the direct beam
        and is not scored. ``None`` (default) uses half the smallest
        reflection radius of ``phase``.

    Notes
    -----
    Tensors are moved to the device and dtype of the call's input, so a
    model whose phase sits on the CPU still predicts for CUDA rotations.
    """

    phase: PhaseTable
    wavelength: float
    sigma_s: float
    excitation_cutoff_q: float
    omega: float
    beam_dirs: Tensor | None = None
    q_min: float | None = None

    def to(self, device) -> TemplateModel:
        """Return a copy with the phase table and quadrature on ``device``."""
        dirs = None if self.beam_dirs is None else self.beam_dirs.to(device)
        return replace(self, phase=self.phase.to(device), beam_dirs=dirs)

    def beam_frame(self, rotations: Tensor) -> Tensor:
        """Reflections in the beam frame, ``(B, M, 3)``, rotations' dtype.

        ``rotations`` are ``(B, 3, 3)`` crystal-to-lab matrices. The
        three-term contraction is written out elementwise, ``R[i,0] g0 +
        R[i,1] g1 + R[i,2] g2`` left to right. That is the order of the Warp
        kernel of ``_template_chain_warp``, but not its rounding: Warp may
        contract to FMA. Row ``b`` of the result does not depend on ``B``, on
        the thread count or on the TF32 setting. The
        float32 GEMM of ``einsum`` does not give this: on an AMD EPYC with MKL
        it gave one rotation a different last ulp in a batch of 1 than in a
        batch of 7. That broke the bit-for-bit chunking contract of
        ``refine_orientations(pattern_chunk_size=...)`` on that CPU.
        """
        g = self.phase.g.to(device=rotations.device, dtype=rotations.dtype)
        r = rotations[:, None]  # (B, 1, 3, 3)
        return (
            r[..., 0] * g[:, 0, None]
            + r[..., 1] * g[:, 1, None]
            + r[..., 2] * g[:, 2, None]
        )

    def _s(self, g_beam: Tensor) -> Tensor:
        """Excitation error, with a leading quadrature axis under precession."""
        dirs = None if self.beam_dirs is None else self.beam_dirs.to(g_beam.device)
        return excitation_error(g_beam, self.wavelength, dirs)

    def excited(self, g_beam: Tensor) -> Tensor:
        """Bool mask of excited reflections, shaped like ``g_beam[..., 0]``.

        Axial: ``|s| < excitation_cutoff_q``. Precession: that holds for any
        direction of the quadrature.
        """
        keep = self._s(g_beam).abs() < self.excitation_cutoff_q
        return keep if self.beam_dirs is None else keep.any(dim=0)

    def envelope(self, g_beam: Tensor) -> Tensor:
        """Excitation envelope ``exp(-s^2 / 2 sigma_s^2)`` (precession: mean).

        The template bank's rounding; :meth:`log_envelope` is the same
        quantity in the log domain, which stays finite where this underflows.
        """
        env = torch.exp(-self._s(g_beam).square() / (2 * self.sigma_s**2))
        return env if self.beam_dirs is None else env.mean(dim=0)

    def log_envelope(self, g_beam: Tensor, scale: float = 1.0) -> Tensor:
        """``scale * log(envelope)``, finite with a finite gradient everywhere.

        Under precession the mean over the quadrature is a log-mean-exp, so
        no direction's underflow turns into ``log(0)`` or a NaN gradient.
        """
        s = self._s(g_beam)
        if self.beam_dirs is None:
            return -scale * s.square() / (2.0 * self.sigma_s**2)
        log_env = torch.logsumexp(-s.square() / (2.0 * self.sigma_s**2), dim=0)
        return scale * (log_env - math.log(s.shape[0]))

    def _u2(self, like: Tensor) -> Tensor:
        """``|U_g|^2`` in the dtype and on the device of ``like``."""
        return self.phase.U.abs().square().to(device=like.device, dtype=like.dtype)

    def predict(self, rotations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Predicted pattern of each orientation.

        Parameters
        ----------
        rotations : torch.Tensor
            Crystal-to-lab rotations of shape ``(B, 3, 3)``.

        Returns
        -------
        qdet : torch.Tensor
            Detector positions ``(qy, qx)`` in 1/Angstrom, ``(B, M, 2)``.
        intensity : torch.Tensor
            ``|U|^2 * envelope``, zero where not excited, ``(B, M)``.
            Differentiable in ``rotations`` through positions and envelope;
            the excitation mask is not, and switching a reflection on or off
            changes its intensity by ``exp(-cut^2 / 2 sigma_s^2)`` of its peak.
        excited : torch.Tensor
            Bool mask of excited reflections, ``(B, M)``.
        """
        g_beam = self.beam_frame(rotations)
        excited = self.excited(g_beam)
        envelope = torch.exp(self.log_envelope(g_beam))
        intensity = self._u2(g_beam)[None] * envelope * excited
        qdet = torch.stack([g_beam[..., 1], g_beam[..., 0]], dim=-1)
        return qdet, intensity, excited

    def weights(self, g_beam: Tensor) -> Tensor:
        """Correlation weights ``(|U|^2 * envelope)^omega``, with NO cutoff.

        The smooth relaxation of the template the refinement differentiates,
        written as ``|U|^(2 omega) * exp(omega * log envelope)``: the same
        number, but ``pow(omega)`` of an envelope that underflows to 0.0 has
        an infinite derivative there and the backward pass returns NaN.
        """
        return self._u2(g_beam).pow(self.omega)[None, :] * torch.exp(
            self.log_envelope(g_beam, scale=self.omega)
        )

    def direct_beam_radius(self, device) -> Tensor | float:
        """Radius inside which a measured peak is the direct beam, 1/A."""
        if self.q_min is not None:
            return self.q_min
        return 0.5 * self.phase.g.to(device).norm(dim=-1).min()

    def scored_peaks(self, qdet: Tensor) -> Tensor:
        """Bool mask of measured peaks outside the direct beam, ``qdet[..., 0]``.

        Detectors report the direct beam, which is not in the kinematic table
        and is hundreds of times brighter than any disk; no fit may score it.
        """
        radius = torch.linalg.vector_norm(qdet, dim=-1)
        return radius >= self.direct_beam_radius(qdet.device)


def scored_by_any(qdet: Tensor, models: Sequence[TemplateModel]) -> Tensor:
    """Peaks a fit over several phases may score: the most permissive rule.

    A peak is scored when any model scores it, i.e. it lies outside the
    smallest of the direct-beam radii.
    """
    masks = torch.stack([model.scored_peaks(qdet) for model in models])
    return masks.any(dim=0)

"""The per-pattern orientation result container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from scatterem.reconstruction import Provenance


@dataclass
class OrientationResult:
    """Per-pattern orientation matches.

    One type carries every per-pattern orientation list in ACOM: the matches
    of :func:`~scatterem.reconstruction.crystallography.acom.match_orientations`
    (every slot valid) and the seeds of
    :func:`~scatterem.reconstruction.crystallography.acom.refine_orientation_mixtures`.

    A slot without a hypothesis is padding, and padding is the same
    everywhere: ``valid`` is False, ``quats`` is the identity quaternion
    ``(1, 0, 0, 0)``, ``corr`` is ``-inf``, ``phase_id`` is ``-1`` and
    ``mirror`` is False.

    Parameters
    ----------
    quats : torch.Tensor
        Matched orientations ``(w, x, y, z)``, crystal to lab, of shape
        ``(N, n_matches, 4)``.
    corr : torch.Tensor
        Correlation score of each match, shape ``(N, n_matches)``.
    reliability : torch.Tensor or None
        Ratio test ``1 - C2 / C1`` between the best zone and the best zone
        farther than the separation threshold, shape ``(N,)``; None where no
        ratio test was made.
    phase_id : torch.Tensor
        Index into the plan list of each match, shape ``(N, n_matches)``.
    mirror : torch.Tensor
        Whether each match came from the mirrored correlogram, bool of
        shape ``(N, n_matches)``.
    scan_shape : tuple of int
        Raster scan shape ``(ny, nx)`` with ``N = ny * nx``.
    valid : torch.Tensor or None, optional
        Whether each slot holds a hypothesis, bool of shape
        ``(N, n_matches)``. Default None, which means every slot is valid.
    provenance : Provenance or None, optional
        Where the matches came from; set by
        :func:`~scatterem.reconstruction.run`, ``None`` from a direct
        call. Default None.
    """

    quats: Tensor
    corr: Tensor
    reliability: Tensor | None
    phase_id: Tensor
    mirror: Tensor
    scan_shape: tuple[int, int]
    # None at construction only: __post_init__ makes it a tensor
    valid: Tensor = field(default=None)  # pyright: ignore[reportAssignmentType]

    __scatterem_name__ = "orientations"

    def __scatterem_figure__(self, ctx):
        from scatterem.reconstruction.crystallography.acom._show import panels

        return panels(self, ctx)

    def __scatterem_frames__(self, axis, ctx):
        from scatterem.reconstruction.crystallography.acom._show import frames

        return frames(self, axis, ctx)

    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        if self.valid is None:
            self.valid = torch.ones(
                self.corr.shape, dtype=torch.bool, device=self.corr.device
            )

    def quat_map(self) -> Tensor:
        """Return the matched quaternions on the scan grid.

        Returns
        -------
        torch.Tensor
            Quaternions of shape ``(ny, nx, n_matches, 4)``.
        """
        ny, nx = self.scan_shape
        return self.quats.reshape(ny, nx, self.quats.shape[1], 4)

    def reliability_map(self) -> Tensor:
        """Return the reliability on the scan grid.

        Returns
        -------
        torch.Tensor
            Reliability of shape ``(ny, nx)``.

        Raises
        ------
        ValueError
            If the result carries no reliability.
        """
        if self.reliability is None:
            raise ValueError("this result carries no reliability (no ratio test)")
        ny, nx = self.scan_shape
        return self.reliability.reshape(ny, nx)

    def corr_map(self) -> Tensor:
        """Return the best match's correlation score on the scan grid.

        Returns
        -------
        torch.Tensor
            Correlation of shape ``(ny, nx)``.
        """
        ny, nx = self.scan_shape
        return self.corr[:, 0].reshape(ny, nx)

    def plot_ipf(self, point_group: str, **kwargs: Any) -> Figure:
        """Plot the best matches as an IPF orientation map with its colour key.

        Parameters
        ----------
        point_group : str
            Laue group of the matched phase.
        **kwargs
            Passed to :func:`~scatterem.reconstruction.crystallography.acom.ipf.plot_orientation_map`
            (``direction``, ``mask``, ``min_corr``, ``gamma``, ``title``,
            ``ax``). Vacuum positions are drawn black.

        Returns
        -------
        matplotlib.figure.Figure
            The map together with its colour key.
        """
        from scatterem.reconstruction.crystallography.acom.ipf import (
            plot_orientation_map,
        )

        return plot_orientation_map(self, point_group, **kwargs)


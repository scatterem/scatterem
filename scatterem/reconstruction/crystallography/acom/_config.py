"""``run`` for ACOM: orientation matching of peak tables or dense patterns.

:class:`AcomConfig` carries the keyword arguments of
:func:`~scatterem.reconstruction.crystallography.acom.match_orientations` and
:class:`AcomDenseConfig` those of
:func:`~scatterem.reconstruction.crystallography.acom.match_dense_patterns`,
with the same defaults; the phase plans are a config field (a tuple) rather
than a second argument. Both return an :class:`AcomResult` wrapping the
function's :class:`OrientationResult`, which carries the same
:class:`~scatterem.reconstruction.Provenance`.
"""

import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import torch
from torch import Tensor

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction._runner import (
    Provenance,
    ReconstructionConfig,
    Result,
    register_runner,
)

from . import match as _match
from ._chunking import DEFAULT_MAX_WORKING_BYTES
from ._result import OrientationResult
from .plan import OrientationPlan

__all__ = ["AcomConfig", "AcomDenseConfig", "AcomResult"]


@dataclass(frozen=True, eq=False, kw_only=True)
class AcomResult(Result):
    """Result of :class:`AcomConfig` and :class:`AcomDenseConfig`.

    Parameters
    ----------
    provenance : Provenance
        Where the result came from.
    diagnostics : Mapping, optional
        Secondary outputs (read-only). :class:`AcomConfig` runs set
        ``"zone_score"``: the implementation that ran per plan
        (``"torch"``); :class:`AcomDenseConfig` runs leave it empty.
    orientations : OrientationResult
        The matches, as the function returns them, with ``provenance`` set.
    """

    orientations: OrientationResult

    __scatterem_name__ = "acom"

    def __scatterem_figure__(self, ctx):
        return self.orientations.__scatterem_figure__(ctx)

    def __scatterem_frames__(self, axis, ctx):
        return self.orientations.__scatterem_frames__(axis, ctx)

    def as_tuple(self) -> tuple[OrientationResult]:
        """Return ``(orientations,)``; the function returns the bare result.

        Returns
        -------
        tuple of OrientationResult
            The matches, wrapped in a 1-tuple.
        """
        return (self.orientations,)


def _plans(config: Any) -> None:
    plans = tuple(config.plans)
    if not plans or not all(isinstance(p, OrientationPlan) for p in plans):
        raise ValueError("plans must be one or more OrientationPlan")
    object.__setattr__(config, "plans", plans)


@dataclass(frozen=True, eq=False, kw_only=True)
class AcomConfig(ReconstructionConfig[AcomResult]):
    """Orientation matching of a ``BraggPeakTable``, run through :func:`run`.

    Fields and defaults are those of
    :func:`~scatterem.reconstruction.crystallography.acom.match_orientations`;
    see it for their meaning.

    Parameters
    ----------
    plans : tuple of OrientationPlan
        One template bank per candidate phase.
    min_zone_sep_deg : float
        Zone separation of the reliability ratio test, in degrees.
    num_matches : int
        Number of orientations to extract per pattern.
    tol_delete : float or None
        Peak-deletion distance in 1/Angstrom; ``None`` uses half the
        ``delta`` of the plan whose phase won each pattern's match.
    pattern_chunk_size : int or None
        Maximum patterns processed together (an upper bound the budget may
        shrink, zones kept whole); ``None`` derives it from
        ``max_working_bytes``.
    zone_chunk_size : int or None
        Maximum template zones correlated together; ``None`` keeps all zones
        together unless one pattern with every zone exceeds
        ``max_working_bytes``.
    max_working_bytes : int
        Working-set budget in bytes.
    backend : str or None
        Zone-scoring implementation: ``None``, ``"torch"`` or ``"auto"``
        (see ``match_orientations``). The result's
        ``diagnostics["zone_score"]`` names the implementation that ran,
        per plan.
    """

    method: ClassVar[str] = "acom"

    plans: tuple[OrientationPlan, ...]
    min_zone_sep_deg: float = 5.0
    num_matches: int = 1
    tol_delete: float | None = None
    pattern_chunk_size: int | None = None
    zone_chunk_size: int | None = None
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES
    backend: str | None = None

    # The plans hold tensors: compared and hashed by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __post_init__(self) -> None:
        _plans(self)


@dataclass(frozen=True, eq=False, kw_only=True)
class AcomDenseConfig(ReconstructionConfig[AcomResult]):
    """Orientation matching of dense patterns, run through :func:`run`.

    Fields and defaults are those of
    :func:`~scatterem.reconstruction.crystallography.acom.match_dense_patterns`;
    see it for their meaning. ``data`` is the ``(B, H, W)`` pattern tensor.

    Parameters
    ----------
    plans : tuple of OrientationPlan
        One template bank per candidate phase.
    center : tuple of float
        Direct-beam position ``(row, col)`` in pixels.
    q_pixel : float or tuple of float
        Reciprocal sampling in 1/Angstrom per pixel.
    scan_shape : tuple of int or None
        Raster shape ``(ny, nx)``; ``None`` means ``(1, B)``.
    min_zone_sep_deg : float
        Zone separation of the reliability ratio test, in degrees.
    n_radial : int
        Radii sampled per shell.
    pattern_chunk_size : int or None
        Maximum patterns processed together (an upper bound the budget may
        shrink, zones kept whole); ``None`` derives it from
        ``max_working_bytes``.
    zone_chunk_size : int or None
        Maximum template zones correlated together; ``None`` keeps all zones
        together unless one pattern with every zone exceeds
        ``max_working_bytes``.
    max_working_bytes : int
        Working-set budget in bytes.
    """

    method: ClassVar[str] = "acom_dense"

    plans: tuple[OrientationPlan, ...]
    center: tuple[float, float]
    q_pixel: float | tuple[float, float]
    scan_shape: tuple[int, int] | None = None
    min_zone_sep_deg: float = 5.0
    n_radial: int = 9
    pattern_chunk_size: int | None = None
    zone_chunk_size: int | None = None
    max_working_bytes: int = DEFAULT_MAX_WORKING_BYTES

    # The plans hold tensors: compared and hashed by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __post_init__(self) -> None:
        _plans(self)


def _result(
    raw: OrientationResult,
    config: ReconstructionConfig[Any],
    data: Any,
    device,
    diagnostics: dict[str, Any] | None = None,
) -> AcomResult:
    provenance = Provenance.capture(config, data, device=device)
    return AcomResult(
        orientations=dataclasses.replace(raw, provenance=provenance),
        provenance=provenance,
        diagnostics=MappingProxyType(diagnostics or {}),
    )


@register_runner(AcomConfig)
def _run_acom(data: Any, config: AcomConfig, reuse) -> AcomResult:
    if not isinstance(data, BraggPeakTable):
        raise TypeError(
            f"AcomConfig needs a BraggPeakTable, got {type(data).__name__}; "
            "dense patterns take AcomDenseConfig"
        )
    # The provenance keeps the request; diagnostics["zone_score"] names the
    # implementation that ran per plan ("auto" and None resolve per machine).
    backend = _match._resolve_zone_score(config.backend, data)
    # Looked up on the module at call time, so a patched module attribute is
    # reached too.
    raw = _match.match_orientations(
        data,
        list(config.plans),
        min_zone_sep_deg=config.min_zone_sep_deg,
        num_matches=config.num_matches,
        tol_delete=config.tol_delete,
        pattern_chunk_size=config.pattern_chunk_size,
        zone_chunk_size=config.zone_chunk_size,
        max_working_bytes=config.max_working_bytes,
        backend=backend,
    )
    ran = [backend] * len(config.plans)
    diagnostics = {"zone_score": tuple(ran)}
    return _result(raw, config, data, data.qdet.device, diagnostics)


@register_runner(AcomDenseConfig)
def _run_acom_dense(data: Any, config: AcomDenseConfig, reuse) -> AcomResult:
    if not isinstance(data, Tensor):
        raise TypeError(
            f"AcomDenseConfig needs a (B, H, W) tensor, got {type(data).__name__}"
        )
    raw = _match.match_dense_patterns(
        data,
        list(config.plans),
        center=config.center,
        q_pixel=config.q_pixel,
        scan_shape=config.scan_shape,
        min_zone_sep_deg=config.min_zone_sep_deg,
        n_radial=config.n_radial,
        pattern_chunk_size=config.pattern_chunk_size,
        zone_chunk_size=config.zone_chunk_size,
        max_working_bytes=config.max_working_bytes,
    )
    return _result(raw, config, data, torch.device(data.device))

"""Automated crystal orientation mapping (ACOM) on sparse Bragg peak lists.

Written for the public release (harmonic ACOM, You et al., preprint 2026).
The point-process refiner has the kinematic intensity model only.

Matches :class:`~scatterem.data.sparse_bragg.BraggPeakTable` peak lists (or
dense patterns, without peak finding) against kinematical templates by
analytic azimuthal-harmonic correlation, with no polar-grid splatting. Every
stage that predicts a pattern uses the plan's one forward model,
:attr:`OrientationPlan.model`. The pipeline:

1. **Calibrate** -- :func:`check_shell_calibration` checks the reciprocal
   pixel size against the phase's radial shells; :func:`select_delta` /
   :func:`select_plan_parameters` pick the kernel width and excitation
   parameters from the data (:func:`radial_scatter`,
   :func:`explained_peak_fraction`).
2. **Plan** -- :func:`build_orientation_plan` builds one template bank per
   phase over the Laue group's fundamental zone
   (:func:`scatterem.crystal.fundamental.fundamental_directions`,
   :func:`scatterem.crystal.symmetry.laue_group`).
3. **Match** -- :func:`match_orientations` (peak lists) and
   :func:`match_dense_patterns` give an :class:`OrientationResult` per
   pattern, optionally with iterative peak deletion for several grains.
4. **Refine, mix, phase** -- :func:`refine_orientations`
   refines a match by batched autograd; :func:`refine_orientation_mixtures`
   fits several overlapping components jointly;
   :func:`refine_orientations_pointprocess` refines several components per
   pattern by a marked point-process likelihood, with the peak-finder
   threshold from :func:`fit_detection_model` (:class:`DetectionModel`,
   :class:`PointProcessResult`);
   :func:`decompose_phases` weights several phases per pattern by
   non-negative least squares; :func:`estimate_position_bandwidth` bounds the
   scan-position bandwidth of an orientation map.
5. **Grains** -- :func:`segment_orientation_map` labels the grains of a 2D
   orientation map (optionally treating the ZOLZ up/down ambiguity as no
   change, and joining near-fibre neighbours by their twist,
   :class:`TwistLink`); :func:`boundary_lengths` measures the boundaries.
   :func:`grain_table`, :func:`boundary_table` and
   :func:`shuffled_boundary_table` describe grains and boundaries
   (misorientation, fibre twist and tilt), with the
   plots :func:`plot_boundary_map` and :func:`plot_boundary_distribution`.
   The fibre descriptors are in :mod:`scatterem.crystal.fibre`.
6. **Evaluate** -- :func:`peak_support`, :func:`match_orientation_sets`,
   :func:`scatterem.crystal.orientation.misorientation_deg_sym`.

Per-pattern orientation lists all share :class:`OrientationResult` and its
padding convention (identity quaternion, ``corr = -inf``, ``phase_id = -1``,
``valid = False``).

**Before matching.** Disk positions must be measured from each pattern's own
direct beam and be free of elliptical distortion: see
:func:`track_direct_beam`, :func:`fit_ellipticity`, :func:`fit_pixel_size` and
:func:`pixels_to_q`. Noisy high-speed scans can optionally be cleaned first by
averaging each pattern with its statistically identical neighbours:
:func:`nlstem_average`, or :func:`nlstem_blocks_sparse` for electron events on
the GPU; or grouped into spatially connected clusters of similar
patterns whose means are matched once per cluster (:func:`neighbour_similarity`,
:func:`grow_clusters`, :func:`cluster_average`, :func:`expand_to_scan`). When the
beam wanders between positions, average through :class:`AlignedPatterns`.
Results plot as IPF orientation maps with their colour key
(:func:`plot_orientation_map`, :meth:`OrientationResult.plot_ipf`); the colours
come from :func:`scatterem.crystal.ipf.ipf_colors`. Pole figures of a direction
family plot with :func:`plot_pole_figure`
(:func:`scatterem.crystal.pole_figure.pole_figure`).
"""

from ._config import AcomConfig, AcomDenseConfig, AcomResult
from .aligned import AlignedPatterns, fill_bad_pixels, shift_to_center
from .alignment import (
    EllipseFit,
    PixelSizeFit,
    correct_ellipticity,
    fit_ellipticity,
    fit_pixel_size,
    pixels_to_q,
    track_direct_beam,
)
from .bandwidth import PositionBandwidthEstimate, estimate_position_bandwidth
from .calibration import (
    CalibrationCheck,
    check_shell_calibration,
)
from .cluster_means import cluster_average, expand_to_scan
from .clustering import (
    ClusterResult,
    grow_clusters,
    real_space_mask,
    select_growth_threshold,
)
from .delta import (
    PlanParameters,
    explained_peak_fraction,
    radial_scatter,
    select_delta,
    select_plan_parameters,
)
from .evaluation import (
    OrientationSetResult,
    PeakSupportResult,
    match_orientation_sets,
    peak_support,
)
from .grain_boundaries import (
    BoundaryTable,
    FibreBoundary,
    GrainTable,
    boundary_table,
    coincidence_excess,
    grain_table,
    plot_boundary_distribution,
    plot_boundary_map,
    shuffled_boundary_table,
)
from .grain_map import TwistLink, boundary_lengths, segment_orientation_map
from .harmonics import dense_pattern_harmonics
from .interop import (
    py4dstem_matrix_to_quaternion,
    quaternion_to_py4dstem_matrix,
)
from .ipf import plot_ipf_key, plot_orientation_map
from .match import (
    OrientationResult,
    match_dense_patterns,
    match_orientations,
)
from .mixture import MixtureRefinementResult, refine_orientation_mixtures
from .nlstem import nlstem_average, nlstem_blocks
from .nlstem_sparse import EventFrames, nlstem_blocks_sparse
from .phase import PhaseDecomposition, decompose_phases
from .plan import OrientationPlan, build_orientation_plan
from .pointprocess import DetectionModel, fit_detection_model
from .pointprocess_refine import PointProcessResult, refine_orientations_pointprocess
from .pole_figure import plot_pole_figure
from .refine import refine_orientations
from .shell_fit import ShellFitCheck, check_shell_fit
from .similarity import (
    NeighbourSimilarity,
    neighbour_similarity,
    pattern_features,
)

__all__ = [
    "AcomConfig",
    "AcomDenseConfig",
    "AcomResult",
    "AlignedPatterns",
    "BoundaryTable",
    "CalibrationCheck",
    "ClusterResult",
    "DetectionModel",
    "EllipseFit",
    "EventFrames",
    "FibreBoundary",
    "GrainTable",
    "MixtureRefinementResult",
    "NeighbourSimilarity",
    "OrientationPlan",
    "OrientationResult",
    "OrientationSetResult",
    "PeakSupportResult",
    "PhaseDecomposition",
    "PixelSizeFit",
    "PlanParameters",
    "PointProcessResult",
    "PositionBandwidthEstimate",
    "ShellFitCheck",
    "TwistLink",
    "boundary_lengths",
    "boundary_table",
    "build_orientation_plan",
    "check_shell_calibration",
    "check_shell_fit",
    "cluster_average",
    "coincidence_excess",
    "correct_ellipticity",
    "decompose_phases",
    "dense_pattern_harmonics",
    "estimate_position_bandwidth",
    "expand_to_scan",
    "explained_peak_fraction",
    "fill_bad_pixels",
    "fit_detection_model",
    "fit_ellipticity",
    "fit_pixel_size",
    "grain_table",
    "grow_clusters",
    "match_dense_patterns",
    "match_orientation_sets",
    "match_orientations",
    "neighbour_similarity",
    "nlstem_average",
    "nlstem_blocks",
    "nlstem_blocks_sparse",
    "pattern_features",
    "peak_support",
    "pixels_to_q",
    "plot_boundary_distribution",
    "plot_boundary_map",
    "plot_ipf_key",
    "plot_orientation_map",
    "plot_pole_figure",
    "py4dstem_matrix_to_quaternion",
    "quaternion_to_py4dstem_matrix",
    "radial_scatter",
    "real_space_mask",
    "refine_orientation_mixtures",
    "refine_orientations",
    "refine_orientations_pointprocess",
    "segment_orientation_map",
    "select_delta",
    "select_growth_threshold",
    "select_plan_parameters",
    "shift_to_center",
    "shuffled_boundary_table",
    "track_direct_beam",
]

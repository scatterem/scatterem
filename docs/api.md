# API reference

Sphinx builds this page from the docstrings of the installed package, so it
cannot drift from the code. Everything below is public; anything not listed
here is internal and may change without notice. The documentation build
fails when a public module exports a name that this page does not show.

## Package settings

```{eval-rst}
.. currentmodule:: scatterem

.. autosummary::
   :nosignatures:

   configure

.. raw:: html

   <span id="configure"></span>

.. autofunction:: configure

```

## Container

```{eval-rst}
.. currentmodule:: scatterem.data.datasets

.. autosummary::
   :nosignatures:

   Dataset
   Dataset4DStem
   DatasetVirtualBrightField4DStem
   with_meta

.. raw:: html

   <span id="dataset"></span>

.. autoclass:: Dataset
   :no-members:

.. raw:: html

   <span id="dataset4dstem"></span>
   <span id="dataset4dstem-from_array"></span>
   <span id="dataset4dstem-calibrate_reciprocal_from_bright_field"></span>
   <span id="dataset4dstem-bright_field_radius_and_center"></span>
   <span id="serializable-save"></span>
   <span id="serializable-load"></span>

.. autoclass:: Dataset4DStem
   :members: from_array, calibrate_reciprocal_from_bright_field, bright_field_radius_and_center, save, load

.. raw:: html

   <span id="datasetvirtualbrightfield4dstem"></span>

.. autoclass:: DatasetVirtualBrightField4DStem
   :no-members:

.. raw:: html

   <span id="with_meta"></span>

.. autofunction:: with_meta

```

## Running a reconstruction

```{eval-rst}
.. currentmodule:: scatterem.reconstruction

.. autosummary::
   :nosignatures:

   run
   Result
   ReconstructionConfig
   Provenance
   register_runner

.. raw:: html

   <span id="run"></span>

.. autofunction:: run

.. raw:: html

   <span id="result"></span>

.. autoclass:: Result
   :no-members:

.. raw:: html

   <span id="reconstructionconfig"></span>

.. autoclass:: ReconstructionConfig
   :no-members:

.. raw:: html

   <span id="provenance"></span>

.. autoclass:: Provenance
   :no-members:

.. raw:: html

   <span id="register_runner"></span>

.. autofunction:: register_runner

```

## Direct ptychography and the aberration fit

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.ptychography.direct

.. autosummary::
   :nosignatures:

   AberrationFitConfig
   AberrationFitResult
   DirectPtychographyConfig
   DirectPtychographyResult

.. raw:: html

   <span id="aberrationfitconfig"></span>

.. autoclass:: AberrationFitConfig
   :no-members:

.. raw:: html

   <span id="aberrationfitresult"></span>
   <span id="aberrationfitresult-applied_to"></span>
   <span id="aberrationfitresult-as_tuple"></span>

.. autoclass:: AberrationFitResult
   :members: applied_to, as_tuple

.. raw:: html

   <span id="directptychographyconfig"></span>

.. autoclass:: DirectPtychographyConfig
   :no-members:

.. raw:: html

   <span id="directptychographyresult"></span>
   <span id="directptychographyresult-as_tuple"></span>

.. autoclass:: DirectPtychographyResult
   :members: as_tuple

```

## Bright-field parallax

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.ptychography.direct

.. autosummary::
   :nosignatures:

   measure_bf_parallax
   fit_aberrations_and_rotation_to_bright_field_shifts
   aberrations_and_rotation_from_bright_field_shifts

.. raw:: html

   <span id="measure_bf_parallax"></span>

.. autofunction:: measure_bf_parallax

.. raw:: html

   <span id="fit_aberrations_and_rotation_to_bright_field_shifts"></span>

.. autofunction:: fit_aberrations_and_rotation_to_bright_field_shifts

.. raw:: html

   <span id="aberrations_and_rotation_from_bright_field_shifts"></span>

.. autofunction:: aberrations_and_rotation_from_bright_field_shifts

```

## Scan rotation and centre-of-mass calibration

```{eval-rst}
.. currentmodule:: scatterem.data.calibration

.. autosummary::
   :nosignatures:

   find_scan_rotation
   ScanRotation
   RotationSearch
   fit_origin
   fit_2D
   plane
   parabola
   bezier_two

.. raw:: html

   <span id="find_scan_rotation"></span>

.. autofunction:: find_scan_rotation

.. raw:: html

   <span id="scanrotation"></span>

.. autoclass:: ScanRotation
   :no-members:

.. raw:: html

   <span id="rotationsearch"></span>

.. autoclass:: RotationSearch
   :no-members:

.. raw:: html

   <span id="fit_origin"></span>

.. autofunction:: fit_origin

.. raw:: html

   <span id="fit_2d"></span>

.. autofunction:: fit_2D

.. raw:: html

   <span id="plane"></span>

.. autofunction:: plane

.. raw:: html

   <span id="parabola"></span>

.. autofunction:: parabola

.. raw:: html

   <span id="bezier_two"></span>

.. autofunction:: bezier_two

```

## Scan-rotation figures

```{eval-rst}
.. currentmodule:: scatterem.vis.rotation_figures

.. autosummary::
   :nosignatures:

   angle_search_figure
   plot_scan_maps

.. raw:: html

   <span id="angle_search_figure"></span>

.. autofunction:: angle_search_figure

.. raw:: html

   <span id="plot_scan_maps"></span>

.. autofunction:: plot_scan_maps

```

## Tilt-corrected dark field

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.darkfield

.. autosummary::
   :nosignatures:

   TiltCorrectedDarkFieldConfig
   TiltCorrectedDarkFieldResult
   tilt_corrected_dark_field_depth_section

.. raw:: html

   <span id="tiltcorrecteddarkfieldconfig"></span>

.. autoclass:: TiltCorrectedDarkFieldConfig
   :no-members:

.. raw:: html

   <span id="tiltcorrecteddarkfieldresult"></span>
   <span id="tiltcorrecteddarkfieldresult-as_tuple"></span>

.. autoclass:: TiltCorrectedDarkFieldResult
   :members: as_tuple

.. raw:: html

   <span id="tilt_corrected_dark_field_depth_section"></span>

.. autofunction:: tilt_corrected_dark_field_depth_section

```

## Fused full field

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.fusion.ffstem

.. autosummary::
   :nosignatures:

   FusedFullFieldConfig
   FusedFullFieldResult

.. raw:: html

   <span id="fusedfullfieldconfig"></span>

.. autoclass:: FusedFullFieldConfig
   :no-members:

.. raw:: html

   <span id="fusedfullfieldresult"></span>
   <span id="fusedfullfieldresult-as_tuple"></span>

.. autoclass:: FusedFullFieldResult
   :members: as_tuple

```

## Reconstruction functions

```{eval-rst}
.. currentmodule:: scatterem.reconstruction

.. autosummary::
   :nosignatures:

   direct_ptychography
   tilt_corrected_dark_field
   fused_full_field

.. raw:: html

   <span id="direct_ptychography"></span>

.. autofunction:: direct_ptychography

.. raw:: html

   <span id="tilt_corrected_dark_field"></span>

.. autofunction:: tilt_corrected_dark_field

.. raw:: html

   <span id="fused_full_field"></span>

.. autofunction:: fused_full_field

```

## Stage 1 of mixed-state ptychography

Stage 1 of the MEMS vortex-probe reconstruction: the seed aperture from the
bright-field shifts of a scan, the detector-ellipse fit of the bright-field
disk, and the streamed preprocessing of a raw Dectris scan into the cache
that both stages read.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.ptychography.direct

.. autosummary::
   :nosignatures:

   freeform_seed_from_scan
   FreeformSeedConfig
   FreeformSeed
   pairwise_bright_field_shifts
   point_invert_detector

.. raw:: html

   <span id="freeform_seed_from_scan"></span>

.. autofunction:: freeform_seed_from_scan

.. raw:: html

   <span id="freeformseedconfig"></span>

.. autoclass:: FreeformSeedConfig
   :no-members:

.. raw:: html

   <span id="freeformseed"></span>

.. autoclass:: FreeformSeed
   :no-members:

.. raw:: html

   <span id="pairwise_bright_field_shifts"></span>

.. autofunction:: pairwise_bright_field_shifts

.. raw:: html

   <span id="point_invert_detector"></span>

.. autofunction:: point_invert_detector

.. currentmodule:: scatterem.data.calibration

.. autosummary::
   :nosignatures:

   fit_detector_ellipse
   DetectorEllipse

.. raw:: html

   <span id="fit_detector_ellipse"></span>

.. autofunction:: fit_detector_ellipse

.. raw:: html

   <span id="detectorellipse"></span>

.. autoclass:: DetectorEllipse
   :no-members:

.. currentmodule:: scatterem.data.scan_cache

.. autosummary::
   :nosignatures:

   prepare_scan_cache
   ScanCacheConfig
   read_dectris_master

.. raw:: html

   <span id="prepare_scan_cache"></span>

.. autofunction:: prepare_scan_cache

.. raw:: html

   <span id="scancacheconfig"></span>

.. autoclass:: ScanCacheConfig
   :no-members:

.. raw:: html

   <span id="read_dectris_master"></span>

.. autofunction:: read_dectris_master

```

## Second-order ptychography

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.ptychography.iterative.second_order

.. autosummary::
   :nosignatures:

   solve_ptychography
   PlanarPtychography
   PlanarConstraints
   PassStopRule
   PassStopCallback
   SolveTarget

.. raw:: html

   <span id="solve_ptychography"></span>

.. autofunction:: solve_ptychography

.. raw:: html

   <span id="planarptychography"></span>

.. autoclass:: PlanarPtychography
   :no-members:

.. raw:: html

   <span id="planarconstraints"></span>

.. autoclass:: PlanarConstraints
   :no-members:

.. raw:: html

   <span id="passstoprule"></span>

.. autoclass:: PassStopRule
   :no-members:

.. raw:: html

   <span id="passstopcallback"></span>

.. autoclass:: PassStopCallback
   :no-members:

.. raw:: html

   <span id="solvetarget"></span>

.. autoclass:: SolveTarget
   :no-members:

.. currentmodule:: scatterem.reconstruction.ptychography.iterative.second_order.planar_constraints

.. autosummary::
   :nosignatures:

   radial_support

.. raw:: html

   <span id="radial_support"></span>

.. autofunction:: radial_support

.. currentmodule:: scatterem.reconstruction.ptychography.iterative.second_order.stop_rule

.. autosummary::
   :nosignatures:

   mode_purity
   state_change

.. raw:: html

   <span id="mode_purity"></span>

.. autofunction:: mode_purity

.. raw:: html

   <span id="state_change"></span>

.. autofunction:: state_change

.. currentmodule:: scatterem.reconstruction.ptychography.iterative.second_order.target

.. autosummary::
   :nosignatures:

   as_solve_target
   register_solve_target

.. raw:: html

   <span id="as_solve_target"></span>

.. autofunction:: as_solve_target

.. raw:: html

   <span id="register_solve_target"></span>

.. autofunction:: register_solve_target

```

## Second-order optimisers

```{eval-rst}
.. currentmodule:: scatterem.optim.second_order

.. autosummary::
   :nosignatures:

   bh_gd
   bh_gd_incremental
   bh_cg
   bh_qn
   BHLog
   AutogradOracle
   ChunkedAutogradOracle
   LinearLeastSquaresOracle
   rdot

.. raw:: html

   <span id="bh_gd"></span>

.. autofunction:: bh_gd

.. raw:: html

   <span id="bh_gd_incremental"></span>

.. autofunction:: bh_gd_incremental

.. raw:: html

   <span id="bh_cg"></span>

.. autofunction:: bh_cg

.. raw:: html

   <span id="bh_qn"></span>

.. autofunction:: bh_qn

.. raw:: html

   <span id="bhlog"></span>

.. autoclass:: BHLog
   :no-members:

.. raw:: html

   <span id="autogradoracle"></span>

.. autoclass:: AutogradOracle
   :no-members:

.. raw:: html

   <span id="chunkedautogradoracle"></span>

.. autoclass:: ChunkedAutogradOracle
   :no-members:

.. raw:: html

   <span id="linearleastsquaresoracle"></span>

.. autoclass:: LinearLeastSquaresOracle
   :no-members:

.. raw:: html

   <span id="rdot"></span>

.. autofunction:: rdot

```

## Probe and object constraints

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.ptychography.iterative.regularization.aperture_support

.. autosummary::
   :nosignatures:

   probe_aperture_support
   measured_bbox_support
   ray_band_mask
   embed_centred

.. raw:: html

   <span id="probe_aperture_support"></span>

.. autofunction:: probe_aperture_support

.. raw:: html

   <span id="measured_bbox_support"></span>

.. autofunction:: measured_bbox_support

.. raw:: html

   <span id="ray_band_mask"></span>

.. autofunction:: ray_band_mask

.. raw:: html

   <span id="embed_centred"></span>

.. autofunction:: embed_centred

.. currentmodule:: scatterem.reconstruction.ptychography.iterative.regularization.absorption_bound

.. autosummary::
   :nosignatures:

   absorption_bound
   bound_absorption
   median5

.. raw:: html

   <span id="absorption_bound"></span>

.. autofunction:: absorption_bound

.. raw:: html

   <span id="bound_absorption"></span>

.. autofunction:: bound_absorption

.. raw:: html

   <span id="median5"></span>

.. autofunction:: median5

.. currentmodule:: scatterem.reconstruction.ptychography.iterative.regularization.probe_modes

.. autosummary::
   :nosignatures:

   orthogonalize_probe

.. raw:: html

   <span id="orthogonalize_probe"></span>

.. autofunction:: orthogonalize_probe

```

## Ptychography losses

```{eval-rst}
.. currentmodule:: scatterem.nn.losses

.. autosummary::
   :nosignatures:

   normalized_amplitude_rmse_loss
   masked_normalized_amplitude_rmse_loss
   masked_mean

.. raw:: html

   <span id="normalized_amplitude_rmse_loss"></span>

.. autofunction:: normalized_amplitude_rmse_loss

.. raw:: html

   <span id="masked_normalized_amplitude_rmse_loss"></span>

.. autofunction:: masked_normalized_amplitude_rmse_loss

.. raw:: html

   <span id="masked_mean"></span>

.. autofunction:: masked_mean

```

## Probe gauges and orbital angular momentum

```{eval-rst}
.. currentmodule:: scatterem.diagnostics.metrics

.. autosummary::
   :nosignatures:

   remove_probe_gauges
   remove_translation_gauge
   remove_phase_ramp_gauge
   to_aperture_plane
   oam_spectrum
   mean_oam
   oam_density_matrix
   adjacent_coherence

.. raw:: html

   <span id="remove_probe_gauges"></span>

.. autofunction:: remove_probe_gauges

.. raw:: html

   <span id="remove_translation_gauge"></span>

.. autofunction:: remove_translation_gauge

.. raw:: html

   <span id="remove_phase_ramp_gauge"></span>

.. autofunction:: remove_phase_ramp_gauge

.. raw:: html

   <span id="to_aperture_plane"></span>

.. autofunction:: to_aperture_plane

.. raw:: html

   <span id="oam_spectrum"></span>

.. autofunction:: oam_spectrum

.. raw:: html

   <span id="mean_oam"></span>

.. autofunction:: mean_oam

.. raw:: html

   <span id="oam_density_matrix"></span>

.. autofunction:: oam_density_matrix

.. raw:: html

   <span id="adjacent_coherence"></span>

.. autofunction:: adjacent_coherence

```
## ACOM

`scatterem.reconstruction.crystallography.acom` maps crystal orientations
from sparse Bragg peak lists. It correlates the azimuthal harmonics of each
peak list with those of kinematic templates analytically, refines the best
match on a sub-grid, and works for precession and non-precession 4D-STEM and
for 4D-STEM in the SEM. The method is described in S. You *et al.*,
*Automated crystal orientation mapping by analytic azimuthal-harmonic
correlation of sparse Bragg peak lists* (preprint,
[arXiv:2612.06060](https://doi.org/10.48550/arXiv.2612.06060), 2026). Four molab
notebooks reproduce the ACOM figures of that paper (Figs. 4-7). They are in
the [acom2d-reproduce](https://github.com/ECLIPSE-Lab/acom2d-reproduce)
repository.

The steps are: calibrate the peak positions, build an orientation plan per
phase, match, refine, and then segment grains and evaluate the map. The
module also averages or clusters noisy patterns before the match.

### ACOM: peak lists

ACOM takes the Bragg peaks of one scan as one table, ragged over the scan
positions.

```{eval-rst}
.. currentmodule:: scatterem.data.sparse_bragg

.. autosummary::
   :nosignatures:

   BraggPeakTable

.. raw:: html

   <span id="braggpeaktable"></span>

.. autoclass:: BraggPeakTable
   :no-members:

```

### ACOM: calibration

Measure the peak positions from the direct beam of each pattern, remove the
elliptical distortion, and check the reciprocal pixel size and the plan
parameters against the data.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   track_direct_beam
   fit_ellipticity
   EllipseFit
   correct_ellipticity
   fit_pixel_size
   PixelSizeFit
   pixels_to_q
   check_shell_calibration
   CalibrationCheck
   check_shell_fit
   ShellFitCheck
   select_delta
   select_plan_parameters
   PlanParameters
   radial_scatter
   explained_peak_fraction

.. raw:: html

   <span id="track_direct_beam"></span>

.. autofunction:: track_direct_beam

.. raw:: html

   <span id="fit_ellipticity"></span>

.. autofunction:: fit_ellipticity

.. raw:: html

   <span id="ellipsefit"></span>

.. autoclass:: EllipseFit
   :no-members:

.. raw:: html

   <span id="correct_ellipticity"></span>

.. autofunction:: correct_ellipticity

.. raw:: html

   <span id="fit_pixel_size"></span>

.. autofunction:: fit_pixel_size

.. raw:: html

   <span id="pixelsizefit"></span>

.. autoclass:: PixelSizeFit
   :no-members:

.. raw:: html

   <span id="pixels_to_q"></span>

.. autofunction:: pixels_to_q

.. raw:: html

   <span id="check_shell_calibration"></span>

.. autofunction:: check_shell_calibration

.. raw:: html

   <span id="calibrationcheck"></span>

.. autoclass:: CalibrationCheck
   :no-members:

.. raw:: html

   <span id="check_shell_fit"></span>

.. autofunction:: check_shell_fit

.. raw:: html

   <span id="shellfitcheck"></span>

.. autoclass:: ShellFitCheck
   :no-members:

.. raw:: html

   <span id="select_delta"></span>

.. autofunction:: select_delta

.. raw:: html

   <span id="select_plan_parameters"></span>

.. autofunction:: select_plan_parameters

.. raw:: html

   <span id="planparameters"></span>

.. autoclass:: PlanParameters
   :no-members:

.. raw:: html

   <span id="radial_scatter"></span>

.. autofunction:: radial_scatter

.. raw:: html

   <span id="explained_peak_fraction"></span>

.. autofunction:: explained_peak_fraction

```

### ACOM: plan and match

Build the template bank of a phase over its fundamental zone, and match peak
lists or dense patterns against it.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   build_orientation_plan
   OrientationPlan
   match_orientations
   match_dense_patterns
   dense_pattern_harmonics
   OrientationResult
   AcomConfig
   AcomDenseConfig
   AcomResult

.. raw:: html

   <span id="build_orientation_plan"></span>

.. autofunction:: build_orientation_plan

.. raw:: html

   <span id="orientationplan"></span>

.. autoclass:: OrientationPlan
   :no-members:

.. raw:: html

   <span id="match_orientations"></span>

.. autofunction:: match_orientations

.. raw:: html

   <span id="match_dense_patterns"></span>

.. autofunction:: match_dense_patterns

.. raw:: html

   <span id="dense_pattern_harmonics"></span>

.. autofunction:: dense_pattern_harmonics

.. raw:: html

   <span id="orientationresult"></span>

.. autoclass:: OrientationResult
   :no-members:

.. raw:: html

   <span id="acomconfig"></span>

.. autoclass:: AcomConfig
   :no-members:

.. raw:: html

   <span id="acomdenseconfig"></span>

.. autoclass:: AcomDenseConfig
   :no-members:

.. raw:: html

   <span id="acomresult"></span>

.. autoclass:: AcomResult
   :no-members:

```

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom.template

.. autosummary::
   :nosignatures:

   TemplateModel
   excitation_error
   scored_by_any

.. raw:: html

   <span id="templatemodel"></span>

.. autoclass:: TemplateModel
   :no-members:

.. raw:: html

   <span id="excitation_error"></span>

.. autofunction:: excitation_error

.. raw:: html

   <span id="scored_by_any"></span>

.. autofunction:: scored_by_any

```

### ACOM: refinement

Refine one or several orientations per pattern, weight several phases per
pattern, and bound the scan-position bandwidth of a map.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   refine_orientations
   refine_orientation_mixtures
   MixtureRefinementResult
   refine_orientations_pointprocess
   PointProcessResult
   fit_detection_model
   DetectionModel
   decompose_phases
   PhaseDecomposition
   estimate_position_bandwidth
   PositionBandwidthEstimate

.. raw:: html

   <span id="refine_orientations"></span>

.. autofunction:: refine_orientations

.. raw:: html

   <span id="refine_orientation_mixtures"></span>

.. autofunction:: refine_orientation_mixtures

.. raw:: html

   <span id="mixturerefinementresult"></span>

.. autoclass:: MixtureRefinementResult
   :no-members:

.. raw:: html

   <span id="refine_orientations_pointprocess"></span>

.. autofunction:: refine_orientations_pointprocess

.. raw:: html

   <span id="pointprocessresult"></span>

.. autoclass:: PointProcessResult
   :no-members:

.. raw:: html

   <span id="fit_detection_model"></span>

.. autofunction:: fit_detection_model

.. raw:: html

   <span id="detectionmodel"></span>

.. autoclass:: DetectionModel
   :no-members:

.. raw:: html

   <span id="decompose_phases"></span>

.. autofunction:: decompose_phases

.. raw:: html

   <span id="phasedecomposition"></span>

.. autoclass:: PhaseDecomposition
   :no-members:

.. raw:: html

   <span id="estimate_position_bandwidth"></span>

.. autofunction:: estimate_position_bandwidth

.. raw:: html

   <span id="positionbandwidthestimate"></span>

.. autoclass:: PositionBandwidthEstimate
   :no-members:

```

### ACOM: averaging and clustering of patterns

Average each pattern with its statistically similar neighbours, or group
connected similar patterns into clusters and match each cluster mean once.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   nlstem_average
   nlstem_blocks
   nlstem_blocks_sparse
   EventFrames
   AlignedPatterns
   fill_bad_pixels
   shift_to_center
   neighbour_similarity
   NeighbourSimilarity
   pattern_features
   grow_clusters
   ClusterResult
   real_space_mask
   select_growth_threshold
   cluster_average
   expand_to_scan

.. raw:: html

   <span id="nlstem_average"></span>

.. autofunction:: nlstem_average

.. raw:: html

   <span id="nlstem_blocks"></span>

.. autofunction:: nlstem_blocks

.. raw:: html

   <span id="nlstem_blocks_sparse"></span>

.. autofunction:: nlstem_blocks_sparse

.. raw:: html

   <span id="eventframes"></span>

.. autoclass:: EventFrames
   :no-members:

.. raw:: html

   <span id="alignedpatterns"></span>

.. autoclass:: AlignedPatterns
   :no-members:

.. raw:: html

   <span id="fill_bad_pixels"></span>

.. autofunction:: fill_bad_pixels

.. raw:: html

   <span id="shift_to_center"></span>

.. autofunction:: shift_to_center

.. raw:: html

   <span id="neighbour_similarity"></span>

.. autofunction:: neighbour_similarity

.. raw:: html

   <span id="neighboursimilarity"></span>

.. autoclass:: NeighbourSimilarity
   :no-members:

.. raw:: html

   <span id="pattern_features"></span>

.. autofunction:: pattern_features

.. raw:: html

   <span id="grow_clusters"></span>

.. autofunction:: grow_clusters

.. raw:: html

   <span id="clusterresult"></span>

.. autoclass:: ClusterResult
   :no-members:

.. raw:: html

   <span id="real_space_mask"></span>

.. autofunction:: real_space_mask

.. raw:: html

   <span id="select_growth_threshold"></span>

.. autofunction:: select_growth_threshold

.. raw:: html

   <span id="cluster_average"></span>

.. autofunction:: cluster_average

.. raw:: html

   <span id="expand_to_scan"></span>

.. autofunction:: expand_to_scan

```

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom.similarity

.. autosummary::
   :nosignatures:

   NEIGHBOUR_OFFSETS

.. raw:: html

   <span id="neighbour_offsets"></span>

.. autodata:: NEIGHBOUR_OFFSETS

```

### ACOM: grains and boundaries

Label the grains of a 2D orientation map and describe the grains and their
boundaries.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   segment_orientation_map
   TwistLink
   boundary_lengths
   grain_table
   GrainTable
   boundary_table
   BoundaryTable
   FibreBoundary
   shuffled_boundary_table
   coincidence_excess
   plot_boundary_map
   plot_boundary_distribution

.. raw:: html

   <span id="segment_orientation_map"></span>

.. autofunction:: segment_orientation_map

.. raw:: html

   <span id="twistlink"></span>

.. autoclass:: TwistLink
   :no-members:

.. raw:: html

   <span id="boundary_lengths"></span>

.. autofunction:: boundary_lengths

.. raw:: html

   <span id="grain_table"></span>

.. autofunction:: grain_table

.. raw:: html

   <span id="graintable"></span>

.. autoclass:: GrainTable
   :no-members:

.. raw:: html

   <span id="boundary_table"></span>

.. autofunction:: boundary_table

.. raw:: html

   <span id="boundarytable"></span>

.. autoclass:: BoundaryTable
   :no-members:

.. raw:: html

   <span id="fibreboundary"></span>

.. autoclass:: FibreBoundary
   :no-members:

.. raw:: html

   <span id="shuffled_boundary_table"></span>

.. autofunction:: shuffled_boundary_table

.. raw:: html

   <span id="coincidence_excess"></span>

.. autofunction:: coincidence_excess

.. raw:: html

   <span id="plot_boundary_map"></span>

.. autofunction:: plot_boundary_map

.. raw:: html

   <span id="plot_boundary_distribution"></span>

.. autofunction:: plot_boundary_distribution

```

### ACOM: evaluation, plots and exchange

Score a map against its peaks or against another map, plot orientation maps
and pole figures, and convert orientations to and from py4DSTEM.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.acom

.. autosummary::
   :nosignatures:

   peak_support
   PeakSupportResult
   match_orientation_sets
   OrientationSetResult
   plot_orientation_map
   plot_ipf_key
   plot_pole_figure
   py4dstem_matrix_to_quaternion
   quaternion_to_py4dstem_matrix

.. raw:: html

   <span id="peak_support"></span>

.. autofunction:: peak_support

.. raw:: html

   <span id="peaksupportresult"></span>

.. autoclass:: PeakSupportResult
   :no-members:

.. raw:: html

   <span id="match_orientation_sets"></span>

.. autofunction:: match_orientation_sets

.. raw:: html

   <span id="orientationsetresult"></span>

.. autoclass:: OrientationSetResult
   :no-members:

.. raw:: html

   <span id="plot_orientation_map"></span>

.. autofunction:: plot_orientation_map

.. raw:: html

   <span id="plot_ipf_key"></span>

.. autofunction:: plot_ipf_key

.. raw:: html

   <span id="plot_pole_figure"></span>

.. autofunction:: plot_pole_figure

.. raw:: html

   <span id="py4dstem_matrix_to_quaternion"></span>

.. autofunction:: py4dstem_matrix_to_quaternion

.. raw:: html

   <span id="quaternion_to_py4dstem_matrix"></span>

.. autofunction:: quaternion_to_py4dstem_matrix

```

### Bragg-disk detection

Detect Bragg disks in dense patterns: FFT cross-correlation with a disk
template, non-maximum suppression and sub-pixel refinement.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.bragg_detect

.. autosummary::
   :nosignatures:

   detect_peaks_batch
   disk_template
   fit_pattern_center

.. raw:: html

   <span id="detect_peaks_batch"></span>

.. autofunction:: detect_peaks_batch

.. raw:: html

   <span id="disk_template"></span>

.. autofunction:: disk_template

.. raw:: html

   <span id="fit_pattern_center"></span>

.. autofunction:: fit_pattern_center

```

<span id="friedel-pairs"></span>

## Friedel pairs

Detect weak oriented Friedel pairs in low-dose scanning diffraction and
compare methods at equal false alarms (see [Friedel pairs](friedel-pairs.md)).

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.friedel_pairs

.. autosummary::
   :nosignatures:

   HarmonicParams
   HarmonicPrep
   LivePairDetector
   PolarTransform
   agreement
   antisymmetric_false_alarm
   angle_error
   angle_of_bin
   anisotropy
   band_px
   band_z
   beam_centers
   fold
   glrt
   glrt2
   glrt_antisymmetric
   glrt_multi
   harmonic_prep
   harmonics
   inject
   injection_benchmark
   injection_grid
   isotropic_level
   noise_factor
   phi_bins
   polar_cube
   polar_peaks
   recovery
   run_methods
   separation_deg
   smoothing_sumw2
   threshold
   var_factor
   vdf
   vdf_noise
   zb_features

.. raw:: html

   <span id="HarmonicParams"></span>

.. autoclass:: HarmonicParams
   :members:

.. raw:: html

   <span id="HarmonicPrep"></span>

.. autoclass:: HarmonicPrep
   :members:

.. raw:: html

   <span id="LivePairDetector"></span>

.. autoclass:: LivePairDetector
   :members:

.. raw:: html

   <span id="PolarTransform"></span>

.. autoclass:: PolarTransform
   :members:

.. raw:: html

   <span id="agreement"></span>

.. autofunction:: agreement

.. raw:: html

   <span id="antisymmetric_false_alarm"></span>

.. autofunction:: antisymmetric_false_alarm

.. raw:: html

   <span id="angle_error"></span>

.. autofunction:: angle_error

.. raw:: html

   <span id="angle_of_bin"></span>

.. autofunction:: angle_of_bin

.. raw:: html

   <span id="anisotropy"></span>

.. autofunction:: anisotropy

.. raw:: html

   <span id="band_px"></span>

.. autofunction:: band_px

.. raw:: html

   <span id="band_z"></span>

.. autofunction:: band_z

.. raw:: html

   <span id="beam_centers"></span>

.. autofunction:: beam_centers

.. raw:: html

   <span id="fold"></span>

.. autofunction:: fold

.. raw:: html

   <span id="glrt"></span>

.. autofunction:: glrt

.. raw:: html

   <span id="glrt2"></span>

.. autofunction:: glrt2

.. raw:: html

   <span id="glrt_antisymmetric"></span>

.. autofunction:: glrt_antisymmetric

.. raw:: html

   <span id="glrt_multi"></span>

.. autofunction:: glrt_multi

.. raw:: html

   <span id="harmonic_prep"></span>

.. autofunction:: harmonic_prep

.. raw:: html

   <span id="harmonics"></span>

.. autofunction:: harmonics

.. raw:: html

   <span id="inject"></span>

.. autofunction:: inject

.. raw:: html

   <span id="injection_benchmark"></span>

.. autofunction:: injection_benchmark

.. raw:: html

   <span id="injection_grid"></span>

.. autofunction:: injection_grid

.. raw:: html

   <span id="isotropic_level"></span>

.. autofunction:: isotropic_level

.. raw:: html

   <span id="noise_factor"></span>

.. autofunction:: noise_factor

.. raw:: html

   <span id="phi_bins"></span>

.. autofunction:: phi_bins

.. raw:: html

   <span id="polar_cube"></span>

.. autofunction:: polar_cube

.. raw:: html

   <span id="polar_peaks"></span>

.. autofunction:: polar_peaks

.. raw:: html

   <span id="recovery"></span>

.. autofunction:: recovery

.. raw:: html

   <span id="run_methods"></span>

.. autofunction:: run_methods

.. raw:: html

   <span id="separation_deg"></span>

.. autofunction:: separation_deg

.. raw:: html

   <span id="smoothing_sumw2"></span>

.. autofunction:: smoothing_sumw2

.. raw:: html

   <span id="threshold"></span>

.. autofunction:: threshold

.. raw:: html

   <span id="var_factor"></span>

.. autofunction:: var_factor

.. raw:: html

   <span id="vdf"></span>

.. autofunction:: vdf

.. raw:: html

   <span id="vdf_noise"></span>

.. autofunction:: vdf_noise

.. raw:: html

   <span id="zb_features"></span>

.. autofunction:: zb_features

```

### Friedel pairs: constants

The method names of `run_methods` and the defaults of the pair template.

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.crystallography.friedel_pairs.methods

.. autodata:: METHODS

.. autodata:: MATCHED

.. autodata:: ALL_METHODS

.. currentmodule:: scatterem.reconstruction.crystallography.friedel_pairs.glrt

.. autodata:: ARC_DEG

.. autodata:: SQ

.. autodata:: MW

.. autodata:: ALPHA_DEFAULT
```

<span id="kinematic-diffraction"></span>

## Kinematic diffraction

The kinematic peak model of the ACOM templates: phase tables, peak
intensities with excitation errors, precession, and the structure factors.

```{eval-rst}
.. currentmodule:: scatterem.simulation.kinematic

.. autosummary::
   :nosignatures:

   PhaseTable
   make_phase
   kinematic_peaks
   merge_peaks
   precession_beam_dirs
   peaks_from_segments

.. raw:: html

   <span id="phasetable"></span>

.. autoclass:: PhaseTable
   :no-members:

.. raw:: html

   <span id="make_phase"></span>

.. autofunction:: make_phase

.. raw:: html

   <span id="kinematic_peaks"></span>

.. autofunction:: kinematic_peaks

.. raw:: html

   <span id="merge_peaks"></span>

.. autofunction:: merge_peaks

.. raw:: html

   <span id="precession_beam_dirs"></span>

.. autofunction:: precession_beam_dirs

.. raw:: html

   <span id="peaks_from_segments"></span>

.. autofunction:: peaks_from_segments

```

```{eval-rst}
.. currentmodule:: scatterem.simulation.kinematic.kinematic_fused

.. autosummary::
   :nosignatures:

   kinematic_fused_warp
   kinematic_fused_warp_supported

.. raw:: html

   <span id="kinematic_fused_warp"></span>

.. autofunction:: kinematic_fused_warp

.. raw:: html

   <span id="kinematic_fused_warp_supported"></span>

.. autofunction:: kinematic_fused_warp_supported

```

```{eval-rst}
.. currentmodule:: scatterem.physics.bloch

.. autosummary::
   :nosignatures:

   StructureFactors
   dynamical_structure_factors
   enumerate_beams
   excitation_errors

.. raw:: html

   <span id="structurefactors"></span>

.. autoclass:: StructureFactors
   :no-members:

.. raw:: html

   <span id="dynamical_structure_factors"></span>

.. autofunction:: dynamical_structure_factors

.. raw:: html

   <span id="enumerate_beams"></span>

.. autofunction:: enumerate_beams

.. raw:: html

   <span id="excitation_errors"></span>

.. autofunction:: excitation_errors

```

```{eval-rst}
.. currentmodule:: scatterem.simulation.builders.lattice

.. autosummary::
   :nosignatures:

   structure_from_arrays
   to_structure
   fcc_sites
   sto_sites
   random_species
   number_density
   estimate_atom_count
   scale_to_target

.. raw:: html

   <span id="structure_from_arrays"></span>

.. autofunction:: structure_from_arrays

.. raw:: html

   <span id="to_structure"></span>

.. autofunction:: to_structure

.. raw:: html

   <span id="fcc_sites"></span>

.. autofunction:: fcc_sites

.. raw:: html

   <span id="sto_sites"></span>

.. autofunction:: sto_sites

.. raw:: html

   <span id="random_species"></span>

.. autofunction:: random_species

.. raw:: html

   <span id="number_density"></span>

.. autofunction:: number_density

.. raw:: html

   <span id="estimate_atom_count"></span>

.. autofunction:: estimate_atom_count

.. raw:: html

   <span id="scale_to_target"></span>

.. autofunction:: scale_to_target

```

<span id="crystal-symmetry"></span>

## Crystal symmetry, lattices and orientations

Laue groups, fundamental zones, lattice geometry, misorientations, IPF
colours, pole figures and fibre-texture descriptors.

```{eval-rst}
.. currentmodule:: scatterem.crystal.symmetry

.. autosummary::
   :nosignatures:

   laue_group
   detect_laue_group
   validate_operators

.. raw:: html

   <span id="laue_group"></span>

.. autofunction:: laue_group

.. raw:: html

   <span id="detect_laue_group"></span>

.. autofunction:: detect_laue_group

.. raw:: html

   <span id="validate_operators"></span>

.. autofunction:: validate_operators

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.fundamental

.. autosummary::
   :nosignatures:

   fundamental_directions
   reduce_to_sector
   sector_boundary
   sector_corners
   sector_key

.. raw:: html

   <span id="fundamental_directions"></span>

.. autofunction:: fundamental_directions

.. raw:: html

   <span id="reduce_to_sector"></span>

.. autofunction:: reduce_to_sector

.. raw:: html

   <span id="sector_boundary"></span>

.. autofunction:: sector_boundary

.. raw:: html

   <span id="sector_corners"></span>

.. autofunction:: sector_corners

.. raw:: html

   <span id="sector_key"></span>

.. autofunction:: sector_key

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.lattice

.. autosummary::
   :nosignatures:

   as_basis
   metric_tensor
   reciprocal_basis
   reciprocal_vectors
   direction_to_cartesian
   angle_between_directions
   angle_between_planes
   cubic_d_spacings
   reduce_indices
   zone_axis_frame

.. raw:: html

   <span id="as_basis"></span>

.. autofunction:: as_basis

.. raw:: html

   <span id="metric_tensor"></span>

.. autofunction:: metric_tensor

.. raw:: html

   <span id="reciprocal_basis"></span>

.. autofunction:: reciprocal_basis

.. raw:: html

   <span id="reciprocal_vectors"></span>

.. autofunction:: reciprocal_vectors

.. raw:: html

   <span id="direction_to_cartesian"></span>

.. autofunction:: direction_to_cartesian

.. raw:: html

   <span id="angle_between_directions"></span>

.. autofunction:: angle_between_directions

.. raw:: html

   <span id="angle_between_planes"></span>

.. autofunction:: angle_between_planes

.. raw:: html

   <span id="cubic_d_spacings"></span>

.. autofunction:: cubic_d_spacings

.. raw:: html

   <span id="reduce_indices"></span>

.. autofunction:: reduce_indices

.. raw:: html

   <span id="zone_axis_frame"></span>

.. autofunction:: zone_axis_frame

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.orientation

.. autosummary::
   :nosignatures:

   misorientation_deg_sym
   misorientation_cubic_deg
   disorientation_axis_angle
   cubic_symmetry_ops
   mean_cubic
   nearest_neighbour_cubic_deg

.. raw:: html

   <span id="misorientation_deg_sym"></span>

.. autofunction:: misorientation_deg_sym

.. raw:: html

   <span id="misorientation_cubic_deg"></span>

.. autofunction:: misorientation_cubic_deg

.. raw:: html

   <span id="disorientation_axis_angle"></span>

.. autofunction:: disorientation_axis_angle

.. raw:: html

   <span id="cubic_symmetry_ops"></span>

.. autofunction:: cubic_symmetry_ops

.. raw:: html

   <span id="mean_cubic"></span>

.. autofunction:: mean_cubic

.. raw:: html

   <span id="nearest_neighbour_cubic_deg"></span>

.. autofunction:: nearest_neighbour_cubic_deg

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.ipf

.. autosummary::
   :nosignatures:

   ipf_colors
   ipf_key
   corner_labels

.. raw:: html

   <span id="ipf_colors"></span>

.. autofunction:: ipf_colors

.. raw:: html

   <span id="ipf_key"></span>

.. autofunction:: ipf_key

.. raw:: html

   <span id="corner_labels"></span>

.. autofunction:: corner_labels

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.pole_figure

.. autosummary::
   :nosignatures:

   pole_figure
   PoleFigure
   pole_vectors
   pole_density_profile

.. raw:: html

   <span id="pole_figure"></span>

.. autofunction:: pole_figure

.. raw:: html

   <span id="polefigure"></span>

.. autoclass:: PoleFigure
   :no-members:

.. raw:: html

   <span id="pole_vectors"></span>

.. autofunction:: pole_vectors

.. raw:: html

   <span id="pole_density_profile"></span>

.. autofunction:: pole_density_profile

```

```{eval-rst}
.. currentmodule:: scatterem.crystal.fibre

.. autosummary::
   :nosignatures:

   fibre_tilt
   FibreTilt
   fibre_twist
   twist_angles
   twist_difference
   fit_fibre_spread
   FibreSpreadFit
   gaussian_fibre_tilt_pdf
   random_tilt_pdf

.. raw:: html

   <span id="fibre_tilt"></span>

.. autofunction:: fibre_tilt

.. raw:: html

   <span id="fibretilt"></span>

.. autoclass:: FibreTilt
   :no-members:

.. raw:: html

   <span id="fibre_twist"></span>

.. autofunction:: fibre_twist

.. raw:: html

   <span id="twist_angles"></span>

.. autofunction:: twist_angles

.. raw:: html

   <span id="twist_difference"></span>

.. autofunction:: twist_difference

.. raw:: html

   <span id="fit_fibre_spread"></span>

.. autofunction:: fit_fibre_spread

.. raw:: html

   <span id="fibrespreadfit"></span>

.. autoclass:: FibreSpreadFit
   :no-members:

.. raw:: html

   <span id="gaussian_fibre_tilt_pdf"></span>

.. autofunction:: gaussian_fibre_tilt_pdf

.. raw:: html

   <span id="random_tilt_pdf"></span>

.. autofunction:: random_tilt_pdf

```

<span id="rotations"></span>

## Rotations

Rotation matrices, finite rotation groups, orientation sampling, maps of
the unit sphere and the 6D rotation representation.

```{eval-rst}
.. currentmodule:: scatterem.rotation.matrix

.. autosummary::
   :nosignatures:

   elementary
   check_rotation
   orthonormality_error
   project_to_so3

.. raw:: html

   <span id="elementary"></span>

.. autofunction:: elementary

.. raw:: html

   <span id="check_rotation"></span>

.. autofunction:: check_rotation

.. raw:: html

   <span id="orthonormality_error"></span>

.. autofunction:: orthonormality_error

.. raw:: html

   <span id="project_to_so3"></span>

.. autofunction:: project_to_so3

```

```{eval-rst}
.. currentmodule:: scatterem.rotation.groups

.. autosummary::
   :nosignatures:

   rotation_group
   closure

.. raw:: html

   <span id="rotation_group"></span>

.. autofunction:: rotation_group

.. raw:: html

   <span id="closure"></span>

.. autofunction:: closure

```

```{eval-rst}
.. currentmodule:: scatterem.rotation.sampling

.. autosummary::
   :nosignatures:

   octahedral_sphere_grid
   spherical_triangle_grid
   random_quaternions

.. raw:: html

   <span id="octahedral_sphere_grid"></span>

.. autofunction:: octahedral_sphere_grid

.. raw:: html

   <span id="spherical_triangle_grid"></span>

.. autofunction:: spherical_triangle_grid

.. raw:: html

   <span id="random_quaternions"></span>

.. autofunction:: random_quaternions

```

```{eval-rst}
.. currentmodule:: scatterem.rotation.sphere

.. autosummary::
   :nosignatures:

   equal_area
   stereographic
   slerp

.. raw:: html

   <span id="equal_area"></span>

.. autofunction:: equal_area

.. raw:: html

   <span id="stereographic"></span>

.. autofunction:: stereographic

.. raw:: html

   <span id="slerp"></span>

.. autofunction:: slerp

```

```{eval-rst}
.. currentmodule:: scatterem.rotation.sixd

.. autosummary::
   :nosignatures:

   to_matrix
   from_matrix
   to_quaternion

.. raw:: html

   <span id="sixd-to_matrix"></span>

.. autofunction:: to_matrix

.. raw:: html

   <span id="sixd-from_matrix"></span>

.. autofunction:: from_matrix

.. raw:: html

   <span id="to_quaternion"></span>

.. autofunction:: to_quaternion

```

<span id="masks"></span>

## Masks

Hard and soft masks in two and three dimensions, and the missing wedge.

```{eval-rst}
.. currentmodule:: scatterem.physics.masks

.. autosummary::
   :nosignatures:

   circle
   ellipse
   rectangle
   sphere
   ellipsoid
   cuboid
   cone
   edge_profile
   soft_edge
   missing_wedge

.. raw:: html

   <span id="circle"></span>

.. autofunction:: circle

.. raw:: html

   <span id="ellipse"></span>

.. autofunction:: ellipse

.. raw:: html

   <span id="rectangle"></span>

.. autofunction:: rectangle

.. raw:: html

   <span id="sphere"></span>

.. autofunction:: sphere

.. raw:: html

   <span id="ellipsoid"></span>

.. autofunction:: ellipsoid

.. raw:: html

   <span id="cuboid"></span>

.. autofunction:: cuboid

.. raw:: html

   <span id="cone"></span>

.. autofunction:: cone

.. raw:: html

   <span id="edge_profile"></span>

.. autofunction:: edge_profile

.. raw:: html

   <span id="soft_edge"></span>

.. autofunction:: soft_edge

.. raw:: html

   <span id="missing_wedge"></span>

.. autofunction:: missing_wedge

```

## Named datasets

```{eval-rst}
.. currentmodule:: scatterem.data.public

.. autosummary::
   :nosignatures:

   You2026Carbon
   You2026Co3O4
   You2026AuLowDose
   You2026Gd2O3

.. raw:: html

   <span id="you2026carbon"></span>

.. autoclass:: You2026Carbon
   :no-members:

.. raw:: html

   <span id="you2026co3o4"></span>

.. autoclass:: You2026Co3O4
   :no-members:

.. raw:: html

   <span id="you2026aulowdose"></span>

.. autoclass:: You2026AuLowDose
   :no-members:

.. raw:: html

   <span id="you2026gd2o3"></span>

.. autoclass:: You2026Gd2O3
   :no-members:

```

## Metadata

```{eval-rst}
.. currentmodule:: scatterem.data.acquisition

.. autosummary::
   :nosignatures:

   AcquisitionMetadata

.. raw:: html

   <span id="acquisitionmetadata"></span>

.. autoclass:: AcquisitionMetadata
   :no-members:

```

## Aberration coefficients and scan metadata

```{eval-rst}
.. currentmodule:: scatterem.data

.. autosummary::
   :nosignatures:

   Aberrations
   SMeta

.. raw:: html

   <span id="aberrations"></span>

.. autoclass:: Aberrations
   :no-members:

.. raw:: html

   <span id="smeta"></span>

.. autoclass:: SMeta
   :no-members:

```

## Aberrations and the probe

```{eval-rst}
.. currentmodule:: scatterem.physics.optics

.. autosummary::
   :nosignatures:

   LENS_LAYOUT
   LENS_TERMS
   AMPLITUDE_LAYOUT
   pack_lens
   unpack_lens
   lens_wavefront
   lens_wavefront_slope
   lens_to_amplitude
   lens_from_amplitude
   RIM_WIDTH_PX
   smooth_disc
   smooth_annulus
   illumination_disc

.. raw:: html

   <span id="lens_layout"></span>

.. autodata:: LENS_LAYOUT

.. raw:: html

   <span id="lens_terms"></span>

.. autodata:: LENS_TERMS

.. raw:: html

   <span id="amplitude_layout"></span>

.. autodata:: AMPLITUDE_LAYOUT

.. raw:: html

   <span id="pack_lens"></span>

.. autofunction:: pack_lens

.. raw:: html

   <span id="unpack_lens"></span>

.. autofunction:: unpack_lens

.. raw:: html

   <span id="lens_wavefront"></span>

.. autofunction:: lens_wavefront

.. raw:: html

   <span id="lens_wavefront_slope"></span>

.. autofunction:: lens_wavefront_slope

.. raw:: html

   <span id="lens_to_amplitude"></span>

.. autofunction:: lens_to_amplitude

.. raw:: html

   <span id="lens_from_amplitude"></span>

.. autofunction:: lens_from_amplitude

.. raw:: html

   <span id="rim_width_px"></span>

.. autodata:: RIM_WIDTH_PX

.. raw:: html

   <span id="smooth_disc"></span>

.. autofunction:: smooth_disc

.. raw:: html

   <span id="smooth_annulus"></span>

.. autofunction:: smooth_annulus

.. raw:: html

   <span id="illumination_disc"></span>

.. autofunction:: illumination_disc

```

## Calibration helpers

```{eval-rst}
.. currentmodule:: scatterem.data.pupil_gauge

.. autosummary::
   :nosignatures:

   measure_pupil
   PupilEstimate
   ESTIMATORS

.. raw:: html

   <span id="measure_pupil"></span>

.. autofunction:: measure_pupil

.. raw:: html

   <span id="pupilestimate"></span>

.. autoclass:: PupilEstimate
   :no-members:

.. raw:: html

   <span id="estimators"></span>

.. autodata:: ESTIMATORS

```

## Physics

```{eval-rst}
.. currentmodule:: scatterem.physics.constants

.. autosummary::
   :nosignatures:

   debroglie_at
   gamma_at
   moving_mass_at
   phase_per_potential_at
   bend_per_tesla_at
   EXACT_PLANCK
   EXACT_E_CHARGE
   EXACT_LIGHT_SPEED
   EXACT_AVOGADRO
   EXACT_BOLTZMANN
   CODATA18_ELECTRON_MASS
   CODATA18_DALTON
   CODATA18_FINE_STRUCTURE
   CODATA18_VACUUM_MU
   CODATA18_ELECTRON_RADIUS
   DERIVED_PLANCK_BAR
   DERIVED_ELECTRON_REST_EV
   DERIVED_AB_COUPLING

.. raw:: html

   <span id="debroglie_at"></span>

.. autofunction:: debroglie_at

.. raw:: html

   <span id="gamma_at"></span>

.. autofunction:: gamma_at

.. raw:: html

   <span id="moving_mass_at"></span>

.. autofunction:: moving_mass_at

.. raw:: html

   <span id="phase_per_potential_at"></span>

.. autofunction:: phase_per_potential_at

.. raw:: html

   <span id="bend_per_tesla_at"></span>

.. autofunction:: bend_per_tesla_at

.. raw:: html

   <span id="exact_planck"></span>

.. autodata:: EXACT_PLANCK

.. raw:: html

   <span id="exact_e_charge"></span>

.. autodata:: EXACT_E_CHARGE

.. raw:: html

   <span id="exact_light_speed"></span>

.. autodata:: EXACT_LIGHT_SPEED

.. raw:: html

   <span id="exact_avogadro"></span>

.. autodata:: EXACT_AVOGADRO

.. raw:: html

   <span id="exact_boltzmann"></span>

.. autodata:: EXACT_BOLTZMANN

.. raw:: html

   <span id="codata18_electron_mass"></span>

.. autodata:: CODATA18_ELECTRON_MASS

.. raw:: html

   <span id="codata18_dalton"></span>

.. autodata:: CODATA18_DALTON

.. raw:: html

   <span id="codata18_fine_structure"></span>

.. autodata:: CODATA18_FINE_STRUCTURE

.. raw:: html

   <span id="codata18_vacuum_mu"></span>

.. autodata:: CODATA18_VACUUM_MU

.. raw:: html

   <span id="codata18_electron_radius"></span>

.. autodata:: CODATA18_ELECTRON_RADIUS

.. raw:: html

   <span id="derived_planck_bar"></span>

.. autodata:: DERIVED_PLANCK_BAR

.. raw:: html

   <span id="derived_electron_rest_ev"></span>

.. autodata:: DERIVED_ELECTRON_REST_EV

.. raw:: html

   <span id="derived_ab_coupling"></span>

.. autodata:: DERIVED_AB_COUPLING

```

## Structures

```{eval-rst}
.. currentmodule:: scatterem.physics.atom_set

.. autosummary::
   :nosignatures:

   AtomSet
   read_atom_set
   has_partial_occupancy
   DEFAULT_TILT_SINE
   FULL_OCCUPANCY_TOLERANCE
   MAX_SUPERCELL_FACTOR

.. raw:: html

   <span id="atomset"></span>
   <span id="atomset-with_fractional"></span>
   <span id="atomset-with_rotation"></span>
   <span id="atomset-replicated"></span>

.. autoclass:: AtomSet
   :members: with_fractional, with_rotation, replicated

.. raw:: html

   <span id="read_atom_set"></span>

.. autofunction:: read_atom_set

.. raw:: html

   <span id="has_partial_occupancy"></span>

.. autofunction:: has_partial_occupancy

.. raw:: html

   <span id="default_tilt_sine"></span>

.. autodata:: DEFAULT_TILT_SINE

.. raw:: html

   <span id="full_occupancy_tolerance"></span>

.. autodata:: FULL_OCCUPANCY_TOLERANCE

.. raw:: html

   <span id="max_supercell_factor"></span>

.. autodata:: MAX_SUPERCELL_FACTOR

```

## Slicing along the beam

```{eval-rst}
.. currentmodule:: scatterem.physics.beam_partition

.. autosummary::
   :nosignatures:

   BeamPartition
   species_order
   edge_snap_margin
   EDGE_SNAP_ULPS

.. raw:: html

   <span id="beampartition"></span>
   <span id="beampartition-uniform"></span>
   <span id="beampartition-from_thicknesses"></span>
   <span id="beampartition-edge_values"></span>
   <span id="beampartition-thicknesses"></span>
   <span id="beampartition-subrange"></span>
   <span id="beampartition-bin_index"></span>
   <span id="beampartition-bin_index_clamped"></span>

.. autoclass:: BeamPartition
   :members: uniform, from_thicknesses, edge_values, thicknesses, subrange, bin_index, bin_index_clamped

.. raw:: html

   <span id="species_order"></span>

.. autofunction:: species_order

.. raw:: html

   <span id="edge_snap_margin"></span>

.. autofunction:: edge_snap_margin

.. raw:: html

   <span id="edge_snap_ulps"></span>

.. autodata:: EDGE_SNAP_ULPS

```

## Projected potentials

```{eval-rst}
.. currentmodule:: scatterem.physics.potential_stack

.. autosummary::
   :nosignatures:

   potential_stack
   check_stack_request
   StackRequest
   resolve_stack_device

.. raw:: html

   <span id="potential_stack"></span>

.. autofunction:: potential_stack

.. raw:: html

   <span id="check_stack_request"></span>

.. autofunction:: check_stack_request

.. raw:: html

   <span id="stackrequest"></span>

.. autoclass:: StackRequest
   :no-members:

.. raw:: html

   <span id="resolve_stack_device"></span>

.. autofunction:: resolve_stack_device

```

## Per-row replacements

```{eval-rst}
.. currentmodule:: scatterem.physics.row_replacements

.. autosummary::
   :nosignatures:

   RowReplacements

.. raw:: html

   <span id="rowreplacements"></span>

.. autoclass:: RowReplacements
   :no-members:

```

## Thermal displacements

```{eval-rst}
.. currentmodule:: scatterem.physics.thermal_jitter

.. autosummary::
   :nosignatures:

   ThermalJitter
   jitter_offsets
   colocated_rows
   COLOCATION_TOLERANCE

.. raw:: html

   <span id="thermaljitter"></span>

.. autoclass:: ThermalJitter
   :no-members:

.. raw:: html

   <span id="jitter_offsets"></span>

.. autofunction:: jitter_offsets

.. raw:: html

   <span id="colocated_rows"></span>

.. autofunction:: colocated_rows

.. raw:: html

   <span id="colocation_tolerance"></span>

.. autodata:: COLOCATION_TOLERANCE

```

## Depth shares

```{eval-rst}
.. currentmodule:: scatterem.physics.axial_shares

.. autosummary::
   :nosignatures:

   axial_shares
   AxialShares
   BEAM_SPREADS
   GAUSS_IMAGE_REACH

.. raw:: html

   <span id="axial_shares"></span>

.. autofunction:: axial_shares

.. raw:: html

   <span id="axialshares"></span>

.. autoclass:: AxialShares
   :no-members:

.. raw:: html

   <span id="beam_spreads"></span>

.. autodata:: BEAM_SPREADS

.. raw:: html

   <span id="gauss_image_reach"></span>

.. autodata:: GAUSS_IMAGE_REACH

```

## Potential rolloff

```{eval-rst}
.. currentmodule:: scatterem.physics.potential_rolloff

.. autosummary::
   :nosignatures:

   rolloff_mask
   check_rolloff
   DEFAULT_ROLLOFF

.. raw:: html

   <span id="rolloff_mask"></span>

.. autofunction:: rolloff_mask

.. raw:: html

   <span id="check_rolloff"></span>

.. autofunction:: check_rolloff

.. raw:: html

   <span id="default_rolloff"></span>

.. autodata:: DEFAULT_ROLLOFF

```

## Spectrum reuse

```{eval-rst}
.. currentmodule:: scatterem.physics.spectrum_sweep

.. autosummary::
   :nosignatures:

   spectrum_sweep
   SweepLedger

.. raw:: html

   <span id="spectrum_sweep"></span>

.. autofunction:: spectrum_sweep

.. raw:: html

   <span id="sweepledger"></span>

.. autoclass:: SweepLedger
   :no-members:

```

## Potential routes

```{eval-rst}
.. currentmodule:: scatterem.physics.route_settings

.. autosummary::
   :nosignatures:

   SpatialRouteSettings
   choose_route
   route_rolloff
   check_route
   check_cutoff
   ROUTE_NAMES
   DEFAULT_PROJECTED_CUTOFF

.. raw:: html

   <span id="spatialroutesettings"></span>

.. autoclass:: SpatialRouteSettings
   :no-members:

.. raw:: html

   <span id="choose_route"></span>

.. autofunction:: choose_route

.. raw:: html

   <span id="route_rolloff"></span>

.. autofunction:: route_rolloff

.. raw:: html

   <span id="check_route"></span>

.. autofunction:: check_route

.. raw:: html

   <span id="check_cutoff"></span>

.. autofunction:: check_cutoff

.. raw:: html

   <span id="route_names"></span>

.. autodata:: ROUTE_NAMES

.. raw:: html

   <span id="default_projected_cutoff"></span>

.. autodata:: DEFAULT_PROJECTED_CUTOFF

```

## Transmission functions

```{eval-rst}
.. currentmodule:: scatterem.physics.thin_slice

.. autosummary::
   :nosignatures:

   thin_slice_transmission
   phase_from_projection

.. raw:: html

   <span id="thin_slice_transmission"></span>

.. autofunction:: thin_slice_transmission

.. raw:: html

   <span id="phase_from_projection"></span>

.. autofunction:: phase_from_projection

```

## Scattering amplitudes

```{eval-rst}
.. currentmodule:: scatterem.physics.atom_amplitudes

.. autosummary::
   :nosignatures:

   born_amplitude
   born_amplitude_array
   born_amplitudes
   potential_spectra
   gamma_wavelength
   validated_atomic_number
   POTENTIAL_PER_AMPLITUDE

.. raw:: html

   <span id="born_amplitude"></span>

.. autofunction:: born_amplitude

.. raw:: html

   <span id="born_amplitude_array"></span>

.. autofunction:: born_amplitude_array

.. raw:: html

   <span id="born_amplitudes"></span>

.. autofunction:: born_amplitudes

.. raw:: html

   <span id="potential_spectra"></span>

.. autofunction:: potential_spectra

.. raw:: html

   <span id="gamma_wavelength"></span>

.. autofunction:: gamma_wavelength

.. raw:: html

   <span id="validated_atomic_number"></span>

.. autofunction:: validated_atomic_number

.. raw:: html

   <span id="potential_per_amplitude"></span>

.. autodata:: POTENTIAL_PER_AMPLITUDE

```

## Sampling grids and pass bands

```{eval-rst}
.. currentmodule:: scatterem.physics.periodic_sampling

.. autosummary::
   :nosignatures:

   PeriodicGrid
   dft_sample_frequencies
   CircularPassBand
   apply_pass_band
   ellipse_mask
   lowpass_ellipse
   MaskCacheStats
   mask_cache_stats
   clear_mask_cache

.. raw:: html

   <span id="periodicgrid"></span>
   <span id="periodicgrid-from_pixel_sizes"></span>

.. autoclass:: PeriodicGrid
   :members: from_pixel_sizes

.. raw:: html

   <span id="dft_sample_frequencies"></span>

.. autofunction:: dft_sample_frequencies

.. raw:: html

   <span id="circularpassband"></span>
   <span id="circularpassband-mask"></span>
   <span id="circularpassband-min_crop_shape"></span>

.. autoclass:: CircularPassBand
   :members: mask, min_crop_shape

.. raw:: html

   <span id="apply_pass_band"></span>

.. autofunction:: apply_pass_band

.. raw:: html

   <span id="ellipse_mask"></span>

.. autofunction:: ellipse_mask

.. raw:: html

   <span id="lowpass_ellipse"></span>

.. autofunction:: lowpass_ellipse

.. raw:: html

   <span id="maskcachestats"></span>

.. autoclass:: MaskCacheStats
   :no-members:

.. raw:: html

   <span id="mask_cache_stats"></span>

.. autofunction:: mask_cache_stats

.. raw:: html

   <span id="clear_mask_cache"></span>

.. autofunction:: clear_mask_cache

```

## STEM-EELS and PRISM driver

```{eval-rst}
.. currentmodule:: scatterem.simulation.eels

.. autosummary::
   :nosignatures:

   PrismEelsSimulator
   PrismResult

.. raw:: html

   <span id="prismeelssimulator"></span>
   <span id="prismeelssimulator-eels_map"></span>
   <span id="prismeelssimulator-qeels"></span>
   <span id="prismeelssimulator-eels_cube"></span>
   <span id="prismeelssimulator-elastic_cbed"></span>
   <span id="prismeelssimulator-probe_q"></span>
   <span id="prismeelssimulator-scan_pixels"></span>
   <span id="prismeelssimulator-transmissions"></span>
   <span id="prismeelssimulator-sites"></span>
   <span id="prismeelssimulator-transition_potentials"></span>

.. autoclass:: PrismEelsSimulator
   :members: eels_map, qeels, eels_cube, elastic_cbed, probe_q, scan_pixels, transmissions, sites, transition_potentials

.. raw:: html

   <span id="prismresult"></span>

.. autoclass:: PrismResult
   :no-members:

```

## Transition potentials

```{eval-rst}
.. currentmodule:: scatterem.simulation.eels

.. autosummary::
   :nosignatures:

   subshell_transitions
   build_transition_potentials
   Transition
   TransitionPotentials
   AtomicRadialWavefunction
   bound_wavefunction
   continuum_wavefunction
   gpaw_available
   cache_dir
   HydrogenicFallbackWarning

.. raw:: html

   <span id="subshell_transitions"></span>

.. autofunction:: subshell_transitions

.. raw:: html

   <span id="build_transition_potentials"></span>

.. autofunction:: build_transition_potentials

.. raw:: html

   <span id="transition"></span>

.. autoclass:: Transition
   :no-members:

.. raw:: html

   <span id="transitionpotentials"></span>

.. autoclass:: TransitionPotentials
   :no-members:

.. raw:: html

   <span id="atomicradialwavefunction"></span>

.. autoclass:: AtomicRadialWavefunction
   :no-members:

.. raw:: html

   <span id="bound_wavefunction"></span>

.. autofunction:: bound_wavefunction

.. raw:: html

   <span id="continuum_wavefunction"></span>

.. autofunction:: continuum_wavefunction

.. raw:: html

   <span id="gpaw_available"></span>

.. autofunction:: gpaw_available

.. raw:: html

   <span id="cache_dir"></span>

.. autofunction:: cache_dir

.. raw:: html

   <span id="hydrogenicfallbackwarning"></span>

.. autoclass:: HydrogenicFallbackWarning
   :no-members:

```

## EELS algorithms

```{eval-rst}
.. currentmodule:: scatterem.simulation.eels

.. autosummary::
   :nosignatures:

   multislice_transition_potential
   prism_transition_potential
   prism_transition_potential_hybrid
   prism_eels_image
   ScatteringMatrix
   PartitionedScatteringMatrix
   DetectorExitSMatrix

.. raw:: html

   <span id="multislice_transition_potential"></span>

.. autofunction:: multislice_transition_potential

.. raw:: html

   <span id="prism_transition_potential"></span>

.. autofunction:: prism_transition_potential

.. raw:: html

   <span id="prism_transition_potential_hybrid"></span>

.. autofunction:: prism_transition_potential_hybrid

.. raw:: html

   <span id="prism_eels_image"></span>

.. autofunction:: prism_eels_image

.. raw:: html

   <span id="scatteringmatrix"></span>

.. autoclass:: ScatteringMatrix
   :no-members:

.. raw:: html

   <span id="partitionedscatteringmatrix"></span>

.. autoclass:: PartitionedScatteringMatrix
   :no-members:

.. raw:: html

   <span id="detectorexitsmatrix"></span>

.. autoclass:: DetectorExitSMatrix
   :no-members:

```

## Elastic PRISM

```{eval-rst}
.. currentmodule:: scatterem.nn.scan_exit_wave

.. autosummary::
   :nosignatures:

   ScanExitWaveOperator
   PrismScanOp
   MultisliceScanOp
   build_prism_smeta
   build_prism_smeta_for_probe

.. raw:: html

   <span id="scanexitwaveoperator"></span>

.. autoclass:: ScanExitWaveOperator
   :no-members:

.. raw:: html

   <span id="prismscanop"></span>

.. autoclass:: PrismScanOp
   :no-members:

.. raw:: html

   <span id="multislicescanop"></span>

.. autoclass:: MultisliceScanOp
   :no-members:

.. raw:: html

   <span id="build_prism_smeta"></span>

.. autofunction:: build_prism_smeta

.. raw:: html

   <span id="build_prism_smeta_for_probe"></span>

.. autofunction:: build_prism_smeta_for_probe

```

## Propagation

```{eval-rst}
.. currentmodule:: scatterem.nn.modules

.. autosummary::
   :nosignatures:

   Propagator
   SubpixShift

.. raw:: html

   <span id="propagator"></span>

.. autoclass:: Propagator
   :no-members:

.. raw:: html

   <span id="subpixshift"></span>

.. autoclass:: SubpixShift
   :no-members:

```

## Slice transmission in ptychography

```{eval-rst}
.. currentmodule:: scatterem.nn.ptychography

.. autosummary::
   :nosignatures:

   multislice_transmit_slice

.. raw:: html

   <span id="multislice_transmit_slice"></span>

.. autofunction:: multislice_transmit_slice

```

## Beamlet sampling

```{eval-rst}
.. currentmodule:: scatterem.utils.stem

.. autosummary::
   :nosignatures:

   beamlet_samples
   natural_neighbor_weights
   fftshift_checkerboard

.. raw:: html

   <span id="beamlet_samples"></span>

.. autofunction:: beamlet_samples

.. raw:: html

   <span id="natural_neighbor_weights"></span>

.. autofunction:: natural_neighbor_weights

.. raw:: html

   <span id="fftshift_checkerboard"></span>

.. autofunction:: fftshift_checkerboard

```

## Free-space propagation and probe shifts

```{eval-rst}
.. currentmodule:: scatterem.physics.propagation

.. autosummary::
   :nosignatures:

   fourier_shift_stack
   propagate
   propagator_kernel
   propagator_phase
   angular_spectrum_kernel
   transfer_phase
   tilt_phase

.. raw:: html

   <span id="fourier_shift_stack"></span>

.. autofunction:: fourier_shift_stack

.. raw:: html

   <span id="propagate"></span>

.. autofunction:: propagate

.. raw:: html

   <span id="propagator_kernel"></span>

.. autofunction:: propagator_kernel

.. raw:: html

   <span id="propagator_phase"></span>

.. autofunction:: propagator_phase

.. raw:: html

   <span id="angular_spectrum_kernel"></span>

.. autofunction:: angular_spectrum_kernel

.. raw:: html

   <span id="transfer_phase"></span>

.. autofunction:: transfer_phase

.. raw:: html

   <span id="tilt_phase"></span>

.. autofunction:: tilt_phase

```

## Grids

```{eval-rst}
.. currentmodule:: scatterem.utils.spectral_mesh

.. autosummary::
   :nosignatures:

   dual_mesh
   shell_means
   ShellMeans

.. raw:: html

   <span id="dual_mesh"></span>

.. autofunction:: dual_mesh

.. raw:: html

   <span id="shell_means"></span>

.. autofunction:: shell_means

.. raw:: html

   <span id="shellmeans"></span>

.. autoclass:: ShellMeans
   :no-members:

```

## Visualisation

```{eval-rst}
.. currentmodule:: scatterem.vis.visualization

.. autosummary::
   :nosignatures:

   show_2d
   show_2d_array

.. raw:: html

   <span id="show_2d"></span>

.. autofunction:: show_2d

.. raw:: html

   <span id="show_2d_array"></span>

.. autofunction:: show_2d_array

```

## EELS radial states

```{eval-rst}
.. currentmodule:: scatterem.simulation.eels.physics.radial

.. autosummary::
   :nosignatures:

   resolve_wavefunctions
   hydrogenic_bound_wavefunction
   free_continuum_wavefunction

.. raw:: html

   <span id="resolve_wavefunctions"></span>

.. autofunction:: resolve_wavefunctions

.. raw:: html

   <span id="hydrogenic_bound_wavefunction"></span>

.. autofunction:: hydrogenic_bound_wavefunction

.. raw:: html

   <span id="free_continuum_wavefunction"></span>

.. autofunction:: free_continuum_wavefunction

```

## Crystal phases

```{eval-rst}
.. currentmodule:: scatterem.crystal.phase

.. autosummary::
   :nosignatures:

   Phase

.. raw:: html

   <span id="phase"></span>

.. autoclass:: Phase
   :no-members:

```

## Elements

```{eval-rst}
.. currentmodule:: scatterem.crystal.elements

.. autosummary::
   :nosignatures:

   atomic_number
   atomic_weight
   symbol

.. raw:: html

   <span id="atomic_number"></span>

.. autofunction:: atomic_number

.. raw:: html

   <span id="atomic_weight"></span>

.. autofunction:: atomic_weight

.. raw:: html

   <span id="symbol"></span>

.. autofunction:: symbol

```

## Fourier helpers

```{eval-rst}
.. currentmodule:: scatterem.physics.fourier

.. autosummary::
   :nosignatures:

   phase_ramp
   fourier_shift
   fourier_rescale
   dft_center
   fftshift_last2
   fftshift_rfft
   ifftshift_rfft
   rfft_shape

.. raw:: html

   <span id="phase_ramp"></span>

.. autofunction:: phase_ramp

.. raw:: html

   <span id="fourier_shift"></span>

.. autofunction:: fourier_shift

.. raw:: html

   <span id="fourier_rescale"></span>

.. autofunction:: fourier_rescale

.. raw:: html

   <span id="dft_center"></span>

.. autofunction:: dft_center

.. raw:: html

   <span id="fftshift_last2"></span>

.. autofunction:: fftshift_last2

.. raw:: html

   <span id="fftshift_rfft"></span>

.. autofunction:: fftshift_rfft

.. raw:: html

   <span id="ifftshift_rfft"></span>

.. autofunction:: ifftshift_rfft

.. raw:: html

   <span id="rfft_shape"></span>

.. autofunction:: rfft_shape

```

## Axis-angle rotations

```{eval-rst}
.. currentmodule:: scatterem.rotation.axis_angle

.. autosummary::
   :nosignatures:

   to_matrix

.. raw:: html

   <span id="to_matrix"></span>

.. autofunction:: to_matrix

```

## Quaternions

```{eval-rst}
.. currentmodule:: scatterem.rotation.quaternion

.. autosummary::
   :nosignatures:

   from_axis_angle
   from_matrix
   from_rotation_vector
   multiply
   to_matrix

.. raw:: html

   <span id="from_axis_angle"></span>

.. autofunction:: from_axis_angle

.. raw:: html

   <span id="from_matrix"></span>

.. autofunction:: from_matrix

.. raw:: html

   <span id="from_rotation_vector"></span>

.. autofunction:: from_rotation_vector

.. raw:: html

   <span id="multiply"></span>

.. autofunction:: multiply

.. raw:: html

   <span id="scatterem-rotation-quaternion-to_matrix"></span>

.. autofunction:: to_matrix

```

## Display and animation

```{eval-rst}
.. currentmodule:: scatterem.vis

.. autosummary::
   :nosignatures:

   show
   show_animated
   save_animated

.. raw:: html

   <span id="show"></span>

.. autofunction:: show

.. raw:: html

   <span id="show_animated"></span>

.. autofunction:: show_animated

.. raw:: html

   <span id="save_animated"></span>

.. autofunction:: save_animated

```

## Colour maps and normalisation

```{eval-rst}
.. currentmodule:: scatterem.vis

.. autosummary::
   :nosignatures:

   choose_colormap
   colormap_for_role
   register_colormaps
   ColourChoice
   DataTraits
   NormalizationConfig
   CustomNormalization

.. raw:: html

   <span id="choose_colormap"></span>

.. autofunction:: choose_colormap

.. raw:: html

   <span id="colormap_for_role"></span>

.. autofunction:: colormap_for_role

.. raw:: html

   <span id="register_colormaps"></span>

.. autofunction:: register_colormaps

.. raw:: html

   <span id="colourchoice"></span>

.. autoclass:: ColourChoice
   :no-members:

.. raw:: html

   <span id="datatraits"></span>

.. autoclass:: DataTraits
   :no-members:

.. raw:: html

   <span id="normalizationconfig"></span>

.. autoclass:: NormalizationConfig
   :no-members:

.. raw:: html

   <span id="customnormalization"></span>

.. autoclass:: CustomNormalization
   :no-members:

```

## Figure style and scale bars

```{eval-rst}
.. currentmodule:: scatterem.vis

.. autosummary::
   :nosignatures:

   use_style
   figure_params
   draw_scale_bar
   ScalebarConfig
   UncalibratedDataWarning

.. raw:: html

   <span id="use_style"></span>

.. autofunction:: use_style

.. raw:: html

   <span id="figure_params"></span>

.. autofunction:: figure_params

.. raw:: html

   <span id="draw_scale_bar"></span>

.. autofunction:: draw_scale_bar

.. raw:: html

   <span id="scalebarconfig"></span>

.. autoclass:: ScalebarConfig
   :no-members:

.. raw:: html

   <span id="uncalibrateddatawarning"></span>

.. autoclass:: UncalibratedDataWarning
   :no-members:

```

## Colour

```{eval-rst}
.. currentmodule:: scatterem.vis.complex_color

.. autosummary::
   :nosignatures:

   complex_to_rgba
   phase_wheel
   tile_to_rgba

.. raw:: html

   <span id="complex_to_rgba"></span>

.. autofunction:: complex_to_rgba

.. raw:: html

   <span id="phase_wheel"></span>

.. autofunction:: phase_wheel

.. raw:: html

   <span id="tile_to_rgba"></span>

.. autofunction:: tile_to_rgba

```

## Scale bars

```{eval-rst}
.. currentmodule:: scatterem.data.sampling

.. autosummary::
   :nosignatures:

   Sampling
   reconstruction_sampling

.. raw:: html

   <span id="sampling"></span>

.. autoclass:: Sampling
   :no-members:

.. raw:: html

   <span id="reconstruction_sampling"></span>

.. autofunction:: reconstruction_sampling

```

## Saving and loading

```{eval-rst}
.. currentmodule:: scatterem.utils.store

.. autosummary::
   :nosignatures:

   Serializable
   load_serializable
   read_schema
   SerializationError
   SCHEMA_VERSION

.. raw:: html

   <span id="serializable"></span>

.. autoclass:: Serializable
   :no-members:

.. raw:: html

   <span id="load_serializable"></span>

.. autofunction:: load_serializable

.. raw:: html

   <span id="read_schema"></span>

.. autofunction:: read_schema

.. raw:: html

   <span id="serializationerror"></span>

.. autoclass:: SerializationError
   :no-members:

.. raw:: html

   <span id="schema_version"></span>

.. autodata:: SCHEMA_VERSION

```

## Supporting modules

<span id="scatterem.data.detector_warp"></span>

### `scatterem.data.detector_warp`

```{eval-rst}
.. currentmodule:: scatterem.data.detector_warp

.. autosummary::
   :nosignatures:

   as_detector_warp
   bright_field_k
   detector_warp_matrix
   polynomial_warp
   warp_table

.. raw:: html

   <span id="as_detector_warp"></span>

.. autofunction:: as_detector_warp

.. raw:: html

   <span id="bright_field_k"></span>

.. autofunction:: bright_field_k

.. raw:: html

   <span id="detector_warp_matrix"></span>

.. autofunction:: detector_warp_matrix

.. raw:: html

   <span id="polynomial_warp"></span>

.. autofunction:: polynomial_warp

.. raw:: html

   <span id="warp_table"></span>

.. autofunction:: warp_table

```

<span id="scatterem.data.geometry"></span>

### `scatterem.data.geometry`

```{eval-rst}
.. currentmodule:: scatterem.data.geometry

.. autosummary::
   :nosignatures:

   Geometry

.. raw:: html

   <span id="geometry"></span>

.. autoclass:: Geometry
   :no-members:

```

<span id="scatterem.nn.regularizers.tv"></span>

### `scatterem.nn.regularizers.tv`

```{eval-rst}
.. currentmodule:: scatterem.nn.regularizers.tv

.. autosummary::
   :nosignatures:

   anisotropic_tv_subgradient
   isotropic_tv_subgradient
   mean_abs_forward_diff
   total_variation_2d
   total_variation_3d

.. raw:: html

   <span id="anisotropic_tv_subgradient"></span>

.. autofunction:: anisotropic_tv_subgradient

.. raw:: html

   <span id="isotropic_tv_subgradient"></span>

.. autofunction:: isotropic_tv_subgradient

.. raw:: html

   <span id="mean_abs_forward_diff"></span>

.. autofunction:: mean_abs_forward_diff

.. raw:: html

   <span id="total_variation_2d"></span>

.. autofunction:: total_variation_2d

.. raw:: html

   <span id="total_variation_3d"></span>

.. autofunction:: total_variation_3d

```

<span id="scatterem.physics.kernels.lens_wavefront_wp"></span>

### `scatterem.physics.kernels.lens_wavefront_wp`

```{eval-rst}
.. currentmodule:: scatterem.physics.kernels.lens_wavefront_wp

.. autosummary::
   :nosignatures:

   lens_to_warp
   lens_wavefront_f32
   lens_wavefront_focus_f32

.. raw:: html

   <span id="lens_to_warp"></span>

.. autofunction:: lens_to_warp

.. raw:: html

   <span id="lens_wavefront_f32"></span>

.. autofunction:: lens_wavefront_f32

.. raw:: html

   <span id="lens_wavefront_focus_f32"></span>

.. autofunction:: lens_wavefront_focus_f32

```

<span id="scatterem.reconstruction.darkfield.core"></span>

### `scatterem.reconstruction.darkfield.core`

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.darkfield.core

.. autosummary::
   :nosignatures:

   compute_ssnr_from_halfset_images
   gaussian_blur1d

.. raw:: html

   <span id="compute_ssnr_from_halfset_images"></span>

.. autofunction:: compute_ssnr_from_halfset_images

.. raw:: html

   <span id="gaussian_blur1d"></span>

.. autofunction:: gaussian_blur1d

```

<span id="scatterem.reconstruction.darkfield.drizzle"></span>

### `scatterem.reconstruction.darkfield.drizzle`

```{eval-rst}
.. currentmodule:: scatterem.reconstruction.darkfield.drizzle

.. autosummary::
   :nosignatures:

   drizzle_resample

.. raw:: html

   <span id="drizzle_resample"></span>

.. autofunction:: drizzle_resample

```

<span id="scatterem.vis.colors"></span>

### `scatterem.vis.colors`

```{eval-rst}
.. currentmodule:: scatterem.vis.colors

.. autosummary::
   :nosignatures:

   UnscientificColormapWarning
   resolve_display
   simulate_cvd
   srgb_to_lab
   warn_if_unscientific

.. raw:: html

   <span id="unscientificcolormapwarning"></span>

.. autoclass:: UnscientificColormapWarning
   :no-members:

.. raw:: html

   <span id="resolve_display"></span>

.. autofunction:: resolve_display

.. raw:: html

   <span id="simulate_cvd"></span>

.. autofunction:: simulate_cvd

.. raw:: html

   <span id="srgb_to_lab"></span>

.. autofunction:: srgb_to_lab

.. raw:: html

   <span id="warn_if_unscientific"></span>

.. autofunction:: warn_if_unscientific

```

<span id="scatterem.vis.normalization"></span>

### `scatterem.vis.normalization`

```{eval-rst}
.. currentmodule:: scatterem.vis.normalization

.. autosummary::
   :nosignatures:

   NORMALIZATION_PRESETS
   INTERVAL_TYPES
   STRETCH_TYPES

.. raw:: html

   <span id="normalization_presets"></span>

.. autodata:: NORMALIZATION_PRESETS
   :no-value:

.. raw:: html

   <span id="interval_types"></span>

.. autodata:: INTERVAL_TYPES

.. raw:: html

   <span id="stretch_types"></span>

.. autodata:: STRETCH_TYPES

```

<span id="scatterem.vis.scale_bar"></span>

### `scatterem.vis.scale_bar`

```{eval-rst}
.. currentmodule:: scatterem.vis.scale_bar

.. autosummary::
   :nosignatures:

   nice_bar_length

.. raw:: html

   <span id="nice_bar_length"></span>

.. autofunction:: nice_bar_length

```

<span id="scatterem.vis.show"></span>

### `scatterem.vis.show`

```{eval-rst}
.. currentmodule:: scatterem.vis.show

.. autosummary::
   :nosignatures:

   Animated
   FigureContext
   FrameSource
   Panel
   ShownFigure
   register

.. raw:: html

   <span id="animated"></span>

.. autoclass:: Animated
   :no-members:

.. raw:: html

   <span id="figurecontext"></span>

.. autoclass:: FigureContext
   :no-members:

.. raw:: html

   <span id="framesource"></span>

.. autoclass:: FrameSource
   :no-members:

.. raw:: html

   <span id="panel"></span>

.. autoclass:: Panel
   :no-members:

.. raw:: html

   <span id="shownfigure"></span>

.. autoclass:: ShownFigure
   :no-members:

.. raw:: html

   <span id="register"></span>

.. autofunction:: register

```

<span id="scatterem.vis.style"></span>

### `scatterem.vis.style`

```{eval-rst}
.. currentmodule:: scatterem.vis.style

.. autosummary::
   :nosignatures:

   line_colours
   style_params

.. raw:: html

   <span id="line_colours"></span>

.. autofunction:: line_colours

.. raw:: html

   <span id="style_params"></span>

.. autofunction:: style_params

```

<span id="scatterem.vis.visualization_utils"></span>

### `scatterem.vis.visualization_utils`

```{eval-rst}
.. currentmodule:: scatterem.vis.visualization_utils

.. autosummary::
   :nosignatures:

   add_cbar_to_ax
   add_colorbars
   special_ticks
   add_scalebar_to_ax
   estimate_scalebar_length

.. raw:: html

   <span id="add_cbar_to_ax"></span>

.. autofunction:: add_cbar_to_ax

.. raw:: html

   <span id="add_colorbars"></span>

.. autofunction:: add_colorbars

.. raw:: html

   <span id="special_ticks"></span>

.. autofunction:: special_ticks

.. raw:: html

   <span id="add_scalebar_to_ax"></span>

.. autofunction:: add_scalebar_to_ax

.. raw:: html

   <span id="estimate_scalebar_length"></span>

.. autofunction:: estimate_scalebar_length

```

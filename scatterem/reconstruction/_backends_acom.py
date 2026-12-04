"""The ``scatterem.reconstruction`` backend rows of ACOM orientation refinement.

Split from :mod:`scatterem.reconstruction._backends` (module size).  Same
contract: one :class:`~scatterem.utils.env.Backend` per kernel that
:func:`~scatterem.reconstruction.crystallography.acom.refine.refine_orientations`
can run more than one way, predicates named as ``"module:function"`` strings,
so importing this module imports no kernel module.  The routes have no
kill switch; the tests force the reference route by monkeypatching
:func:`~scatterem.utils.env.resolve_backend`.
"""

from __future__ import annotations

from scatterem.utils.env import Backend, register_backend

__all__ = [
    "ACOM_REFINE_CHAIN",
    "ACOM_REFINE_COMPOSE",
    "ACOM_REFINE_GRAPH",
    "ACOM_REFINE_PEAK_SUM",
]

_A = "scatterem.reconstruction.crystallography.acom"
_WARP_CUDA = ("scatterem.physics._warp_interop:warp_sees_cuda",)

#: The peak-template sum of ``refine._kernel_correlation``: one Warp thread per
#: ``(pattern, reflection)`` with a hand-written backward
#: (``acom._kernel_corr_warp``), or the dense ``(B, P, M)``
#: torch stage.  Not bit-equal: the kernel sums the peaks in another order
#: (float32 rounding).  No atomics.  The predicate takes ``(qt, w_g, qdet,
#: w_m)``: CUDA float32 with constant peaks and peak weights.
ACOM_REFINE_PEAK_SUM = register_backend(
    Backend(
        name="acom_refine_peak_sum",
        impls=("warp", "torch"),
        available={"warp": _WARP_CUDA},
        accepts={"warp": (f"{_A}._kernel_corr_warp:peak_sum_supported",)},
    )
)

#: The template chain of ``refine._kernel_correlation`` (beam frame, weights,
#: excitation gate, detector positions): one Warp kernel each way, the
#: backward one tiled block of lanes per pattern
#: (``acom._template_chain_warp``), or about 50 elementwise torch kernels.  Not
#: bit-equal (float32 rounding).  No atomics.  The predicate takes ``(r,
#: model)``: CUDA float32 rotations under an axial (non-precession) plan.
ACOM_REFINE_CHAIN = register_backend(
    Backend(
        name="acom_refine_chain",
        impls=("warp", "torch"),
        available={"warp": _WARP_CUDA},
        accepts={"warp": (f"{_A}._template_chain_warp:chain_supported",)},
    )
)

#: The composed rotation of ``refine._compose`` (rotation vector, Hamilton
#: product with the seed, normalised matrix): one Warp thread per pattern each
#: way with a hand-written adjoint (``acom._compose_warp``), or
#: about 25 small torch kernels each way.  Not bit-equal (float32 rounding).
#: No atomics.  The predicate takes ``(w, q_seed)``: CUDA float32 ``(B, 3)`` and
#: ``(B, 4)`` operands, a seed without gradient.
ACOM_REFINE_COMPOSE = register_backend(
    Backend(
        name="acom_refine_compose",
        impls=("warp", "torch"),
        available={"warp": _WARP_CUDA},
        accepts={"warp": (f"{_A}._compose_warp:compose_supported",)},
    )
)

#: The Adam steps of one ``refine._refine_chunk`` block replayed from one
#: captured CUDA graph (``acom._refine_graph``), or the eager
#: loop.  Not bit-equal: the graph runs ``capturable=True`` Adam, whose bias
#: corrections are computed on the device (float32 rounding).  The capture
#: runs on one side stream per device of the data; a failed capture runs the
#: block eagerly and the row declines that device until
#: ``_refine_graph.clear_refine_graphs``.  The predicate takes ``(q_seed,
#: steps, every)``: the current CUDA device, enough steps for the warm-up, no
#: active-set rebuild (``every``), autograd on, not inside another capture.
ACOM_REFINE_GRAPH = register_backend(
    Backend(
        name="acom_refine_graph",
        impls=("graph", "eager"),
        accepts={"graph": (f"{_A}._refine_graph:refine_graph_supported",)},
    )
)

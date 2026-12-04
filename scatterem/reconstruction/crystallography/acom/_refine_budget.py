"""Working-set budget of :func:`.refine.refine_orientations` per pattern.

Split from :mod:`.refine` (module size). The chunk budget asks the same
``acom_refine_peak_sum`` row as :func:`.refine._kernel_correlation`, so the
estimate follows the route that runs.
"""

from __future__ import annotations

import torch
from torch import Tensor

from scatterem.reconstruction._backends_acom import ACOM_REFINE_PEAK_SUM
from scatterem.rotation import quaternion
from scatterem.utils.env import resolve_backend

from .template import TemplateModel


def _refine_bytes_per_pattern(
    qdet: Tensor, model: TemplateModel, *, gated: bool = True, fused: bool = False
) -> int:
    """Estimated forward + backward working bytes of one pattern's refinement.

    The ``(P, M)`` kernel stage holds the ``(P, M, 2)`` differences, the
    squared distance, the kernel and its weighted products, each saved for
    the backward and matched there by a gradient (about 12 values per
    peak-reflection pair); a precession quadrature of ``D`` directions adds
    ``(D, M)`` envelope terms (about 6 each), and the excitation gate
    evaluates the ``(D, M)`` excitation errors a second time (6 more).
    With ``fused`` (the Warp route of :func:`.refine._kernel_correlation`) there is
    no ``(P, M)`` stage: the kernel reads the peaks in place and writes ``S``
    and ``G``; with the template, its weights and their gradients that is
    about 16 values per reflection (Au, 42 peaks, 258 reflections, gated:
    measured 24.7 kB per pattern, estimated 28.9 kB; dense estimate 533 kB).
    """
    peaks, reflections = int(qdet.shape[1]), int(model.phase.g.shape[0])
    directions = 1 if model.beam_dirs is None else int(model.beam_dirs.shape[0])
    per_direction = 12 if gated else 6
    per_reflection = 16 if fused else 12 * peaks
    return (
        qdet.element_size()
        * reflections
        * (per_reflection + per_direction * directions)
    )


def _takes_fused_route(
    q_seed: Tensor, qdet: Tensor, w_m: Tensor, model: TemplateModel
) -> bool:
    """Whether :func:`.refine._kernel_correlation` takes the fused route for these inputs.

    Resolves the ``acom_refine_peak_sum`` row on the template of the first
    seed, so the chunk budget and the route cannot disagree.
    """
    if q_seed.shape[0] == 0:
        return False
    with torch.no_grad():
        gb = model.beam_frame(quaternion.to_matrix(q_seed[:1]))
        w_g = model.weights(gb)
    qt = torch.stack([gb[..., 1], gb[..., 0]], dim=-1)
    args = (qt, w_g, qdet[:1], w_m[:1])
    return resolve_backend(ACOM_REFINE_PEAK_SUM, None, *args) == "warp"

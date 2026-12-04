"""Shared kinematic Bragg-peak predictor (simulator, baseline and nn model)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from scatterem._full_precision import full_precision_einsum, full_precision_matmul
from scatterem.physics._forward_ad import carries_tangent
from scatterem.physics.bloch import excitation_errors
from scatterem.simulation._backends import MULTISCAN_KINEMATIC, is_warp

from ._excitation import _check_excitation, _relrod_gate, _sigma_intensity
from ._merge_scatter import merge_sums
from ._sigma_fused import sigma_peaks_fused
from .kinematic_fused import kinematic_fused_operands_ok, kinematic_fused_warp
from .phases import PhaseTable

__all__ = ["precession_beam_dirs", "kinematic_peaks", "merge_peaks"]


def precession_beam_dirs(
    precession_deg: float, n_azimuth: int = 12, *, dtype=torch.float32, device="cpu"
) -> Tensor:
    """(B, 3) unit incident-beam directions; B = 1 when precession_deg == 0."""
    if precession_deg == 0.0:
        return torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=device)
    phi = math.radians(precession_deg)
    om = torch.arange(n_azimuth, dtype=dtype, device=device) * (2 * math.pi / n_azimuth)
    return torch.stack(
        [
            math.sin(phi) * torch.cos(om),
            math.sin(phi) * torch.sin(om),
            torch.full_like(om, math.cos(phi)),
        ],
        dim=-1,
    )


def _differentiable(*operands: Tensor) -> bool:
    """Whether autograd records an operand, in reverse or in forward mode.

    The fast branches below write with ``out=`` and in place. Reverse mode
    cannot record that, and an ``out=`` op refuses a forward-mode dual
    operand, so either case takes the expression branch.
    """
    grad = torch.is_grad_enabled() and any(t.requires_grad for t in operands)
    return grad or carries_tangent(*operands)


def _excitation_errors_planes(base: Tensor, wavelength: float, z: Tensor) -> Tensor:
    """``excitation_errors`` for the single-beam case, off the einsum's OWN layout.

    ``torch.einsum("sij,mj->smi", R_lab, g)`` hands back a permuted VIEW whose
    storage order is (S, 3, M), so ``g_lab.reshape(-1, 3)`` cannot be a view: it
    materialises a transpose copy of the whole (S, M, 3) block -- 15.8 MiB on
    a large host benchmark -- purely so that ``excitation_errors`` can run a
    length-3 inner reduction and an (S*M, 3) @ (3, 1) GEMV on it.  On the host both
    of those run far off the memory roof (the reduction at 12x, the GEMV at 7x,
    measured against a 123 GiB/s ``copy_`` roof on the same (S, M) block), while the
    same two quantities taken off the three CONTIGUOUS (S, M) planes are ordinary
    elementwise work and the copy is not needed at all.

    ``base`` is that plane view, ``(S, 3, M)``; the return is ``(1, S, M)``, which is
    what ``excitation_errors(...).reshape(1, S, M)`` produces.  The arithmetic is
    written to reproduce that function statement for statement, in its order: the
    three-term sum keeps the ``(y*y + x*x) + z*z`` order a length-3 ``sum(dim=1)``
    performs, and ``matmul(z[0], base)`` contracts the same three products the GEMV
    does.  That it is BIT-EXACT is measured, not argued, which is why the caller guards on the layout and on
    ``B == 1`` and otherwise falls back to the shared function.

    The caller also guards on the HOST, and that guard is a MEASUREMENT: on CUDA the
    two spellings disagree by up to 7.4e-02 because ``scatterem/__init__.py`` sets
    ``float32_matmul_precision="medium"``, so an (S*M, 3) @ (3, 1) GEMV and a
    ``(3,) x (S, 3, M)`` contraction round their three products differently under
    TF32.  Nothing is lost by declining it there: the float32 / hard-gate / B == 1
    case CUDA actually runs takes the fused Warp kernel above, and the remaining
    fallbacks are not on any registered row.  Both GEMMs now run at "highest"
    whatever the process precision (:mod:`scatterem._full_precision`);
    whether the two spellings then agree on CUDA has not been
    re-measured, so the host guard stays.
    """
    # Written against THREE (S, M) buffers, not eleven.  The straight expression
    # form of the five statements below allocates a fresh full-size float32
    # temporary for every binary op -- ``gy*gy``, ``gx*gx``, their sum, ``gz*gz``,
    # its sum, ``2*g_dot_z``, ``wavelength*gsq``, their difference, ``2*wl*g_dot_z``,
    # ``den`` and the quotient -- eleven blocks of 5.0 MiB at S=7325, M=180 to hand
    # back one.  Nothing on the host coalesces them: this is the CPU branch, so
    # there is no launch latency to blame and no Warp fusion to reach for (a
    # ``wp.launch`` on a CPU device is a single-threaded scalar loop).  What it
    # costs is traffic and, because each block is far above glibc's mmap
    # threshold, freshly faulted pages: 6 calls per series, ~350 MiB/iter of
    # them, 12.1 % of a large host benchmark in self time alone.
    #
    # BIT-EXACT, and by construction rather than by luck -- every rewrite below is
    # an IEEE identity on the same operands in the same order:
    #   * ``a += b`` is the same rounding as ``a + b``, so the three-term sum keeps
    #     its ``(gy*gy + gx*gx) + gz*gz`` association;
    #   * ``x * c`` and ``c * x`` are identical for a python scalar c;
    #   * ``c - x == c + (-x)`` and ``(-c) * x == -(c * x)`` exactly, negation
    #     being exact -- which is what lets ``den`` be built in place;
    #   * ``2.0 * wavelength`` is the same float64 scalar either way.
    # Verified at the real operands too, not only argued.
    #
    # GATED ON AUTOGRAD, and that gate is not defensive -- it is required.  ``out=``
    # is not differentiable at all (``mul(): functions with out=... arguments don't
    # support automatic differentiation``) and the in-place writes would rewrite
    # buffers the graph still needs, so the expression form below is the ONLY body
    # the differentiable orientation-refinement path may take.  It is kept
    # statement for statement as it shipped rather than re-derived, so the two
    # branches are the same arithmetic and the fast one is the one that is
    # measured.
    gy, gx, gz = base[:, 0], base[:, 1], base[:, 2]
    if _differentiable(base, z):
        gsq = gy * gy + gx * gx + gz * gz  # (S, M)
        g_dot_z = full_precision_matmul(z[0], base)  # (S, M)
        n_dot_z = (z * z).sum(dim=1)  # (1,), n_hat is z_hat here
        num = 2.0 * g_dot_z - wavelength * gsq
        den = 2.0 * n_dot_z[0] - 2.0 * wavelength * g_dot_z
        return (num / den).unsqueeze(0)
    gsq = gy * gy  # (S, M)
    t = gx * gx
    gsq += t
    torch.mul(gz, gz, out=t)
    gsq += t
    # z_hat SHORT-CIRCUIT.  ``beam_dirs`` defaults to exactly ``[[0, 0, 1]]`` and
    # that is what every non-precession caller passes, so the ``(3,) x (S, 3, M)`` contraction below reads all THREE
    # planes to hand back the third: ``matmul((0,0,1), base)`` is
    # ``0*gy + 0*gx + 1*gz``, i.e. ``gz``, and ``(z*z).sum(dim=1)`` is exactly 1.0.
    # The clone is required and is not the cost: ``den`` is built by writing into
    # ``g_dot_z`` in place, which must not be a view of ``base``.  It reads and
    # writes one (S, M) plane where the GEMV reads three and writes one.
    #
    # The gate is ``torch.equal``, NEVER ``allclose``: the identity holds for the
    # exact vector and for nothing near it.  The two spellings can differ in
    # exactly one place -- ``0*gy + 0*gx`` is ``+0``, so ``+0 + gz`` returns ``+0``
    # where ``gz`` is ``-0`` -- and that difference cannot reach an output, because
    # ``s`` is consumed only through ``sinc(t*s)**2`` and ``|s|``, both of which are
    # blind to the sign of a zero.  Measured bit-exact on the row all the same, at
    # all four ``(semiconvergence_angle, soft)`` corners, by the oracle's
    # ``shipped-vs-original-body`` invariant.
    if z.shape == (1, 3) and torch.equal(
        z, torch.tensor([[0.0, 0.0, 1.0]], dtype=z.dtype, device=z.device)
    ):
        g_dot_z = gz.clone()  # (S, M) == matmul(z[0], base)
        two_n_dot_z = 2.0  # 2.0 * (z*z).sum(dim=1)[0], which is exactly 1.0
    else:
        g_dot_z = full_precision_matmul(z[0], base)  # (S, M)
        n_dot_z = (z * z).sum(dim=1)  # (1,), n_hat is z_hat here
        two_n_dot_z = 2.0 * n_dot_z[0]
    gsq *= wavelength  # wavelength * gsq
    num = torch.mul(g_dot_z, 2.0, out=t)  # 2.0 * g_dot_z
    num -= gsq
    den = torch.mul(g_dot_z, 2.0 * wavelength, out=g_dot_z)
    den.neg_().add_(two_n_dot_z)  # 2.0 * n_dot_z[0] - 2.0 * wavelength * g_dot_z
    num /= den
    return num.unsqueeze(0)


def _relrod_intensity(
    s: Tensor, gate: Tensor, t: Tensor, w2: Tensor, U2: Tensor
) -> Tensor:
    """Evaluate gated relrod intensity and average over incident directions.

    ``s`` and ``gate`` have shape ``(B, S, M)``; excitation errors are in 1/A.
    Thickness ``t`` [A] and squared weights ``w2`` have shape ``(S, 1)``;
    squared structure-factor magnitudes ``U2`` [1/A^4] have shape ``(M,)``.
    Inputs share a floating dtype/device. Return ``(S, M)`` intensities in
    that dtype/device, retaining gradients when any input requires them.
    """
    if _differentiable(s, gate, t, w2, U2):
        inten = (w2 * U2[None, :] * t**2 * torch.sinc(t * s) ** 2 * gate).mean(dim=0)
    else:
        # Same expression, same association, one buffer.  Eager writes a fresh full
        # (B, S, M) temporary for each of the four broadcasting multiplies plus one
        # for ``sinc`` and one for the square, then a seventh for the mean -- ~11
        # full blocks at cpu_large (5.27 MB each) to hand back one.  Every op here is
        # elementwise, and IEEE multiply is commutative, so folding the chain into a
        # single scratch is bit-exact; ``_excitation_errors_planes`` above carries
        # the identical rewrite for the identical reason.  ``out=``/in-place is not
        # differentiable, hence the branch.
        #
        # The association is NOT touched: the two small factors still reach full
        # (S, M) width at the first multiply, exactly as the shipped expression
        # does.  Reassociating them into an (S, 1) product first is a real pass
        # deletion but moves bits, and this function's bit-equality oracle gate
        # (``kinematic_peaks_bit_exact``) is written on this exact expression.
        pref = w2 * U2[None, :]  # (S, M)
        pref *= t**2
        sc = torch.mul(t, s)  # (B, S, M)
        torch.sinc(sc, out=sc)
        sc *= sc
        sc *= pref
        sc *= gate
        # mean over a length-1 axis is that axis's only element (sum of one term,
        # then an exact division by 1.0), so at B == 1 -- every non-precession
        # caller, including the whole CPU forward -- the reduction is a full
        # read-and-write of (1, S, M) for nothing.
        inten = sc.squeeze(0) if sc.shape[0] == 1 else sc.mean(dim=0)
    return inten


def kinematic_peaks(
    R_lab: Tensor,
    phase: PhaseTable,
    thickness: Tensor,
    weight: Tensor,
    wavelength: float,
    *,
    beam_dirs: Tensor | None = None,
    semiconvergence_angle: float = 0.0,
    s_cutoff_scale: float = 1.0,
    soft: bool = False,
    soft_tau_scale: float = 0.2,
    excitation_model: str = "relrod",
    sigma_s: float | None = None,
    n_sigma: float = 3.0,
    intensity_exponent: float = 1.0,
) -> tuple:
    """Kinematic peak positions and intensities for a batch of segments.

    Parameters
    ----------
    R_lab : (S, 3, 3) crystal->lab rotations (any sample
        tilt already folded in).
    thickness : (S,) segment thickness along the beam [A].
    weight : (S,) crystallinity amplitudes.
    beam_dirs : (B, 3) incident directions (precession quadrature); default
        [[0, 0, 1]]. Intensities are averaged over B.
    soft : sigmoid relrod gate instead of a hard cutoff (for gradients).
    excitation_model : ``"relrod"`` (default, unchanged) or ``"sigma"``.

        ``"relrod"`` ties the excitation window to the segment thickness,
        gating at ``|s| <= s_cutoff_scale / t`` with a ``sinc^2(t s)`` profile.
        That couples how many reflections survive to a thickness which, on a
        blind support, is both large and over-estimated.

        ``"sigma"`` decouples the two: the window is an explicit Gaussian in
        excitation error, ``exp(-s^2 / (2 sigma_s^2))``, truncated at
        ``n_sigma * sigma_s``, and does not depend on ``t`` at all. ``sigma_s``
        is in 1/A.
    sigma_s : Gaussian excitation width [1/A]; required for ``"sigma"``.
    n_sigma : hard truncation of the Gaussian, in units of ``sigma_s``.
    intensity_exponent : ``omega``; the structure-factor term enters as
        ``(|U_g|^2)^omega``. ``omega = 1`` is the kinematic intensity,
        ``omega = 0`` gives every excited reflection equal weight (geometry
        only), ``omega = 0.5`` is amplitude-like.

    Returns
    -------
    qdet : (S, M, 2) detector-plane (qy, qx) [1/A].
    intensity : (S, M); zero outside the window.
        relrod: ``I = weight^2 (|U_g|^2)^omega t^2 sinc^2(t s) * gate``, gate at
        ``|s| <= s_cutoff_scale / t + semiconvergence_angle |g_perp|``.
        sigma:  ``I = weight^2 (|U_g|^2)^omega t^2 exp(-s^2/(2 sigma^2))``,
        truncated at ``|s| <= n_sigma * sigma``.
    """
    _check_excitation(excitation_model, sigma_s)
    dtype = R_lab.dtype
    g_lab = full_precision_einsum("sij,mj->smi", R_lab, phase.g.to(dtype))  # (S, M, 3)
    S, M = g_lab.shape[0], g_lab.shape[1]
    if beam_dirs is None:
        beam_dirs = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=R_lab.device)
    beam_dirs = beam_dirs.to(dtype)
    if (
        excitation_model == "relrod"
        and float(intensity_exponent) == 1.0
        and kinematic_fused_operands_ok(g_lab, thickness, weight, beam_dirs, phase.U)
        and is_warp(MULTISCAN_KINEMATIC, R_lab, beam_dirs, semiconvergence_angle, soft)
    ):
        # Everything from the excitation error to the two outputs is elementwise,
        # yet eager writes ELEVEN full (S, M) temporaries to get there -- 1.694 ms
        # at S=21557, M=180 against a 0.077 ms store-only roof for the outputs it
        # produces.  One Warp thread per (s, m) keeps the chain in registers.  The
        # two cuBLAS products stay in torch, deliberately: their accumulation is
        # not reproducible in a kernel, and they cost 0.10 + 0.09 ms.  Bit-exact,
        # and gated as such -- see ``kinematic_fused.py``, whose docstring names
        # the four spellings that carry it (the non-contracting `__f*_rn`
        # intrinsics, the OUTER-PAIR-FIRST three-term sum, ``sinc``, and
        # ``s_cutoff_scale / t`` being a reciprocal-multiply, not a division).
        g_flat = g_lab.reshape(-1, 3)
        z = beam_dirs.reshape(-1, 3)
        return kinematic_fused_warp(
            g_flat,
            full_precision_matmul(g_flat, z.transpose(0, 1)),
            (z * z).sum(dim=1),
            thickness.to(dtype),
            weight.to(dtype),
            (phase.U.abs() ** 2).to(dtype),
            float(wavelength),
            float(s_cutoff_scale),
            S,
            M,
        )
    fused = sigma_peaks_fused(excitation_model, g_lab, beam_dirs, phase.U, thickness,
        weight, intensity_exponent, wavelength, sigma_s, n_sigma)  # fmt: skip
    if fused is not None:  # "sigma", float32 CUDA, with a gradient: _sigma_fused.py
        return fused
    base = g_lab.permute(0, 2, 1)  # (S, 3, M): the einsum's own storage order
    if base.device.type == "cpu" and beam_dirs.shape[0] == 1 and base.is_contiguous():
        s = _excitation_errors_planes(base, float(wavelength), beam_dirs.reshape(-1, 3))
    else:
        s = excitation_errors(
            g_lab.reshape(-1, 3), float(wavelength), beam_dirs, beam_dirs
        ).reshape(beam_dirs.shape[0], S, M)
    t = thickness.to(dtype)[:, None]  # (S, 1)
    U2 = (phase.U.abs() ** 2).to(dtype)
    if float(intensity_exponent) != 1.0:
        U2 = U2.clamp_min(0) ** float(intensity_exponent)
    w2 = weight.to(dtype)[:, None] ** 2
    if excitation_model == "sigma":
        # _check_excitation guarantees a positive sigma_s here; the `or` is for the checker
        inten = _sigma_intensity(s, t, w2, U2, float(sigma_s or 0.0), n_sigma)
    else:
        gate = _relrod_gate(
            s, g_lab, t, semiconvergence_angle, s_cutoff_scale, soft, soft_tau_scale
        )
        inten = _relrod_intensity(s, gate, t, w2, U2)
    qdet = torch.stack([g_lab[..., 1], g_lab[..., 0]], dim=-1)  # (qy, qx)
    return qdet, inten


def merge_peaks(scan_idx: Tensor, qdet: Tensor, intensity: Tensor, tol: float) -> tuple:
    """Merge peaks of the same scan position within a tol-sized q bin.

    Returns intensity-summed peaks at intensity-weighted mean positions —
    what a detector measures when depth segments diffract to the same spot.
    """
    if scan_idx.numel() == 0:
        return scan_idx, qdet, intensity
    by = torch.round(qdet[:, 0] / tol).long()
    bx = torch.round(qdet[:, 1] / tol).long()
    # The three key columns are BOUNDED integers, so pack them into one int64 and
    # sort that instead of asking torch.unique for a lexicographic row sort of an
    # (N, 3) tensor.  The mixed-radix encoding below is strictly monotone in
    # (scan_idx, by, bx), so ascending encoded order IS lexicographic row order and
    # the merged output keeps the exact ordering callers inherit from unique(dim=0).
    # One fused min/max reduction, so this costs a single host sync, not six.
    bounds = torch.stack(
        [
            scan_idx.min(),
            scan_idx.max(),
            by.min(),
            by.max(),
            bx.min(),
            bx.max(),
        ]
    ).tolist()
    s_min, s_max, by_min, by_max, bx_min, bx_max = bounds
    ny = by_max - by_min + 1
    nx = bx_max - bx_min + 1
    packed = (s_max - s_min + 1) * ny * nx
    if packed < (1 << 62):
        lin = ((scan_idx - s_min) * ny + (by - by_min)) * nx + (bx - bx_min)
        # ``lin`` lies in ``[0, packed)`` by construction, so when the packed extent
        # fits int32 the key can be NARROWED without moving a value -- these are
        # exact integers, not a rounded encoding.  It is worth doing because the sort
        # inside ``torch.unique`` is the single largest stage of this function: on the
        # cpu_large peak list (N = 794512) it is 34 % of the whole call, and its cost
        # is key BYTES, so int32 measures 4.05 ms against int64's 6.72 ms.  The cast
        # itself is 0.07 ms and ``return_inverse`` hands back int64 either way, so the
        # three ``index_add_`` below are untouched.  Bit-exact: the sorted unique set
        # and the inverse permutation are functions of the integer key alone.
        if packed <= 0x7FFFFFFF:
            lin = lin.to(torch.int32)
        uniq_lin, inverse = torch.unique(lin, return_inverse=True)
        n = uniq_lin.shape[0]
        # Widen BEFORE re-adding ``s_min``: the quotient fits int32 whenever ``lin``
        # did, but ``s_min`` itself is unbounded and adding it in int32 could wrap.
        scan_out = torch.div(uniq_lin, ny * nx, rounding_mode="floor")
        scan_out = scan_out.to(torch.int64) + s_min
    else:  # bins too wide to pack; fall back to the row sort
        key = torch.stack([scan_idx, by, bx], dim=1)
        uniq, inverse = torch.unique(key, dim=0, return_inverse=True)
        n = uniq.shape[0]
        scan_out = uniq[:, 0]
    # ``scatter_add_`` rather than ``index_add_``, which computes the same thing from
    # the same arguments (``out[inverse[i]] += src[i]``) but is 1.40x faster per pass
    # on the host: at cpu_large these three reductions are 39.7 % of ``merge_peaks``
    # and 7.65 -> 6.21 ms of it.  The two ATen CPU kernels differ in how they split
    # the work -- ``index_add_``'s gets SLOWER with more threads (1.70 ms at 1 thread,
    # 2.20 at 10) because every worker rescans the index to find the slices it owns,
    # while ``scatter_add_`` does not.  Bit-exact, not merely close: both accumulate
    # in ascending source order, verified elementwise on float32 and float64 over
    # random-duplicate / all-distinct / single-group / N=1 / N=0 cases and against a
    # strictly sequential sum of 1e6 values into one slot.  On CUDA both use atomics
    # and neither reproduces against ITSELF (this row already differed base-vs-base
    # on ~700 words); under ``use_deterministic_algorithms(True)`` -- which
    # ``scatter_add_`` supports here, so no caller loses that option -- the two
    # primitives are bit-identical.  On a large host call the three passes run
    # concurrently (row ``merge_concurrent_scatter``).
    i_sum, qy, qx = merge_sums(inverse, n, qdet, intensity)
    q_mean = torch.stack([qy, qx], dim=-1) / i_sum.clamp_min(1e-30)[:, None]
    return scan_out, q_mean, i_sum


# Re-applied on top of main's optimized primitives (merge of 2026-09-10).
# This is a composition over ``kinematic_peaks`` and ``merge_peaks`` -- it does
# no hot math of its own -- so it inherits the perf/lab speedups in both rather
# than reintroducing the pre-optimization versions.
def peaks_from_segments(
    rows,
    phases,
    *,
    wavelength: float,
    R_tilt,
    beam_dirs: Tensor | None = None,
    semiconvergence_angle: float = 0.0,
    s_cutoff_scale: float = 1.0,
    q_merge_tol: float = 0.01,
    q_max_det: float | None = None,
    min_rel_intensity: float = 1e-4,
    intensity_fn=None,
) -> tuple:
    """Merged Bragg peaks for a ragged table of (pixel, crystal) segments.

    Several rows may share a ``scan_idx`` — that is the overlap
    representation: a beam column crossing k crystals contributes k rows, and
    ``merge_peaks`` sums their intensities, so the pattern of a pixel is the
    sum over the crystals along its column.

    Parameters
    ----------
    rows : duck-typed segment table with ``scan_idx`` (N,) int64,
        ``phase_id`` (N,) integer index into ``phases``, ``R_crystal``
        (N, 3, 3) crystal->sample rotations (any strain deformation already
        folded in), ``thickness`` (N,) [A] and ``weight`` (N,).
    phases : sequence of PhaseTable, indexed by ``rows.phase_id``.
    R_tilt : (3, 3) sample->lab rotation, applied to every row.
    q_max_det : detector radius cut [1/A]; default max ``phase.q_max``.
    intensity_fn : optional ``(phase, R_lab, thickness, weight) -> (S, M)``
        replacement for the kinematic magnitudes (Bloch mode). The kinematic
        relrod gate is still applied on top.

    Returns
    -------
    (scan_idx (P,) int64, qdet (P, 2) float32, intensity (P,) float32)
    after ``merge_peaks``; three empty tensors when nothing is excited.
    """
    dev = rows.scan_idx.device
    q_lim = max(p.q_max for p in phases) if q_max_det is None else float(q_max_det)
    R_tilt = torch.as_tensor(R_tilt, dtype=torch.float32).to(dev)
    all_scan, all_q, all_i = [], [], []
    for p_i, phase in enumerate(phases):
        m = (rows.phase_id == p_i).nonzero(as_tuple=True)[0]
        if m.numel() == 0:
            continue
        R_lab = full_precision_matmul(R_tilt[None], rows.R_crystal[m])
        thick = rows.thickness[m]
        wt = rows.weight[m]
        qdet, inten = kinematic_peaks(
            R_lab,
            phase,
            thick,
            wt,
            wavelength,
            beam_dirs=beam_dirs,
            semiconvergence_angle=semiconvergence_angle,
            s_cutoff_scale=s_cutoff_scale,
        )
        if intensity_fn is not None:
            gate = inten > 0
            inten = intensity_fn(phase, R_lab, thick, wt)
            inten = inten * gate.to(inten.dtype)
        if inten.numel() == 0 or inten.max() <= 0:
            continue
        keep = inten > min_rel_intensity * inten.max()
        seg_scan = rows.scan_idx[m][:, None].expand_as(inten)
        all_scan.append(seg_scan[keep])
        all_q.append(qdet[keep])
        all_i.append(inten[keep])
    if not all_scan:
        return (
            torch.zeros(0, dtype=torch.int64, device=dev),
            torch.zeros(0, 2, dtype=torch.float32, device=dev),
            torch.zeros(0, dtype=torch.float32, device=dev),
        )
    s_pk = torch.cat(all_scan)
    q_pk = torch.cat(all_q)
    i_pk = torch.cat(all_i)
    inside = q_pk.norm(dim=1) <= q_lim
    return merge_peaks(s_pk[inside], q_pk[inside], i_pk[inside], q_merge_tol)

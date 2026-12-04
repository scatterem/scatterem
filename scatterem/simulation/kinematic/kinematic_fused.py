"""The per-element half of ``kinematic_peaks`` as one Warp kernel.

Why this exists
---------------
``kinematics.kinematic_peaks`` turns a batch of segment rotations into detector
positions and kinematic intensities.  Written in eager torch it is a chain of
elementwise ops, but every link writes a full ``(S, M)`` (or ``(S, M, 3)``)
temporary: the excitation-error numerator, denominator and quotient, the
``|s|``, the compare, the cast to float, ``t*s``, ``sinc``, its square, and four
broadcast multiplies.  Measured at a ``large`` benchmark
shape (S=21557, M=180, one thread-block of statements per launch):

    WHOLE kinematic_peaks   1.694 ms
      excitation_errors     0.773   (45.6 %)
      inten chain           0.296   (17.5 %)
      sinc^2                0.156
      reshape copy          0.150
      qdet stack            0.148
      gate                  0.122
      einsum                0.104
    store-only ROOF         0.077   -> a 22x ceiling

i.e. it is bound by handing each launch what the previous one just computed, not
by arithmetic and not by launch count.  One thread per ``(s, m)`` keeps the whole
chain in registers and writes ``qdet`` and ``inten`` once.

What stays in torch, and why
----------------------------
The two **matmuls** stay: ``g_lab = einsum("sij,mj->smi", ...)`` and
``g_dot_z = g_flat @ z.T``.  They are cheap (0.10 and ~0.09 ms) and they are
cuBLAS, whose exact accumulation this kernel cannot reproduce -- measured, not
assumed: at a random ``z`` no association of a three-term dot product
reproduces ``g @ z.T`` (best 66092 of 262144 values differ).  Keeping them keeps
the whole path bit-exact for **any** beam direction rather than only for the
``[0, 0, 1]`` every registered configuration happens to use.

Bit-exactness is a contract here, not an aspiration
---------------------------------------------------
``kinematic_peaks`` is gated by ``torch.equal`` against a frozen copy of its
original body (the perf-lab ``kinematic_peaks_bit_exact`` invariant), and its
``gate`` is a HARD THRESHOLD -- a step function, where one ULP of ``s`` flips an
intensity from its full value to exactly zero.  Four spellings are load-bearing
and every one of them was measured against torch, not reasoned about:

* **nvrtc contracts ``a*b + c*d`` into an FMA** (16103 of 65536 random values
  differ from torch's two-kernel form).  The eager body rounds every product
  before it adds, so every arithmetic operation below is written with the
  ``__fmul_rn`` / ``__fadd_rn`` / ``__fsub_rn`` / ``__fdiv_rn`` intrinsics, which
  the compiler is not permitted to contract.  Spelled with the ordinary
  operators this kernel is silently wrong in the last bit.
* **the three-term sum ``(g*g).sum(dim=1)`` is not left-associated.**  torch's
  reduction over a contiguous last axis of length 3 pairs the OUTER two elements
  first: ``(x0*x0 + x2*x2) + x1*x1`` reproduces it exactly (0 of 262144), while
  ``((x0+x1)+x2)`` differs on 60140 and ``(x0+(x1+x2))`` on 59944.
* **``torch.sinc``** is ``x == 0 ? 1 : sin(pi*x)/(pi*x)`` with ``pi`` as the
  float32 nearest of the double literal; that spelling reproduces it on 65536 of
  65536 random values.
* **``s_cutoff_scale / t`` is a RECIPROCAL FOLLOWED BY A MULTIPLY, not a
  division.**  On CUDA torch lowers ``python_float / float32_tensor`` to
  ``scalar * (1/t)``, which differs from a true ``__fdiv_rn(scalar, t)`` on
  280043 of 1048576 random values at ``s_cutoff_scale=0.3`` (and 321674 at 3.0).
  This was a real defect in the first version of this kernel and only
  mutation-driven strengthening of the gate exposed it, because the two
  spellings agree **exactly whenever the scale is a power of two** -- and every
  registered configuration uses 1.0, so nothing in the repository could see it.
  It matters because ``s_max`` is only ever consumed by a hard compare: the
  spelling is invisible except exactly at a gate tie, where it flips an
  intensity between its full value and zero.

Placement has a measured reason: ``import scatterem`` does not import ``scatterem.nn``, so
putting a Warp kernel for this path under ``nn/functional/warp/`` would drag the
whole ``nn`` subtree in at ~1.4 s per process (and be a circular import).
"""

from __future__ import annotations

import torch
import warp as wp
from torch import Tensor

from scatterem.physics import _warp_interop as wi
from scatterem.physics._forward_ad import carries_tangent
from scatterem.physics._warp_rn import fadd_rn as _fadd
from scatterem.physics._warp_rn import fdiv_rn as _fdiv
from scatterem.physics._warp_rn import fmul_rn as _fmul
from scatterem.physics._warp_rn import fsub_rn as _fsub

__all__ = ["kinematic_fused_warp", "kinematic_fused_warp_supported"]


# Round-to-nearest binary primitives.  The compiler may not contract these into
# FMAs, which is the whole point: the eager body rounds every product before it
# adds.  See the module docstring.
@wp.kernel
def _kinematic_kernel(
    g: wp.array(dtype=wp.float32, ndim=2),  # (S*M, 3) g_lab, row-major
    gdz: wp.array(dtype=wp.float32, ndim=2),  # (S*M, 1) g . z_hat  # pyright: ignore
    ndz: wp.array(dtype=wp.float32, ndim=1),  # (1,) n_hat . z_hat  # pyright: ignore
    th: wp.array(dtype=wp.float32, ndim=1),  # (S,) thickness  # pyright: ignore
    wt: wp.array(dtype=wp.float32, ndim=1),  # (S,) crystallinity amplitude
    u2: wp.array(dtype=wp.float32, ndim=1),  # (M,) |U_g|^2  # pyright: ignore
    lam: wp.float32,  # float32(wavelength)
    two_lam: wp.float32,  # float32(2.0 * wavelength)
    cutoff: wp.float32,  # float32(s_cutoff_scale)
    m_cols: wp.int32,
    qdet: wp.array(dtype=wp.float32, ndim=3),  # (S, M, 2) out  # pyright: ignore
    inten: wp.array(dtype=wp.float32, ndim=2),  # (S, M) out  # pyright: ignore
) -> None:
    s, m = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    i = s * m_cols + m  # pyright: ignore[reportOperatorIssue]
    gx = g[i, 0]
    gy = g[i, 1]
    gz = g[i, 2]
    # ``(g_cart * g_cart).sum(dim=1)`` -- OUTER PAIR FIRST, see the docstring.
    gsq = _fadd(_fadd(_fmul(gx, gx), _fmul(gz, gz)), _fmul(gy, gy))
    gd = gdz[i, 0]
    # ``excitation_errors``: num = 2 g.z - lam |g|^2 ; den = 2 n.z - 2 lam g.n,
    # and ``kinematic_peaks`` passes the beam direction as BOTH, so g.n is g.z.
    num = _fsub(_fmul(2.0, gd), _fmul(lam, gsq))
    den = _fsub(_fmul(2.0, ndz[0]), _fmul(two_lam, gd))
    sg = _fdiv(num, den)

    t = th[s]
    # ``s_cutoff_scale / t`` is a RECIPROCAL FOLLOWED BY A MULTIPLY, not a
    # division -- see the docstring.  This one was a real defect in v1 of this
    # kernel and only mutation-driven strengthening of the gate exposed it.
    s_max = _fmul(cutoff, _fdiv(1.0, t))
    gate = float(0.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    if wp.abs(sg) <= s_max:
        gate = float(1.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant

    x = _fmul(t, sg)
    sinc = float(1.0)  # noqa: UP018 -- declares a mutable Warp local; a bare literal is a constant
    if x != 0.0:
        pr = _fmul(3.14159265358979323846, x)
        sinc = _fdiv(wp.sin(pr), pr)
    sinc2 = _fmul(sinc, sinc)

    w = wt[s]
    v = _fmul(_fmul(w, w), u2[m])
    v = _fmul(v, _fmul(t, t))
    v = _fmul(v, sinc2)
    v = _fmul(v, gate)
    inten[s, m] = v
    qdet[s, m, 0] = gy  # (qy, qx)
    qdet[s, m, 1] = gx


def kinematic_fused_warp_supported(
    R_lab: Tensor,
    beam_dirs: Tensor,
    semiconvergence_angle: float,
    soft: bool,
) -> bool:
    """Whether this kernel reproduces the eager body for these operands.

    Everything here is host-known, so the predicate costs no device sync.  The
    excluded cases are the ones whose arithmetic this kernel does not carry:
    ``semiconvergence_angle != 0`` adds the ``g_perp`` term to ``s_max``, ``soft`` replaces
    the hard gate with a sigmoid, ``B > 1`` averages over a precession
    quadrature, and a non-float32 dtype would silently change precision.
    """
    return (
        R_lab.device.type == "cuda"
        and R_lab.dtype == torch.float32
        and semiconvergence_angle == 0.0
        and not soft
        and beam_dirs.shape[0] == 1
    )


def kinematic_fused_operands_ok(*operands: Tensor) -> bool:
    """Whether no operand needs a derivative through this forward-only kernel.

    The kernel has no adjoint and no tangent: an operand that requires grad
    (with grad mode on) or that carries a forward-mode tangent keeps the eager
    body, which is differentiable. Host-known, so it costs no device sync.

    Parameters
    ----------
    *operands : Tensor
        The lab-frame reciprocal vectors (they carry the derivatives of the
        rotations and of ``phase.g``), thicknesses, weights, beam directions
        and structure factors.

    Returns
    -------
    bool
        True if the kernel may run without dropping a derivative.
    """
    grad = torch.is_grad_enabled() and any(t.requires_grad for t in operands)
    return not grad and not carries_tangent(*operands)


def kinematic_fused_warp(
    g_flat: Tensor,
    g_dot_z: Tensor,
    n_dot_z: Tensor,
    thickness: Tensor,
    weight: Tensor,
    u2: Tensor,
    wavelength: float,
    s_cutoff_scale: float,
    n_rows: int,
    m_cols: int,
) -> tuple:
    """``(qdet, inten)`` for the hard-gate, single-beam, float32 case.

    ``g_flat`` is ``g_lab.reshape(-1, 3)``, ``g_dot_z`` the ``(S*M, 1)`` cuBLAS
    product ``g_flat @ z.T`` and ``n_dot_z`` the ``(1,)`` foil-normal dot -- the
    three quantities this kernel deliberately does not compute itself.
    """
    dev = g_flat.device
    qdet = torch.empty((n_rows, m_cols, 2), dtype=torch.float32, device=dev)
    inten = torch.empty((n_rows, m_cols), dtype=torch.float32, device=dev)
    # ``return_ctype=True`` skips constructing a ``wp.array`` object per operand;
    # it is only valid because every array parameter above is explicitly typed.
    wp.launch(
        kernel=_kinematic_kernel,
        dim=(n_rows, m_cols),
        inputs=[
            wi.from_torch(g_flat.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(g_dot_z.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(n_dot_z.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(thickness.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(weight.contiguous(), dtype=wp.float32, return_ctype=True),
            wi.from_torch(u2.contiguous(), dtype=wp.float32, return_ctype=True),
            wp.float32(wavelength),
            # 2*lam is formed in float64 and rounded ONCE, which is what the eager
            # ``2.0 * lam * g_dot_n`` does: both factors are python floats.
            wp.float32(2.0 * wavelength),
            wp.float32(s_cutoff_scale),
            wp.int32(m_cols),
        ],
        outputs=[
            wi.from_torch(qdet, dtype=wp.float32, return_ctype=True),
            wi.from_torch(inten, dtype=wp.float32, return_ctype=True),
        ],
        device=wi.device_from_torch(dev),
    )
    return qdet, inten

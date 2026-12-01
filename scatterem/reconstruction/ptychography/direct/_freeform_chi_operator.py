"""The linear forward of the free-form phase fit and its regularized solve.

``_chi_to_bright_field_shifts`` is the shift model ``(1 / 2 pi) grad chi`` read
at the scan-rotated detector position -- central differences with step ``dk``
and a bicubic resample, as in the research forward this fit linearizes.
``_shift_operator`` applies it to every basis column, which is exact because
every step is linear; ``_solve_chi`` is the float64 least-squares solve with
the curvature prior and optional Huber IRLS.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__: list[str] = []


def _rotated_sampling_grid(
    shape: tuple[int, int],
    rotation_deg: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """``grid_sample`` grid that reads each pixel at its position rotated by ``-rotation_deg``.

    The rotation is about the optical-axis pixel ``(H // 2, W // 2)`` (where
    the fftshifted frequency is zero) and is a true rotation in pixel units,
    also on a non-square grid. Returns shape ``(1, H, W, 2)``, normalized for
    ``align_corners=False``.
    """
    h, w = shape
    cy, cx = float(h // 2), float(w // 2)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype) - cy,
        torch.arange(w, device=device, dtype=dtype) - cx,
        indexing="ij",
    )
    a = math.radians(-rotation_deg)
    ys = cy + math.cos(a) * yy + math.sin(a) * xx
    xs = cx + math.cos(a) * xx - math.sin(a) * yy
    return torch.stack([(2.0 * xs + 1.0) / w - 1.0, (2.0 * ys + 1.0) / h - 1.0], -1)[
        None
    ]


def _chi_to_bright_field_shifts(chi: Tensor, dk: float, rotation_deg: float) -> Tensor:
    """Bright-field shifts ``(1 / 2 pi) grad chi`` at the rotated detector positions.

    Parameters
    ----------
    chi : Tensor
        Aberration phase in radians, shape ``(..., H, W)``, floating.
    dk : float
        Detector pixel size in 1/Angstrom.
    rotation_deg : float
        Scan rotation in degrees, as for ``aberrations_to_image_shifts``.

    Returns
    -------
    Tensor
        Shape ``(..., 2, H, W)``, ``[s_y, s_x]`` in Angstrom. The gradient is
        ``torch.gradient`` (central differences, one-sided at the grid edge);
        the rotated field is sampled bicubically with border padding.
    """
    lead, (h, w) = chi.shape[:-2], chi.shape[-2:]
    flat = chi.reshape(-1, h, w)
    gy, gx = torch.gradient(flat, dim=(1, 2), spacing=(dk, dk))
    g = torch.stack([gy, gx], 1).reshape(-1, 1, h, w)
    grid = _rotated_sampling_grid((h, w), rotation_deg, chi.device, chi.dtype)
    g = F.grid_sample(
        g,
        grid.expand(g.shape[0], -1, -1, -1),
        mode="bicubic",
        padding_mode="border",
        align_corners=False,
    )
    return g.reshape(*lead, 2, h, w) / (2.0 * math.pi)


def _shift_operator(
    basis: Tensor,
    shape: tuple[int, int],
    dk: float,
    rotation_deg: float,
    mask: Tensor,
    chunk: int = 256,
) -> Tensor:
    """Linear map from control points to ``[s_y[mask]; s_x[mask]]``.

    Parameters
    ----------
    basis : Tensor
        Shape ``(H * W, n)``: ``chi = basis @ c`` row-major over the grid.
    shape : tuple of int
        Grid ``(H, W)``.
    dk : float
        Detector pixel size in 1/Angstrom.
    rotation_deg : float
        Scan rotation in degrees.
    mask : Tensor
        Boolean ``(H, W)``: the pixels whose shifts are fitted.
    chunk : int, optional
        Basis columns forwarded at once (bounds peak memory). Default is 256.

    Returns
    -------
    Tensor
        Shape ``(2 * mask.sum(), n)``, dtype of ``basis``; ``s_y`` rows first.
    """
    n = basis.shape[1]
    sy, sx = [], []
    for start in range(0, n, chunk):
        cols = basis[:, start : start + chunk].T.reshape(-1, *shape)
        s = _chi_to_bright_field_shifts(cols, dk, rotation_deg)
        sy.append(s[:, 0][:, mask].T)
        sx.append(s[:, 1][:, mask].T)
    return torch.cat([torch.cat(sy, 1), torch.cat(sx, 1)], 0)


def _solve_chi(
    operator: Tensor,
    target: Tensor,
    prior: Tensor,
    smoothness: float,
    huber_delta: float | None = None,
    n_irls: int = 0,
    gauge: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Regularized, optionally Huber-reweighted least squares in float64.

    Minimizes ``sum w (A c - b)^2 + scale (smoothness |P c|^2 + gauge |c|^2)``
    with ``scale`` the mean column energy of ``A`` (so both weights are
    relative). ``gauge`` only pins the free constant of ``chi``. With
    ``huber_delta``, ``n_irls`` reweightings ``w = min(1, delta / |r|)`` follow
    the unweighted solve.

    Returns
    -------
    control_points : Tensor
        Shape ``(n,)``, float64.
    weights : Tensor
        Final per-row IRLS weights, shape ``(2 N,)``; all ones without Huber.
    """
    a = operator.double()
    b = target.double()
    p = prior.double()
    w = torch.ones_like(b)
    scale = float((a**2).sum(0).mean())
    eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
    reg = scale * (smoothness * (p.T @ p) + gauge * eye)
    n_solves = n_irls + 1 if huber_delta is not None else 1
    c = torch.zeros(a.shape[1], device=a.device, dtype=a.dtype)
    for it in range(n_solves):
        aw = a * w[:, None]
        c = torch.linalg.solve(a.T @ aw + reg, aw.T @ b)
        if it < n_solves - 1:
            r = (a @ c - b).abs()
            w = torch.where(r <= huber_delta, 1.0, huber_delta / r)
    return c, w

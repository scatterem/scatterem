"""Streaming passes of :func:`scatterem.data.scan_cache.prepare_scan_cache`.

Each pass reads the raw frames once, in chunks, on the configured device.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from torch import Tensor

if TYPE_CHECKING:
    from scatterem.data.scan_cache import ScanCacheConfig


def plane_coefficients(cy: Tensor, cx: Tensor) -> Tensor:
    """Least-squares descan plane ``d = a r + b c + e``, zero mean over the scan.

    ``cy`` and ``cx`` are the ``(ny, nx)`` pattern COMs on scan row ``r`` and
    column ``c``. Returns float64 ``(2, 3)``: rows ``dy``, ``dx`` of
    ``(a, b, e)``. The least-squares fit sets ``a`` and ``b``; ``e`` makes the
    plane zero-mean over the scan.
    """
    ny, nx = cy.shape
    r, c = torch.meshgrid(
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij",
    )
    design = torch.stack([r.reshape(-1), c.reshape(-1), torch.ones(ny * nx)], dim=1)
    rows = []
    for com in (cy, cx):
        coef = torch.linalg.lstsq(design, com.reshape(-1, 1).double()).solution[:, 0]
        coef[2] = -(coef[0] * (ny - 1) + coef[1] * (nx - 1)) / 2.0
        rows.append(coef)
    return torch.stack(rows)


def evaluate_plane(coef: Tensor, n: int) -> Tensor:
    """Float64 ``(n, n, 2)`` descan ``(dy, dx)`` of the plane ``coef``."""
    idx = torch.arange(n, dtype=torch.float64)
    r, c = torch.meshgrid(idx, idx, indexing="ij")
    return torch.stack([a * r + b * c + e for a, b, e in coef.double()], dim=-1)


def robust(m: np.ndarray, bad: np.ndarray | None = None) -> np.ndarray:
    """Clip hot pixels to the median of the bright pixels."""
    gg = m if bad is None else m[~bad]
    return np.minimum(m, np.median(gg[gg > 0.3 * np.percentile(gg, 99)]))


class Frames:
    """Gain-corrected, bad-pixel-filled, row-flipped chunks of the raw frames."""

    def __init__(
        self, frames: Any, bad: np.ndarray, gain: np.ndarray, cfg: ScanCacheConfig
    ) -> None:
        self.frames = frames
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.gain = torch.from_numpy(np.where(bad, 1.0, gain)).float().to(self.dev)
        self.badt = torch.from_numpy(bad).to(self.dev)
        self.fill: Tensor | None = None

    def raw(self, i: int) -> Tensor:
        """Chunk ``i``: counts over the gain, zero on bad pixels."""
        a = self.frames[i : i + self.cfg.chunk].astype(np.int64)
        a = a.clip(0, self.cfg.clip_max).astype(np.int32)
        c = torch.from_numpy(a).to(self.dev).float() / self.gain
        c[:, self.badt] = 0
        return c

    def filled(self, i: int) -> Tensor:
        """Chunk ``i`` with the fill values on bad pixels, rows flipped."""
        if self.fill is None:
            raise RuntimeError("the fill values are set by the first pass")
        c = self.raw(i)
        c[:, self.badt] = self.fill
        return c.flip(1)


def mean_and_fill(
    reader: Frames, n: int, bad: np.ndarray, fill_size: int
) -> np.ndarray:
    """Pass 1: mean pattern; sets the fill values; returns the filled mean."""
    shape = tuple(reader.frames.shape[1:])
    acc = torch.zeros(shape, dtype=torch.float64, device=reader.dev)
    for i in range(0, n, reader.cfg.chunk):
        acc += reader.raw(i).sum(0, dtype=torch.float64)
    mean = (acc / n).cpu().numpy()
    fill = uniform_filter(np.where(bad, 0, mean), fill_size) / np.maximum(
        uniform_filter((~bad).astype(float), fill_size), 1e-6
    )
    reader.fill = torch.from_numpy(fill[bad]).float().to(reader.dev)
    return np.where(bad, fill, mean)


def com_pass(
    reader: Frames, n: int, cy: float, cx: float, radius: float
) -> tuple[np.ndarray, Tensor]:
    """Pass 2: total counts and COM inside ``com_radius`` disk radii."""
    dev = reader.dev
    h, w = reader.frames.shape[1:]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    win = (torch.hypot(yy - cy, xx - cx) < reader.cfg.com_radius * radius).float()
    com = torch.empty(n, 2, device=dev)
    tot = torch.empty(n, device=dev)
    ch = reader.cfg.chunk
    for i in range(0, n, ch):
        c = reader.filled(i)
        tot[i : i + ch] = c.sum((1, 2))
        bb = c * win
        t = bb.sum((1, 2))
        com[i : i + ch, 0] = (bb * yy).sum((1, 2)) / t
        com[i : i + ch, 1] = (bb * xx).sum((1, 2)) / t
    return tot.cpu().numpy(), com.double().cpu()


@dataclass(frozen=True)
class Window:
    """Raw window and binning that put the disk centre on the binned centre."""

    y0: int
    x0: int
    ty: float
    tx: float
    pad: int
    n_bin: int

    @classmethod
    def around(
        cls, cy: float, cx: float, shape: tuple[int, int], cfg: ScanCacheConfig
    ) -> Window:
        """The window of a disk centred at ``(cy, cx)`` on an ``shape`` frame."""
        b, win = cfg.bin_factor, cfg.window
        n_bin = win // b
        c_raw_in_win = b * (n_bin // 2) + (b - 1) / 2
        y0, x0 = int(round(cy - c_raw_in_win)), int(round(cx - c_raw_in_win))
        h, w = shape
        pad = max(0, -y0, -x0, y0 + win - h, x0 + win - w)
        return cls(y0, x0, y0 + c_raw_in_win, x0 + c_raw_in_win, pad, n_bin)

    def cut(self, c: Tensor, win: int, b: int) -> Tensor:
        """Window and bin a ``(k, H, W)`` chunk."""
        p, n = self.pad, self.n_bin
        o = torch.nn.functional.pad(c, (p, p, p, p))
        o = o[:, self.y0 + p : self.y0 + p + win, self.x0 + p : self.x0 + p + win]
        return o.reshape(-1, n, b, n, b).sum((2, 4))


def fourier_shift_(c: Tensor, s: Tensor, ky: Tensor, kx: Tensor) -> None:
    """Shift each frame of ``c`` by ``s`` (``(k, 2)`` px) in place; clamp at 0."""
    ph = torch.exp(
        -2j * torch.pi * (s[:, 0, None, None] * ky + s[:, 1, None, None] * kx)
    )
    c.copy_(torch.fft.ifft2(torch.fft.fft2(c) * ph).real.clamp_min(0))


def shift_bin_pass(
    reader: Frames,
    n: int,
    ns: int,
    shifts: Tensor,
    window: Window,
    store: Callable[[int, np.ndarray], None],
) -> tuple[np.ndarray, np.ndarray]:
    """Pass 3: shift, window and bin every frame; ``store(i, block)`` keeps it."""
    cfg, dev = reader.cfg, reader.dev
    h, w = reader.frames.shape[1:]
    ky = torch.fft.fftfreq(h, device=dev)[:, None]
    kx = torch.fft.fftfreq(w, device=dev)[None, :]
    nb = window.n_bin
    acc = torch.zeros((nb, nb), dtype=torch.float64, device=dev)
    tot_win = np.empty(n, np.float32)
    for i in range(0, n, cfg.chunk):
        c = reader.filled(i)
        for j in range(0, c.shape[0], cfg.shift_chunk):
            part = c[j : j + cfg.shift_chunk]
            fourier_shift_(part, shifts[i + j : i + j + part.shape[0]], ky, kx)
        o = window.cut(c, cfg.window, cfg.bin_factor)
        acc += o.sum(0, dtype=torch.float64)
        tot_win[i : i + o.shape[0]] = o.sum((1, 2)).cpu().numpy()
        store(i, o.cpu().numpy())
    return (acc / n).cpu().numpy(), tot_win


def noise_check(
    cache: np.ndarray,
    tot_win: np.ndarray,
    mean_b: np.ndarray,
    geometry: tuple[int, int, int, int],
    rows: int,
    dev: torch.device,
) -> float:
    """Var/mean of neighbour differences on the bright field, first rows only.

    Pairs of horizontal neighbours among the brightest 10 % of positions
    (window counts) give ``var(a - b) / 2 / mean``; 1 for Poisson counts.
    """
    ns, nc, c0, stride = geometry
    ncs = nc // stride
    rows = min(rows, ncs)
    nb = mean_b.shape[0]
    o4 = torch.from_numpy(np.asarray(cache[: rows * ncs])).to(dev)
    o4 = o4.reshape(rows, ncs, nb, nb)
    tw = tot_win.reshape(ns, ns)[
        c0 : c0 + rows * stride : stride, c0 : c0 + nc : stride
    ]
    sel = tw > np.percentile(tw, 90)
    m2 = torch.from_numpy(sel[:, 1:] & sel[:, :-1]).to(dev)
    diff = (o4[:, 1:] - o4[:, :-1])[m2]
    if diff.shape[0] < 2:
        return float("nan")  # too few bright neighbour pairs (a tiny crop)
    avg = (0.5 * (o4[:, 1:] + o4[:, :-1]))[m2]
    bf = torch.from_numpy(mean_b > 0.5 * mean_b.max()).to(dev)
    return float((diff[:, bf].var(0) / 2).mean() / avg[:, bf].mean())


def store_into(
    out: np.ndarray, ns: int, nc: int, c0: int, stride: int
) -> Callable[[int, np.ndarray], None]:
    """Writer of the cropped, strided positions of a chunk into ``out``."""
    ncs = nc // stride

    def store(i: int, block: np.ndarray) -> None:
        idx = np.arange(i, i + block.shape[0])
        iy, ix = idx // ns - c0, idx % ns - c0
        k = (iy >= 0) & (iy < nc) & (ix >= 0) & (ix < nc)
        k &= (iy % stride == 0) & (ix % stride == 0)
        out[(iy[k] // stride) * ncs + ix[k] // stride] = block[k]

    return store


def scan_geometry(n: int, cfg: ScanCacheConfig) -> tuple[int, int, int]:
    """Scan side ``ns``, kept side ``nc`` and crop offset ``c0``; validated."""
    ns = int(round(n**0.5))
    if ns * ns != n:
        raise ValueError(f"the scan must be square; got {n} frames")
    nc = cfg.crop or ns
    if not 0 < nc <= ns or nc % cfg.stride:
        raise ValueError(
            f"crop {nc} must be in (0, {ns}] and a multiple of stride {cfg.stride}"
        )
    return ns, nc, (ns - nc) // 2


def descan(com: Tensor, ns: int) -> tuple[Tensor, Tensor, list[float], float]:
    """Descan plane (zero mean), its coefficients, peak-to-peak and COM rms."""
    com = com.reshape(ns, ns, 2)
    coef = plane_coefficients(com[..., 0], com[..., 1])
    plane = evaluate_plane(coef, ns)
    plane = plane - plane.mean((0, 1))
    resid = com - com.mean((0, 1)) - plane
    ptp = [float(plane[..., k].max() - plane[..., k].min()) for k in (0, 1)]
    return plane, coef, ptp, float(resid.std((0, 1)).norm())

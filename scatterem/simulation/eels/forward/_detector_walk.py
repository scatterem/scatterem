"""The slice walk of a detector-side matrix ``S2``.

A column of ``S2`` at slice ``s`` is ``T_s P T_(s+1) P ... T_(nz-1) v``: the
conjugate detector plane wave ``v`` walks from the exit surface back to ``s``.
The walk runs once for slice 0. :meth:`_DetectorWalk.peel_to` then removes the
front slices one by one with ``S_(s+1) = P^-1 (S_s / T_s)``.

``1 / T`` equals ``conj(T)`` only for ``|T| = 1``. A band-limited transmission
function has ``|T|`` from about 0.7 to 1.2, so the conjugate loses intensity
at every slice (up to 34 % after 96 coarse slices of gold).

The division is exact, but it also divides the rounding errors. They stay
small for band-limited functions. With real absorption they grow without
limit, because the walk has damped the waves that the division must restore. One
column of noise takes the same steps and measures the growth. When it is too
large, the walk starts again from the exit surface.
"""

from __future__ import annotations

from math import pi

import torch
from torch import Tensor

from scatterem.physics.propagation import _mul_kernel, _scaled_propagator, propagate
from scatterem.simulation._wave.exit_walk import _unit_transmission_slices

#: Largest accepted growth of a rounding error, relative to the matrix. The walk
#: from the exit surface has errors of 1e-5 to 1e-4 in complex64, and the matrix
#: stays close to that. Band-limited stacks seldom reach the limit.
_LARGEST_GROWTH = 8.0


def _conj_propagate(waves: Tensor, kernel: Tensor) -> Tensor:
    """Inverse Fresnel step ``ifft(fft(.) * conj(kernel))`` (kernel is even).

    ``ifft2``'s default ``norm="backward"`` applies its ``1/(MY*MX)`` as a
    SEPARATE full-stack pass after the transform: at the live
    ``r7_eels/large/image`` shape ((37, 256, 256) complex64, 18.50 MiB) the
    inverse costs 0.1757 ms against the forward's 0.1175, and the 0.0582 ms
    difference is 16.3 % of the 0.3562 ms round trip.
    :func:`~scatterem.physics.propagation.propagate` already
    deletes exactly that pass by transforming with ``norm="forward"`` and
    folding the scale into the propagator plane instead -- one pass over a
    single ``(MY, MX)`` plane, and through :func:`_scaled_propagator`'s memo
    only on the first call for a given propagator.  Its docstring records that
    the fold was deliberately kept out of ``propagator_kernel`` *because this
    function normalises its own inverse with the same kernel*; this is that
    fold, made on this side.

    The fold is taken ONLY when ``MY*MX`` is a power of two, because that is
    exactly when it is BIT-EXACT rather than merely equivalent: scaling the
    plane by ``1/(MY*MX)`` is then a lossless binary exponent shift, so
    ``x * (conj(k)/n)`` and ``(x * conj(k))/n`` round identically.  Measured at
    256 px (``n = 65536``): ``torch.equal`` True and the round trip goes
    0.3562 -> 0.2958 ms = **1.2043x**, worth 1.0405x on ``large/image`` where
    this leg is 23 % of the row.  At 192 px (``n = 36864 = 2**12 * 9``) the same
    fold is worth more still (1.3049x) but moves the result by 2.3e-7 of peak,
    which this target's sha256 digest gate would -- correctly -- refuse, so the
    shipped out-of-place spelling is kept there.  It is also kept for the
    autograd path, where ``_mul_kernel``'s in-place write would clobber a value
    the graph needs.
    """
    n = int(waves.shape[-2]) * int(waves.shape[-1])
    if n & (n - 1) == 0 and not (
        kernel.requires_grad or (torch.is_grad_enabled() and waves.requires_grad)
    ):
        return torch.fft.ifft2(
            _mul_kernel(
                torch.fft.fft2(waves, dim=(-2, -1)),
                _scaled_propagator(kernel, n).conj(),
            ),
            dim=(-2, -1),
            norm="forward",
        )
    return torch.fft.ifft2(
        torch.fft.fft2(waves, dim=(-2, -1)) * kernel.conj(), dim=(-2, -1)
    )


class _DetectorWalk:
    """Build ``S`` from the exit surface and remove front slices from it.

    The host class sets ``transmissions``, ``kernel``, ``ny`` and ``nx``, and
    calls :meth:`_init_walk`.
    """

    transmissions: Tensor
    kernel: Tensor
    ny: int
    nx: int
    S: Tensor
    _start: int
    _noise: Tensor | None

    def _init_walk(self, beams: Tensor) -> None:
        """Walk the conjugate plane waves of the signed ``beams`` to slice 0."""
        self._walk_beams = beams.to(self.transmissions.device, torch.float64)
        # A slice whose transmission function is exactly ``1 + 0j`` has an
        # identity multiply, so both walks skip it -- bit-identically, and the
        # multiply is a full out-of-place pass over the stack. The propagation is
        # *not* skipped: composing two Fresnel kernels is not the same float as
        # applying them either side of an FFT round trip.
        self._unit_slices = _unit_transmission_slices(self.transmissions)
        modulus = self.transmissions.detach().abs()
        rounding = 16 * torch.finfo(modulus.dtype).eps
        self._pure_phase = bool((modulus - 1).abs().max() <= rounding)
        self.S = self._from_exit(0)
        self._start = 0
        self._reset_noise()

    def _from_exit(self, start: int) -> Tensor:
        """Transpose multislice from the exit surface back to slice ``start``.

        It is the adjoint of ``forward_exit``: transmit at every slice, propagate
        between, in reverse slice order.
        """
        T, ny, nx = self.transmissions, self.ny, self.nx
        ry = torch.arange(ny, device=T.device, dtype=torch.float64).view(1, ny, 1)
        rx = torch.arange(nx, device=T.device, dtype=torch.float64).view(1, 1, nx)
        gy, gx = self._walk_beams[:, 0], self._walk_beams[:, 1]
        # Conjugate plane waves e_d*(r) = exp(-2pi i g_d . r / N).
        u = torch.exp(
            -2j * pi * (gy[:, None, None] * ry / ny + gx[:, None, None] * rx / nx)
        ).to(T.dtype)
        for j in range(T.shape[0] - 1, start - 1, -1):
            if not self._unit_slices[j]:
                u = u * T[j]
            if j > start:
                u = propagate(u, self.kernel)
        return u

    def _reset_noise(self) -> None:
        """Start a new noise column; its growth is 1 relative to ``S``."""
        self._noise = None
        if self._pure_phase:  # every step is unitary: nothing can grow
            return
        T = self.transmissions
        rng = torch.Generator(device=T.device).manual_seed(0)
        self._noise = torch.randn(
            1, self.ny, self.nx, dtype=T.dtype, device=T.device, generator=rng
        )
        self._noise_scale = self._noise_over_matrix()

    def _noise_over_matrix(self) -> float:
        """Norm of the noise column over the norm of the matrix."""
        noise, matrix = self._noise, self.S.detach()
        assert noise is not None
        return float(torch.linalg.vector_norm(noise) / torch.linalg.vector_norm(matrix))

    def _peel_slice(self, waves: Tensor, j: int) -> Tensor:
        """Remove slice ``j`` from the front of ``waves``."""
        if not self._unit_slices[j]:
            T = self.transmissions[j]
            waves = waves * (T.conj() if self._pure_phase else 1 / T)
        return _conj_propagate(waves, self.kernel)

    def peel_to(self, start: int) -> None:
        """Advance the start slice to ``start`` (remove front slices, reused S2).

        Parameters
        ----------
        start : int
            Target starting slice index; must be >= the current start slice, since
            slices already peeled off cannot be restored.
        """
        for j in range(self._start, start):
            self.S = self._peel_slice(self.S, j)
            if self._noise is None:
                continue
            with torch.no_grad():
                self._noise = self._peel_slice(self._noise, j)
            growth = self._noise_over_matrix() / self._noise_scale
            # Written so that NaN (an opaque pixel, T = 0) also starts a new walk.
            if not growth <= _LARGEST_GROWTH:
                self.S = self.S.new_empty(0)  # free it before the new walk
                self.S = self._from_exit(start)
                self._reset_noise()
                break
        self._start = start

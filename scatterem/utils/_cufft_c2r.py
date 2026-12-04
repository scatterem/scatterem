"""A cuFFT C2R along dim 0 that consumes its input, for callers that own it.

Private. Lazily imported: ``import scatterem`` never loads cuFFT through
here. The caller is
:func:`scatterem.reconstruction.crystallography.acom._matching_math.correlate_coefficients_gbz`;
the row ``irfft_c2r_dim0`` in :mod:`scatterem.utils._backends`
chooses this path or ``torch.fft.irfft``.

Why this exists
---------------
cuFFT's complex-to-real transforms overwrite their input, so ATen's
``_fft_c2r_cufft`` clones the input before it executes the plan (pytorch
gh-34551). A caller that built the half spectrum itself and never reads it
again pays for that clone: one extra read and write of the spectrum and one
extra allocation of its size. In the ACOM match the input of each correlogram
``irfft`` is a dead ``bmm`` result.

:func:`irfft_dim0_consume` executes one strided 1-D C2R plan on the
``libcufft`` that torch has loaded, on torch's current stream, with the
workspace from torch's caching allocator, as ATen does, but without the
clone. It is ``torch.equal`` to
``torch.fft.irfft(x, n=n, dim=0, norm="forward")``.

Contract: after a call, the contents of the input are UNDEFINED.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import threading
from collections import OrderedDict

import torch

__all__ = [
    "CALLS",
    "MIN_NUMEL",
    "irfft_dim0_consume",
    "irfft_dim0_supported",
    "libcufft_loads",
]

#: ``[ran]``: a host-side counter only, so a test can prove that the direct
#: path ran rather than infer it from a timing.
CALLS = [0]

#: Smallest output count ``n * prod(x.shape[1:])`` that takes the direct
#: path. Below it the transform is host-bound and the ctypes dispatch (about
#: 8 us) costs more than the clone saves (RTX A6000).
MIN_NUMEL = 1 << 21

_CUFFT_C2R = 0x2C
_MAX_PLANS = 8

_lib: ctypes.CDLL | None = None
_lib_failed = False
_lock = threading.Lock()
#: ``(device index, "dim0", n, m) -> (handle, workspace bytes)``, LRU.
_plans: OrderedDict[tuple, tuple[int, int]] = OrderedDict()


def _open() -> ctypes.CDLL | None:
    """Open the ``libcufft`` that torch uses, or return None.

    ``dlopen`` by soname returns the copy that the process already mapped
    (torch's CUDA libraries load it), so the plan runs the library that
    ``torch.fft`` runs. The wheel path is only a fallback.
    """
    try:
        return ctypes.CDLL("libcufft.so.11")
    except OSError:
        pass
    try:
        # By name, so that pyright reads the same in the CPU environment of
        # record (no nvidia.cufft) and in a CUDA venv (with it).
        _nc = importlib.import_module("nvidia.cufft")
        base = os.path.dirname(str(_nc.__file__))
        return ctypes.CDLL(os.path.join(base, "lib", "libcufft.so.11"))
    except (ImportError, OSError, TypeError):
        return None


def _load() -> ctypes.CDLL | None:
    """The ``libcufft`` with the argument types set; None if it does not load."""
    global _lib, _lib_failed
    if _lib is not None or _lib_failed:
        return _lib
    lib = _open()
    if lib is None:
        _lib_failed = True
        return None
    ll = ctypes.c_longlong
    lib.cufftCreate.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cufftSetAutoAllocation.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.cufftMakePlanMany64.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ll),
        ctypes.POINTER(ll),
        ll,
        ll,
        ctypes.POINTER(ll),
        ll,
        ll,
        ctypes.c_int,
        ll,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.cufftSetStream.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.cufftSetWorkArea.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.cufftExecC2R.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.cufftDestroy.argtypes = [ctypes.c_int]
    _lib = lib
    return lib


def libcufft_loads() -> bool:
    """Whether ``libcufft`` loads (the row's ``available`` predicate).

    Returns
    -------
    bool
        True when CUDA is available and the library opens.
    """
    return torch.cuda.is_available() and _load() is not None


def irfft_dim0_supported(x: torch.Tensor, n: int) -> bool:
    """Whether :func:`irfft_dim0_consume` may run (row ``irfft_c2r_dim0``).

    Parameters
    ----------
    x : torch.Tensor
        The half spectrum, ``(n//2+1, *rest)``.
    n : int
        The output length along dim 0.

    Returns
    -------
    bool
        True for an eager call (no ``torch.compile`` trace, no CUDA-graph
        capture) on a contiguous CUDA complex64 tensor with at least two
        dimensions and no autograd, with ``x.shape[0] == n//2+1`` and an
        output count ``n * prod(rest)`` of at least :data:`MIN_NUMEL`.
    """
    n = int(n)
    return (
        x.is_cuda
        and x.dtype == torch.complex64
        and x.ndim >= 2
        and not x.requires_grad
        and x.is_contiguous()
        and n >= 1
        and int(x.shape[0]) == n // 2 + 1
        and n * int(x[0].numel()) >= MIN_NUMEL
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    )


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"cuFFT {what} failed with status {rc}")


def _plan_dim0(lib: ctypes.CDLL, device: torch.device, n: int, m: int) -> tuple:
    """Return ``(handle, workspace bytes)`` of the strided 1-D C2R plan.

    The ``(n//2+1, m)`` input and the ``(n, m)`` output are row-major, so the
    transform runs along stride ``m`` with distance 1 between the ``m``
    batches. The plan is built on a cache miss.
    """
    key = (device.index, "dim0", n, m)
    hit = _plans.get(key)
    if hit is not None:
        _plans.move_to_end(key)
        return hit
    ll = ctypes.c_longlong
    dims, inembed, onembed = (ll * 1)(n), (ll * 1)(n // 2 + 1), (ll * 1)(n)
    handle = ctypes.c_int()
    _check(lib.cufftCreate(ctypes.byref(handle)), "cufftCreate")
    try:
        # The workspace comes from torch's allocator per call, as in ATen.
        _check(lib.cufftSetAutoAllocation(handle.value, 0), "cufftSetAutoAllocation")
        ws = ctypes.c_size_t()
        geometry = (1, dims, inembed, m, 1, onembed, m, 1, _CUFFT_C2R, m)
        _check(
            lib.cufftMakePlanMany64(handle.value, *geometry, ctypes.byref(ws)),
            "cufftMakePlanMany64",
        )
    except Exception:
        lib.cufftDestroy(handle.value)
        raise
    _plans[key] = (handle.value, int(ws.value))
    while len(_plans) > _MAX_PLANS:
        (dev_idx, *_), (old, _ws) = _plans.popitem(last=False)
        # A plan owns device state (twiddles) that a queued launch may read.
        torch.cuda.synchronize(dev_idx)
        lib.cufftDestroy(old)
    return _plans[key]


def irfft_dim0_consume(x: torch.Tensor, n: int) -> torch.Tensor:
    """``torch.fft.irfft(x, n=n, dim=0, norm="forward")``, without the input clone.

    The call overwrites ``x``. Call it only where
    :func:`irfft_dim0_supported` accepts ``x`` and :func:`libcufft_loads` is
    true (the row ``irfft_c2r_dim0`` checks both).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(n//2+1, *rest)`` complex64 half spectrum on CUDA.
        Consumed: its contents are undefined after the call.
    n : int
        The output length along dim 0.

    Returns
    -------
    torch.Tensor
        A new ``(n, *rest)`` float32 tensor. One strided 1-D C2R plan covers
        the ``prod(rest)`` columns.
    """
    n = int(n)
    m = int(x[0].numel())
    lib = _load()
    if lib is None:
        raise RuntimeError("libcufft did not load")
    with torch.cuda.device(x.device):
        out = torch.empty((n, *x.shape[1:]), dtype=torch.float32, device=x.device)
        stream = torch.cuda.current_stream(x.device)
        with _lock:
            handle, ws_bytes = _plan_dim0(lib, x.device, n, m)
            work = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=x.device)
            _check(lib.cufftSetStream(handle, stream.cuda_stream), "cufftSetStream")
            _check(lib.cufftSetWorkArea(handle, work.data_ptr()), "cufftSetWorkArea")
            _check(
                lib.cufftExecC2R(handle, x.data_ptr(), out.data_ptr()), "cufftExecC2R"
            )
        # ``work`` is released here. The caching allocator is stream-ordered,
        # so the block is not given out again before the launch on ``stream``
        # completes: the lifetime ATen gives its own cuFFT workspace.
    CALLS[0] += 1
    return out

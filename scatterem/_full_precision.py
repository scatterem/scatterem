"""Float32 GEMMs that ignore the process-wide matmul precision.

Any program that calls :func:`scatterem.configure` runs at
``torch.set_float32_matmul_precision("medium")``. Under "medium" a float32 (or complex64) GEMM
may round its inputs to TF32 or bfloat16 -- about three significant digits --
depending on the hardware and on the kernel cuBLAS or oneDNN picks for the shape.
That is the intended trade for the large physics GEMMs; it is wrong for GEMMs
that compute GEOMETRY (rotations, reciprocal-lattice vectors in the lab frame,
beam columns, scan positions), whose result would then depend on whether it was
computed inside a fit or outside, and on the GPU it ran on.

The helpers here run such a GEMM at "highest", and its backward too: the
autograd nodes the forward records get a pre-hook that switches to "highest" and
a post-hook that restores the setting, so the backward runs the very kernels
plain autograd runs, saves nothing extra and recomputes nothing. At "highest"
the helpers are the plain torch call, bit for bit, forward and backward.

The setting is process-wide, and the autograd engine runs CPU and CUDA nodes on
different threads, so entries are counted under a lock: the first saves the
setting and switches, the last restores it. Limits: a double backward
(``create_graph=True``) records new nodes that are not hooked, so second-order
products follow the process precision; an unhooked node that runs while a hooked
one does (another device's thread) runs at "highest" too; a backward node that
raises skips its post-hook, which leaves "highest" set until the next entry finds
the setting moved (a fit restores its own on an exception); a precision set
between a pre- and its post-hook is overwritten; autocast is not disabled (no
scatterem fit uses it).
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from scatterem._configure import _matmul_state, _restore_records

__all__ = [
    "full_precision",
    "full_precision_call",
    "full_precision_einsum",
    "full_precision_matmul",
]

_REDUCIBLE = (torch.float32, torch.complex64)


_LOCK = threading.Lock()
_HELD: dict = {"depth": 0, "state": None}


def _enter() -> None:
    """Switch to "highest" (or count one more holder of it)."""
    with _LOCK:
        if _HELD["depth"] and _matmul_state()[0] != "highest":
            # An exit was skipped (a backward node raised) and the setting has
            # moved since: start the count over from the setting as it is now.
            _HELD["depth"] = 0
        if _HELD["depth"] == 0:
            state = _matmul_state()
            _HELD["state"] = None if state[0] == "highest" else state
            if _HELD["state"] is not None:
                torch.set_float32_matmul_precision("highest")
        _HELD["depth"] += 1


def _exit() -> None:
    """Drop one holder; the last one restores the saved setting."""
    with _LOCK:
        if _HELD["depth"] == 0:
            return
        _HELD["depth"] -= 1
        if _HELD["depth"] == 0:
            state, _HELD["state"] = _HELD["state"], None
            _restore(state)


def _restore(state: tuple[str | None, str | None, str | None] | None) -> None:
    # None: the first holder found "highest" and switched nothing. A state torch
    # could not report (the legacy ``allow_tf32`` flag was written) gets its two
    # backend records back, which carry the numerics, rather than leave the
    # process at "highest" for good (``_configure._restore_records``).
    if state is not None:
        _restore_records(state)


@contextlib.contextmanager
def full_precision() -> Iterator[None]:
    """Run the block with float32 matmuls at ``"highest"``, then restore.

    Every record torch keeps of the precision is restored exactly
    (:func:`scatterem._configure._matmul_state`). Process-wide, like the setting
    itself: do not use it from concurrent threads. Gradients of what the block
    computes are NOT covered; use :func:`full_precision_call` for those.

    Yields
    ------
    None
    """
    _enter()
    try:
        yield
    finally:
        _exit()


def _pre_hook(_grad_outputs) -> None:
    _enter()


def _post_hook(_grad_inputs, _grad_outputs) -> None:
    _exit()


def _hook_backward(out: Tensor, inputs: tuple[Tensor, ...]) -> None:
    """Run every autograd node between ``out`` and ``inputs`` at "highest"."""
    # Keyed by id with the node held as the value: a node's Python wrapper can be
    # freed and its id reused by another while the walk runs.
    stop = {id(t.grad_fn): t.grad_fn for t in inputs if t.grad_fn is not None}
    seen: dict[int, object] = {}
    todo = [out.grad_fn]
    while todo:
        node = todo.pop()
        if node is None or id(node) in seen or id(node) in stop:
            continue
        seen[id(node)] = node
        if type(node).__name__ == "AccumulateGrad":  # a leaf input
            continue
        node.register_prehook(_pre_hook)
        node.register_hook(_post_hook)
        todo.extend(next_node for next_node, _ in node.next_functions)


def full_precision_call(fn: Callable[..., Tensor], *tensors: Tensor) -> Tensor:
    """``fn(*tensors)`` at ``"highest"`` float32 matmul precision, with its gradient.

    For a function whose forward or backward runs GEMMs (``torch.linalg.inv``
    differentiates with two). The forward runs inside :func:`full_precision`;
    when autograd records it, each node it records runs its backward at
    "highest" too. Operands that are neither float32 nor complex64 take the
    plain call.

    Parameters
    ----------
    fn : callable
        Differentiable function of the tensors, returning one tensor.
    *tensors : Tensor
        Its arguments.

    Returns
    -------
    Tensor
        ``fn(*tensors)``, bit-identical to it at "highest", whatever the
        precision; so is its gradient.
    """
    if not any(t.dtype in _REDUCIBLE for t in tensors):
        return fn(*tensors)
    with full_precision():
        out = fn(*tensors)
    if out.grad_fn is not None:
        _hook_backward(out, tensors)
    return out


def full_precision_matmul(a: Tensor, b: Tensor) -> Tensor:
    """``a @ b`` at ``"highest"`` float32 matmul precision, forward and backward.

    Parameters
    ----------
    a, b : Tensor
        Operands, any shapes ``torch.matmul`` accepts.

    Returns
    -------
    Tensor
        ``a @ b``, bit-identical to it at "highest", whatever the precision.
    """
    return full_precision_call(torch.matmul, a, b)


def full_precision_einsum(equation: str, *operands: Tensor) -> Tensor:
    """``torch.einsum`` at ``"highest"`` float32 matmul precision.

    Forward and backward; the result keeps the memory layout ``torch.einsum``
    gives it.

    Parameters
    ----------
    equation : str
        The einsum equation.
    *operands : Tensor
        Its operands.

    Returns
    -------
    Tensor
        ``torch.einsum(equation, *operands)``, bit-identical to it at "highest",
        whatever the precision.
    """

    def fn(*ops: Tensor) -> Tensor:
        return torch.einsum(equation, *ops)

    return full_precision_call(fn, *operands)

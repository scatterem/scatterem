"""Scalar argument checks shared by the ACOM modules.

Each public function keeps the error wording its callers have always raised
(tests match on it); they differ only in that wording and in whether a
``bool`` or a non-real value is rejected before the range check.
"""

from __future__ import annotations

import math
from numbers import Real


def _in_range(value: float, *, allow_zero: bool) -> bool:
    """Whether ``value`` is finite and positive (or zero, when allowed)."""
    return math.isfinite(value) and (value >= 0.0 if allow_zero else value > 0.0)


def finite_scalar(
    name: str, value: float, *, allow_zero: bool = False, strict_type: bool = False
) -> float:
    """Return ``float(value)``; raise "must be finite and positive|nonnegative".

    With ``strict_type`` a ``bool`` or non-real value raises the same error
    instead of being converted.
    """
    if strict_type and (not isinstance(value, Real) or isinstance(value, bool)):
        ok = False
    else:
        value = float(value)
        ok = _in_range(value, allow_zero=allow_zero)
    if not ok:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return float(value)


def positive_number(name: str, value: float) -> float:
    """Return ``float(value)``; raise "must be a positive finite number, got ..."."""
    value = float(value)
    if not _in_range(value, allow_zero=False):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def positive_and_finite(name: str, value: float) -> float:
    """Return ``float(value)``; raise "must be positive and finite", bools too."""
    if isinstance(value, bool) or not _in_range(value, allow_zero=False):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def positive_int(name: str, value: int) -> int:
    """Return ``value``; raise "must be a positive integer" unless an int >= 1."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def positive_pair(name: str, value: float | tuple[float, float]) -> tuple[float, float]:
    """Return one value or a pair as two floats, each positive and finite."""
    values = (value, value) if isinstance(value, int | float) else tuple(value)
    if len(values) != 2 or any(not _in_range(v, allow_zero=False) for v in values):
        raise ValueError(f"{name} must contain one or two positive finite values")
    return float(values[0]), float(values[1])

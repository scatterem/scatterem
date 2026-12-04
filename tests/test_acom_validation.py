"""The shared ACOM scalar checks keep each caller's wording."""

import math

import pytest

from scatterem.reconstruction.crystallography.acom import _validation as v


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_finite_scalar_rejects_non_positive_and_non_finite(bad) -> None:
    with pytest.raises(ValueError, match=r"^lr must be finite and positive$"):
        v.finite_scalar("lr", bad)


def test_finite_scalar_allow_zero_and_strict_type() -> None:
    assert v.finite_scalar("x", 0, allow_zero=True) == 0.0
    assert v.finite_scalar("x", True) == 1.0  # converted unless strict
    with pytest.raises(ValueError, match=r"^x must be finite and nonnegative$"):
        v.finite_scalar("x", -1e-9, allow_zero=True)
    for bad in (True, "1.0", None):
        with pytest.raises(ValueError, match=r"^x must be finite and positive$"):
            v.finite_scalar("x", bad, strict_type=True)
    assert v.finite_scalar("x", 2, strict_type=True) == 2.0


def test_positive_number_names_the_value() -> None:
    assert v.positive_number("tol", 3) == 3.0
    with pytest.raises(ValueError, match=r"tol must be a positive finite number, got"):
        v.positive_number("tol", math.inf)


def test_positive_and_finite_rejects_bool() -> None:
    assert v.positive_and_finite("tolerance", 0.5) == 0.5
    with pytest.raises(ValueError, match=r"^tolerance must be positive and finite$"):
        v.positive_and_finite("tolerance", True)
    with pytest.raises(ValueError, match="positive and finite"):
        v.positive_and_finite("tolerance", math.nan)


@pytest.mark.parametrize("bad", [0, -2, True, 1.5, "3"])
def test_positive_int(bad) -> None:
    with pytest.raises(ValueError, match=r"^k must be a positive integer$"):
        v.positive_int("k", bad)
    assert v.positive_int("k", 4) == 4


def test_positive_pair() -> None:
    assert v.positive_pair("q", 0.5) == (0.5, 0.5)
    assert v.positive_pair("q", (0.25, 2)) == (0.25, 2.0)
    for bad in ((1.0,), (1.0, 0.0), (1.0, math.inf), (1.0, 2.0, 3.0)):
        with pytest.raises(ValueError, match="one or two positive finite values"):
            v.positive_pair("q", bad)

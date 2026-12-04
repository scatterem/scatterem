"""Student-t(4) and normal log density, cdf and survival function match SciPy."""

import math
from collections.abc import Callable
from typing import Any

import pytest
import scipy.stats
import torch
from torch import Tensor

from scatterem.reconstruction.crystallography.acom._tdist import t_cdf, t_logpdf, t_sf

# The float64 SciPy normal reference underflows beyond |z| = 37.
NORMAL_TAIL_LIMIT = 37.0
T4_TAIL_LIMIT = 1e3
# The normal density underflows float32 beyond |z| = 13, so its gradient is
# positive only up to |z| = 10. The t(4) density stays representable to 100.
NORMAL_GRAD_LIMIT = 10.0
T4_GRAD_LIMIT = 100.0


def _reference(nu: float) -> Any:
    return scipy.stats.norm if math.isinf(nu) else scipy.stats.t(nu)


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_t_matches_scipy(nu: float) -> None:
    z = torch.linspace(-6, 6, 25, dtype=torch.float64)
    ref = _reference(nu)
    assert torch.allclose(
        t_logpdf(z, nu),
        torch.as_tensor(ref.logpdf(z.numpy())),
        rtol=0,
        atol=1e-12,
    )
    assert torch.allclose(
        t_cdf(z, nu), torch.as_tensor(ref.cdf(z.numpy())), rtol=0, atol=1e-12
    )
    assert torch.allclose(
        t_sf(z, nu), torch.as_tensor(ref.sf(z.numpy())), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_tails_match_scipy_in_relative_error(nu: float) -> None:
    limit = NORMAL_TAIL_LIMIT if math.isinf(nu) else T4_TAIL_LIMIT
    m = torch.logspace(math.log10(6.0), math.log10(limit), 400, dtype=torch.float64)
    ref = _reference(nu)
    lower = torch.as_tensor(ref.cdf((-m).numpy()))
    upper = torch.as_tensor(ref.sf(m.numpy()))
    assert (((t_cdf(-m, nu) - lower).abs() / lower).max()) < 1e-6
    assert (((t_sf(m, nu) - upper).abs() / upper).max()) < 1e-6


def test_t_cdf_is_monotone_and_differentiable() -> None:
    z = torch.linspace(-8, 8, 101, requires_grad=True)
    c = t_cdf(z, 4.0)
    c.sum().backward()
    assert (c[1:] > c[:-1]).all()
    assert torch.isfinite(z.grad).all() and (z.grad > 0).all()


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_float32_tails_stay_in_unit_interval(nu: float) -> None:
    z = torch.linspace(-1e4, 1e4, 200001, dtype=torch.float32, requires_grad=True)
    c = t_cdf(z, nu)
    c.sum().backward()
    s = t_sf(z.detach(), nu)
    assert ((c >= 0) & (c <= 1)).all()
    assert ((s >= 0) & (s <= 1)).all()


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_float32_cdf_and_sf_are_monotone(nu: float) -> None:
    z = torch.linspace(-1e4, 1e4, 200001, dtype=torch.float32)
    c = t_cdf(z, nu)
    s = t_sf(z, nu)
    dc = c[1:] - c[:-1]
    ds = s[1:] - s[:-1]
    assert (dc >= 0).all() and (ds <= 0).all()
    # Near 1, float32 steps are coarser than the true step, so equal neighbours
    # are expected there. Strict steps are checked where float32 resolves them:
    # both cdf values below 0.5, and both sf values below 0.5. Zeros may repeat.
    lower = c[1:] < 0.5
    assert ((dc > 0) | (c[1:] == 0))[lower].all()
    upper = s[:-1] < 0.5
    assert ((ds < 0) | (s[:-1] == 0))[upper].all()


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_float32_gradient_is_the_density(nu: float) -> None:
    z = torch.linspace(-1e4, 1e4, 200001, dtype=torch.float32, requires_grad=True)
    t_cdf(z, nu).sum().backward()
    g = z.grad
    assert torch.isfinite(g).all() and (g >= 0).all()
    limit = NORMAL_GRAD_LIMIT if math.isinf(nu) else T4_GRAD_LIMIT
    inner = z.detach().abs() <= limit
    assert (g[inner] > 0).all()
    density = torch.exp(t_logpdf(z.detach()[inner], nu))
    assert torch.allclose(g[inner], density, rtol=1e-5, atol=0)


@pytest.mark.parametrize("nu", [4.0, math.inf])
def test_derivative_at_zero_is_the_density(nu: float) -> None:
    zero = torch.zeros(1, dtype=torch.float64)
    density = math.exp(float(t_logpdf(zero, nu)))
    for fn, sign in [(t_cdf, 1.0), (t_sf, -1.0)]:
        z = zero.clone().requires_grad_()
        fn(z, nu).sum().backward()
        assert float(z.grad) == pytest.approx(sign * density, rel=1e-12)


@pytest.mark.parametrize("nu", [4.0, math.inf])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_keeps_shape_and_dtype(nu: float, dtype: torch.dtype) -> None:
    z = torch.linspace(-3, 3, 15, dtype=dtype).reshape(3, 5)
    for out in (t_logpdf(z, nu), t_cdf(z, nu), t_sf(z, nu)):
        assert out.shape == z.shape and out.dtype == dtype


@pytest.mark.parametrize("fn", [t_logpdf, t_cdf, t_sf])
def test_unsupported_nu_raises(fn: Callable[[Tensor, float], Tensor]) -> None:
    with pytest.raises(ValueError, match="nu"):
        fn(torch.zeros(1), 3.0)

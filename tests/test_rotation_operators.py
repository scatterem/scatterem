"""TESTS A: discrete curl and divergence.

Oracles: analytic fields, a convergence rate, the rotation identities derived
from the definitions, and a loop over the batch.
"""

import math

import numpy as np
import pytest
import torch

from scatterem.data.calibration._rotation_solver import curl_2d, divergence_2d


def soft_test_field(shape, seed, corr=3.0):
    """Two smooth random components: white noise low-passed by a Gaussian."""
    rng = np.random.default_rng(seed)
    k0 = np.fft.fftfreq(shape[0])[:, None]
    k1 = np.fft.fftfreq(shape[1])[None, :]
    w = np.exp(-2 * np.pi**2 * corr**2 * (k0**2 + k1**2))
    out = [
        np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * w).real for _ in range(2)
    ]
    return out[0], out[1]


def np_rotate(fx, fy, angle_in_deg):
    t = math.radians(angle_in_deg)
    return math.cos(t) * fx - math.sin(t) * fy, math.sin(t) * fx + math.cos(t) * fy


# A.1 -------------------------------------------------------------------------


def _linear(m, shape, step):
    x = np.arange(shape[0])[:, None] * step[0] * np.ones(shape)
    y = np.arange(shape[1])[None, :] * step[1] * np.ones(shape)
    return m[0, 0] * x + m[0, 1] * y, m[1, 0] * x + m[1, 1] * y


def test_linear_field_curl_and_divergence_are_exact():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((2, 2))
    step = (0.5, 2.0)
    fx, fy = _linear(m, (7, 5), step)
    fx, fy = torch.tensor(fx), torch.tensor(fy)
    curl = curl_2d(fx, fy, scan_spacing=step).numpy()
    div = divergence_2d(fx, fy, scan_spacing=step).numpy()
    np.testing.assert_allclose(curl, m[1, 0] - m[0, 1], atol=1e-12)
    np.testing.assert_allclose(div, m[0, 0] + m[1, 1], atol=1e-12)
    # Negative control: the transposed matrix has the opposite curl.
    assert not np.allclose(curl, m[0, 1] - m[1, 0], atol=1e-6)


# A.2 -------------------------------------------------------------------------


def _analytic_gradient(h, alpha=0.7, beta=0.45, length=12.0, rotational=False):
    n = round(length / h) + 1
    x = np.arange(n)[:, None] * h * np.ones((n, n))
    y = np.arange(n)[None, :] * h * np.ones((n, n))
    fx = alpha * np.cos(alpha * x) * np.cos(beta * y)
    fy = -beta * np.sin(alpha * x) * np.sin(beta * y)
    if rotational:
        fx, fy = fx - y, fy + x
    return torch.tensor(fx), torch.tensor(fy)


def test_gradient_field_curl_converges_at_second_order():
    errs = []
    for h in (0.4, 0.2, 0.1):
        fx, fy = _analytic_gradient(h)
        errs.append(float(curl_2d(fx, fy, scan_spacing=h).abs().max()))
    assert errs[0] / errs[1] >= 3.0
    assert errs[1] / errs[2] >= 3.0
    # Negative control: a rotational part (-y, x) has curl 2 at every h.
    fx, fy = _analytic_gradient(0.1, rotational=True)
    np.testing.assert_allclose(
        curl_2d(fx, fy, scan_spacing=0.1).numpy(), 2.0, atol=1e-2
    )


# A.3 -------------------------------------------------------------------------


def test_rotation_covariance_of_curl_and_divergence():
    """curl(R f) = cos θ curl f + sin θ div f; div(R f) = cos θ div f − sin θ curl f.

    This identity is the basis of the closed-form objective, so it is the
    symmetry worth checking.
    """
    fx, fy = soft_test_field((23, 31), seed=2)
    theta = 37.9
    t = math.radians(theta)
    rx, ry = np_rotate(fx, fy, theta)
    k = curl_2d(torch.tensor(fx), torch.tensor(fy)).numpy()
    d = divergence_2d(torch.tensor(fx), torch.tensor(fy)).numpy()
    kr = curl_2d(torch.tensor(rx), torch.tensor(ry)).numpy()
    dr = divergence_2d(torch.tensor(rx), torch.tensor(ry)).numpy()
    np.testing.assert_allclose(kr, math.cos(t) * k + math.sin(t) * d, atol=1e-12)
    np.testing.assert_allclose(dr, math.cos(t) * d - math.sin(t) * k, atol=1e-12)
    # Negative control: the opposite sense of rotation does not match.
    assert not np.allclose(kr, math.cos(t) * k - math.sin(t) * d, atol=1e-6)


# A.4 -------------------------------------------------------------------------


def test_batch_axes_equal_a_loop():
    rng = np.random.default_rng(3)
    fx = torch.tensor(rng.standard_normal((3, 2, 9, 6)))
    fy = torch.tensor(rng.standard_normal((3, 2, 9, 6)))
    for op in (curl_2d, divergence_2d):
        batch = op(fx, fy, scan_spacing=(0.3, 1.7))
        for i in range(3):
            for j in range(2):
                assert torch.equal(
                    batch[i, j], op(fx[i, j], fy[i, j], scan_spacing=(0.3, 1.7))
                )


# A.5 -------------------------------------------------------------------------


def test_output_shape_dtype_and_smallest_field():
    fx = torch.zeros((8, 5), dtype=torch.float32)
    assert curl_2d(fx, fx).shape == (7, 4)
    assert divergence_2d(fx, fx).dtype == torch.float32
    small = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64)
    assert curl_2d(small, small).shape == (1, 1)
    # f = (y, 0) on the 2 x 2 grid: curl = -1.
    fxs = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    assert float(curl_2d(fxs, torch.zeros_like(fxs))) == -1.0


@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (5,)])
def test_too_small_fields_raise(shape):
    f = torch.zeros(shape)
    with pytest.raises(ValueError):
        curl_2d(f, f)
    with pytest.raises(ValueError):
        divergence_2d(f, f)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        curl_2d(torch.zeros((4, 4)), torch.zeros((4, 5)))
    with pytest.raises(ValueError):
        curl_2d(
            torch.zeros((4, 4), dtype=torch.int64),
            torch.zeros((4, 4), dtype=torch.int64),
        )
    with pytest.raises(ValueError):
        curl_2d(torch.zeros((4, 4)), torch.zeros((4, 4)), scan_spacing=(1.0, -1.0))

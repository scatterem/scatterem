"""The batched NNLS must not raise on a rank-deficient system.

Found by running the mixture refinement on the real AuAgPd
peak lists: ``torch.linalg.solve`` raised ``The solver failed because the
input matrix is singular`` on batch element 824 of 8,866. Two components
that predict the same peaks give identical Gram columns, and the ridge was
``1e-7`` relative -- at float32 epsilon, so it does not restore rank.
"""

import torch

from scatterem.reconstruction.crystallography.acom.phase import _nnls_exhaustive


def test_duplicate_columns_do_not_raise() -> None:
    a = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [0.5, 0.5]]])  # identical columns
    y = torch.tensor([[1.0, 2.0, 0.5]])
    weights, residual = _nnls_exhaustive(a, y)
    assert weights.shape == (1, 2)
    assert torch.isfinite(weights).all()
    assert float(residual) >= 0.0
    assert torch.isfinite(residual).all()
    assert (weights >= 0).all()


def test_an_all_zero_system_is_handled() -> None:
    a = torch.zeros(2, 5, 3)
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    weights, residual = _nnls_exhaustive(a, y)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights, torch.zeros_like(weights))
    assert float(residual[0]) == 1.0


def test_a_well_posed_system_is_still_solved_exactly() -> None:
    a = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]])
    y = torch.tensor([[3.0, 4.0, 0.0]])
    weights, residual = _nnls_exhaustive(a, y)
    torch.testing.assert_close(
        weights, torch.tensor([[3.0, 4.0]]), rtol=1e-4, atol=1e-4
    )
    assert float(residual) < 1e-4


def test_the_negative_branch_is_still_clipped() -> None:
    """A component the data does not support must come out at zero."""
    a = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    y = torch.tensor([[2.0, -3.0]])  # the second column would want w < 0
    weights, _ = _nnls_exhaustive(a, y)
    assert (weights >= 0).all()
    assert float(weights[0, 0]) > 1.0

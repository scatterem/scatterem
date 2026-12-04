"""py4DSTEM orientation conventions, pinned by an absolute test.

py4DSTEM's ``orientation.matrix`` has to be TRANSPOSED to be read as
scatterem's crystal-to-lab rotation. That was established the hard way in
both head-to-head comparisons and recorded only in their READMEs, so it is
pinned here the same way it was found: by predicting reflections and asking
which reading explains the measured peaks.
"""

import pytest
import torch
from test_acom_match import WAVELENGTH, _gold_phase, _synthetic_table

from scatterem.reconstruction.crystallography.acom.interop import (
    py4dstem_matrix_to_quaternion,
    quaternion_to_py4dstem_matrix,
)
from scatterem.reconstruction.crystallography.acom.template import excitation_error
from scatterem.rotation import quaternion
from scatterem.rotation.sampling import random_quaternions


def _explains(table, phase, quats, *, tol=0.05, s_cut=0.05):
    """Fraction of predicted spots that land on a measured peak."""
    rot = quaternion.to_matrix(quats.double())
    g_beam = torch.einsum("bij,mj->bmi", rot, phase.g.double())
    keep = excitation_error(g_beam, WAVELENGTH).abs() < s_cut
    spots = torch.stack([g_beam[..., 1], g_beam[..., 0]], dim=-1)
    hit = total = 0
    for b in range(len(quats)):
        i0, i1 = int(table.offsets[b]), int(table.offsets[b + 1])
        measured = table.qdet[i0:i1].double()
        predicted = spots[b][keep[b]]
        total += len(predicted)
        if len(predicted) and len(measured):
            hit += int((torch.cdist(predicted, measured).min(dim=1).values < tol).sum())
    return hit / max(total, 1)


def test_round_trip_through_the_py4dstem_convention() -> None:
    quats = random_quaternions(16, seed=4)
    back = py4dstem_matrix_to_quaternion(quaternion_to_py4dstem_matrix(quats))
    # quaternions double-cover SO(3): compare the rotations, not the signs
    torch.testing.assert_close(
        quaternion.to_matrix(back.double()),
        quaternion.to_matrix(quats.double()),
        rtol=1e-10,
        atol=1e-10,
    )


def test_the_transpose_is_the_reading_that_explains_the_data() -> None:
    """The evidence that fixes the convention, as an assertion.

    Peaks are generated from known crystal-to-lab rotations, so the matching
    py4DSTEM matrices are their transposes. Reading those through the adapter
    must recover the generating orientation; reading them as-is must not.
    """
    phase = _gold_phase()
    truth = random_quaternions(12, seed=9)
    table = _synthetic_table(phase, truth)

    py4dstem = quaternion_to_py4dstem_matrix(truth)
    adapted = py4dstem_matrix_to_quaternion(py4dstem)
    naive = torch.from_numpy(py4dstem.numpy()).double()  # read as-is, no transpose

    from scatterem.rotation import quaternion

    explained_adapted = _explains(table, phase, adapted)
    explained_naive = _explains(table, phase, quaternion.from_matrix(naive).float())
    assert explained_adapted > 0.9
    assert explained_adapted > 3 * explained_naive


def test_shapes_and_validation() -> None:
    single = py4dstem_matrix_to_quaternion(torch.eye(3))
    assert single.shape == (4,)
    batch = py4dstem_matrix_to_quaternion(torch.eye(3)[None].expand(5, 3, 3))
    assert batch.shape == (5, 4)

    with pytest.raises(ValueError, match="3x3"):
        py4dstem_matrix_to_quaternion(torch.zeros(3, 2))
    with pytest.raises(ValueError, match="rotation"):
        py4dstem_matrix_to_quaternion(torch.zeros(3, 3))
    with pytest.raises(ValueError, match="rotation"):
        py4dstem_matrix_to_quaternion(torch.diag(torch.tensor([1.0, 1.0, -1.0])))


def test_accepts_numpy_as_py4dstem_hands_it_over() -> None:
    numpy_matrix = quaternion_to_py4dstem_matrix(random_quaternions(3, seed=1)).numpy()
    quats = py4dstem_matrix_to_quaternion(numpy_matrix)
    assert quats.shape == (3, 4)

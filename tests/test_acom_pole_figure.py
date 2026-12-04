"""plot_pole_figure: selection of a match result and the drawn figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scatterem.crystal.pole_figure import pole_figure
from scatterem.crystal.symmetry import laue_group
from scatterem.reconstruction.crystallography.acom import plot_pole_figure
from scatterem.reconstruction.crystallography.acom._result import OrientationResult
from scatterem.rotation.sampling import random_quaternions


def _quats(n, seed=0):
    return random_quaternions(n, seed=seed)


def _result(quats, corr, phase):
    n = quats.shape[0]
    return OrientationResult(
        quats=quats[:, None],
        corr=corr[:, None],
        reliability=torch.ones(n),
        phase_id=phase[:, None],
        mirror=torch.zeros(n, 1, dtype=torch.bool),
        scan_shape=(2, n // 2),
    )


def _drawn(fig):
    ax = fig.axes[0]
    return np.ma.getdata(ax.collections[0].get_array()).reshape(-1)


def test_draws_density_colour_bar_and_title():
    q = _quats(200)
    fig = plot_pole_figure(q, "m-3m", (1, 1, 1), circles_deg=(70.53,))
    assert len(fig.axes) == 2  # pole figure + colour bar
    assert fig.axes[0].get_title() == "<111> pole figure"
    assert fig.axes[1].get_ylabel() == "m.r.d."
    ref = pole_figure(q.to(torch.float64), (1, 1, 1), laue_group("m-3m")).mrd.numpy()
    got = _drawn(fig)
    fin = np.isfinite(ref.reshape(-1))
    np.testing.assert_allclose(got[fin], np.clip(ref.reshape(-1)[fin], 0.1, None))
    plt.close(fig)


def test_match_result_drops_vacuum_and_masked_positions():
    q = _quats(6, seed=1)
    corr = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    phase = torch.tensor([0, 0, 0, -1, 0, 0])
    mask = torch.tensor([True, True, True, True, True, False])
    fig = plot_pole_figure(
        _result(q, corr, phase), "m-3m", (1, 0, 0), mask=mask, sigma_deg=0.0, n_bins=31
    )
    keep = torch.tensor([0, 1, 4])
    ref = pole_figure(
        q[keep].to(torch.float64),
        (1, 0, 0),
        laue_group("m-3m"),
        n_bins=31,
        sigma_deg=0.0,
    )
    fin = np.isfinite(ref.mrd.numpy().reshape(-1))
    np.testing.assert_allclose(
        _drawn(fig)[fin], np.clip(ref.mrd.numpy().reshape(-1)[fin], 0.1, None)
    )
    plt.close(fig)


def test_into_given_axes_and_errors():
    q = _quats(4, seed=2)
    fig, ax = plt.subplots()
    out = plot_pole_figure(
        q.reshape(2, 2, 4), "m-3", (1, 1, 0), ax=ax, log=False, title="t"
    )
    assert out is fig and ax.get_title() == "t"
    plt.close(fig)
    with pytest.raises(ValueError, match="mask has 3 positions"):
        plot_pole_figure(q, "m-3m", mask=[True, False, True])
    with pytest.raises(ValueError, match="no orientation is left"):
        plot_pole_figure(q, "m-3m", mask=[False] * 4)


def test_phase_selection_and_per_position_weights():
    q = _quats(6, seed=4)
    corr = torch.ones(6)
    phase = torch.tensor([0, 1, 0, 1, 0, 0])
    res = _result(q, corr, phase)
    with pytest.raises(ValueError, match="several phases"):
        plot_pole_figure(res, "m-3m")
    w = torch.tensor([1.0, 5.0, 2.0, 5.0, 0.0, 3.0])  # one per position
    fig = plot_pole_figure(
        res, "m-3m", (1, 0, 0), phase=0, weights=w, sigma_deg=0.0, n_bins=31
    )
    keep = torch.tensor([0, 2, 4, 5])
    ref = pole_figure(
        q[keep].to(torch.float64), (1, 0, 0), laue_group("m-3m"),
        n_bins=31, sigma_deg=0.0, weights=w[keep],
    ).mrd.numpy().reshape(-1)  # fmt: skip
    fin = np.isfinite(ref)
    np.testing.assert_allclose(_drawn(fig)[fin], np.clip(ref[fin], 0.1, None))
    plt.close(fig)
    with pytest.raises(ValueError, match="weights has 2 positions"):
        plot_pole_figure(res, "m-3m", phase=0, weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="match result only"):
        plot_pole_figure(q, "m-3m", phase=0)


def test_non_cubic_title_is_cartesian():
    fig = plot_pole_figure(_quats(10, seed=5), "6/mmm", (0, 1, 0))
    assert fig.axes[0].get_title() == "(0, 1, 0) Cartesian pole figure"
    plt.close(fig)

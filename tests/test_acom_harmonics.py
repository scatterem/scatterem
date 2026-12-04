import torch

from scatterem.reconstruction.crystallography.acom.harmonics import pattern_harmonics


def test_single_peak_coefficients_are_analytic() -> None:
    # one peak at radius 0.5, azimuth 30 deg, intensity 16 -> w = 16**0.25 = 2
    phi = torch.deg2rad(torch.tensor(30.0))
    qdet = torch.stack([0.5 * torch.sin(phi), 0.5 * torch.cos(phi)])[None]  # (qy,qx)
    x = pattern_harmonics(
        batch_index=torch.zeros(1, dtype=torch.long),
        qdet=qdet,
        intensity=torch.tensor([16.0]),
        n_patterns=1,
        q_shells=torch.tensor([0.5, 0.9]),
        n_harmonics=8,
        delta=0.08,
        omega=0.25,
    )
    assert x.shape == (1, 2, 8)
    k = torch.arange(8, dtype=torch.float32)
    # sqrt-kernel azimuthal envelope exp(-k^2 delta^2 / (4 q^2)) on the pattern side
    env = torch.exp(-(k**2) * 0.08**2 / (4 * 0.5**2))
    expected = 2.0 * env * torch.exp(-1j * k * phi)
    assert torch.allclose(x[0, 0], expected.to(x.dtype), atol=1e-5)
    # far shell: radial sqrt-kernel ~ exp(-0.4^2 / 0.08^2) ~ 1.4e-11
    assert x[0, 1].abs().max() < 1e-4


def test_direct_beam_is_excluded() -> None:
    # a saturated central beam inside half the smallest shell radius (always
    # present in real data) must not leak into the shell coefficients
    real = torch.tensor([[0.0, 0.2]])
    central = torch.tensor([[0.0, 0.05]])
    kwargs = dict(
        n_patterns=1,
        q_shells=torch.tensor([0.2, 0.4]),
        n_harmonics=6,
        delta=0.08,
        omega=0.25,
    )
    x_clean = pattern_harmonics(
        batch_index=torch.zeros(1, dtype=torch.long),
        qdet=real,
        intensity=torch.tensor([1.0]),
        **kwargs,
    )
    x_dirty = pattern_harmonics(
        batch_index=torch.zeros(2, dtype=torch.long),
        qdet=torch.cat([real, central]),
        intensity=torch.tensor([1.0, 1e8]),
        **kwargs,
    )
    assert torch.allclose(x_dirty, x_clean, atol=1e-5)


def test_batched_patterns_accumulate_independently() -> None:
    qdet = torch.tensor([[0.0, 0.5], [0.0, 0.5], [0.5, 0.0]])
    batch = torch.tensor([0, 1, 1])
    x = pattern_harmonics(
        batch_index=batch,
        qdet=qdet,
        intensity=torch.ones(3),
        n_patterns=2,
        q_shells=torch.tensor([0.5]),
        n_harmonics=4,
        delta=0.08,
        omega=0.25,
    )
    assert x.shape == (2, 1, 4)
    # pattern 1 has two peaks -> k=0 coefficient is 2x pattern 0's
    assert torch.allclose(x[1, 0, 0], 2 * x[0, 0, 0], atol=1e-5)


def test_dense_pattern_harmonics_agree_with_peak_list_phases() -> None:
    from scatterem.reconstruction.crystallography.acom.harmonics import (
        dense_pattern_harmonics,
    )

    # one Gaussian spot at radius 0.5 1/A, azimuth 30 deg, on a 128x128 grid
    h = w = 128
    dq = 0.02
    cy = cx = 64.0
    phi = torch.deg2rad(torch.tensor(30.0))
    py, px = cy + 0.5 * torch.sin(phi) / dq, cx + 0.5 * torch.cos(phi) / dq
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    pattern = torch.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2 * 1.5**2))[None]
    q_shells = torch.tensor([0.5, 0.9])
    x = dense_pattern_harmonics(
        pattern,
        center=(cy, cx),
        q_pixel=dq,
        q_shells=q_shells,
        n_gamma=90,
        delta=0.08,
        omega=0.25,
    )
    assert x.shape == (1, 2, 46) and x.dtype == torch.complex64
    # phase of every harmonic is -k*phi, as for the analytic peak-list sum
    k = torch.arange(1, 8, dtype=torch.float32)
    ang = torch.angle(x[0, 0, 1:8] * torch.exp(1j * k * phi))
    assert ang.abs().max() < 0.05, ang
    # the far shell sees only the tail of the spot
    assert x[0, 1].abs().max() < 0.05 * x[0, 0].abs().max()


def test_direct_beam_is_ignored() -> None:
    # a 500x brighter peak at the origin (the detector's centre beam) must not
    # change the harmonics of the pattern
    qdet = torch.tensor([[0.0, 0.5], [0.5, 0.0]])
    kw = dict(
        n_patterns=1,
        q_shells=torch.tensor([0.08, 0.5]),
        n_harmonics=8,
        delta=0.08,
        omega=0.25,
    )
    clean = pattern_harmonics(
        batch_index=torch.zeros(2, dtype=torch.long),
        qdet=qdet,
        intensity=torch.ones(2),
        **kw,
    )
    with_beam = pattern_harmonics(
        batch_index=torch.zeros(3, dtype=torch.long),
        qdet=torch.cat([qdet, torch.tensor([[0.0003, -0.0002]])]),
        intensity=torch.tensor([1.0, 1.0, 500.0]),
        **kw,
    )
    assert torch.allclose(clean, with_beam)
    # and an explicit q_min=0 keeps it, so the default is what filtered it
    kept = pattern_harmonics(
        batch_index=torch.zeros(3, dtype=torch.long),
        qdet=torch.cat([qdet, torch.tensor([[0.0003, -0.0002]])]),
        intensity=torch.tensor([1.0, 1.0, 500.0]),
        q_min=0.0,
        **kw,
    )
    assert not torch.allclose(clean, kept)

import math

import numpy as np
import pytest
import torch

from scatterem.data.sparse_bragg import BraggPeakTable
from scatterem.reconstruction.crystallography.bragg_detect import (
    detect_peaks_batch,
    disk_template,
)


def _table_one_pattern(qdet, intensity):
    qdet = torch.as_tensor(qdet, dtype=torch.float32)
    return BraggPeakTable.from_peak_list(
        torch.zeros(qdet.shape[0], dtype=torch.int64),
        qdet,
        torch.as_tensor(intensity, dtype=torch.float32),
        (1, 1),
    )










def _frozen_disk_template(radius_px, size=None, edge_px=0.5):
    """Test oracle: ``disk_template`` as it was before physics.masks."""
    size = size or int(2 * math.ceil(radius_px) + 5)
    yy, xx = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    d = ((yy - size // 2) ** 2 + (xx - size // 2) ** 2).sqrt()
    t = torch.sigmoid((radius_px - d) / edge_px)
    return t / t.sum().clamp_min(1e-12)


@pytest.mark.parametrize(
    ("radius", "size", "edge"), [(3.0, None, 0.5), (4.6, 16, 1.0), (2.2, 11, 0.25)]
)
def test_disk_template_is_bit_identical_to_the_replaced_implementation(
    radius, size, edge
):
    assert torch.equal(
        disk_template(radius, size, edge), _frozen_disk_template(radius, size, edge)
    )


def _noisy_pattern_with_bright_beam(seed=0, n=8, side=128):
    """Poisson patterns: a very bright direct beam plus weak disks on a ring."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:side, :side].astype(np.float64)
    c = side / 2
    rate = np.zeros((side, side))
    rate += 4000.0 * np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * 2.5**2))  # beam
    spots = []
    for k in range(6):
        a = k * math.pi / 3 + 0.3
        sy, sx = c + 30 * math.sin(a), c + 30 * math.cos(a)
        rate += 25.0 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 2.5**2))
        spots.append((sy, sx))
    rate += 0.3  # background
    pats = torch.from_numpy(rng.poisson(np.broadcast_to(rate, (n, side, side)))).float()
    return pats, np.array(spots), (c, c)


def _recall(pidx, pos, spots, n):
    hit = 0
    for b in range(n):
        p = pos[pidx == b].numpy()
        hit += sum(len(p) and np.min(np.hypot(*(p - s).T)) < 1.5 for s in spots)
    return hit / (n * len(spots))


def test_relative_threshold_loses_weak_disks_to_an_unmasked_beam():
    pats, spots, _ = _noisy_pattern_with_bright_beam()
    tmpl = disk_template(2.5, size=25) - disk_template(7.0, size=25)
    pidx, pos, _ = detect_peaks_batch(pats, tmpl, threshold_rel=0.08)
    assert _recall(pidx, pos, spots, len(pats)) < 0.2  # the beam sets the scale


def test_sigma_threshold_finds_weak_disks_with_the_beam_in_place():
    pats, spots, centre = _noisy_pattern_with_bright_beam()
    tmpl = disk_template(2.5, size=25) - disk_template(7.0, size=25)
    pidx, pos, _ = detect_peaks_batch(pats, tmpl, threshold_sigma=8.0)
    assert _recall(pidx, pos, spots, len(pats)) > 0.95
    # the beam is simply another detection, at the pattern centre
    near = (pos - torch.tensor(centre)).norm(dim=1) < 1.0
    assert int(near.sum()) == len(pats)


def test_sigma_threshold_does_not_fire_on_pure_noise():
    rng = np.random.default_rng(1)
    pats = torch.from_numpy(rng.poisson(0.8, (16, 128, 128))).float()
    tmpl = disk_template(2.5, size=25) - disk_template(7.0, size=25)
    pidx, _, _ = detect_peaks_batch(pats, tmpl, threshold_sigma=8.0)
    assert pidx.shape[0] <= 2  # a handful at most over 16 noise-only patterns
    more = detect_peaks_batch(pats, tmpl, threshold_sigma=3.0)[0].shape[0]
    assert more > pidx.shape[0]  # lowering the threshold admits more

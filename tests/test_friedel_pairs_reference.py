"""The port against committed outputs of the validated oscem code.

``tests/fixtures/friedel_pairs_oscem_reference.npz`` holds a 12 x 12 x 40 x 72
polar cube (Poisson counts with four injected pairs, uint8) and the outputs of
``oscem.sced.detect`` at oscem commit d71019b on it: score and angle maps of
all seven methods in the (100) and control bands, thresholds and alphas, with
and without the exact smoothing variance, and ``glrt2``. On the machine that
wrote it, this package reproduced every value bit for bit; the tolerance
allows for a different BLAS or libm (least squares, eigendecomposition,
``arctan2``); angles are compared modulo pi.
"""

from pathlib import Path

import numpy as np
import pytest

import scatterem.reconstruction.crystallography.friedel_pairs as fp
from scatterem.reconstruction.crystallography.friedel_pairs.methods import (
    ALL_METHODS,
)

REF = Path(__file__).parent / "fixtures" / "friedel_pairs_oscem_reference.npz"
BANDS = {"100": (0.52, 0.70), "control": (1.20, 1.40)}


def _flipped(a, b, tol=1e-6):
    """Return the fraction of axial angles (period pi) that differ by > tol."""
    d = np.mod(np.asarray(a) - np.asarray(b) + np.pi / 2, np.pi) - np.pi / 2
    return float((np.abs(d) > tol).mean())


@pytest.fixture(scope="module")
def ref():
    with np.load(REF) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("exact", [True, False])
def test_all_methods_match_oscem(ref, exact):
    P = ref["P"].astype(np.float32)
    K = float(ref["q_per_px"])
    o = fp.run_methods(P, K, BANDS, methods=ALL_METHODS, exact_var=exact)
    e = int(exact)
    for m in ALL_METHODS:
        for bn in BANDS:
            s, a = o["maps"][(m, bn)]
            np.testing.assert_allclose(
                s, ref[f"{e}_{m}_{bn}_score"], rtol=1e-9, atol=1e-9, err_msg=m
            )
            # harm angles are continuous (last bits differ between platforms);
            # a binned angle may flip only on a numerical tie of two bins
            assert _flipped(a, ref[f"{e}_{m}_{bn}_angle"]) <= 0.01, (m, bn)
        assert o["thr"][m] == pytest.approx(float(ref[f"{e}_{m}_thr"]), rel=1e-9)
    for bn in BANDS:
        assert o["alpha"][bn] == pytest.approx(float(ref[f"{e}_alpha_{bn}"]), rel=1e-9)


def test_glrt2_matches_oscem(ref):
    P = ref["P"].astype(np.float32)
    K = float(ref["q_per_px"])
    r0, r1 = fp.band_px(K, *BANDS["100"])
    for i, x in enumerate(fp.glrt2(P, r0, r1, K, alpha=1.7)):
        if i % 2 == 0:
            np.testing.assert_allclose(x, ref[f"glrt2_{i}"], rtol=1e-9, atol=1e-9)
        else:
            assert _flipped(x, ref[f"glrt2_{i}"]) <= 0.01

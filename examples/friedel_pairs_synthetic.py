"""Find weak Friedel pairs in a synthetic low-dose scan, at equal false alarms.

A synthetic polar cube stands in for a 4D-SCED scan: a bright unscattered
beam, an isotropic background and Poisson counts. Friedel pairs of known
orientation are added in 3 x 3 blocks of scan positions, at an amplitude near
the detection limit, and two crossing pairs in some blocks. Four methods of
``scatterem.reconstruction.crystallography.friedel_pairs`` then score every
pattern; one rule sets every threshold (1 % false alarms in a reflection-free
control band). The script prints

1. the false-alarm rate of each method in a second empty band (it must stay
   near 1 %),
2. the recovered fraction of the injected pairs and the rms angle error,
3. how often ``glrt2`` finds both of two crossing pairs.

It needs numpy and scipy only and runs on a CPU in a few minutes:

    python examples/friedel_pairs_synthetic.py

Method: M. Wu et al., energy-filtered 4D-SCED of organic solar-cell blends
(2026). The gallery notebooks apply the same methods to the measured scans.
"""

import numpy as np

from scatterem.reconstruction.crystallography import friedel_pairs as fp

Q_PER_PX = 0.02  # 1/nm per detector pixel of the synthetic cube
BANDS = {
    "100": (0.52, 0.70),  # band with the injected pairs
    "empty": (0.85, 1.00),  # second reflection-free band (check)
    "control": (1.20, 1.40),  # sets the thresholds
}
Q_PAIR = 0.61  # 1/nm, centre of the injected pairs


def noise_cube(n=48, nr=96, na=72, seed=0):
    """Poisson counts of an unscattered beam and an isotropic background."""
    rng = np.random.default_rng(seed)
    r = np.arange(nr)
    npix = np.maximum(2 * np.pi * (r + 0.5) / na, 0.2)[:, None] * np.ones(na)
    lam = (50 * np.exp(-0.5 * (r / 2.0) ** 2) + 0.8 / (1 + (r / 20) ** 2))[:, None]
    lam = lam * npix
    cube = rng.poisson(np.broadcast_to(lam, (n, n, nr, na))).astype(np.float32)
    return cube, npix


def main():
    P, npix = noise_cube()
    A0 = fp.isotropic_level(P, npix, Q_PER_PX, Q_PAIR)
    print(f"synthetic cube {P.shape}, isotropic level A0 = {A0:.3f} counts/px")

    # 1. One pair per block at 0.8 x A0 (near the limit), random angles.
    cen, theta = fp.injection_grid(P.shape, spacing=7, margin=3, seed=1)
    Q = fp.inject(P, npix, Q_PER_PX, Q_PAIR, 0.8 * A0, theta, cen,
                  rng=np.random.default_rng(3))  # fmt: skip
    out = fp.run_methods(Q, Q_PER_PX, BANDS, fa=0.01)
    rec, err = fp.recovery(out, "100", cen, theta)
    print("\nmethod  threshold  false alarms (empty band)  recovered  rms angle")
    for m in fp.methods.METHODS:
        e = "-" if err[m] is None else f"{err[m]:5.1f} deg"
        print(
            f"{m:6s}  {out['thr'][m]:9.2f}  {out['frac'][m]['empty']:24.3f}"
            f"  {rec[m]:9.2f}  {e}"
        )

    # 2. Two crossing pairs (-35 and +35 deg) per block: overlapping crystallites.
    cen2, _ = fp.injection_grid(P.shape, seed=2)
    P_two = P
    for k, ang in enumerate((-0.6, 0.6)):
        P_two = fp.inject(P_two, npix, Q_PER_PX, Q_PAIR, 4 * A0, np.full(len(cen2), ang),
                       cen2, rng=np.random.default_rng(4 + k))  # fmt: skip
    X = fp.zb_features(P_two)
    r0, r1 = fp.band_px(Q_PER_PX, *BANDS["100"])
    c0, c1 = fp.band_px(Q_PER_PX, *BANDS["control"])
    s1, a1, s2, a2 = fp.glrt2(P_two, r0, r1, Q_PER_PX, X=X)
    t = fp.threshold(fp.glrt2(P_two, c0, c1, Q_PER_PX, X=X)[0])
    i, j = cen2[:, 0], cen2[:, 1]
    both = (s1[i, j] > t) & (s2[i, j] > t)
    sep = fp.separation_deg(a1[i, j], a2[i, j])
    print(
        f"\nglrt2: both crossing pairs found in {100 * both.mean():.0f} % of the "
        f"blocks; median angle between them {np.median(sep[both]):.0f} deg "
        "(injected: 69 deg)"
    )


if __name__ == "__main__":
    main()

# Weak Friedel pairs in low-dose scanning diffraction

This page covers the detection of weak, oriented Friedel pairs in scanning
diffraction of semicrystalline films: one pair of arcs per pattern, a few
counts per reflection, on a strong amorphous and unscattered-beam background.
The methods are those of M. Wu, I. Kraus, K. Dengel, P. Pelz, E. Spiecker,
*Mapping nanodomains with weak reflections in low-dose 4D-SCED of organic
solar-cell blends by energy filtering and noise-normalized methods*
(preprint, [arXiv:2612.34810](https://doi.org/10.48550/arXiv.2612.34810), 2026).
The package is
`scatterem.reconstruction.crystallography.friedel_pairs`. It needs numpy and
scipy only and runs on a CPU.

## The idea in one paragraph

A crystallite in the beam gives a Friedel pair: two arcs on opposite sides of
the unscattered beam, at the radius of its reflection. In polar coordinates
around the beam centre, the pair is a two-fold modulation of the intensity
along the azimuth. Centrosymmetric diffraction has no odd harmonics, so the
three-fold harmonic at the same radius measures the noise of the data itself:
detector charge sharing and the fluctuations of the unscattered beam included.
The two methods of the paper use this noise reference and a model of the
unscattered beam. The **radial harmonics** give the two-fold harmonic of a
band in units of its noise. The **generalized likelihood-ratio test (GLRT)**
fits the arc shape that a crystallite gives. Each method is compared with the
published references, virtual dark-field sectors and polar peak finding,
under one false-alarm rule.

## The parts

| Part | What it does |
|---|---|
| `beam_centers`, `polar_cube` | Beam centre of every pattern, and the polar cube `P(sy, sx, r, phi)` around it: the input of every method |
| `harmonics`, `harmonic_prep`, `noise_factor` | Radial harmonics: z of the two-fold harmonic per band, with the noise factor alpha from odd harmonics |
| `glrt`, `glrt2`, `glrt_multi` | GLRT of one pair, of a second (overlapping) pair, and of a free arc width |
| `vdf`, `polar_peaks`, `vdf_noise` | The published references, and a noise-normalized vDF |
| `run_methods`, `threshold`, `agreement` | Every method on one cube, thresholds from the control band, detection fractions and method agreement |
| `glrt_antisymmetric`, `antisymmetric_false_alarm` | The false-alarm rate inside a band that holds reflections |
| `injection_benchmark`, `inject`, `recovery` | Synthetic pairs added to real data, and the fraction each method recovers |
| `LivePairDetector` | The same methods while a scan is recorded, frame by frame |

## One false-alarm rule for all methods

The scores of the four methods have different null distributions, so a fixed
cut compares nothing. `run_methods` sets each method's threshold at the
`1 - fa` quantile of its own score in a reflection-free **control band** of the
same scan, and reports the fraction of patterns above it in every band. Check
a second empty band: a false-alarm rate there far above `fa` means that the
score's noise changes with radius, and the control band does not calibrate
it.

To try the calls without a download, make a stand-in scan: Poisson noise
around a bright central beam, with no reflections.

```python
import numpy as np

rng = np.random.default_rng(0)
yy, xx = np.mgrid[:256, :256] - 128.0
pattern = 2.0 + 500.0 * (np.hypot(yy, xx) < 6)
data = rng.poisson(pattern, size=(16, 16, 256, 256)).astype(np.float32)
q_per_px = 0.03                             # nm^-1 per detector pixel
```

```python
from scatterem.reconstruction.crystallography import friedel_pairs as fp

cy, cx = fp.beam_centers(data)              # data: (Sy, Sx, det_y, det_x)
P, npix = fp.polar_cube(data, cy, cx)       # (Sy, Sx, 96, 72)
bands = {"100": (0.52, 0.70), "pipi": (2.50, 2.80), "control": (1.45, 1.60)}
out = fp.run_methods(P, q_per_px, bands, fa=0.01)
out["frac"]["glrt"]["100"]                  # fraction of patterns with a (100) pair
score, angle = out["maps"][("glrt", "100")] # per scan position
```

`q_per_px` is the calibration in the unit of the band limits (here 1/d in
nm⁻¹). In 4D-SCED the camera length changes with the specimen height:
calibrate every scan on its own reflections, for example the oriented π–π
peak (the gallery notebooks show how).

## Two settings to know

- `exact_var` (default `True`) uses the exact variance of the real-space
  smoothing at the scan edges. `exact_var=False` reproduces the numbers of
  the paper.
- `noise_orders` (default `(3,)`, as published) selects the odd harmonics
  that set alpha. A three-fold artefact of the setup, such as the spike star
  of the unscattered beam behind an energy filter, raises alpha3 only; then
  `(5, 7)` is the less conservative reference. Compare both when alpha3 of a
  band stands out.

## Examples

- Three [gallery](gallery.md) notebooks apply the methods to the four scans of
  the paper: filtered against unfiltered data, the injection benchmark, and
  the as-cast film with overlapping crystallites.
- `examples/friedel_pairs_synthetic.py` runs every method on a synthetic
  cube, on a CPU, with no data to download.

The [API reference](api.md#friedel-pairs) lists every function.

# Highland model vs Geant4 (MCS_sim)

Compares the layer-by-layer Highland estimate of the beam width with the Geant4
simulation MCS_sim: a 6 m air beamline with three scintillator stations (PVC box with
thinned windows, Mylar-wrapped scintillator) and virtual scoring planes. The rest of
`simulation_comparison/` (the WCTE beamline model) is not used or changed, except that
the regression test imports `beam_setup.py` and `layers.py` to check the legacy mode.

## Setup

```bash
cd simulation_comparison
.venv/bin/pip install -r geant4_comparison/requirements.txt
```

The Geant4 input is the MCS_sim momentum scan for one scintillator size: `scan.mac`
(15 cm) or `run_scan.sh <size_cm>` writes
`<MCS_sim build>/out/scint<size>cm/scan_<particle>_<p>MeVc.root` plus
`MCS_sim_beamline.yaml`, the material budget Geant4 wrote for the same geometry. The
output directory, the scan (`scan_dir`) and the event selection (`trigger`) are set in
`config.yaml`; `--scan-dir` and `--trigger` override them.

## Run

```bash
.venv/bin/python geant4_comparison/compare_scan.py              # all particles, momenta, modes
.venv/bin/python geant4_comparison/compare_scan.py --particles mu+ --momenta 300 500
.venv/bin/python geant4_comparison/compare_scan.py --trigger all_scints
.venv/bin/python geant4_comparison/compare_scan.py --scan-dir scint10cm --trigger all_scints
.venv/bin/python geant4_comparison/compare_selections.py        # sizes and triggers together
.venv/bin/python -m pytest geant4_comparison/tests               # checks of the model and reader
```

## Event selection (trigger)

- `all`: every primary that reaches a plane.
- `all_scints`: only events whose primary entered all three scintillators
  (`triggerAll == 1` in the `primaries` tree), as a coincidence trigger of the three
  stations would select. The cut uses the whole event, so it also applies at planes
  upstream of a station.

The Highland model knows nothing about the scintillator size: it is the same for both
selections. The trigger removes the primaries that scattered far, so it narrows the
Geant4 distribution, most at low momentum. Comparing the two selections and several
sizes measures this aperture effect.

## Output

`compare_scan.py` writes to `geant4_comparison/results/<scan_dir>/<trigger>/` (not
tracked by git):

| File | Content |
|---|---|
| `comparison.csv` | one row per particle, momentum and plane: trigger efficiency, Geant4 fits and every model mode |
| `ratio_sigma_plane3.png` | model/Geant4 width at the last plane vs p (key figure) |
| `ratio_sigma_all_planes.png`, `ratio_theta0_all_planes.png` | the same for every plane, width and angle |
| `sigma_vs_z_<particle>.png` | width along the beamline for a few momenta |
| `fit_example_<particle>.png` | 2D histogram and fitted core at the last plane, 500 MeV/c |

The grey band in the ratio plots is the quoted ±11% accuracy of the Highland formula.
`g4_survival` is the fraction of all generated events whose primary is selected and
reaches the plane; `g4_trigger_eff` is the fraction of events that pass the trigger.

`compare_selections.py` reads every `results/<scan_dir>/<trigger>/comparison.csv` (or
those given with `--runs`, the first being the reference) and writes
`results/selections_plane<k>.png` and `.csv`: the Geant4 width, the trigger efficiency
and the width relative to the reference vs p, at the last plane by default.

## Files

- `g4_beamline.py` reads `MCS_sim_beamline.yaml`: materials (density, X0, I, Z/A from the
  element fractions), the on-axis layers from the gun onward, and the scoring planes.
  All lengths in mm.
- `highland.py` contains the transport model and its modes (below).
- `g4_output.py` reads the `planes` tree with uproot and keeps the primary (`trackID == 1`,
  `pz > 0`) at each plane, optionally only in triggered events. It fills a 2D histogram of (x, y) and fits a 2D Gaussian
  (binned Poisson likelihood), iteratively restricted to ±2.5σ in x and y, so
  single-scattering tails and nuclear-interaction products do not inflate σ. The angles
  θx, θy get the same core fit in 1D.
- `compare_scan.py` loops over the scan, writes the CSV and the plots.
- `compare_selections.py` combines the results of several scans and triggers.

## Model modes

Each preset adds one correction to the previous one:

| Preset | transport | log term | log form | energy loss |
|---|---|---|---|---|
| `legacy` | as `beam_setup.py` | per layer | ln(x/X0) | none |
| `+covariance` | σ-matrix (with cov(x,θ)) | per layer | ln(x/X0) | none |
| `+cumulative_log` | σ-matrix | total x/X0 to the plane | ln(x/X0) | none |
| `+eloss` | σ-matrix | total x/X0 to the plane | ln(x/X0) | Bethe-Bloch (+ brems for e+) |
| `full_pdg` | σ-matrix | total x/X0 to the plane | ln(x z²/(X0 β²)) | Bethe-Bloch (+ brems for e+) |

- **legacy** reproduces `beamline_layer.propagate()` exactly (tested to 1e-10):
  `var_x += (θ0 L)²/3 + var_θ L²`, `var_θ += θ0²`. It omits the `2 L cov(x,θ)` term, so a
  kick followed by drifts L1 and L2 gives θ0²(L1² + L2²) instead of θ0²(L1 + L2)².
- **σ-matrix** propagates the Fermi-Eyges moments of one projection through each layer:
  `var_x += 2L cov + L² var_θ + θ0² L²/3`, `cov += L var_θ + θ0² L/2`, `var_θ += θ0²`.
- **Per-layer log term**: `1 + 0.038 ln(x/X0)` of each thin layer (e.g. 0.67 for 50 µm
  Mylar). **Cumulative**: the log term from the total x/X0 between the gun and the plane,
  applied to all upstream layers (Lynch & Dahl / PDG).
- **Energy loss**: mean Bethe-Bloch loss without density effect (within 0.5% of NIST
  PSTAR for protons in water), plus the mean radiative loss E·x/X0 for e±. Layers are
  split into steps of ≤ 0.05 g/cm²; a particle that stops gives NaN downstream.

## Notes for interpreting the results

- **World size.** Scans from before the trigger was added (files directly in `out/`)
  used a 1 m wide world that clipped the beam at 100 MeV/c (σ ≈ 190–280 mm at the last
  plane). The world is now 4 m wide.
- **Stations clip the beam.** At low momentum the beam at the downstream stations is
  wider than the window (scintillator size − 10 mm) and the scintillator. Off-axis
  particles cross the 3 mm PVC wall, which the on-axis model does not include. The
  `all_scints` trigger removes these events.
- **Pion decays.** Pions decay in flight (survival 16–85% at the last plane); the fits
  use the surviving primaries.
- **Low-momentum protons stop.** Protons at 100–200 MeV/c stop in station 0; 300 MeV/c
  stops in station 1 in the model with energy loss, so those planes have no fit.
- **2D vs 1D fit.** The 2D core fit is about 1% narrower than a 1D core fit of the x
  projection, because the projection also includes events from the y tails.

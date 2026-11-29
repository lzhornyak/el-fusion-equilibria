# ELM for Fusion Equilibrium

An extension of "Learned Lagrangian Models of PDEs via Euler-Lagrange Residual Minimization" (ELM) to fusion equilibrium transfer between machines.

The exact environment is pinned with [pixi](https://pixi.sh) (install via `curl -fsSL https://pixi.sh/install.sh | bash`). To ensure exact reproduction, run `pixi install --locked` to regenerate the pinned environment from `pixi.lock`.

**Hardware for bit-exact reproduction:** an x86-64 CPU with AVX-512F, i.e. Intel Xeon Skylake-SP or later, or AMD
Zen 4 or later. On systems without AVX-512F, the results will be numerically different, but the qualitative behavior should be similar.

## High-Level Overview

A more detailed description will be provided in the methods report.

| Stage | What happens |
|---|---|
| 1. Fix the flux peak | Using the Thomson chords and a force balance, estimate the position of peak flux (R, Z). |
| 2. Estimate the current profile | A learned model + physics estimates how the current is distributed and how that distribution changes across the shot. |
| 3. Find the equilibrium | Using the above estimates and a learned operator, solve for the equilibrium using ELM. |
| 4. Postprocessing and read-out | q95 and betaN are calculated and some smoothing is applied to the predictions. |


## Producing Predictions

To produce predictions from the supplied artifacts, run the following commands:

    pixi run python -m elmeq.law
    pixi run python -m elmeq.export run      --tag d3d  --split private --out out/d3d  --workers 20
    pixi run python -m elmeq.export assemble --tag d3d  --split private --out out/d3d
    pixi run python -m elmeq.export run      --tag mast --split private --out out/mast --workers 20
    pixi run python -m elmeq.export assemble --tag mast --split private --out out/mast

To regenerate the artifacts, run the following command:

    pixi run python -m train --out <dir> --workers 20

To predict with the retrained model, prefix the export commands with `ELMEQ_ARTIFACTS=<absolute dir>` (the training run
compiles the operators itself, so skip `elmeq.law`).

A summary of the artifacts produced by the above commands is provided in the Artifacts section below.


## Artifacts

| File | What it is |
|---|---|
| `geometry/{d3d,mast}.npz`, `geometry/{d3d,mast}_filaments.npz` | grid, coils and their circular filaments, masks, first wall |
| `models/axis_calibration_d3d.npz` | DIII-D Thomson-axis calibration (offset and ridge head) |
| `models/profile_head.npz`, `models/mean_shape.npz` | profile head (MLP) and its fleet mean shape |
| `models/resistivity.json` | resistivity multiplier of the current diffusion |
| `models/density.npz` | learned density |
| `law/metric_mlp.npz`, `law/source_mlp.npz` | the learned operator: networks for the metric and the source (`python -m train.law_mlp`; not used at inference) |
| `law/law.json` | the equilibrium law: its four constants, fitted by `python -m train` in the closed form distilled from the above learned operator |
| `law/elmop_{d3d,mast}_s4law.npz` | the law compiled for each machine's grid and coils (built by `python -m elmeq.law`) |
| `geometry/d3d_domain.npz` | the DIII-D plasma domain (training-set boundaries) |
| `models/ion_ratio_d3d.json` | DIII-D total-to-electron pressure ratio of the betaN read-out (MAST's is a literature constant in `elmeq/machine.py`) |

## Data

The competition parquet files, from two Hugging Face dataset repositories at these revisions:

| Repository | Revision | Split directories |
|---|---|---|
| `Sophelio/fusion-equilibrium-challenge` (v1.1.0) | `1e280905b85f2a6fdde7e06fca8cf3a1edf447cb` | `diii_d_train/`, `diii_d_public_test/`, `mast_public_test/` |
| `ganatma/fusion-equilibrium-challenge-final` | `965040c12b814f33c8e7209f6b1799932247e793` | `diii_d_private_test/`, `mast_private_test/` |

    huggingface-cli download Sophelio/fusion-equilibrium-challenge --repo-type dataset \
        --revision 1e280905b85f2a6fdde7e06fca8cf3a1edf447cb --local-dir <dev>
    huggingface-cli download ganatma/fusion-equilibrium-challenge-final --repo-type dataset \
        --revision 965040c12b814f33c8e7209f6b1799932247e793 --local-dir <final>

Put the five split directories (`<dev>/data/*`, `<final>/data/*`) side by side in one directory and set `ELMEQ_DATA`
to it (default `<repo>/data`).

No other data is required to reproduce the results. Training reads DIII-D labels only (`diii_d_train/`); no MAST
label is used. For MAST, training reads only the grid and coil table of one `mast_public_test/` file. Inference reads
only the test splits' inputs.

## Numbers and results taken from literature

No pretrained model and no external training data or equilibria are used; the only external inputs are the public
machine-description tables and literature values below.

**Constants from the literature:**

| Constant (where) | Value | Source |
|---|---|---|
| MAST betaN pressure ratio `r_ion` (`elmeq/machine.py`) | 2.571 = 1.8 / 0.7 | R.J. Akers et al., "On the Neutral Beam Heating of MAST", 18th IAEA Fusion Energy Conference (Sorrento, 2000) EX4/19. T_i ~ T_e and ion dilution 0.8 give p_th/p_e = 1.8; fast ions carry "10-50% of the total stored energy", taken at the midpoint, 30%. |
| Vertical scan extent `Z_EXTENT` (`elmeq/position.py`) | 0.21 m | Meyer et al., "L-H transition and pedestal studies on MAST", Nucl. Fusion 51 (2011) 113011, Table 1 (Zmag 0.21 m). |
| MAST centre-column face `MAST_R0_A` (`train/geometry.py`) | R0 - a = 0.20 m | Sykes et al., "First results from MAST", Nucl. Fusion 41 (2001) 1423, Table 1 (design a = 0.65 m, R = 0.85 m) |
| Neoclassical resistivity, bootstrap current (`elmeq/diffusion.py`) | formulas | Sauter, Angioni and Lin-Liu, Phys. Plasmas 6 (1999) 2834, erratum 9 (2002) 5140; Redl et al., Phys. Plasmas 28 (2021) 022502 |
| DIII-D first wall (`train/inputs/d3d_wall.csv`) | 117-vertex limiter contour | freegs 0.8.2, `freegs.machine.DIIID().wall` |
| DIII-D E-coil elements (`train/inputs/d3d_ecoil.csv`) | E-coil block of EFIT's `mhdin.dat` (shot 168191) | EFIT machine description as distributed with OMAS: github.com/gafusion/omas, `omas/machine_mappings/support_files/d3d/168191/mhdin.dat` |

## Other "Magic Numbers" and their sources

The values below are fixed constants produced during development, as well as the different settings between machines. Unless otherwise mentioned, they originate from visualizing and experimenting with the DIII-D training data. Their origin is provided to the best of my recollection.

| Constant (file) | Value | Reasoning |
|---|---|---|
| `TOL_ACCEPT` (`predict.py`) | 1e-4 | Three orders of magnitude above the target for equilibrium; if greater, the frame fails and gap-filling methods are used.  |
| `EMIT_CTRL` (`predict.py`) | 0.5 | A hedge between two, incomplete interpretations: two additional coils exist that pin the radial and vertical position, and one where only the measured coils exist. Smaller or larger values were found to be worse on D-IIID.|
| `SHIFT_MAX` (`predict.py`) | 0.10 m | A limit on how far the solution can drift from the radial and vertical fix, arbitrary but needed since ramp frames can diverge. |
| `SMOOTH_WIN` (`predict.py`) | 13 frames | Centered filter to remove jitter in solutions caused by jitter in inputs. Arbitrary but found to work on DIII-D. |
| `Q95_LAMBDA` (`predict.py`) | 0.85 | Q95 was found to be especially volatile, so a small retraction towards the median is used to smooth out the ramp frames. Chosen on the leaderboard. |
| `Q95_HEAD_MAX` (`predict.py`) | 12.24 | If Q95 is especially poor, we re-solve. This is the 99.5th percentile of q95 over DIII-D training data (`python -m train.q95_range`). |
| `SMOOTH_FRAMES` (`position.py`) | 3 | The Thomson chords are jittery, so to stabilize the prediction a filter is applied. |
| Radial estimator, DIII-D (`machine.py`) | half-max p_e centroid + calibration | The learned calibration (`models/axis_calibration_d3d.npz`) is fitted on DIII-D axes against this estimator. |
| Radial estimator, MAST (`machine.py`) | p_e^2-weighted centroid | MAST has no labels to calibrate against, so the estimator must sit near the axis on its own. Squaring p_e weights the core, where the axis is. Chosen by a leaderboard comparison against uncalibrated half-max. |
| `SCAN_IP_FRAC` (`position.py`) | 0.6 | The vertical component is mostly constant during the steady-state (high Ip) of the shot, so the target is fixed across the entire shot. Frames above this value are used. Mostly to eliminate ramp frames. |
| `SCAN_STRIDE` (`position.py`) | 4 | To reduce computation, only every fourth frame is considered in the above. |
| Boundary search domain, DIII-D (`machine.py`) | training-set envelope + 2 cells  | Chosen to mimic how the envelope in the scorer is found. |
| Boundary search domain, MAST (`machine.py`) | whole grid | Was found to be the best of a couple alternatives on the leaderboard. |
| Law operator stride (`law.py`) | 4 | Flux is smooth and we use bicubic cells, so we reduce computation. |
| `PL_ERODE` (`train/geometry.py`) | 2 | Small separation of the plasma away from the walls, two chosen as in boundary domain. |
| `EDGE` (`head.py`); read-out levels (`readout.py`) | ψn 0.995; 0.999 and 0.95 | ψn = 1 passes through the X-point and is not smooth; 0.995 and 0.999 sit just inside it but are otherwise arbitrary and only different because they are in different files. q95 is defined at 0.95. |
| `U_MAX` (`density.py`) | 1.0 | Bounds the learned density's multiplier, so it stays a redistribution. |
| Solenoid row weight, MAST (`train/geometry.py`) | 0.5 | Measured from MAST inputs. Set by comparing the flat-top loop voltage with Sauter resistivity from Thomson T_e. |
| Z_eff, ln Λ, T_sep (`models/resistivity.json`) | 1.5, 17, 0.2 x T_e(ψn 0.95) | Standard values: a clean deuterium plasma has Z_eff 1-2, ln Λ 17 is typical for tokamaks, and the edge temperature falls steeply. 1.5 and 0.2 tied for best in a small comparison on DIII-D. |
| Diffusion grid and step (`models/resistivity.json`) | 96 nodes; 4 steps per EFIT interval | Fine enough to resolve the diffusion across the profile and between frames. |
| Multiplier inputs (`train/resistivity.py`) | ρ, ln(T_e/T_e0), ln q, bias | ν* and ε already enter Sauter's formula, so they are left out to avoid counting them twice. |
| Breakdown and floors (`diffusion.py`) | Ip > 2% of peak, start ≤ 0.05 s, no jump > 10%, ≥ 20 ms before the first frame; T_e ≥ 5 eV (edge 10), n_e ≥ 1e17 m^-3, q ≥ 0.5 | The diffusion starts when the current does, with a linear ramp if the trace jumps. The floors keep the formulas finite where Thomson reads zero. Round values. |
| Axis calibration size; density stages (`train/`) | 112 shots; two stages | From 112 shots on, the held-out error stops changing across seeds. The density trains in two stages because a teacher-forced start ends better than a flat one. |
| Profile head and density variant (`train/`) | errors-in-variables inputs; weight decay 0.1 | The head is trained on noisy inputs, matching the error of the features it sees at inference. Weight decay keeps the density a redistribution. |
| Validity guard, learned density | switches (`--no-guard`, `--identity-density`) | On/off switches; the three submitted combinations are the three Final entries. |

## Compute

- **GPU:** 0 GPU-hours. Training and inference run on the CPU only.
- **Hardware:** one AMD Ryzen 9 9900X (12 cores, 24 threads), 62 GB RAM.
- **Training** (`python -m train --out <dir> --workers 20`, the whole model, both machines): 2 h 05 min wall-clock,
  measured in the locked environment. No separate data-generation step exists; the training steps' equilibrium
  solves are included in that time.
- **Inference** (`python -m elmeq.export run`, 20-22 workers): `diii_d_private_test` (879 shots) 2 h 19 min,
  `mast_private_test` (1205 shots) 39 min.

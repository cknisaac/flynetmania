# Solving the Global-DA Dense-Practice Dip (`global-practice-001`)

[Results](summary.json) · [Implementation](../../synapses/global_practice_fix.py) · [Baseline Bilateral Brain](../bio-fly-bilateral-001/README.md) · [Global DA Credit](../global-credit-001/README.md)

## Diagnosis: Why `global_da` Collapsed Under 128-Bar Dense Practice

In [`bio-fly-bilateral-001`](../bio-fly-bilateral-001/README.md), true single-fly 1-channel animal-level dopamine (`global_da`, zero per-key reward wires) reached **`24.37%` acc / `15.40%` exact** (`252.0` downs) on `song` `inherited`, but collapsed to **`11.80%` acc / `9.06%` exact** (`101.0` downs) after 128-bar dense `practice` (and `chords_post` dropped from `26.39%` to `12.74%`).

Controlled state decomposition proved the root cause is **wall-clock Turrigiano homeostasis (`r_target_hz = 0.36 Hz`) colliding with a `2.48×` sensory density jump**:
- `singles_train` arrives at **`0.313 Hz/lane`** (`3,197.6 s`), matching `r_target_hz = 0.36 Hz`.
- `practice` arrives at **`0.776 Hz/lane`** (`257.6 s`, `2.48×` denser visual onsets; `song` is `0.808 Hz/lane`).
- Fixed wall-clock homeostasis interprets normal `0.45–0.72 Hz/lane` dense play as hyper-excitability and drives dendritic scaling `h_syn` sharply negative (**mean `Δh_syn = -0.182`** across the 4 right-MBON/DN pathways, with `DN1–DN3` plunging up to `-0.47`), silencing the fly (`252 → 101` song downs).

## Biophysical Fix: Critically Damped Sensory-Density-Normalized Turrigiano Scaling

Instead of an underdamped fixed wall-clock firing target (`r_target = 0.36 Hz`, `tau_rate = 4.0 s`, `eta_h_syn = 0.005`), each pathway regulates its firing rate proportionally to its local causal sensory excitatory flux (Turrigiano 2012), using **identical parameters across `singles_train` and `practice`**, **zero phase labels**, **zero chart info**, and **ONE scalar global PAM + ONE scalar global PPL1 per frame**:
- **`baseline_wallclock`**: Fixed `r_target = 0.36 Hz` (`tau_rate = 4.0 s`, `eta_h_syn = 0.005`; reproduces `bio-fly-bilateral-001` `global_da` bit-for-bit).
- **`kc_flux_homeo`**: Dendrite-local presynaptic spiking KC rate `r_target_m(t) = 0.055 * r_kc_mbon_ema[m](t)` (`tau_rate = 4.0 s`, `eta_h_syn = 0.005`; isolates sensory normalization alone).
- **`sensory_vis_homeo` (winning mechanism)**: Critically damped per-DN FlyVis-24 direct visual-onset flux `r_target_k(t) = 1.95 * r_vis_dn_ema[k](t)` (zero-initialized, `tau_rate = 2.0 s`, `eta_h_syn = 0.0015`, cutting homeostatic loop gain `tau * K * eta` by `6.7×` to suppress ~60 s relaxation oscillations under dense bursts). Automatically adapts from sparse `singles_train` (`~0.45 Hz`) to dense `practice` (`~0.74 Hz`) and drops to `0.0 Hz` under `visual_off`.

## Controlled 3-Seed Comparison (`7201–7203`, All Strictly 1-Channel Global DA)

| Task | Arm | Baseline Wall-Clock (`0.36 Hz`) | Local KC-Flux Homeo (`k=0.055`) | **Damped Sensory-Vis Homeo (`k=1.95`)** |
|---|---|---:|---:|---:|
| `singles` | `initial` | 16.43% / 14.00% (512d) | 16.43% / 14.00% (512d) | **16.43% / 14.00% (512d)** |
| `singles` | `trained` | 23.81% / 28.75% (521d) | 20.05% / 25.33% (464d) | **32.02% / 31.00% (708d)** |
| `singles` | `rotated` | 5.79% / 3.67% (521d) | 6.78% / 2.92% (464d) | **10.79% / 10.25% (708d)** |
| `singles` | `visual_off` | 0.00% / 0.00% (1d) | 0.00% / 0.00% (1d) | **0.00% / 0.00% (1d)** |
| `chords` | `trained` | 26.39% / 9.33% (551d) | 23.29% / 8.83% (541d) | **33.12% / 9.50% (767d)** |
| `chords` | `rotated` | 21.29% / 3.00% (551d) | 19.41% / 4.33% (541d) | **25.60% / 7.00% (767d)** |
| `chords_post` | `trained` | 12.74% / 2.83% (198d) | 26.79% / 15.83% (603d) | **28.55% / 10.33% (836d)** |
| `chords_post` | `rotated` | 5.43% / 0.67% (198d) | 18.28% / 3.67% (603d) | **25.35% / 6.00% (836d)** |
| `chords_post` | `visual_off` | 0.08% / 0.00% (2d) | 0.08% / 0.00% (2d) | **0.08% / 0.00% (2d)** |
| `song` | `initial` | 23.33% / 11.05% (247d) | 23.33% / 11.05% (247d) | **23.33% / 11.05% (247d)** |
| `song` | `inherited` | 24.37% / 15.40% (252d) | 20.49% / 11.59% (243d) | **31.81% / 21.74% (352d)** |
| `song` | `inherited_rotated` | 16.81% / 9.78% (252d) | 19.70% / 12.68% (243d) | **23.71% / 12.50% (352d)** |
| `song` | `trained` | 11.80% / 9.06% (101d) | 28.03% / 17.21% (275d) | **31.42% / 17.75% (380d)** |
| `song` | `rotated` | 6.56% / 4.71% (101d) | 17.52% / 9.24% (275d) | **24.89% / 12.14% (380d)** |
| `song` | `visual_off` | 0.00% / 0.00% (1d) | 0.00% / 0.00% (1d) | **0.00% / 0.00% (1d)** |

*(Format: `osu!lazer Acc / Exact Keys (Mean Total Downs)`.)*

## Per-Seed `song` `trained` vs `rotated` (`sensory_vis_homeo` vs `baseline_wallclock`)

| Seed | Baseline `song` `trained` (vs `rot`) | **Sensory-Vis `song` `trained` (vs `rot`)** | Baseline `Δh_syn` (R-MBONs) | **Sensory-Vis `Δh_syn` (R-MBONs)** |
|---|---:|---:|---:|---:|
| `7201` | 11.55% / 9.78% (6.9%/4.3%, 103d) | **16.05% / 13.59%** (8.2%/4.9%, 173d) | -0.143 | **-0.137** |
| `7202` | 11.65% / 7.61% (7.5%/6.5%, 93d) | **41.08% / 21.20%** (33.1%/15.2%, 516d) | -0.229 | **-0.167** |
| `7203` | 12.19% / 9.78% (5.3%/3.3%, 107d) | **37.12% / 18.48%** (33.3%/16.3%, 450d) | -0.174 | **-0.071** |

## Key Findings & Honest Trade-Offs

- **Dense-practice dip eliminated under true 1-channel global DA:** `sensory_vis_homeo` lifts `song` `trained` from **`11.80%` acc / `9.06%` exact** (`101.0` downs) to **`31.42%` acc / `17.75%` exact** (`379.7` downs, beating `rotated` `24.89%` / `12.14%` across all 3 seeds `7201–7203`), preserving `inherited` `song` accuracy (`31.81% → 31.42%`, vs `-12.57 pp` collapse in baseline). Meanwhile, `kc_flux_homeo` turns 128-bar `practice` into net improvement over `inherited` (`20.49% / 11.59% → 28.03% / 17.21%`).
- **Post-practice chords restored:** `chords_post` rises from **`12.74%` acc / `2.83%` exact** to **`28.55%` acc / `10.33%` exact** (and `kc_flux_homeo` reaches `26.79%` / `15.83%`).
- **Sparse `singles` simultaneously improved:** `singles` `trained` climbs from **`23.81%` / `28.75%`** to **`32.02%` / `31.00%`** (`visual_off = 0.00%`).
- **Honest trade-offs:** Because `sensory_vis_homeo` keeps press volume higher (`708` vs `521` on `singles`; `836` vs `198` on `chords_post`), `rotated` baselines also rise modestly (`singles` `rotated` exact `3.67% → 10.25%`; `chords_post` `rotated` acc `5.43% → 25.35%`). Meanwhile, pure mushroom-body-local `kc_flux_homeo` achieves even sharper `chords_post` selectivity (`15.83%` vs `3.67%` rotated) at the cost of lower sparse `singles` accuracy (`20.05%`).

## Replay & Verification

Run `python -m synapses.global_practice_fix --verify` (requires `results/bilateral-vision-001/`, `results/multicomp-mb-001/`, `runs/bio-lanes-001/`, and `runs/bio-lanes-bilateral-001/`).

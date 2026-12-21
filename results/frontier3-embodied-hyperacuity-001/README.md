# Frontier 3B: Free-Standing `compliant` 2-DoF Thorax `MANC 3D` Pinnacle + Microsaccadic Retinal Hyperacuity

[Summary JSON](summary.json) · [Implementation](../../synapses/frontier3_embodied_hyperacuity.py) · [Tests](../../tests/test_frontier3_embodied_hyperacuity.py)

CPU-only verification (`CUDA_VISIBLE_DEVICES="-1"`) of the locked Phase 8 Connectome Pinnacle (`osu-pinnacle-001`, `pinnacle_v8_20_30_weights.npz`, **zero retraining**) across:
1. **Free-Standing `compliant` 2-DoF Thorax `MANC v1.2.3` (`1,394` COBA neurons) + 3D MuJoCo**: balancing body weight under gravity across `222 BPM` streams, chords, and concurrent LNs on `05_fd_another (S=28)` & `04_cc_omega (S=28)`.
2. ***Drosophila* Microsaccadic Retinal Hyperacuity (Juusola et al. 2017, *eLife*; Kemppainen et al. 2022, *PNAS*)**: resolving `S = 20` (`v = 0.396 px/ms`) optical Rayleigh crowding on `07_planet_shaper` (`6.03★`) via light-adapted `BoxEye` rhabdomere contraction (`kernel_size: 13 -> 9 -> 7 -> 5` + `|y - HIT_Y| <= 5 px`, keeping exact `721` ommatidia coordinates).

## 1. Tethered vs. Free-Standing `compliant` 2-DoF Thorax `MANC 3D` Pinnacle (`S = 28`)

- **Compliant Blank-Screen `0`-Press Gate (`g = 5.0, 6.0, 7.5 nS`)**: `passed=True` (`0` presses across all gains, `V in [-59.276, -45.005] mV`).
- **Optimal Compliant Gain**: `g_manc_lc10_hold_ns = g_manc_l2_off_ext_ns = 7.5 nS` (matching Phase 8's `6.0 nS` calibration!).

| Map (`Speed`) | Mode (`g`) | **MANC 3D Acc / Exact** | `Rotated` Acc | Misses | **Max Combo** | `[300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `Tail Med` | `Thorax z` (real mm, `min..max / std`) | `Pitch` (`min..max / std °`) | Peak Force | `MANC V` (mV) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|
| `05_fd_another` (`S=28`) | `tethered` (`6.0nS`) | **99.83% / 99.72%** | 28.85% | 1 | **2,833** | `[2888, 166, 2, 1, 0, 1]` | 98.88% | 100.00% | +3.0 ms | `1.6000..1.6000` (`σ=0.00000`) | `+0.00..+0.00` (`σ=0.000`) | `29.50 N` | `[-69.8, -43.5]` |
| `05_fd_another` (`S=28`) | `compliant` (`5.0nS`) | **99.65% / 99.72%** | 29.70% | 1 | **2,833** | `[2549, 505, 2, 1, 0, 1]` | 98.40% | 100.00% | +3.0 ms | `1.5898..1.6163` (`σ=0.00493`) | `-2.63..+0.96` (`σ=0.670`) | `29.72 N` | `[-69.8, -43.5]` |
| `05_fd_another` (`S=28`) | `compliant` (`6.0nS`) | **99.67% / 99.72%** | 29.73% | 1 | **2,833** | `[2579, 475, 2, 1, 0, 1]` | 98.31% | 100.00% | +3.0 ms | `1.5885..1.6162` (`σ=0.00498`) | `-2.62..+1.15` (`σ=0.677`) | `28.98 N` | `[-69.8, -43.5]` |
| `05_fd_another` (`S=28`) | `compliant` (`7.5nS`) | **99.67% / 99.72%** | 29.66% | 1 | **2,833** | `[2574, 480, 2, 1, 0, 1]` | 98.33% | 100.00% | +3.0 ms | `1.5891..1.6173` (`σ=0.00501`) | `-2.78..+1.07` (`σ=0.681`) | `29.58 N` | `[-69.8, -43.5]` |
| `04_cc_omega` (`S=28`) | `tethered` (`6.0nS`) | **99.94% / 100.00%** | 25.58% | 0 | **1,145** | `[1100, 45, 0, 0, 0, 0]` | 95.07% | 100.00% | +4.0 ms | `1.6000..1.6000` (`σ=0.00000`) | `+0.00..+0.00` (`σ=0.000`) | `29.24 N` | `[-69.8, -43.5]` |
| `04_cc_omega` (`S=28`) | `compliant` (`5.0nS`) | **99.80% / 100.00%** | 25.11% | 0 | **1,145** | `[1006, 139, 0, 0, 0, 0]` | 93.81% | 100.00% | +5.0 ms | `1.5817..1.6161` (`σ=0.00474`) | `-2.62..+2.08` (`σ=0.645`) | `28.46 N` | `[-69.8, -43.5]` |
| `04_cc_omega` (`S=28`) | `compliant` (`6.0nS`) | **99.83% / 100.00%** | 25.13% | 0 | **1,145** | `[1027, 118, 0, 0, 0, 0]` | 93.77% | 100.00% | +5.0 ms | `1.5825..1.6164` (`σ=0.00476`) | `-2.65..+1.97` (`σ=0.647`) | `29.04 N` | `[-69.8, -43.5]` |
| `04_cc_omega` (`S=28`) | `compliant` (`7.5nS`) | **99.83% / 100.00%** | 25.20% | 0 | **1,145** | `[1029, 116, 0, 0, 0, 0]` | 93.79% | 100.00% | +1.0 ms | `1.5826..1.6160` (`σ=0.00479`) | `-2.60..+1.96` (`σ=0.651`) | `28.68 N` | `[-69.8, -43.5]` |

## 2. *Drosophila* Microsaccadic Retinal Hyperacuity (`S = 20` Diffraction Breakthrough)

- **BoxEye Zero-Gates (`kernel_size in [13, 9, 7, 5]`, `|y - HIT_Y| <= 5 px`)**: `passed=True` (all blank/uniform `< 1e-6`, `blank_exact_zero=True`, blank/steady/ramp presses=`0/0/0`, strict causality=`True`).
- **MB Necessity on `07_planet_shaper S = 20` (`ks = 5`)**: Trained **`96.30%`** vs Naive `47.86%` (`+48.44 pp`) and MB-Ablated `48.38%` (`+47.92 pp`).

### 2A. Rhabdomere Acceptance Kernel Sweep on `07_planet_shaper` (`6.03★`, `S = 20`, Zero Retraining)

| `BoxEye` `kernel_size` | `90–120 ms` Jack `s_hit` Valley (`Med` / `Mean`) | **OD9 Acc** | **Exact Keys** | **Misses** | **Max Combo** | `[300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `Rotated` Acc |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `13 px` (`|y-HIT_Y|<=5`) | `0.2692` / `0.2530` | **84.59%** | **75.16%** | **900** | **255** | `[4704, 332, 13, 5, 6, 900]` | 94.51% | 95.08% | 40.90% |
| `9 px` (`|y-HIT_Y|<=5`) | `0.1667` / `0.1435` | **91.63%** | **86.28%** | **481** | **255** | `[5107, 350, 11, 5, 6, 481]` | 95.30% | 96.37% | 42.84% |
| `7 px` (`|y-HIT_Y|<=5`) | `0.0714` / `0.0669` | **94.57%** | **91.13%** | **308** | **262** | `[5336, 296, 11, 4, 5, 308]` | 95.68% | 97.15% | 43.56% |
| `5 px` (`|y-HIT_Y|<=5`) | `0.0000` / `0.0000` | **96.30%** | **93.98%** | **206** | **321** | `[5509, 225, 11, 4, 5, 206]` | 95.50% | 97.41% | 43.97% |

### 2B. Cross-Map & Cross-Speed Regression Check (`ks = 13` Baseline vs. `ks = 5` Hyperacuity)

| Map (`Speed`) | Variant | `90–120 ms` Valley `Med` | **OD9 Acc / Exact** | **Misses** | **Max Combo** | `LN Cov` | `Conc LN` | `Rotated` Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `07_planet_shaper` (`S=20`) | Baseline (`ks=13`) | `0.2692` | **84.59% / 75.16%** | 900 | 255 | 94.51% | 95.08% | 40.90% |
| `07_planet_shaper` (`S=20`) | **Hyperacuity (`ks=5`)** | `0.0000` | **96.30% / 93.98%** | 206 | 321 | 95.50% | 97.41% | 43.97% |
| `07_planet_shaper` (`S=28`) | Baseline (`ks=13`) | `0.0000` | **99.12% / 99.15%** | 46 | 747 | 96.78% | 97.93% | 44.46% |
| `07_planet_shaper` (`S=28`) | **Hyperacuity (`ks=5`)** | `0.0000` | **99.26% / 99.34%** | 38 | 1,677 | 96.01% | 97.93% | 44.31% |
| `06_cc_insane` (`S=20`) | Baseline (`ks=13`) | `0.4115` | **94.89% / 95.20%** | 85 | 284 | 91.83% | 94.84% | 32.78% |
| `06_cc_insane` (`S=20`) | **Hyperacuity (`ks=5`)** | `0.2000` | **95.92% / 96.59%** | 67 | 288 | 92.65% | 96.07% | 33.89% |
| `04_cc_omega` (`S=20`) | Baseline (`ks=13`) | — | **99.74% / 99.49%** | 2 | 953 | 98.80% | 100.00% | 25.00% |
| `04_cc_omega` (`S=20`) | **Hyperacuity (`ks=5`)** | — | **99.94% / 99.83%** | 0 | 1,145 | 97.89% | 100.00% | 25.40% |

## 3. Verification

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.frontier3_embodied_hyperacuity --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_frontier3_embodied_hyperacuity.py -v
```

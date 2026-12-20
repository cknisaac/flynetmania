# Level 5 v2 3-Stage Behavioral Shaping Campaign (`level5-v2-shaping-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](shaping_v2_weights.npz) · [Implementation](../../synapses/level5_v2_shaping_training.py) · [Tests](../../tests/test_level5_v2_shaping_training.py)

Causal 3-stage operant shaping (**Hit Notes First -> Tighten Timing -> OD9 Precision Polish**) on the bug-fixed 100% conductance-based (`COBA`, 1 ms) Level 5 v2 unified brain (`synapses/level5_v2_unified.py`), trained strictly on `singles_train` and `practice` (zero test-split leakage, zero backprop, exact unmodified OD9 `behavior/core.py` test evaluation).

## 1. Regime A (`compartment_da`) 6-Seed Head-to-Head vs Fixed-OD9 Spaced & Single-Pass

| Task | Arm | Shaping Dev (`7201–7203`) Acc / Exact | **Shaping OOS (`7301–7303`) Acc / Exact** | **Shaping 6-Seed Acc / Exact (FH%)** | Fixed-OD9 Spaced 6-Seed Acc / Exact (FH%) | Single-Pass 6-Seed Acc / Exact | Gain vs Fixed-OD9 (`Acc` / `Exact` / `FH`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | 18.85% / 12.17% | **18.76% / 12.17%** | **18.80% / 12.17% (25.8%)** | 18.80% / 12.17% (25.8%) | 18.80% / 12.17% | +0.00% / +0.00% / +0.0% |
| `singles` | `trained` | 43.73% / 43.67% | **43.50% / 47.25%** | **43.62% / 45.46% (47.6%)** | 43.81% / 46.00% (48.6%) | 41.02% / 25.12% | -0.20% / -0.54% / -1.0% |
| `singles` | `rotated` | 9.90% / 3.92% | **9.56% / 3.92%** | **9.73% / 3.92% (6.8%)** | 9.32% / 3.92% (6.8%) | 22.58% / 3.88% | +0.42% / +0.00% / +0.0% |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.08%** | **0.00% / 0.04% (0.0%)** | 0.00% / 0.04% (0.0%) | 0.00% / 0.04% | +0.00% / +0.00% / +0.0% |
| `chords` | `initial` | 25.07% / 12.00% | **25.99% / 12.33%** | **25.53% / 12.17% (32.5%)** | 25.53% / 12.17% (32.5%) | 25.53% / 12.17% | +0.00% / +0.00% / +0.0% |
| `chords` | `trained` | 27.03% / 14.17% | **26.52% / 10.33%** | **26.77% / 12.25% (30.5%)** | 40.10% / 14.50% (42.7%) | 35.88% / 12.00% | -13.33% / -2.25% / -12.2% |
| `chords` | `rotated` | 22.54% / 4.67% | **21.58% / 4.67%** | **22.06% / 4.67% (19.7%)** | 34.58% / 6.17% (28.3%) | 33.38% / 6.83% | -12.51% / -1.50% / -8.5% |
| `chords` | `visual_off` | 0.00% / 0.00% | **0.11% / 0.00%** | **0.05% / 0.00% (0.1%)** | 0.05% / 0.00% (0.1%) | 0.05% / 0.00% | +0.00% / +0.00% / +0.0% |
| `chords_post` | `trained` | 35.63% / 13.50% | **35.31% / 15.17%** | **35.47% / 14.33% (43.8%)** | 36.60% / 15.42% (44.6%) | 38.84% / 10.92% | -1.13% / -1.08% / -0.8% |
| `chords_post` | `rotated` | 26.18% / 4.17% | **24.15% / 3.33%** | **25.17% / 3.75% (24.2%)** | 25.90% / 4.17% (25.1%) | 31.88% / 4.67% | -0.73% / -0.42% / -1.0% |
| `chords_post` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00% (0.0%)** | 0.00% / 0.00% (0.0%) | 0.00% / 0.00% | +0.00% / +0.00% / +0.0% |
| `song` | `initial` | 28.17% / 11.05% | **24.46% / 9.24%** | **26.31% / 10.14% (34.9%)** | 26.31% / 10.14% (34.9%) | 26.31% / 10.14% | +0.00% / +0.00% / +0.0% |
| `song` | `av_sync` | 41.49% / 22.64% | **40.25% / 24.64%** | **40.87% / 23.64% (49.7%)** | 40.63% / 23.28% (50.3%) | 40.48% / 18.39% | +0.24% / +0.36% / -0.6% |
| `song` | `av_shifted_187ms` | 41.40% / 22.64% | **40.90% / 25.18%** | **41.15% / 23.91% (49.8%)** | 40.57% / 23.73% (50.0%) | 40.13% / 18.03% | +0.58% / +0.18% / -0.2% |
| `song` | `rotated` | 21.32% / 5.25% | **21.37% / 6.88%** | **21.35% / 6.07% (22.6%)** | 20.86% / 5.62% (22.7%) | 29.29% / 7.43% | +0.48% / +0.45% / -0.1% |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00% (0.0%)** | 0.00% / 0.00% (0.0%) | 0.00% / 0.00% | +0.00% / +0.00% / +0.0% |

### Regime A Stage-by-Stage Progression (`all_6seed`)

| Stage | Passes | `singles` Acc / Exact / FH% (`dt`) | `chords_post` Acc / Exact / FH% (`dt`) | `song` (`av_sync`) Acc / Exact / FH% (`dt`) |
|---|---:|---:|---:|---:|
| Initial (Untrained) | 0 | 18.80% / 12.17% / 25.8% (`+32.1ms`) | 25.70% / 11.00% / 31.2% (`+33.5ms`) | **26.31% / 10.14% / 34.9%** (`+43.1ms`) |
| Stage 1: Hit Notes First | 2 | 32.11% / 29.71% / 33.0% (`+6.8ms`) | 30.68% / 13.92% / 36.8% (`+22.9ms`) | **36.22% / 17.21% / 44.7%** (`+18.0ms`) |
| Stage 2: Tighten Timing | 5 | 38.19% / 29.33% / 39.2% (`+9.1ms`) | 35.85% / 11.50% / 43.1% (`+21.1ms`) | **40.12% / 18.75% / 48.2%** (`+24.4ms`) |
| Stage 3: OD9 Precision Polish | 7 | 43.62% / 45.46% / 47.6% (`+6.8ms`) | 35.47% / 14.33% / 43.8% (`+24.7ms`) | **40.87% / 23.64% / 49.7%** (`+20.1ms`) |

### Regime A Judgment Count Breakdown (`all_6seed` Total `[Perf, Great, Good, Ok, Meh, Miss]`)

| Task | Method | `[Perf, Great, Good, Ok, Meh, Miss]` | Miss Rate | Downs / Note | Utility |
|---|---|---|---:|---:|---:|
| `singles` | Shaping (`level5-v2-shaping-001`) | `[266, 377, 511, 158, 141, 947]` | **39.5%** | 456.7 | **-0.036** |
| `singles` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[254, 387, 515, 169, 145, 930]` | 38.8% | 445.2 | -0.028 |
| `chords_post` | Shaping (`level5-v2-shaping-001`) | `[186, 262, 518, 170, 74, 1190]` | **49.6%** | 417.2 | **-0.207** |
| `chords_post` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[189, 260, 566, 157, 67, 1161]` | 48.4% | 400.2 | -0.186 |
| `song` | Shaping (`level5-v2-shaping-001`) | `[91, 151, 362, 117, 28, 523]` | **41.1%** | 222.5 | **-0.083** |
| `song` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[87, 150, 372, 104, 26, 533]` | 41.9% | 218.7 | -0.093 |

## 2. Regime B (`global_da`, 1-Channel Animal-Level DA) 6-Seed Shaping vs Fixed-OD9 Spaced

| Task | Arm | Shaping Dev Acc / Exact | **Shaping OOS Acc / Exact** | **Shaping 6-Seed Acc / Exact (FH%)** | Fixed-OD9 Spaced 6-Seed Acc / Exact (FH%) | Gain vs Fixed-OD9 |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `trained` | 28.87% / 26.00% | **28.33% / 27.67%** | **28.60% / 26.83% (32.6%)** | 29.07% / 24.83% (31.5%) | -0.47% / +2.00% |
| `singles` | `rotated` | 9.40% / 2.42% | **8.45% / 2.67%** | **8.92% / 2.54% (6.6%)** | 11.14% / 3.50% (6.7%) | -2.21% / -0.96% |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.08% / 0.08%** | **0.04% / 0.04% (0.0%)** | 0.04% / 0.04% (0.0%) | +0.00% / +0.00% |
| `chords_post` | `trained` | 31.57% / 12.67% | **29.79% / 12.00%** | **30.68% / 12.33% (33.5%)** | 31.64% / 10.17% (33.3%) | -0.96% / +2.17% |
| `chords_post` | `rotated` | 31.07% / 4.33% | **30.66% / 5.67%** | **30.87% / 5.00% (28.4%)** | 31.86% / 4.17% (29.8%) | -1.00% / +0.83% |
| `chords_post` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00% (0.0%)** | 0.00% / 0.00% (0.0%) | +0.00% / +0.00% |
| `song` | `trained` | 35.45% / 14.13% | **34.78% / 13.22%** | **35.11% / 13.68% (40.6%)** | 35.52% / 13.04% (41.4%) | -0.41% / +0.63% |
| `song` | `rotated` | 29.38% / 9.78% | **30.30% / 11.05%** | **29.84% / 10.42% (27.8%)** | 29.11% / 9.60% (27.4%) | +0.73% / +0.82% |
| `song` | `visual_off` | 0.00% / 0.00% | **0.15% / 0.00%** | **0.08% / 0.00% (0.1%)** | 0.08% / 0.00% (0.1%) | +0.00% / +0.00% |

### Regime B Stage-by-Stage Progression (`all_6seed`)

| Stage | Passes | `singles` Acc / Exact / FH% (`dt`) | `chords_post` Acc / Exact / FH% (`dt`) | `song` Acc / Exact / FH% (`dt`) |
|---|---:|---:|---:|---:|
| Initial (Untrained) | 0 | 19.04% / 12.58% / 25.7% (`+32.9ms`) | 25.80% / 12.42% / 32.3% (`+35.3ms`) | **27.55% / 9.15% / 36.7%** (`+42.4ms`) |
| Stage 1: Hit Notes First | 2 | 22.38% / 25.58% / 31.4% (`+16.7ms`) | 22.95% / 8.33% / 32.6% (`+26.8ms`) | **27.42% / 10.69% / 36.0%** (`+32.1ms`) |
| Stage 2: Tighten Timing | 4 | 26.37% / 27.29% / 32.9% (`+25.9ms`) | 26.92% / 9.00% / 35.9% (`+33.0ms`) | **31.20% / 13.22% / 40.2%** (`+31.7ms`) |
| Stage 3: OD9 Precision Polish | 6 | 28.60% / 26.83% / 32.6% (`+22.5ms`) | 30.68% / 12.33% / 33.5% (`+28.8ms`) | **35.11% / 13.68% / 40.6%** (`+31.5ms`) |

### Regime B Judgment Count Breakdown (`all_6seed` Total `[Perf, Great, Good, Ok, Meh, Miss]`)

| Task | Method | `[Perf, Great, Good, Ok, Meh, Miss]` | Miss Rate | Downs / Note | Utility |
|---|---|---|---:|---:|---:|
| `singles` | Shaping (`level5-v2-shaping-001`) | `[140, 157, 453, 208, 163, 1279]` | **53.3%** | 533.3 | **-0.307** |
| `singles` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[149, 160, 439, 229, 173, 1250]` | 52.1% | 568.0 | -0.291 |
| `chords_post` | Shaping (`level5-v2-shaping-001`) | `[208, 164, 424, 212, 119, 1273]` | **53.0%** | 574.0 | **-0.281** |
| `chords_post` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[204, 199, 435, 170, 114, 1278]` | 53.2% | 606.8 | -0.274 |
| `song` | Shaping (`level5-v2-shaping-001`) | `[95, 106, 279, 175, 43, 574]` | **45.1%** | 276.0 | **-0.171** |
| `song` | Fixed-OD9 Spaced (`level5-v2-trained-001`) | `[102, 105, 270, 187, 50, 558]` | 43.9% | 279.5 | -0.155 |

## 3. Seed `7201` Zero-Shot Transfer to `MANC v1.2.3` (1,394 Neurons) + 3D MuJoCo Legs

| Task | Body / Thorax | Arm | Acc / Exact | FH% | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) | Max Pitch / Roll (`deg`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **44.89% / 45.00%** | 49.0% | -0.015 | +13.01 | 29.23 | 0.00° / 0.00° |
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **8.20% / 3.75%** | 7.2% | -0.808 | +38.30 | 29.23 | 0.00° / 0.00° |
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 23.62 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **45.95% / 44.50%** | 49.0% | -0.006 | +11.24 | 15.71 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **8.45% / 3.75%** | 7.2% | -0.805 | +36.50 | 15.71 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 9.09 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **44.68% / 45.00%** | 49.0% | -0.018 | +13.94 | 12.32 | 2.10° / 2.55° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **8.11% / 3.75%** | 7.2% | -0.809 | +39.60 | 12.32 | 2.10° / 2.55° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 7.18 | 1.77° / 1.49° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **37.70% / 16.00%** | 48.5% | -0.136 | +28.49 | 29.23 | 0.00° / 0.00° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **30.08% / 2.50%** | 30.8% | -0.327 | +26.29 | 29.23 | 0.00° / 0.00° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 22.14 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **37.94% / 15.50%** | 48.5% | -0.134 | +27.11 | 15.54 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **30.12% / 3.00%** | 30.8% | -0.331 | +27.16 | 15.54 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 9.24 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **37.20% / 15.50%** | 48.8% | -0.140 | +28.42 | 11.86 | 2.36° / 2.63° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **29.20% / 2.50%** | 30.8% | -0.339 | +29.56 | 11.86 | 2.36° / 2.63° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 7.12 | 1.80° / 1.48° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **39.86% / 22.28%** | 48.6% | -0.079 | +19.92 | 29.22 | 0.00° / 0.00° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **20.39% / 9.78%** | 19.8% | -0.535 | +13.55 | 29.22 | 0.00° / 0.00° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 0.00 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **40.17% / 21.74%** | 49.5% | -0.067 | +20.31 | 15.68 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **20.39% / 9.24%** | 20.3% | -0.531 | +14.05 | 15.68 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 0.00 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **40.19% / 21.74%** | 49.1% | -0.070 | +22.17 | 12.97 | 2.23° / 2.36° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **20.86% / 9.78%** | 20.3% | -0.527 | +17.70 | 12.97 | 2.23° / 2.36° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **0.00% / 0.00%** | 0.0% | -1.000 | — | 0.00 | 0.01° / 0.00° |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_shaping_training.py -q
```

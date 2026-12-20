# Level 5 v2 Champion Accuracy Push (`level5-v2-accuracy-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](champion_v2_weights.npz) · [Implementation](../../synapses/level5_v2_accuracy_push.py) · [Tests](../../tests/test_level5_v2_accuracy_push.py)

Breaks the `~40%` miss ceiling of `level5-v2-shaping-001` while keeping **100% of Level 5 v2's validated biology intact** (`all_gates_passed = True`, `19/19` open-loop & coupled biophysical gates PASS, `0` blank presses in 1D & 3D, strict `singles_train + practice` training ONLY, exact unmodified OD9 `behavior/core.py` evaluation, zero backprop/lookahead).

## 1. Biophysical Gates (`19/19 PASS`) & Calibrated `CHAMPION_V2_CFG` Changes

- **Open-Loop & Coupled Gates (`19/19` PASS):** `blank_1d=0`, `blank_3d=0`, `stripe=0`, `3D_peak=0.0 N`, `V in [-71.649, -8.473] mV`.
- **Root Cause #1 (`MBON -> DN` vs `Shaker I_A` + `18`-IN `LAL/PS`):** Lowered tonic MBON baseline (`g_mbon_base_ns: 0.66 -> 0.58`, `g_ab_base_ns: 0.32 -> 0.28`), amplified `KC -> MBON` & `KCab-p -> MBON` drive (`kc_syn_scale: 0.10 -> 0.28`, `g_kc_mbon_exc_ns: 2.80 -> 6.00`, `g_kcabp_ab_exc_ns: 1.60 -> 4.00`, `g_ab_m2m_ns: 0.05 -> 0.20`), and balanced all 4 DN pathways (`g_dn0_base_ns: 0.58 -> 0.64`, `g_m20_to_dn0_ns: 2.60 -> 3.00`, `g_mbon09L_to_m20_ns: 1.00 -> 1.90`, `g_mbon35L_to_dn1_ns: 0.95 -> 1.30`, `g_mbon27L_to_dn2_ns: 1.20 -> 1.70`, `g_mbon32L_to_dn2_ns: 0.38 -> 0.65`, `g_lal_to_dn3_ns: 1.25 -> 1.30`, `g_mbon32L_to_lal_ns: 2.80 -> 3.40`, `g_bg_inh_ns: 0.45 -> 0.54`).
- **Root Cause #2 (Retinotopic `dn4` Selectivity):** Sharpened `dn4_own_mix: 0.60 -> 0.92` and `g_vis_dn_ns: 0.70 -> 0.58`.
- **Root Cause #3 & #4 (`w_max` + `24`-Unit `JO-A/B` Audio Anticipation):** Increased `w_max: 1.00 -> 1.25`, `homeo_rate: 0.003 -> 0.0018`, `aud_syn_scale: 0.025 -> 0.18`, `g_aud_mbon_exc_ns: 0.45 -> 0.75` (plus `gda_h_syn_max: 0.85 -> 0.35`, `gda_damped_eta_h_syn: 0.0020 -> 0.0010` for `global_da`).

## 2. Four-Way 6-Seed Head-to-Head (`compartment_da`, Untouched OOS `7301–7303`)

| Task | Arm | Champ Dev (`7201–7203`) Acc / Exact | **Champ OOS (`7301–7303`) Acc / Exact** | **Champ 6-Seed Acc / Exact (FH%)** | v2 Shaping Default 6-Seed | v2 Single-Pass 6-Seed | v0 COBA-2C (Simpler Bio) | Champ 6-Seed Utility |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | 21.48% / 14.83% | **21.63% / 15.58%** | **21.56% / 15.21% (15.2%)** | 18.80% / 12.17% | 18.80% / 12.17% | 25.17% / 13.92% | **-0.465** |
| `singles` | `trained` | 46.50% / 50.75% | **48.61% / 47.83%** | **47.55% / 49.29% (54.3%)** | 43.62% / 45.46% | 41.02% / 25.12% | 47.72% / 45.33% | **+0.134** |
| `singles` | `rotated` | 9.69% / 4.00% | **12.11% / 4.58%** | **10.90% / 4.29% (7.8%)** | 9.73% / 3.92% | 22.58% / 3.88% | 11.05% / 4.62% | **-0.756** |
| `singles` | `visual_off` | 0.86% / 1.42% | **0.78% / 1.42%** | **0.82% / 1.42% (1.2%)** | 0.00% / 0.04% | 0.00% / 0.04% | 0.11% / 0.12% | **-0.979** |
| `chords` | `initial` | 18.91% / 10.50% | **19.18% / 9.17%** | **19.04% / 9.83% (25.5%)** | 25.53% / 12.17% | 25.53% / 12.17% | 30.86% / 10.92% | **-0.524** |
| `chords` | `trained` | 19.17% / 9.50% | **20.48% / 12.17%** | **19.83% / 10.83% (30.3%)** | 26.77% / 12.25% | 35.88% / 12.00% | 38.95% / 13.92% | **-0.499** |
| `chords` | `rotated` | 14.07% / 2.17% | **15.53% / 4.00%** | **14.80% / 3.08% (15.2%)** | 22.06% / 4.67% | 33.38% / 6.83% | 26.15% / 2.58% | **-0.654** |
| `chords` | `visual_off` | 0.58% / 0.00% | **0.73% / 0.00%** | **0.65% / 0.00% (1.0%)** | 0.05% / 0.00% | 0.05% / 0.00% | 0.08% / 0.00% | **-0.984** |
| `chords_post` | `trained` | 33.66% / 16.83% | **32.78% / 14.00%** | **33.22% / 15.42% (42.8%)** | 35.47% / 14.33% | 38.84% / 10.92% | 36.44% / 13.50% | **-0.225** |
| `chords_post` | `rotated` | 21.81% / 3.50% | **21.71% / 3.17%** | **21.76% / 3.33% (22.1%)** | 25.17% / 3.75% | 31.88% / 4.67% | 25.33% / 3.83% | **-0.509** |
| `chords_post` | `visual_off` | 1.19% / 0.00% | **1.10% / 0.00%** | **1.15% / 0.00% (1.6%)** | 0.00% / 0.00% | 0.00% / 0.00% | 0.05% / 0.00% | **-0.974** |
| `song` | `initial` | 22.49% / 11.41% | **21.63% / 13.04%** | **22.06% / 12.23% (28.9%)** | 26.31% / 10.14% | 26.31% / 10.14% | 30.48% / 10.51% | **-0.439** |
| `song` | `av_sync` | 43.23% / 24.28% | **39.56% / 22.10%** | **41.40% / 23.19% (51.1%)** | 40.87% / 23.64% | 40.48% / 18.39% | 43.59% / 23.64% | **-0.040** |
| `song` | `av_shifted_187ms` | 42.56% / 23.37% | **39.00% / 22.46%** | **40.78% / 22.92% (50.6%)** | 41.15% / 23.91% | 40.13% / 18.03% | — | **-0.049** |
| `song` | `rotated` | 19.84% / 7.97% | **17.74% / 6.34%** | **18.79% / 7.16% (19.4%)** | 21.35% / 6.07% | 29.29% / 7.43% | 20.76% / 4.08% | **-0.566** |
| `song` | `visual_off` | 0.80% / 0.36% | **0.88% / 0.36%** | **0.84% / 0.36% (1.3%)** | 0.00% / 0.00% | 0.00% / 0.00% | 0.24% / 0.18% | **-0.980** |

### Regime A Judgment Breakdown & Miss Rate (`all_6seed` Total `[Perf, Great, Good, Ok, Meh, Miss]`)

| Task | Method | `[Perf, Great, Good, Ok, Meh, Miss]` | Miss Rate | Downs / Note | Utility | `mean_dt` |
|---|---|---|---:|---:|---:|---:|
| `singles` | **Champion Accuracy Push** | `[238, 319, 636, 429, 194, 584]` | **24.3%** | 610.5 | **+0.134** | `-11.15ms` |
| `singles` | v2 3-Stage Shaping (Default) | `[266, 377, 511, 158, 141, 947]` | 39.5% | 456.7 | -0.036 | `+6.77ms` |
| `chords_post` | **Champion Accuracy Push** | `[159, 195, 544, 222, 104, 1176]` | **49.0%** | 405.3 | **-0.225** | `+11.36ms` |
| `chords_post` | v2 3-Stage Shaping (Default) | `[186, 262, 518, 170, 74, 1190]` | 49.6% | 417.2 | -0.207 | `+24.71ms` |
| `song` | **Champion Accuracy Push** | `[100, 143, 341, 163, 54, 471]` | **37.0%** | 240.5 | **-0.040** | `+14.35ms` |
| `song` | v2 3-Stage Shaping (Default) | `[91, 151, 362, 117, 28, 523]` | 41.1% | 222.5 | -0.083 | `+20.06ms` |

### Regime A Stage-by-Stage Progression (`all_6seed`)

| Stage | Passes | `singles` Acc / Exact / FH% (`dt`) | `chords_post` Acc / Exact / FH% (`dt`) | `song` (`av_sync`) Acc / Exact / FH% (`dt`) |
|---|---:|---:|---:|---:|
| Initial (Untrained) | 0 | 21.56% / 15.21% / 15.2% (`+13.5ms`) | 19.43% / 9.92% / 25.4% (`+22.4ms`) | **22.06% / 12.23% / 28.9%** (`+30.5ms`) |
| Stage 1: Hit Notes First | 1 | 36.05% / 45.50% / 43.8% (`-11.7ms`) | 26.08% / 12.92% / 37.4% (`+16.7ms`) | **32.03% / 18.30% / 43.9%** (`+9.0ms`) |
| Stage 2: Tighten Timing | 2 | 42.75% / 46.17% / 52.5% (`-14.8ms`) | 32.07% / 14.92% / 42.5% (`+11.9ms`) | **38.50% / 21.20% / 50.2%** (`+14.1ms`) |
| Stage 3: OD9 Precision Polish | 3 | 47.55% / 49.29% / 54.3% (`-11.2ms`) | 33.22% / 15.42% / 42.8% (`+11.4ms`) | **41.40% / 23.19% / 51.1%** (`+14.3ms`) |

## 3. Regime B (`global_da`, 1-Channel Animal-Level DA) 6-Seed Comparison

| Task | Arm | Champ Dev (`7201–7203`) | **Champ OOS (`7301–7303`)** | **Champ 6-Seed Acc / Exact (FH%)** | v2 Shaping Default 6-Seed | Champ Utility |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `trained` | 24.82% / 33.83% | **26.75% / 33.17%** | **25.78% / 33.50% (28.2%)** | 28.60% / 26.83% | -0.324 |
| `singles` | `rotated` | 6.01% / 4.08% | **6.96% / 4.92%** | **6.48% / 4.50% (4.0%)** | 8.92% / 2.54% | -0.853 |
| `singles` | `visual_off` | 0.69% / 1.25% | **0.99% / 1.67%** | **0.84% / 1.46% (1.2%)** | 0.04% / 0.04% | -0.979 |
| `chords_post` | `trained` | 28.50% / 14.50% | **33.28% / 16.50%** | **30.89% / 15.50% (36.9%)** | 30.68% / 12.33% | -0.234 |
| `chords_post` | `rotated` | 28.69% / 6.50% | **31.59% / 9.00%** | **30.14% / 7.75% (26.8%)** | 30.87% / 5.00% | -0.316 |
| `chords_post` | `visual_off` | 0.49% / 0.00% | **0.82% / 0.17%** | **0.66% / 0.08% (1.1%)** | 0.00% / 0.00% | -0.984 |
| `song` | `trained` | 32.91% / 17.21% | **31.89% / 12.86%** | **32.40% / 15.04% (39.6%)** | 35.11% / 13.68% | -0.200 |
| `song` | `rotated` | 21.66% / 7.07% | **24.93% / 9.96%** | **23.30% / 8.51% (21.5%)** | 29.84% / 10.42% | -0.476 |
| `song` | `visual_off` | 0.67% / 0.72% | **0.57% / 0.36%** | **0.62% / 0.54% (1.3%)** | 0.08% / 0.00% | -0.982 |

## 4. Seed `7201` Biological Mutant Verification (`compartment_da`)

| Condition | Singles Acc / Exact (Miss%) | Chords Post Acc / Exact | Song (`av_sync`) Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|
| `intact_champion` | 47.13% / 54.50% (24.5%) | 34.86% / 19.50% | **42.34% / 24.46%** | -0.021 |
| `fumin_ddat_ko` | 23.35% / 17.50% (60.2%) | 27.59% / 5.50% | **29.86% / 13.59%** | -0.259 |
| `no_nitric_oxide` | 48.41% / 56.00% (22.5%) | 32.52% / 14.50% | **39.40% / 25.00%** | -0.087 |
| `no_cacophony_ca` | 23.19% / 12.75% (58.8%) | 30.32% / 14.50% | **30.50% / 13.04%** | -0.242 |
| `no_shaker_ia` | 44.84% / 50.50% (26.5%) | 32.70% / 14.00% | **39.67% / 22.28%** | -0.072 |

## 5. Seed `7201` Zero-Shot Transfer to `MANC v1.2.3` (1,394 Neurons) + 3D MuJoCo Legs

| Task | Body / Thorax | Arm | Acc / Exact | FH% | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) | Max Pitch / Roll (`deg`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **47.81% / 55.50%** | 55.5% | +0.151 | -7.73ms | 29.23 | 0.00° / 0.00° |
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **9.30% / 4.50%** | 10.5% | -0.769 | +50.56ms | 29.23 | 0.00° / 0.00° |
| `singles` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **0.41% / 1.25%** | 1.2% | -0.984 | +0.00ms | 28.77 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **47.81% / 55.50%** | 55.5% | +0.152 | -9.08ms | 16.11 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **9.34% / 4.50%** | 10.5% | -0.769 | +48.57ms | 16.11 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **0.41% / 1.25%** | 1.2% | -0.984 | -2.00ms | 10.32 | 0.00° / 0.00° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **48.07% / 55.25%** | 56.0% | +0.159 | -6.70ms | 12.08 | 2.31° / 2.37° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **9.21% / 4.50%** | 10.5% | -0.773 | +50.48ms | 12.08 | 2.31° / 2.37° |
| `singles` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **0.41% / 1.25%** | 1.2% | -0.984 | +2.00ms | 10.14 | 1.86° / 2.28° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **34.17% / 20.00%** | 46.0% | -0.182 | +18.33ms | 29.23 | 0.00° / 0.00° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **24.34% / 4.50%** | 27.0% | -0.445 | +16.22ms | 29.23 | 0.00° / 0.00° |
| `chords_post` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **1.65% / 0.00%** | 2.2% | -0.962 | +22.50ms | 28.88 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **34.58% / 20.00%** | 45.8% | -0.180 | +17.29ms | 15.48 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **24.66% / 4.50%** | 27.0% | -0.442 | +14.69ms | 15.48 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **1.65% / 0.00%** | 2.2% | -0.961 | +20.00ms | 10.51 | 0.00° / 0.00° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **34.46% / 20.00%** | 45.8% | -0.181 | +20.32ms | 11.84 | 2.28° / 2.40° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **24.82% / 4.50%** | 26.8% | -0.441 | +15.90ms | 11.84 | 2.28° / 2.40° |
| `chords_post` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **1.65% / 0.00%** | 2.2% | -0.962 | +26.00ms | 10.04 | 1.87° / 1.80° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `trained` | **41.41% / 20.11%** | 51.9% | -0.022 | +19.08ms | 29.23 | 0.00° / 0.00° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `rotated` | **20.96% / 8.15%** | 18.4% | -0.532 | +13.41ms | 29.23 | 0.00° / 0.00° |
| `song` | Stylized 20-VNC + 3D (`tethered`) | `visual_off` | **1.01% / 0.54%** | 2.4% | -0.970 | +31.00ms | 29.11 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `trained` | **41.71% / 20.65%** | 51.9% | -0.020 | +17.28ms | 15.04 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `rotated` | **20.96% / 8.15%** | 18.4% | -0.532 | +12.06ms | 15.04 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`tethered`) | `visual_off` | **1.01% / 0.54%** | 2.4% | -0.970 | +29.00ms | 11.50 | 0.00° / 0.00° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `trained` | **41.87% / 21.20%** | 52.4% | -0.013 | +18.91ms | 12.13 | 2.36° / 2.56° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `rotated` | **20.88% / 8.70%** | 18.4% | -0.533 | +14.92ms | 12.13 | 2.36° / 2.56° |
| `song` | MANC v1.2.3 + 3D (`compliant` 2-DoF) | `visual_off` | **1.16% / 0.54%** | 2.4% | -0.968 | +31.00ms | 8.30 | 1.83° / 1.67° |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_accuracy_push.py -q
```

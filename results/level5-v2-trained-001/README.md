# Level 5 v2 Spaced-Repetition Training Campaign (`level5-v2-trained-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](trained_v2_weights.npz) · [Implementation](../../synapses/level5_v2_spaced_training.py) · [Tests](../../tests/test_level5_v2_spaced_training.py)

Full-compute multi-pass spaced-repetition training of the flagship 100% conductance-based (`COBA`, 1 ms) Level 5 v2 biological brain (`synapses/level5_v2_unified.py`) strictly on `singles_train` and `practice` (zero test-split leakage), with biophysical inter-session rest consolidation (`rest_consolidation_step`: `dDAT` clearance, `NOS/NO/cGMP` decay, `Dop1R1/cAMP/PKA` reset, and `DPM` 5-HT `w_fast -> w_slow` LTM transfer).

- **Schedule locked on Dev (`7201–7203`) with ZERO retuning on untouched OOS (`7301–7303`)**:
  - **Regime A (`compartment_da`):** `8`-pass spaced schedule (`7 x [singles_train -> rest -> practice -> rest] + singles_train -> rest`), annealed `rate = [8.0, 6.5, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5]`.
  - **Regime B (`global_da`, 1-channel DA, zero per-key wires & zero hand-WTA):** `6`-pass spaced schedule (`6 x [singles_train -> rest -> practice -> rest]`), annealed `gda_rate = [12.0, 9.5, 7.5, 5.5, 4.0, 3.0]`.

## 1. Regime A (`compartment_da`) 6-Seed Spaced-Trained vs Single-Pass Baseline

| Task | Arm | Spaced Dev (`7201–7203`) Acc / Exact | **Spaced Untouched OOS (`7301–7303`) Acc / Exact** | **Spaced 6-Seed Acc / Exact** | Single-Pass 6-Seed Acc / Exact | 6-Seed Gain (`Acc` / `Exact`) |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | 18.85% / 12.17% | **18.76% / 12.17%** | **18.80% / 12.17%** | 18.80% / 12.17% | +0.00% / +0.00% |
| `singles` | `trained` | 44.03% / 44.92% | **43.60% / 47.08%** | **43.81% / 46.00%** | 41.02% / 25.12% | +2.80% / +20.88% |
| `singles` | `rotated` | 9.65% / 4.08% | **8.98% / 3.75%** | **9.32% / 3.92%** | 22.58% / 3.88% | -13.26% / +0.04% |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.08%** | **0.00% / 0.04%** | 0.00% / 0.04% | +0.00% / +0.00% |
| `chords` | `initial` | 25.07% / 12.00% | **25.99% / 12.33%** | **25.53% / 12.17%** | 25.53% / 12.17% | +0.00% / +0.00% |
| `chords` | `trained` | 40.29% / 12.17% | **39.91% / 16.83%** | **40.10% / 14.50%** | 35.88% / 12.00% | +4.22% / +2.50% |
| `chords` | `rotated` | 35.68% / 6.00% | **33.48% / 6.33%** | **34.58% / 6.17%** | 33.38% / 6.83% | +1.20% / -0.67% |
| `chords` | `visual_off` | 0.00% / 0.00% | **0.11% / 0.00%** | **0.05% / 0.00%** | 0.05% / 0.00% | +0.00% / +0.00% |
| `chords_post` | `trained` | 35.88% / 14.50% | **37.32% / 16.33%** | **36.60% / 15.42%** | 38.84% / 10.92% | -2.24% / +4.50% |
| `chords_post` | `rotated` | 26.74% / 5.17% | **25.06% / 3.17%** | **25.90% / 4.17%** | 31.88% / 4.67% | -5.98% / -0.50% |
| `chords_post` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | 0.00% / 0.00% | +0.00% / +0.00% |
| `song` | `initial` | 28.17% / 11.05% | **24.46% / 9.24%** | **26.31% / 10.14%** | 26.31% / 10.14% | +0.00% / +0.00% |
| `song` | `av_sync` | 41.88% / 22.83% | **39.38% / 23.73%** | **40.63% / 23.28%** | 40.48% / 18.39% | +0.15% / +4.89% |
| `song` | `av_shifted_187ms` | 41.73% / 23.37% | **39.41% / 24.09%** | **40.57% / 23.73%** | 40.13% / 18.03% | +0.44% / +5.71% |
| `song` | `rotated` | 21.05% / 5.43% | **20.68% / 5.80%** | **20.86% / 5.62%** | 29.29% / 7.43% | -8.42% / -1.81% |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | 0.00% / 0.00% | +0.00% / +0.00% |

### Regime A Pass-by-Pass 6-Seed Learning Curve (`all_6seed`)

| Pass | `singles` Acc / Exact (rot) | `chords_post` Acc / Exact (rot) | `song` Acc / Exact (rot) |
|---:|---:|---:|---:|
| 1 | 37.27% / 21.87% (17.7%) | 38.02% / 9.08% (31.8%) | **41.17% / 19.02%** (28.3%) |
| 2 | 38.08% / 22.46% (17.2%) | 39.72% / 11.08% (33.0%) | **41.37% / 18.03%** (28.4%) |
| 4 | 38.68% / 23.54% (13.0%) | 38.08% / 9.08% (30.1%) | **40.54% / 16.94%** (27.1%) |
| 6 | 37.92% / 25.37% (11.2%) | 36.98% / 10.83% (28.9%) | **40.71% / 17.39%** (25.5%) |
| 8 | 43.81% / 46.00% (9.3%) | 36.60% / 15.42% (25.9%) | **40.63% / 23.28%** (20.9%) |

## 2. Regime B (`global_da`, 1-Channel Animal-Level DA) 6-Seed Spaced vs Single-Pass

| Task | Arm | Spaced Dev (`7201–7203`) Acc / Exact | **Spaced Untouched OOS (`7301–7303`) Acc / Exact** | **Spaced 6-Seed Acc / Exact** | Single-Pass Dev (`7201–7203`) Acc / Exact |
|---|---|---:|---:|---:|---:|
| `singles` | `trained` | 29.75% / 24.92% | **28.39% / 24.75%** | **29.07% / 24.83%** | 23.57% / 21.75% |
| `singles` | `rotated` | 10.54% / 2.92% | **11.73% / 4.08%** | **11.14% / 3.50%** | 14.15% / 3.00% |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.08% / 0.08%** | **0.04% / 0.04%** | 0.00% / 0.00% |
| `chords_post` | `trained` | 31.56% / 10.50% | **31.72% / 9.83%** | **31.64% / 10.17%** | 25.48% / 10.83% |
| `chords_post` | `rotated` | 32.21% / 4.50% | **31.52% / 3.83%** | **31.86% / 4.17%** | 24.62% / 3.17% |
| `chords_post` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | 0.00% / 0.00% |
| `song` | `trained` | 36.81% / 14.49% | **34.23% / 11.59%** | **35.52% / 13.04%** | 31.22% / 14.86% |
| `song` | `rotated` | 29.93% / 8.88% | **28.30% / 10.33%** | **29.11% / 9.60%** | 24.63% / 9.42% |
| `song` | `visual_off` | 0.00% / 0.00% | **0.15% / 0.00%** | **0.08% / 0.00%** | 0.00% / 0.00% |

### Regime B Pass-by-Pass 6-Seed Learning Curve (`all_6seed`)

| Pass | `singles` Acc / Exact (rot) | `chords_post` Acc / Exact (rot) | `song` Acc / Exact (rot) |
|---:|---:|---:|---:|
| 1 | 23.73% / 28.17% (7.8%) | 25.53% / 9.50% (25.4%) | **29.13% / 12.86%** (25.0%) |
| 2 | 23.38% / 25.50% (7.6%) | 24.16% / 8.58% (24.2%) | **29.70% / 11.96%** (23.3%) |
| 4 | 26.98% / 27.88% (8.2%) | 27.88% / 9.17% (24.5%) | **32.34% / 13.41%** (24.9%) |
| 6 | 29.07% / 24.83% (11.1%) | 31.64% / 10.17% (31.9%) | **35.52% / 13.04%** (29.1%) |

## 3. Seed `7201` 3D MuJoCo Embodied & `MANC v1.2.3` Transfer (`tethered`)

| Task | Condition | Arm | Acc / Exact | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) |
|---|---|---|---:|---:|---:|---:|
| `singles` | 1D Spaced -> 3D Zero-Shot | `trained` | **43.21% / 49.00%** | -0.034 | +9.23 | 29.23 |
| `singles` | 1D Spaced -> 3D Zero-Shot | `rotated` | **7.78% / 4.25%** | -0.812 | +26.30 | 29.23 |
| `singles` | 1D Spaced -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 23.62 |
| `singles` | 1D Spaced -> 3D Practice -> 3D | `trained` | **38.31% / 32.75%** | -0.132 | +13.09 | 29.23 |
| `singles` | 1D Spaced -> 3D Practice -> 3D | `rotated` | **10.70% / 4.25%** | -0.747 | +52.91 | 29.23 |
| `singles` | 1D Spaced -> 3D Practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 23.62 |
| `singles` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `trained` | **43.86% / 48.75%** | -0.028 | — | 14.31 |
| `singles` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `rotated` | **7.79% / 4.25%** | -0.814 | — | 14.31 |
| `singles` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 9.09 |
| `chords_post` | 1D Spaced -> 3D Zero-Shot | `trained` | **34.11% / 16.00%** | -0.207 | +31.51 | 29.23 |
| `chords_post` | 1D Spaced -> 3D Zero-Shot | `rotated` | **27.42% / 6.00%** | -0.380 | +34.40 | 29.23 |
| `chords_post` | 1D Spaced -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 22.14 |
| `chords_post` | 1D Spaced -> 3D Practice -> 3D | `trained` | **36.13% / 12.50%** | -0.169 | +21.35 | 29.23 |
| `chords_post` | 1D Spaced -> 3D Practice -> 3D | `rotated` | **30.80% / 3.50%** | -0.296 | +33.17 | 29.23 |
| `chords_post` | 1D Spaced -> 3D Practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 22.14 |
| `chords_post` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `trained` | **34.52% / 17.00%** | -0.203 | — | 16.07 |
| `chords_post` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `rotated` | **27.75% / 6.00%** | -0.377 | — | 16.07 |
| `chords_post` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 9.24 |
| `song` | 1D Spaced -> 3D Zero-Shot | `trained` | **40.09% / 21.74%** | -0.078 | +28.98 | 28.99 |
| `song` | 1D Spaced -> 3D Zero-Shot | `rotated` | **18.13% / 9.78%** | -0.587 | +22.36 | 28.99 |
| `song` | 1D Spaced -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 0.00 |
| `song` | 1D Spaced -> 3D Practice -> 3D | `trained` | **36.78% / 15.76%** | -0.140 | +35.62 | 29.23 |
| `song` | 1D Spaced -> 3D Practice -> 3D | `rotated` | **26.27% / 10.33%** | -0.422 | +15.53 | 29.23 |
| `song` | 1D Spaced -> 3D Practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 0.00 |
| `song` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `trained` | **40.30% / 23.91%** | -0.082 | — | 15.68 |
| `song` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `rotated` | **18.28% / 9.24%** | -0.587 | — | 15.68 |
| `song` | 1D Spaced -> MANC v1.2.3 + 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 0.00 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_spaced_training.py -q
```

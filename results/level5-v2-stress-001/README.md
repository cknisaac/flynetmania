# Level 5 v2 Biological Stress & Plasticity Suite (`level5-v2-stress-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_v2_reversal_and_speed.py) · [Tests](../../tests/test_level5_v2_reversal_and_speed.py)

Two closed-loop stress & plasticity experiments on the unmodified **Level 5 v2 Unified Brain** (`level5_v2_unified.py`), **Literal 1,394-Neuron `MANC v1.2.3` VNC** (`manc_v12_vnc.py`), and **3D Articulated MuJoCo Fly** (`manc_embodied_fly.py`) across dev seeds `7201–7203`:

## 1. Experiment 1 — Mid-Life Key-Remap Reversal Learning (`WT` vs `NOS` KO vs `fumin` `dDAT` KO)

- **Protocol:** Strict single-pass `singles_train + practice` under normal `(J, D, K, F)` mapping (`Phase A`), then cyclic 4-key permutation `(1, 2, 3, 0)` (`J->D->K->F->J`, 0 fixed points) across 1, 2, and 3 reversal passes (`Phase B`), evaluated on held-out `singles` & `song`.

### Held-Out `singles` Reversal Trajectory (`3-Seed Mean`)

| Condition | Phase A Acc / Exact | Pass 0 Drop (`New` Acc / `Old` Persev) | Pass 1 `New` / `Old` Acc (Strict Persev) | Pass 2 `New` / `Old` Acc (Strict Persev) | **Pass 3 `New` / `Old` Acc (Exact / Utility / Persev)** |
|---|---:|---:|---:|---:|---:|
| `WT_intact` | 38.60% / 22.00% | 12.19% / 36.25% | 17.55% / 18.37% (19.8%) | 17.03% / 14.08% (17.7%) | **18.10%** / 18.96% (9.1% / -0.561 / 20.8%) |
| `no_nitric_oxide` | 38.68% / 22.17% | 13.29% / 35.50% | 18.17% / 17.48% (19.9%) | 18.73% / 14.92% (18.3%) | **17.62%** / 18.01% (10.0% / -0.571 / 21.8%) |
| `fumin_ddat_ko` | 20.33% / 12.17% | 9.90% / 24.25% | 9.06% / 20.74% (26.5%) | 8.47% / 20.16% (26.3%) | **8.70%** / 20.57% (1.1% / -0.800 / 26.8%) |

### Held-Out `song` Reversal Trajectory (`3-Seed Mean`)

| Condition | Phase A Acc / Exact | Pass 0 Drop (`New` Acc / `Old` Persev) | Pass 1 `New` / `Old` Acc (Strict Persev) | Pass 2 `New` / `Old` Acc (Strict Persev) | **Pass 3 `New` / `Old` Acc (Exact / Utility / Persev)** |
|---|---:|---:|---:|---:|---:|
| `WT_intact` | 41.54% / 17.39% | 19.24% / 28.77% | 21.90% / 32.73% (21.9%) | 20.70% / 29.64% (20.3%) | **22.11%** / 32.12% (5.6% / -0.453 / 20.1%) |
| `no_nitric_oxide` | 42.31% / 18.12% | 19.93% / 30.19% | 19.98% / 31.79% (22.8%) | 20.62% / 29.72% (19.7%) | **21.48%** / 29.51% (7.8% / -0.470 / 20.3%) |
| `fumin_ddat_ko` | 30.46% / 11.41% | 16.81% / 19.02% | 14.80% / 29.80% (20.9%) | 14.98% / 30.19% (20.9%) | **16.46%** / 29.94% (4.5% / -0.604 / 20.0%) |

## 2. Experiment 2 — Superhuman Speed / High-BPM Biological Bottleneck Mapping (`1.0x`–`3.0x` Unseen `song`)

All 3 motor layers are driven by the **exact same `1 ms` Level 5 v2 brain DN spike trains** at each speed (`1.0x–3.0x`).

### Brain (`VPN/KC/MB/LAL`) & 3-Layer Motor Scaling (`3-Seed Mean`, Fixed-ms OD9 vs Speed-Scaled Windows)

| Speed | Target NPS | Brain DN Hz (Cov) | `COBA-20 1D` Fixed / Scaled Acc (Eff NPS, Hold, Fused) | `MANC-1394 1D` Fixed / Scaled Acc (Eff NPS, MN Hz, Fused) | `MANC-1394 + 3D MuJoCo Tethered` Fixed / Scaled Acc (Eff NPS, Contact, Hold, Fused) |
|---:|---:|---:|---:|---:|---:|
| `1.00x` | 3.23 | 1.02 Hz (26.7%) | 41.5% / 41.5% (1.56 NPS, 44.6 ms, 0.0%) | 41.7% / 41.7% (1.56 NPS, 0.10 Hz, 0.1%) | 40.3% / 40.3% (1.55 NPS, 15.4 N, 79.6 ms, 0.1%) |
| `1.25x` | 4.04 | 1.25 Hz (28.6%) | 45.0% / 38.7% (2.19 NPS, 44.4 ms, 0.0%) | 45.1% / 39.4% (2.19 NPS, 0.12 Hz, 0.1%) | 42.7% / 36.1% (2.20 NPS, 15.0 N, 79.9 ms, 0.1%) |
| `1.50x` | 4.85 | 1.41 Hz (26.1%) | 45.2% / 32.5% (2.60 NPS, 43.8 ms, 0.0%) | 45.3% / 33.4% (2.61 NPS, 0.14 Hz, 0.3%) | 43.6% / 30.0% (2.61 NPS, 13.3 N, 79.6 ms, 0.4%) |
| `2.00x` | 6.46 | 1.72 Hz (31.6%) | 48.5% / 26.3% (3.77 NPS, 43.7 ms, 0.0%) | 48.8% / 27.0% (3.77 NPS, 0.17 Hz, 0.0%) | 47.0% / 22.5% (3.79 NPS, 15.5 N, 79.0 ms, 0.0%) |
| `2.50x` | 8.08 | 1.93 Hz (25.0%) | 41.8% / 16.1% (4.33 NPS, 43.3 ms, 0.0%) | 42.2% / 16.8% (4.34 NPS, 0.20 Hz, 0.0%) | 40.0% / 12.0% (4.28 NPS, 14.1 N, 78.2 ms, 0.0%) |
| `3.00x` | 9.69 | 2.07 Hz (22.6%) | 40.5% / 9.6% (5.20 NPS, 43.4 ms, 0.0%) | 41.0% / 9.9% (5.18 NPS, 0.22 Hz, 0.0%) | 38.0% / 7.8% (5.20 NPS, 15.4 N, 78.6 ms, 0.0%) |

### Seed `7201` `MANC-1394 + 3D MuJoCo Compliant` 2-DoF Thorax Speed Scaling

| Speed | Target NPS | Fixed Acc / Exact | Scaled Acc / Exact | Eff NPS (Fixed / Scaled) | MN Hz | Hold (`ms`) | Fused Press Rate | Peak Contact (`N`) | Max Thorax Tilt (`°`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00x` | 3.23 | 38.0% / 16.3% | 38.0% / 16.3% | 1.43 / 1.43 | 0.13 | 73.4 | 0.0% | 11.54 | 2.42° |
| `1.25x` | 4.04 | 42.0% / 19.6% | 36.6% / 17.4% | 2.12 / 1.93 | 0.16 | 74.0 | 0.4% | 14.97 | 2.58° |
| `1.50x` | 4.85 | 43.9% / 19.0% | 29.8% / 15.8% | 2.49 / 2.10 | 0.18 | 74.3 | 0.8% | 15.84 | 2.84° |
| `2.00x` | 6.46 | 46.2% / 22.8% | 21.4% / 8.2% | 3.78 / 2.44 | 0.21 | 73.5 | 0.0% | 12.13 | 2.74° |
| `2.50x` | 8.08 | 37.1% / 12.5% | 9.4% / 3.8% | 4.27 / 1.49 | 0.24 | 73.8 | 0.0% | 15.33 | 2.44° |
| `3.00x` | 9.69 | 38.3% / 12.5% | 7.1% / 0.5% | 5.26 / 1.19 | 0.27 | 74.0 | 0.0% | 17.19 | 2.54° |

### Biological Layer Bottleneck Attribution

- **First layer below 70% of `1.00x` accuracy (`fixed_ms` / `scaled`):** fixed-ms=`None`, speed-scaled=`['coba_20_1d', 'manc_1394_1d', 'manc_1394_mujoco_3d_tethered']` (Brain DN coverage <70% speed=`None`).
- **Relative accuracy/coverage drop at `2.00x` vs `1.00x` (fixed-ms | scaled):** Brain DN coverage `-18.2%`, `COBA-20 1D` `-16.9% | +36.6%`, `MANC-1394 1D` `-16.9% | +35.3%`, `MANC-1394 + 3D MuJoCo` `-16.6% | +44.2%`.
- **Peak achieved `effective_nps` (fixed-ms):** `COBA-20 1D` = `5.20 NPS` (@ `3.00x`), `MANC-1394 1D` = `5.18 NPS` (@ `3.00x`), `MANC-1394 + 3D MuJoCo` = `5.20 NPS` (@ `3.00x`).
- **Tetanic fusion (`fused_press_rate`, holds >= 100 ms) from `1.00x` -> `3.00x`:** `COBA-20 1D` `0.0% -> 0.0%`, `MANC-1394 1D` `0.1% -> 0.0%`, `MANC-1394 + 3D MuJoCo` `0.1% -> 0.0%`.

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_reversal_and_speed.py -q
```

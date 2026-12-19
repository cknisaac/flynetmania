# Level 5 Upgrade D: Live Closed-Loop Unified Brain + 3D MuJoCo Fly Legs (`level5-embodied-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_embodied_closed_loop.py) · [Tests](../../tests/test_level5_embodied_closed_loop.py)

Couples the exact 100% conductance-based (`COBA`) Unified Level 5 biological brain (`synapses/level5_unified_bio.py`) **live** to the 3D articulated MuJoCo *Drosophila melanogaster* legs (`synapses/embodied_fly_leg.py`, NeuroMechFly v2 proportions, real 3D `FeCO` proprioception + Campaniform Sensilla `<touch>` load sensors) **during both training (`singles_train + practice`) and evaluation (`singles`, `chords_post`, `song`)** with **zero invented biology or parameter retuning**.

## 1. Verification Gates (`all_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `1d_bit_exactness` | **PASS** | `compartment_da=True`, `global_da=True` vs `level5_unified_bio` |
| 2. `chunk5ms_vs_1ms` | **PASS** | Tethered exact=True (`1.11x`), Compliant exact=True (`1.12x`) |
| 3. `real_3d_keycap_actuation` | **PASS** | `act=26 ms` (`30 ms` poll), `hold=55 ms` (no-FeCO `75 ms`), `peak=28.229 N`, quad tilt `3.461 deg` |
| 4. `zero_spontaneous` | **PASS** | Blank 5 s tethered/compliant: `0/0` presses (`0.0 N`); steady stripe >= 0.5 s: `0` presses |

## 2. Tethered 3D MuJoCo Adaptation (Dev Seeds `7201–7203` Mean)

| Task | Condition | Arm | osu!lazer Acc | Exact Keys | Utility | Mean `dt` (`ms`) | Med `dt` (`ms`) | First-Hit `dt` (`ms`) | Peak Contact (`N`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `singles` | 1D Trained -> 1D Eval | `trained` | **39.26%** | **24.92%** | -0.135 | +17.46 | +33.33 | +20.03 | — |
| `singles` | 1D Trained -> 1D Eval | `rotated` | **21.53%** | **4.83%** | -0.550 | +21.38 | +19.17 | +18.97 | — |
| `singles` | 1D Trained -> 3D Zero-Shot | `trained` | **37.04%** | **25.42%** | -0.152 | +23.84 | +40.00 | +26.79 | 29.23 |
| `singles` | 1D Trained -> 3D Zero-Shot | `rotated` | **20.77%** | **4.58%** | -0.555 | +29.39 | +27.50 | +27.30 | 29.23 |
| `singles` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.00%** | **0.00%** | -1.000 | — | — | — | 27.83 |
| `singles` | 3D Embodied-Trained -> 3D | `trained` | **38.95%** | **23.92%** | -0.118 | +23.50 | +38.33 | +26.17 | 29.23 |
| `singles` | 3D Embodied-Trained -> 3D | `rotated` | **20.17%** | **4.67%** | -0.550 | +37.11 | +43.33 | +38.00 | 29.23 |
| `singles` | 3D Embodied-Trained -> 3D | `visual_off` | **0.00%** | **0.00%** | -1.000 | — | — | — | 27.83 |
| `chords_post` | 1D Trained -> 1D Eval | `trained` | **36.99%** | **12.00%** | -0.163 | +14.41 | +30.00 | +19.04 | — |
| `chords_post` | 1D Trained -> 1D Eval | `rotated` | **33.80%** | **4.83%** | -0.247 | +22.30 | +36.67 | +12.73 | — |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `trained` | **35.41%** | **11.17%** | -0.168 | +18.53 | +38.33 | +22.75 | 29.23 |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `rotated` | **32.26%** | **4.83%** | -0.256 | +27.24 | +41.67 | +17.62 | 29.23 |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.08%** | **0.00%** | -0.998 | -5.00 | -5.00 | -5.00 | 15.89 |
| `chords_post` | 3D Embodied-Trained -> 3D | `trained` | **35.27%** | **10.17%** | -0.160 | +17.85 | +36.67 | +20.01 | 29.23 |
| `chords_post` | 3D Embodied-Trained -> 3D | `rotated` | **30.13%** | **4.17%** | -0.298 | +26.41 | +42.50 | +15.71 | 29.23 |
| `chords_post` | 3D Embodied-Trained -> 3D | `visual_off` | **0.08%** | **0.00%** | -0.998 | -5.00 | -5.00 | -5.00 | 15.89 |
| `song` | 1D Trained -> 1D Eval | `trained` | **42.95%** | **18.48%** | -0.022 | +20.68 | +37.50 | +20.47 | — |
| `song` | 1D Trained -> 1D Eval | `rotated` | **29.76%** | **8.33%** | -0.343 | +8.41 | +0.00 | +6.57 | — |
| `song` | 1D Trained -> 3D Zero-Shot | `trained` | **41.15%** | **17.03%** | -0.043 | +26.52 | +43.33 | +26.43 | 29.23 |
| `song` | 1D Trained -> 3D Zero-Shot | `rotated` | **29.29%** | **9.06%** | -0.345 | +13.84 | +6.67 | +13.31 | 29.23 |
| `song` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.00%** | **0.00%** | -1.000 | — | — | — | 8.06 |
| `song` | 3D Embodied-Trained -> 3D | `trained` | **40.24%** | **17.03%** | -0.053 | +24.09 | +40.83 | +25.27 | 29.21 |
| `song` | 3D Embodied-Trained -> 3D | `rotated` | **28.39%** | **8.15%** | -0.360 | +11.68 | +6.67 | +8.77 | 29.21 |
| `song` | 3D Embodied-Trained -> 3D | `visual_off` | **0.00%** | **0.00%** | -1.000 | — | — | — | 8.06 |

## 3. Seed `7201` Compliant 2-DoF Thorax Suspension (Live 3D Training + Eval)

| Task | Condition | Arm | osu!lazer Acc | Exact Keys | Mean `dt` (`ms`) | Peak Contact (`N`) | Max Tilt P/R (`deg`) |
|---|---|---|---:|---:|---:|---:|---:|
| `singles` | 1D Trained -> 3D Compliant Zero-Shot | `trained` | **39.23%** | **35.00%** | +16.40 | 29.03 | 3.21/4.38 |
| `singles` | 1D Trained -> 3D Compliant Zero-Shot | `rotated` | **9.56%** | **4.25%** | +51.29 | 29.03 | 3.21/4.38 |
| `singles` | 1D Trained -> 3D Compliant Zero-Shot | `visual_off` | **0.00%** | **0.00%** | — | 23.95 | 2.87/2.20 |
| `singles` | 3D Compliant-Trained -> 3D Compliant | `trained` | **39.98%** | **29.75%** | +29.31 | 30.50 | 3.18/5.03 |
| `singles` | 3D Compliant-Trained -> 3D Compliant | `rotated` | **14.44%** | **4.00%** | +47.38 | 30.50 | 3.18/5.03 |
| `singles` | 3D Compliant-Trained -> 3D Compliant | `visual_off` | **0.00%** | **0.00%** | — | 23.95 | 2.87/2.20 |
| `chords_post` | 1D Trained -> 3D Compliant Zero-Shot | `trained` | **33.68%** | **15.00%** | +18.92 | 30.06 | 3.56/4.89 |
| `chords_post` | 1D Trained -> 3D Compliant Zero-Shot | `rotated` | **30.02%** | **2.50%** | +28.45 | 30.06 | 3.56/4.89 |
| `chords_post` | 1D Trained -> 3D Compliant Zero-Shot | `visual_off` | **0.00%** | **0.00%** | — | 15.21 | 2.49/1.89 |
| `chords_post` | 3D Compliant-Trained -> 3D Compliant | `trained` | **35.23%** | **15.00%** | +29.32 | 30.02 | 3.54/4.77 |
| `chords_post` | 3D Compliant-Trained -> 3D Compliant | `rotated` | **28.82%** | **3.50%** | +37.06 | 30.02 | 3.54/4.77 |
| `chords_post` | 3D Compliant-Trained -> 3D Compliant | `visual_off` | **0.00%** | **0.00%** | — | 15.21 | 2.49/1.89 |
| `song` | 1D Trained -> 3D Compliant Zero-Shot | `trained` | **39.46%** | **17.39%** | +32.05 | 29.70 | 3.25/4.31 |
| `song` | 1D Trained -> 3D Compliant Zero-Shot | `rotated` | **25.84%** | **8.15%** | +22.47 | 29.70 | 3.25/4.31 |
| `song` | 1D Trained -> 3D Compliant Zero-Shot | `visual_off` | **0.00%** | **0.00%** | — | 0.00 | 0.31/0.00 |
| `song` | 3D Compliant-Trained -> 3D Compliant | `trained` | **38.58%** | **16.30%** | +35.87 | 28.80 | 3.62/4.17 |
| `song` | 3D Compliant-Trained -> 3D Compliant | `rotated` | **27.27%** | **9.78%** | +15.75 | 28.80 | 3.62/4.17 |
| `song` | 3D Compliant-Trained -> 3D Compliant | `visual_off` | **0.00%** | **0.00%** | — | 0.00 | 0.31/0.00 |

## 4. Runtime Measurements

- Seed `7201` (`tethered`): `1D singles_train=158.1s`, `3D singles_train=261.1s`, `3D practice=21.0s`, full seed=`645.3s`.
- Seed `7202` (`tethered`): `1D singles_train=156.9s`, `3D singles_train=258.9s`, `3D practice=21.2s`, full seed=`638.5s`.
- Seed `7203` (`tethered`): `1D singles_train=160.5s`, `3D singles_train=263.8s`, `3D practice=20.8s`, full seed=`651.4s`.
- Seed `7201` (`compliant`): `3D singles_train=264.4s`, `3D practice=21.4s`, full seed=`651.6s`.

## Replay & Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_embodied_closed_loop --verify
.\.venv\Scripts\python.exe -m pytest tests/test_level5_embodied_closed_loop.py -q
```

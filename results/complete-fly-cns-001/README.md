# Complete End-to-End Digital *Drosophila* Nervous System (`complete-fly-cns-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/complete_fly_cns.py) · [Tests](../../tests/test_complete_fly_cns.py)

Wires the **`139,248`-neuron FlyWire FAFB v783 GPU Brain** (`WholeBrain139kV2Plastic`, `3,673,673` fast-NT edges / `50.7M` synapses) directly to the **`1,394`-neuron Janelia `MANC v1.2.3` `COBA` VNC** (`56,023` synapses, `11,681` L<->R commissural, `265` T1/T2 leg MNs, `204` FeCO/CS -> `121` ANs) and **3D articulated NeuroMechFly v2 MuJoCo body** (`tethered` & `compliant` 2-DoF thorax) in exact **`5 ms` causal closed loop** — totaling **`140,642` connectome-exact neurons** running faster than real time (`2.25x` eval, `1.88x` online learn on `NVIDIA GeForce RTX 3080`).

## 1. Architecture & Deterministic `121 -> 131` Cervical Neck-Tract Mapping

- **HEAD (`RTX 3080 GPU`):** `WholeBrain139kV2Plastic` (`139,248` neurons, `306` binocular VPNs, `359` `JO-A/B`, `4,056` DoOR/GRN/JO-C/E/bristle world senses, `131` `AN` channels, native `323` DANs + `423` KCs + `DPM/APL`).
- **NECK (`5 ms` causal delay):** Descending `4` rhythm DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`); ascending **`121` MANC `AN`s -> `131` FAFB `AN`s** mapped deterministically (`side_match=100%`, `leg_neuromere_match=100%`, `unique_manc_ans_mapped=121/121`), prioritizing `CS_trochanter`-driven MANC ANs onto FAFB `an_tactile` (`88`) and `FeCO`-driven MANC ANs onto FAFB `an_prop` (`43`).
- **THORAX + BODY (`CPU`):** `MancEmbodiedBody` (`1,394` MANC v1.2.3 COBA neurons + 3D MuJoCo legs).

| Leg Tract | MANC `AN`s | FAFB `an_tactile` | FAFB `an_prop` | FAFB Total | Unique MANC Covered |
|---|---:|---:|---:|---:|---:|
| `L1` | 28 | 20 | 11 | 31 | 28 / 28 |
| `L2` | 28 | 19 | 10 | 29 | 28 / 28 |
| `R1` | 31 | 25 | 11 | 36 | 31 / 31 |
| `R2` | 34 | 24 | 11 | 35 | 34 / 34 |

## 2. Open-Loop End-to-End Biophysical Gates (`all_gates_passed = True`)

| Gate | Status | Measured Result Across `140,642` Neurons + 3D MuJoCo |
|---|---|---|
| `gate1_complete_cns_stability` | **PASS** | `0 Hz` 5 s rest: `0` presses, `0.0 N`, `0/1,303` DNs `>50 Hz`, `Ti_ext=9.9 Hz`, `V in [-71.11, -44.98] mV`; `2 Hz` rest: `0/1,303` DNs `>50 Hz`, `APL=30.6 Hz`, `V in [-72.75, -26.68] mV` |
| `gate2_brain_manc_3d_roundtrip` | **PASS** | `139k` DN drive -> `76` 3D presses (contact `[13.861, 18.293, 18.506, 19.394] N`, compliant pitch `1.995°`) -> `8478` FeCO/CS -> `2407` MANC AN -> `2453` FAFB AN spikes -> `139k` `AN_targets` recruited: **`1666` spikes (`0.335 Hz`)** (`an_on`) vs **`928` (`0.186 Hz`)** (`an_off`); `<10 ms` AN leakage=`0` |
| `gate3_realtime_throughput` | **PASS** | Tethered eval: **`2.222 ms / 5 ms`** (`444.42 ms/sim-s`, **`2.25x` real-time**); Tethered learn: **`2.653 ms / 5 ms`** (`530.6 ms/sim-s`, **`1.88x` real-time**); Compliant eval: `2.196 ms / 5 ms` (`2.28x` real-time) |

## 3. Mode A: Dev 3-Seed (`7201–7203`) Complete `140,642`-Neuron Closed-Loop `song` Benchmark

Transferred Level 5 `coba_states[seed]['pr']` MB weights (`gap=False`, `2 Hz` whole-brain noise, `1,394`-neuron MANC VNC + 3D MuJoCo):

| Condition (`tethered`, 3-Seed Mean) | osu!lazer Acc | Exact Keys | First Great+ | Utility | Downs | Peak Force (N) | MANC `AN` Spikes (`L1/L2/R1/R2 Hz`) | Brain `AN` / `AN_targets` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`complete_cns_full_world_an_on`** | **32.04%** | 7.79% | 8.18% | -0.195 | 461.7 | 22.93 | 12727 (`2.0/0.6/1.4/1.6`) | `3.27` / `3.93` |
| `complete_cns_full_world_an_off` (AN ablated) | **34.15%** | 9.78% | 8.33% | -0.147 | 446.3 | 23.16 | 12552 (`2.1/0.6/1.3/1.6`) | `2.00` / `3.92` |
| `complete_cns_vision_only` | **33.52%** | 9.60% | 8.18% | -0.167 | 454.3 | 23.87 | 12671 (`2.1/0.6/1.3/1.6`) | `3.26` / `3.55` |
| `initial` (untrained native FlyWire, full world + AN) | **32.03%** | 6.70% | 8.49% | -0.194 | 455.7 | 24.43 | 12348 (`1.9/0.6/1.4/1.6`) | `3.24` / `3.93` |
| `rotated` (`full_world_an_on`) | **32.86%** | 8.70% | 12.11% | -0.252 | 461.7 | 22.93 | 12727 (`2.0/0.6/1.4/1.6`) | `3.27` / `3.93` |
| `rotated` (`vision_only`) | **32.66%** | 9.24% | 10.22% | -0.215 | 454.3 | 23.87 | 12671 (`2.1/0.6/1.3/1.6`) | `3.26` / `3.55` |
| `visual_off` (full world + AN ON) | **6.65%** | 2.90% | 2.67% | -0.825 | 143.3 | 20.45 | 3872 (`0.4/0.1/0.7/0.7`) | `2.40` / `3.89` |

### Seed `7201` Compliant 2-DoF Thorax & Full `1,303`-DN Census

| Condition (`compliant`, Seed `7201` `song`) | Acc / Exact | Peak Contact (N) | Max Tilt Pitch / Roll (°) | MANC `AN` Spikes (`Hz`) | `>50 Hz` / `1,303` DNs |
|---|---:|---:|---:|---|---:|
| **`complete_cns_full_world_an_on`** | **32.45% / 11.41%** | 22.33 | 2.24° / 2.88° | 12368 (`2.0/0.6/1.4/1.6`) | `0` |
| `complete_cns_full_world_an_off` | **33.93% / 10.87%** | 22.71 | 2.21° / 2.85° | 12198 (`2.0/0.6/1.3/1.6`) | `0` |
| `complete_cns_vision_only` | **35.11% / 11.41%** | 24.51 | 2.45° / 2.88° | 13226 (`2.0/0.6/1.6/1.7`) | `0` |
| `initial` | **30.60% / 8.70%** | 22.00 | 2.25° / 3.05° | 13233 (`2.1/0.7/1.4/1.7`) | `0` |
| `rotated` (`full_world_an_on`) | **30.71% / 10.87%** | 22.33 | 2.24° / 2.88° | 12368 (`2.0/0.6/1.4/1.6`) | `0` |
| `visual_off` | **8.77% / 4.89%** | 12.56 | 1.95° / 2.60° | 4116 (`0.5/0.1/0.7/0.7`) | `0` |

- **Full `1,303`-DN Census (`Seed 7201` `compliant` `complete_cns_full_world_an_on`):** mean `3.79 Hz`, median `2.26 Hz`, p95 `10.48 Hz`, max `42.47 Hz`, **`0` / `1,303` DNs `> 50 Hz`**.

## 4. Mode B: Honest Hypothesis Test of Literature Sparse-KC Calibration (`Seed 7201`, Single-Pass `practice -> song`)

Tested inside the complete `140,642`-neuron CNS (`tethered`, `gap=True`, `full_world` + `JO-A/B` + `AN ON`, `2 Hz` noise) comparing unmodified Shiu `g_kc_vis=300.0` vs sparse-KC calibration `g_kc_vis=15.0` (Turner et al. 2008 / Lin et al. 2014 `1–3 Hz` regime):

| Condition | `g_kc_vis` | `KCg-d` (`Hz`) | `rcam > 0.5` | `neg:pos` US | `r` vs `coba_states` | `initial` Acc | **`online_trained` Acc / Exact** | `rotated` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmodified Shiu | `300.0` | 36.15 | 66.2% | `3.74:1` | `+0.1749` | 31.15% | **27.61% / 10.33%** | 25.30% |
| Sparse-KC Calibrated | `15.0` | 2.18 | 18.6% | `3.86:1` | `+0.1188` | 31.37% | **29.64% / 8.15%** | 29.50% |

- **Honest Scientific Verdict:** Scaling `g_kc_vis` from `300.0` down to `15.0` successfully places `KCg-d` inside the published `1–3 Hz` sparse regime (`36.15 Hz -> 2.18 Hz`) and eliminates `Ca2+/CaM` saturation (`rcam > 0.5`: `66.2% -> 18.6%`), shifting `song` accuracy from `27.61%` to **`29.64%`** (vs Track 2's `31.28–32.17%`). However, `PPL1` tonic hyperactivity (`0.2415 uM` vs PAM `0.0900 uM`) and naive excess-press punishment (`3.86:1`, `kc_diff_mean=-0.0903`) still dominate single-pass online weight correlation (`r = +0.1188`), confirming Track 2's multi-factor diagnosis.

## 5. Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.complete_fly_cns
.\.venv\Scripts\python.exe -m pytest tests/test_complete_fly_cns.py -q
```

# Wave 2 · Track 1: Literal `1,394`-Neuron `MANC v1.2.3` VNC Coupled Live to 3D MuJoCo Fly (`manc-embodied-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/manc_embodied_fly.py) · [Tests](../../tests/test_manc_embodied_fly.py)

Couples the unmodified **1,394-neuron 100% conductance-based (`COBA`, 1 ms) Janelia FlyEM `MANC v1.2.3`** VNC (`manc_v12_vnc.py`) directly to the **3D articulated NeuroMechFly v2 MuJoCo legs** (`embodied_fly_leg.py`, `tethered` & `compliant` 2-DoF thorax) with real 3D `FeCO_club/claw/hook` + `<touch>` `CS_trochanter` feedback (`5 ms` delay) driving `796` VNC INs and `121` Ascending Neurons (`ANs`). Exposes the modular `MancEmbodiedBody` class with `reset()` and `step_5ms(dn_spikes_5x4)`.

## 1. Five Open-Loop 3D Biomechanics & Neurobiology Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `zero_spontaneous_rest` | **PASS** | `0` rest presses over 2 s, `0.0 N` keycap force, `0` SN/IN/AN/flexor spikes, `Ti_ext = 9.75 Hz`, `V in [-59.276, -45.005] mV` |
| 2. `3d_actuation_and_feco` | **PASS** | 1-spike latency `[25, 25, 25, 25] ms` (contact onset `[16, 16, 16, 15] ms`, force `[9.366, 9.077, 8.91, 8.672] N`); 10 Hz tapping `AN` spikes `888` intact vs `790` FeCO-ablated (`+98` AN spikes vs `0` at rest); compliant quad pitch `1.73°` |
| 3. `sustained_hold_and_ceiling` | **PASS** | 500 ms@60 Hz holds `[555, 555, 550, 545] ms`; 10 Hz taps `[10, 9, 10, 10]/10` vs 16 Hz `[1, 1, 1, 1]` & 18 Hz `[1, 1, 1, 1]` fused |
| 4. `commissural_crosstalk_3d` | **PASS** | `DNg13_L` unilateral 3D tapping contralateral `R` `IN+MN` spikes: `459` intact -> `22` cross-LR ablated (`MN 0->0`) |
| 5. `5ms_chunk_equivalence` | **PASS** | Bit-exact `step_5ms` vs `1 ms` interleaved: tethered=`True` (`123.1 ms/sim-s`), compliant=`True` (`102.3 ms/sim-s`) |

### Honest Open-Loop `manc_literal_mn` 3D Readout (5x100 Hz Burst)

| DN | `selective_ensemble` 1-sp Latency / Peak Force | `literal_mn` 5x100Hz 3D Downs `[L1, L2, R1, R2]` | `literal_mn` Peak Force `[L1, L2, R1, R2]` (N) |
|---|---|---:|---:|
| `DNp42_L` | 25 ms / 9.37 N | `[1, 0, 2, 1]` | `[18.1, 0.0, 14.73, 29.08]` |
| `DNg13_L` | 25 ms / 9.08 N | `[1, 1, 0, 1]` | `[36.1, 22.54, 0.55, 12.98]` |
| `DNa03_R` | 25 ms / 8.91 N | `[0, 0, 0, 0]` | `[0.0, 0.0, 0.51, 0.0]` |
| `DNa02_R` | 25 ms / 8.67 N | `[0, 0, 1, 1]` | `[0.0, 0.0, 44.12, 43.88]` |

## 2. Apples-to-Apples Dev 3-Seed (`7201–7203`) Closed-Loop Replay Benchmark

Identical trained Level 5 (`level5_unified_bio.py`, `compartment_da`) 1 ms DN spike trains replayed across all VNC/body configurations (**zero retraining**):

| Phase | Arm | `stylized_20_1d` Acc / Exact | `stylized_20_mujoco_3d` Acc / Exact | **`manc_1394_mujoco_3d_tethered` Acc / Exact** | MANC `AN` Spikes (`Hz` L1/L2/R1/R2) |
|---|---|---:|---:|---:|---:|
| `singles` | `trained` | 39.26% / 24.92% | 37.04% / 25.42% | **37.73% / 25.33%** | `16246 (0.4/0.2/0.4/0.5)` |
| `singles` | `rotated` | 21.53% / 4.83% | 20.77% / 4.58% | **20.95% / 4.58%** | `16246 (0.4/0.2/0.4/0.5)` |
| `singles` | `visual_off` | 0.00% / 0.00% | 0.00% / 0.00% | **0.00% / 0.00%** | `2807 (0.0/0.0/0.1/0.2)` |
| `chords_post` | `trained` | 36.99% / 12.00% | 35.41% / 11.17% | **35.82% / 11.50%** | `13873 (0.7/0.3/0.8/0.7)` |
| `chords_post` | `rotated` | 33.80% / 4.83% | 32.26% / 4.83% | **32.39% / 4.83%** | `13873 (0.7/0.3/0.8/0.7)` |
| `chords_post` | `visual_off` | 0.08% / 0.00% | 0.08% / 0.00% | **0.08% / 0.00%** | `64 (0.0/0.0/0.0/0.0)` |
| `song` | `av_sync` | 42.95% / 18.48% | 41.15% / 17.03% | **41.57% / 17.75%** | `7408 (1.1/0.4/0.8/0.9)` |
| `song` | `rotated` | 29.76% / 8.33% | 29.29% / 9.06% | **29.10% / 9.24%** | `7408 (1.1/0.4/0.8/0.9)` |
| `song` | `visual_off` | 0.00% / 0.00% | 0.00% / 0.00% | **0.00% / 0.00%** | `202 (0.0/0.0/0.0/0.1)` |

### Seed `7201` Compliant 2-DoF Thorax (`manc_1394_mujoco_3d_compliant`)

| Phase | Arm | Acc / Exact | Peak Contact (N) | Max Tilt Pitch / Roll (°) | `AN` Spikes (`Hz` L1/L2/R1/R2) |
|---|---|---:|---:|---:|---:|
| `singles` | `trained` | 38.95% / 35.00% | 16.83 | 2.08° / 2.55° | `15756 (0.4/0.2/0.4/0.5)` |
| `singles` | `rotated` | 9.67% / 4.00% | 16.83 | 2.08° / 2.55° | `15756 (0.4/0.2/0.4/0.5)` |
| `singles` | `visual_off` | 0.00% / 0.00% | 7.24 | 1.79° / 1.50° | `2504 (0.0/0.0/0.1/0.2)` |
| `chords_post` | `trained` | 34.09% / 15.50% | 15.91 | 2.23° / 2.47° | `12723 (0.6/0.3/0.7/0.7)` |
| `chords_post` | `rotated` | 29.49% / 2.50% | 15.91 | 2.23° / 2.47° | `12723 (0.6/0.3/0.7/0.7)` |
| `chords_post` | `visual_off` | 0.00% / 0.00% | 7.12 | 1.80° / 1.48° | `52 (0.0/0.0/0.0/0.0)` |
| `song` | `av_sync` | 39.54% / 16.30% | 11.13 | 1.96° / 2.48° | `7021 (1.0/0.4/0.8/0.9)` |
| `song` | `rotated` | 25.53% / 8.15% | 11.13 | 1.96° / 2.48° | `7021 (1.0/0.4/0.8/0.9)` |
| `song` | `visual_off` | 0.00% / 0.00% | 0.00 | 0.01° / 0.00° | `0 (0.0/0.0/0.0/0.0)` |

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.manc_embodied_fly --verify
.\.venv\Scripts\python.exe -m pytest tests/test_manc_embodied_fly.py -q
```

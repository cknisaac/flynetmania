# Layer 2: Embodied 3D *Drosophila* Leg Biomechanics in MuJoCo (`embodied-leg-001`)

[Results](summary.json) · [Manifest](study.json) · [3D Documentary Video](embodied_7201.mp4) · [Implementation](../../synapses/embodied_fly_leg.py) · [Tests](../../tests/test_embodied_fly_leg.py)

Closes the **Physical Fly Limit (Layer 2)** gap by replacing the 1D scalar micro-switch in Layer 3 with a real **MuJoCo 4.2.0 3D articulated 4-leg (+ 2 rear stabilizing legs) *Drosophila melanogaster* biomechanical rig** physically stomping **4 spring-damper micro-travel keycaps**, driven directly by our exact spiking VNC premotor / size-principle / antagonist extensor circuit (`synapses/vnc_premotor_circuit.py`) and tested apples-to-apples on the exact trained `COBA-2C + Spiking VPN` DN spike trains (`synapses/bio_fly_6seed_coba.py`, **zero retraining**).

## Anatomical Model & Transparent Dimensional Scaling

- **Segment Proportions (Lobato-Rios et al. 2022 *Nature Methods* / NeuroMechFly v2):**
  - Coxa `0.35 mm` (`0.035 m`), Trochanter-Femur `0.70 mm` (`0.070 m`), Tibia `0.65 mm` (`0.065 m`), Tarsus `0.55 mm` (`0.055 m`).
  - **Geometric length scaling (`100×`):** `1 mm` real *Drosophila* = `0.10 m` in MuJoCo with physiological cuticle density (`1000 kg/m³`) so segment masses (`~10–40 g`) and inertias sit squarely in MuJoCo's well-conditioned solver regime with zero micro-mass jitter.
  - **Unscaled biological time (`1×`):** `dt = 1 ms` matches real cervical conduction (`5 ms`), NMJ (`5 ms`), muscle twitch (`tau_f = 20 ms`), and OD9 polling (`5 ms` / `200 Hz`) so all actuation latencies, natural hold durations, angular velocities, and tempo limits are **100% scale-invariant in real biological time**. Force equivalence to real *Drosophila* fast tibial flexion (~`350 µN`, Azevedo et al. 2020) is reported alongside raw model Newtons (`1.0 model N ≈ 25.0 µN`).
- **4 Articulated Playing Legs + 2 Rear Stabilizers (`L3, R3`):**
  - `L1` (front-left) → `key_J` / `DNp42_L` · `L2` (mid-left) → `key_D` / `DNg13_L` · `R1` (front-right) → `key_K` / `DNa03_R` · `R2` (mid-right) → `key_F` / `DNa02_R`.
  - 3 real articulated hinge joints per playing leg (`coxa_pitch`, `femur_tibia`, `tibia_tarsus`) + 4 spring-damper sliding keycaps (`1.0` travel unit = `0.010 m` / `0.10 mm` real; actuation at `0.45`, release hysteresis at `0.25`; real 3D sphere-box contact).
  - Two mounting modes: **`tethered`** (rigid dorsal electrophysiology pin) and **`compliant`** (2-DoF spring-damper pitch/roll thorax suspension).
- **Closed-Loop Real MuJoCo Sensors:** Real `femur_tibia` `jointpos`/`jointvel` sensors drive the causal `3 ms` FeCO proprioceptive afferents fed back into the spiking VNC (`MN_ext` braking + `IN_inh` disinhibition); real `<touch>` sensors on each tarsus tip record Campaniform Sensilla normal contact load; press/release events come **strictly** from physical MuJoCo keycap slide travel (zero software shortcuts).

## Open-Loop 3D Biomechanical Gates (`6/6 PASS`)

| Gate | Result | Key Measurements |
|---|---|---|
| **1. Rest Stability** | PASS | `0` false presses over `1000 ms`; max contact `0.0000 N`; tonic `MN_ext` `11.0 Hz` holding tarsi cleanly off keycaps |
| **2. DN → Physical Keycap Latency** | PASS | Tarsus impact `23 ms` → physical keycap actuation **`28 ms`** (`30 ms` on 5 ms poll; **`+8 ms`** physical inertia/travel above Layer 3 1D VNC's `20 ms`) |
| **3. Single-Twitch Release & Rebound** | PASS | **`55 ms`** natural hold (`1` press, `1` release, `0` bounce double-taps; post-release max travel `0.149`); ablating real MuJoCo FeCO prolongs hold to `65 ms` |
| **4. Sustained 500 ms 50 Hz Hold** | PASS | **`1`** continuous key hold (`540 ms`, `0` chatter, peak contact `20.10 N`) |
| **5. Tempo Stress Test (Physical Limit)** | PASS | Clean 10/10 ceiling **`16 Hz`**: `5 Hz` (`10/10`), `10 Hz` (`10/10`), `15 Hz` (`10/10`), `20 Hz` (`3/10` fused) |
| **6. Tethered vs. Compliant Chords/Quads** | PASS | Tethered tilt `0.00°`; Compliant `L1+L2` roll **`2.95°`**, `L1+R1` pitch **`2.91°`**, 4-key quad pitch **`2.62°`** with front-to-mid recoil load transfer (`12.75` vs `14.68 N`) |

### Gate 5 · Empirical Single-Leg Tempo Stress Curve (Physical Fly Limit)

| Rate (`Hz`) | ISI (`ms`) | Separated Taps | Mean Hold (`ms`) | Min Release Gap (`ms`) | Peak Contact (`N`) | Regime |
|---:|---:|---:|---:|---:|---:|---|
| `5` | `200` | **10/10** | 50.5 | 145 | 19.71 | Clean separated taps |
| `10` | `100` | **10/10** | 52.5 | 45 | 20.14 | Clean separated taps |
| `12` | `83` | **10/10** | 54.0 | 25 | 19.71 | Clean separated taps |
| `14` | `71` | **10/10** | 46.0 | 20 | 19.71 | Clean separated taps |
| `15` | `67` | **10/10** | 41.5 | 25 | 19.71 | Clean separated taps |
| `16` | `62` | **10/10** | 39.5 | 20 | 19.71 | Clean separated taps |
| `18` | `56` | **2/10** | 237.5 | 75 | 19.71 | Tetanic fusion (Physical Limit) |
| `20` | `50` | **3/10** | 145.0 | 30 | 19.71 | Tetanic fusion (Physical Limit) |

### Gate 6 · Tethered vs. Compliant Multi-Leg Chord & Quad Physics

| Pattern | Mode | Actuated | Latency (`ms`) | Mean Peak Contact (`N` / real `µN`) | Max Thorax Pitch (`°`) | Max Thorax Roll (`°`) |
|---|---|---|---:|---:|---:|---:|
| `single_L1` | `tethered` | YES | 30 | 13.65 N (341 µN) | 0.00° | 0.00° |
| `single_L1` | `compliant` | YES | 30 | 12.96 N (324 µN) | 2.14° | 1.76° |
| `chord_L1_L2_ipsi` | `tethered` | YES | 30/30 | 13.70 N (342 µN) | 0.00° | 0.00° |
| `chord_L1_L2_ipsi` | `compliant` | YES | 30/30 | 13.17 N (329 µN) | 2.14° | 2.95° |
| `chord_L1_R1_front` | `tethered` | YES | 30/30 | 13.65 N (341 µN) | 0.00° | 0.00° |
| `chord_L1_R1_front` | `compliant` | YES | 30/30 | 12.88 N (322 µN) | 2.91° | 0.00° |
| `chord_L1_R2_diag` | `tethered` | YES | 30/30 | 13.70 N (342 µN) | 0.00° | 0.00° |
| `chord_L1_R2_diag` | `compliant` | YES | 30/30 | 14.15 N (354 µN) | 1.63° | 0.38° |
| `quad_4key` | `tethered` | YES | 30/30/30/30 | 13.70 N (342 µN) | 0.00° | 0.00° |
| `quad_4key` | `compliant` | YES | 30/30/30/30 | 13.71 N (343 µN) | 2.62° | 0.00° |

## Apples-to-Apples Benchmark: Layer 3 (1D VNC) vs. Layer 2 (3D Articulated MuJoCo Fly Legs)

Identical trained `COBA-2C + Spiking VPN` 1 ms DN spike trains across unseen seeds **`7201, 7202, 7203`** (zero retraining, verified bit-identical to `run_coba_bilateral_episode`):

| Task | Arm | Layer / Rig | osu!lazer Acc | Exact Keys | First Great+ | Utility | Med `|dt|` (`ms`) | Peak Contact (`N`) | Max Tilt P/R (`°`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | Layer 3 · 1D VNC | **25.55%** | **14.33%** | 7.83% | -0.395 | 60.0 | — | — |
| `singles` | `initial` | Layer 2 · 3D MuJoCo Tethered | **23.62%** | **14.50%** | 6.58% | -0.402 | 70.8 | 21.19 | 0.00/0.00 |
| `singles` | `trained` | Layer 3 · 1D VNC | **47.79%** | **44.25%** | 23.00% | +0.011 | 40.0 | — | — |
| `singles` | `trained` | Layer 2 · 3D MuJoCo Tethered | **45.54%** | **44.17%** | 21.25% | -0.015 | 40.0 | 21.19 | 0.00/0.00 |
| `singles` | `rotated` | Layer 3 · 1D VNC | **11.48%** | **5.00%** | 4.33% | -0.745 | 45.0 | — | — |
| `singles` | `rotated` | Layer 2 · 3D MuJoCo Tethered | **11.12%** | **5.00%** | 4.00% | -0.751 | 50.0 | 21.19 | 0.00/0.00 |
| `singles` | `visual_off` | Layer 3 · 1D VNC | **0.17%** | **0.17%** | 0.17% | -0.997 | 20.0 | — | — |
| `singles` | `visual_off` | Layer 2 · 3D MuJoCo Tethered | **0.17%** | **0.17%** | 0.17% | -0.997 | 20.0 | 20.67 | 0.00/0.00 |
| `chords` | `initial` | Layer 3 · 1D VNC | **31.09%** | **11.00%** | 11.08% | -0.286 | 50.8 | — | — |
| `chords` | `initial` | Layer 2 · 3D MuJoCo Tethered | **29.20%** | **10.83%** | 8.67% | -0.283 | 61.7 | 21.19 | 0.00/0.00 |
| `chords` | `trained` | Layer 3 · 1D VNC | **38.03%** | **13.33%** | 17.25% | -0.165 | 46.7 | — | — |
| `chords` | `trained` | Layer 2 · 3D MuJoCo Tethered | **35.89%** | **13.50%** | 14.92% | -0.187 | 51.7 | 21.19 | 0.00/0.00 |
| `chords` | `rotated` | Layer 3 · 1D VNC | **26.84%** | **3.50%** | 9.50% | -0.393 | 48.3 | — | — |
| `chords` | `rotated` | Layer 2 · 3D MuJoCo Tethered | **25.91%** | **3.50%** | 9.58% | -0.399 | 54.2 | 21.19 | 0.00/0.00 |
| `chords` | `visual_off` | Layer 3 · 1D VNC | **0.00%** | **0.00%** | 0.00% | -1.000 | — | — | — |
| `chords` | `visual_off` | Layer 2 · 3D MuJoCo Tethered | **0.00%** | **0.00%** | 0.00% | -1.000 | — | 19.09 | 0.00/0.00 |
| `song` | `initial` | Layer 3 · 1D VNC | **32.25%** | **11.59%** | 12.42% | -0.228 | 58.3 | — | — |
| `song` | `initial` | Layer 2 · 3D MuJoCo Tethered | **30.62%** | **10.87%** | 12.11% | -0.246 | 68.3 | 21.19 | 0.00/0.00 |
| `song` | `initial` | Layer 2 · 3D MuJoCo Compliant | **30.57%** | **10.87%** | 12.11% | -0.246 | 66.7 | 21.10 | 2.94/4.37 |
| `song` | `trained` | Layer 3 · 1D VNC | **42.04%** | **21.38%** | 17.77% | -0.069 | 50.0 | — | — |
| `song` | `trained` | Layer 2 · 3D MuJoCo Tethered | **40.54%** | **18.30%** | 17.30% | -0.078 | 53.3 | 21.19 | 0.00/0.00 |
| `song` | `trained` | Layer 2 · 3D MuJoCo Compliant | **40.67%** | **18.30%** | 17.30% | -0.079 | 53.3 | 21.02 | 2.97/3.77 |
| `song` | `rotated` | Layer 3 · 1D VNC | **20.82%** | **3.80%** | 9.59% | -0.531 | 47.5 | — | — |
| `song` | `rotated` | Layer 2 · 3D MuJoCo Tethered | **21.22%** | **4.53%** | 9.91% | -0.517 | 45.0 | 21.19 | 0.00/0.00 |
| `song` | `rotated` | Layer 2 · 3D MuJoCo Compliant | **21.11%** | **4.53%** | 9.75% | -0.521 | 45.0 | 21.02 | 2.97/3.77 |
| `song` | `visual_off` | Layer 3 · 1D VNC | **0.18%** | **0.18%** | 0.16% | -0.996 | 70.0 | — | — |
| `song` | `visual_off` | Layer 2 · 3D MuJoCo Tethered | **0.18%** | **0.18%** | 0.16% | -0.995 | 60.0 | 19.38 | 0.00/0.00 |
| `song` | `visual_off` | Layer 2 · 3D MuJoCo Compliant | **0.18%** | **0.18%** | 0.16% | -0.995 | 60.0 | 16.56 | 2.36/2.06 |

## 3D Documentary Video

- **File:** [embodied_7201.mp4](embodied_7201.mp4) (`1280×720`, `28 fps`, `700` frames verified via ffmpeg decode, `3.53 MB`, `0.56×` slow-motion of Seed `7201` unseen song on the **`compliant`** 3D *Drosophila* rig).
- Composites the offscreen MuJoCo 3D view (articulated legs, red-eyed *Drosophila* body, colored micro-travel keycaps lighting up on physical press) with the live scrolling 4-lane note highway, OD9 judgments, and real-time keycap travel / Campaniform Sensilla contact-force traces.

## Replay & Verification

```powershell
python -m synapses.embodied_fly_leg --verify
pytest tests/test_embodied_fly_leg.py
```

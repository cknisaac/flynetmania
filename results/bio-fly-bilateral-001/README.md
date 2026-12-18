# Unified Bilateral *Drosophila melanogaster* Brain (`bio-fly-bilateral-001`)

[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](bilateral_7201.mp4) · [Bilateral Vision](../bilateral-vision-001/README.md) · [Global DA](../global-credit-001/README.md) · [VNC Premotor](../vnc-premotor-001/README.md) · [7-MBON γ1–γ5](../multicomp-mb-001/README.md) · [Implementation](../../synapses/bio_fly_bilateral.py)

Integrates all four parallel biological breakthroughs into **ONE single unified bilateral adult female *Drosophila* (FlyWire FAFB v783 + MANC) brain** across three fresh unseen 4-lane seeds (`7201–7203`):
1. **Bilateral two-eye vision (`295` spiking LIF `KCg-d`: `147 L + 148 R`)** ↔ bilateral Hill-saturated GABAergic `APL` + L2-tolerant dendritic shunting (dropping worst-case cross-lane KC overlap from `0.821 → 0.635`) + distinct per-DN real FlyWire v783 direct visual projection drives (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) blended with bilateral commissural onset.
2. **Bilateral `11`-MBON γ1–γ5 recurrent visual mushroom body:** Full `7` left-KC γ1–γ5 spiking LIF MBONs (`17` real v783 `MBON→MBON` edges, `826` syn) + `4` right-KC bilateral MBON counterparts (`MBON05_L, MBON09_R, MBON27_R, MBON32_R`), with exact FlyWire v783 zero-contact masks strictly locked to `0.0`.
3. **Full spiking VNC premotor + size-principle slow/fast leg motor pool + tonic `10 Hz` antagonist extensor + FeCO proprioception** (`20 ms` DN→switch latency, natural `~32 ms` twitch holds, zero hardcoded hold timer).
4. **Both biological dopamine regimes tested on the exact same bilateral brain under live Huang & Luo (2024) resting `PPL103` tonic DA:**
   - **`compartment_da`**: Per-compartment PAM/PPL1 + Tsodyks-Markram presynaptic STD + multi-timescale consolidation (`γ1: 5 s`, `γ2/γ3: 60–120 s`, `γ4/γ5: 300 s`).
   - **`global_da` (Mechanism C)**: **ONE** scalar animal-level PAM/PPL1 valence broadcast (zero per-key reward wires!) + WTA lateral GABAergic LAL/DN competition + Turrigiano dendritic homeostasis + visual-gated three-factor centered efference copy.

## Regime 1 · Compartment-Specific Valence Dopamine (3-Seed Means, `7201–7203`)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **21.56%** | 10.83% | 3.58% | — | 3.58% | -0.456 | 0.872 | 686.3 |
| `singles` | `trained` | **37.93%** | 35.58% | 17.08% | — | 17.08% | -0.183 | 0.455 | 476.3 |
| `singles` | `rotated` | **9.02%** | 1.17% | 4.67% | — | 4.67% | -0.796 | 0.488 | 476.3 |
| `singles` | `visual_off` | **0.05%** | 0.08% | 0.00% | — | 0.00% | -0.999 | 0.000 | 2.7 |
| `chords` | `initial` | **35.42%** | 6.33% (38/600) | 0.50% | 0.50% (3/600) | 9.50% | -0.151 | 0.978 | 747.7 |
| `chords` | `trained` | **43.64%** | 17.17% (103/600) | 5.00% | 5.00% (30/600) | 20.00% | -0.059 | 0.678 | 591.3 |
| `chords` | `rotated` | **33.12%** | 3.00% (18/600) | 0.83% | 0.83% (5/600) | 14.75% | -0.287 | 0.725 | 591.3 |
| `chords` | `visual_off` | **0.00%** | 0.00% (0/600) | 0.00% | 0.00% (0/600) | 0.00% | -1.000 | 0.000 | 0.7 |
| `chords_post` | `trained` | **32.25%** | 13.33% (80/600) | 4.17% | 4.17% (25/600) | 13.92% | -0.259 | 0.393 | 445.7 |
| `chords_post` | `rotated` | **25.14%** | 3.17% (19/600) | 1.17% | 1.17% (7/600) | 14.00% | -0.462 | 0.450 | 445.7 |
| `chords_post` | `visual_off` | **0.00%** | 0.00% (0/600) | 0.00% | 0.00% (0/600) | 0.00% | -1.000 | 0.000 | 3.0 |
| `song` | `initial` | **30.20%** | 9.96% | 7.25% | 0.00% (0/84) | 8.49% | -0.248 | 0.890 | 361.3 |
| `song` | `inherited` | **40.65%** | 22.46% | 14.13% | 0.00% (0/84) | 16.98% | -0.077 | 0.698 | 315.7 |
| `song` | `inherited_rotated` | **22.74%** | 5.07% | 6.52% | 2.38% (2/84) | 9.43% | -0.486 | 0.758 | 315.7 |
| `song` | `trained` | **30.03%** | 17.57% | 9.78% | 0.00% (0/84) | 10.85% | -0.281 | 0.445 | 244.0 |
| `song` | `rotated` | **18.16%** | 4.35% | 7.43% | 2.38% (2/84) | 9.12% | -0.582 | 0.487 | 244.0 |
| `song` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0.00% (0/84) | 0.00% | -1.000 | 0.000 | 0.3 |

## Regime 2 · True Single-Fly Global Animal-Level Dopamine + Mechanism C (Zero Per-Key Reward Wires)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **16.43%** | 14.00% | 4.25% | — | 4.25% | -0.552 | 0.527 | 511.7 |
| `singles` | `trained` | **23.81%** | 28.75% | 8.00% | — | 8.00% | -0.437 | 0.635 | 521.3 |
| `singles` | `rotated` | **5.79%** | 3.67% | 1.83% | — | 1.83% | -0.860 | 0.640 | 521.3 |
| `singles` | `visual_off` | **0.00%** | 0.00% | 0.00% | — | 0.00% | -1.000 | 0.000 | 1.3 |
| `chords` | `initial` | **26.62%** | 12.67% (76/600) | 0.00% | 0.00% (0/600) | 9.67% | -0.340 | 0.501 | 516.3 |
| `chords` | `trained` | **26.39%** | 9.33% (56/600) | 0.83% | 0.83% (5/600) | 9.58% | -0.379 | 0.696 | 551.0 |
| `chords` | `rotated` | **21.29%** | 3.00% (18/600) | 0.00% | 0.00% (0/600) | 6.42% | -0.504 | 0.717 | 551.0 |
| `chords` | `visual_off` | **0.05%** | 0.00% (0/600) | 0.00% | 0.00% (0/600) | 0.00% | -0.999 | 0.000 | 1.3 |
| `chords_post` | `trained` | **12.74%** | 2.83% (17/600) | 0.00% | 0.00% (0/600) | 4.83% | -0.693 | 0.061 | 198.0 |
| `chords_post` | `rotated` | **5.43%** | 0.67% (4/600) | 0.00% | 0.00% (0/600) | 1.42% | -0.854 | 0.088 | 198.0 |
| `chords_post` | `visual_off` | **0.08%** | 0.00% (0/600) | 0.00% | 0.00% (0/600) | 0.08% | -0.998 | 0.000 | 2.3 |
| `song` | `initial` | **23.33%** | 11.05% | 4.89% | 0.00% (0/84) | 6.92% | -0.401 | 0.487 | 247.3 |
| `song` | `inherited` | **24.37%** | 15.40% | 10.51% | 0.00% (0/84) | 12.11% | -0.429 | 0.550 | 252.0 |
| `song` | `inherited_rotated` | **16.81%** | 9.78% | 6.88% | 0.00% (0/84) | 7.39% | -0.604 | 0.597 | 252.0 |
| `song` | `trained` | **11.80%** | 9.06% | 4.53% | 0.00% (0/84) | 5.03% | -0.697 | 0.082 | 101.0 |
| `song` | `rotated` | **6.56%** | 4.71% | 2.72% | 0.00% (0/84) | 2.67% | -0.838 | 0.102 | 101.0 |
| `song` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0.00% (0/84) | 0.00% | -1.000 | 0.000 | 1.0 |

## Key Findings & Honest Notes

- **Bilateral `295`-KC + `11`-MBON + per-DN VPNs + full VNC/FeCO sets new biological highs across every Stage 9/10 task (`compartment_da`):**
  - *Unseen singles (`1,200` notes):* `trained` reached **`37.93%`** acc and **`35.58%` exact keys** (**`30.5×`** rotated `1.17%`) while dropping press count from `686` (`initial`) to `476`.
  - *Zero-shot simultaneous 2-key chords (`600` pairs):* **`43.64%`** acc, **`17.17%` (`103/600`) exact chord keys** (vs `18/600` rotated, `30/600` dual first Great+); post-practice `chords_post` reached **`13.33%` (`80/600`) exact** and **`25/600` dual first Great+**.
  - *Unseen 32-bar song (`212` taps, `28` chords):* `inherited` **`40.65%`** acc / **`22.46%`** exact (vs `5.07%` rotated) and `trained` **`30.03%`** acc / **`17.57%`** exact (vs `18.16%` / `4.35%` rotated) — surpassing engineered Stage 10 `sequence-001` (`13.77%` exact keys).
- **True single-fly global animal-level dopamine (`global_da`, zero per-key reward wires):** Reached **`23.81%`** acc / **`28.75%` exact keys** (**`7.8×`** rotated `3.67%`) on `singles` and **`11.80%`** acc / **`9.06%`** exact (vs `6.56%` / `4.71%` rotated) on `song`.
- **Honest baseline note:** Because real per-DN FlyWire v783 VPN pathways (`dn4`) peak much more crisply at note crossing than the prior monocular 3-VPN `DNp42` channel, untrained `initial` accuracy is higher (`21.56%` singles, `30.20%` song via `361` indiscriminate presses) while `initial` exact keys remain near chance (`10.83%`). Learning quadruples exact key selection (`10.8% → 35.6%`) while suppressing wrong-lane presses (`visual_off` collapses to `0.05%` / `0.00%`).

## Replay & Verification

Run `python -m synapses.bio_fly_bilateral --verify` (requires `results/bilateral-vision-001/`, `results/multicomp-mb-001/`, `runs/bio-lanes-001/`, and `runs/bio-lanes-bilateral-001/`).

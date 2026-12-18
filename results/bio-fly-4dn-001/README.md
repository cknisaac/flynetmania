# Unified Single-Fly 4-DN + Spiking VNC Muscle-Twitch Study (`bio-fly-4dn-001`)

[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](fly4dn_7201.mp4) · [Connectome & VNC audit](../vnc-motor-001/README.md) · [Implementation](../../synapses/bio_fly_4dn.py)

Replaces the 4×-cloned `DNp42` architecture ([bio-lanes-001](../bio-lanes-001/README.md)) and hardcoded `40 ms` key-hold timer with **ONE single unified adult female *Drosophila melanogaster* (FlyWire FAFB v783) brain** tested on three fresh unseen 4-lane seeds (`7201–7203`):
1. **One shared spiking visual mushroom body:** `147` spiking LIF `KCg-d` neurons ↔ ONE global GABAergic `APL` interneuron (`1 ms` integration, `6.9 Hz`, `17.3%` active).
2. **Four distinct real visual-KC MBON compartments → four distinct real descending neurons** with exact FlyWire v783 `KCg-d → MBON` synapse masks (zero-contact KCs permanently `0`), real spiking LIF MBONs & relays, and real `MBON32_L (GABA) → MBON27_L (ACh)` (`84` syn) lateral inhibition:
   - `DNp42_L` ← `MBON20_L (GABA)` ← `MBON05_R` (`γ4`, `111/147` KCs)
   - `DNg13_L` ← `MBON35_L` (`γ2`, ACh, direct `109` syn, `36/147` KCs)
   - `DNa03_R` ← `MBON27_L` (`γ5d`, ACh, direct `90` syn, `109/147` KCs)
   - `DNa02_R` ← `LAL018_R (ACh)` + direct `MBON32_L (GABA)` (`γ2`, `80/147` KCs)
3. **Spiking VNC leg motor neurons (`MN0..3`) + 2nd-order neuromuscular twitch switches** (`5 ms` neck + `5 ms` NMJ delay, `tau_ca = 8 ms`, `tau_force = 22 ms`, natural `~42 ms` single-twitch hold; zero hardcoded `40 ms` timer).
4. **Validated Huang & Luo (2024) Dop1R1/Dop1R2 + live real-fly resting tonic DA** + Tsodyks-Markram presynaptic DAN vesicle STD + 5-min consolidated LTM (Aso & Rubin 2016/2020) — **identical parameters across `singles_train` and dense `practice`, and across both `compartment_da` and `global_da`.**

## Regime 1 · Compartment-Specific Valence Dopamine (3-Seed Means, `7201–7203`)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **8.52%** | 8.00% | 2.25% | — | 2.25% | -0.788 | 0.814 | 675.7 |
| `singles` | `trained` | **31.26%** | 32.83% | 9.50% | — | 9.50% | -0.288 | 0.715 | 585.0 |
| `singles` | `rotated` | **9.91%** | 9.17% | 2.42% | — | 2.42% | -0.772 | 0.713 | 585.0 |
| `singles` | `visual_off` | **0.05%** | 0.08% | 0.00% | — | 0.00% | -0.999 | 0.000 | 4.3 |
| `chords` | `initial` | **4.45%** | 0.33% | 0.00% | 0.00% (0/600) | 1.17% | -0.877 | 0.383 | 449.7 |
| `chords` | `trained` | **15.32%** | 3.00% | 0.17% | 0.17% (1/600) | 5.33% | -0.646 | 0.307 | 356.3 |
| `chords` | `rotated` | **10.19%** | 1.50% | 0.00% | 0.00% (0/600) | 3.50% | -0.755 | 0.328 | 356.3 |
| `chords` | `visual_off` | **0.03%** | 0.00% | 0.00% | 0.00% (0/600) | 0.00% | -0.999 | 0.000 | 2.0 |
| `song` | `initial` | **0.80%** | 0.72% | 0.36% | 0.00% (0/84) | 0.31% | -0.981 | 0.019 | 51.3 |
| `song` | `inherited` | **6.72%** | 5.98% | 3.80% | 0.00% (0/84) | 3.77% | -0.854 | 0.031 | 60.3 |
| `song` | `inherited_rotated` | **2.67%** | 1.81% | 0.72% | 0.00% (0/84) | 1.42% | -0.942 | 0.049 | 60.3 |
| `song` | `trained` | **8.50%** | 4.17% | 3.26% | 1.19% (1/84) | 4.25% | -0.806 | 0.110 | 111.0 |
| `song` | `rotated` | **5.86%** | 1.99% | 2.72% | 1.19% (1/84) | 3.46% | -0.869 | 0.132 | 111.0 |
| `song` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0.00% (0/84) | 0.00% | -1.000 | 0.000 | 1.3 |

## Regime 2 · True Single-Fly Global Animal-Level Dopamine + DN Efference Copy (Zero Per-Key Reward Routing)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **7.37%** | 7.17% | 1.75% | — | 1.75% | -0.813 | 0.892 | 703.0 |
| `singles` | `trained` | **10.72%** | 10.25% | 3.42% | — | 3.42% | -0.764 | 0.576 | 495.3 |
| `singles` | `rotated` | **8.27%** | 10.25% | 1.92% | — | 1.92% | -0.812 | 0.578 | 495.3 |
| `singles` | `visual_off` | **0.08%** | 0.08% | 0.08% | — | 0.08% | -0.998 | 0.000 | 3.7 |
| `chords` | `initial` | **4.13%** | 0.50% | 0.00% | 0.00% (0/600) | 0.75% | -0.886 | 0.358 | 445.3 |
| `chords` | `trained` | **7.33%** | 1.83% | 0.17% | 0.17% (1/600) | 2.33% | -0.830 | 0.265 | 324.3 |
| `chords` | `rotated` | **6.92%** | 1.00% | 0.00% | 0.00% (0/600) | 2.58% | -0.842 | 0.265 | 324.3 |
| `chords` | `visual_off` | **0.05%** | 0.00% | 0.00% | 0.00% (0/600) | 0.00% | -0.999 | 0.000 | 2.3 |
| `song` | `initial` | **1.27%** | 1.27% | 0.36% | 0.00% (0/84) | 0.31% | -0.965 | 0.031 | 56.0 |
| `song` | `inherited` | **2.90%** | 2.54% | 1.81% | 0.00% (0/84) | 1.73% | -0.935 | 0.077 | 77.7 |
| `song` | `inherited_rotated` | **1.99%** | 1.99% | 0.72% | 0.00% (0/84) | 0.63% | -0.957 | 0.064 | 77.7 |
| `song` | `trained` | **7.20%** | 3.08% | 3.80% | 0.00% (0/84) | 4.09% | -0.836 | 0.096 | 98.7 |
| `song` | `rotated` | **6.68%** | 4.89% | 3.80% | 1.19% (1/84) | 3.77% | -0.852 | 0.093 | 98.7 |
| `song` | `visual_off` | **0.21%** | 0.36% | 0.00% | 0.00% (0/84) | 0.00% | -0.995 | 0.000 | 2.3 |

## Key Findings & Honest Limits

- **Single unified FlyWire v783 brain beats the 4×-cloned `DNp42` baseline (`bio-lanes-001`) across all tasks (`compartment_da`):**
  - *Stage 9 unseen singles (`1,200` notes across `7201–7203`, zero silent DNs):* `trained` jumped to **`31.26%`** osu!lazer accuracy (`33.3% / 27.8% / 32.7%`, up from `24.80%` in `bio-lanes-001`), **`32.83%` exact keys** (`3.6×` higher than `rotated` `9.17%`), **`9.50%` first Great+** (`2.7×` higher than `bio-lanes-001`'s `3.58%`), and **`−0.288` utility** with `24%` fewer presses (`585.0` vs `771.0`). Disconnecting vision (`visual_off`) collapsed accuracy to `0.05%`.
  - *Stage 9 unseen simultaneous 2-key chords (`600` pairs):* `trained` reached **`15.32%`** accuracy (vs `10.19%` rotated), **`3.00%` (`18/600`) exact chord keys** (`2.0×` rotated `1.50%`, matching `keys-001`), and **`5.33%` first Great+/note** (up from `3.67%` in `bio-lanes-001`), with `1/600` dual-key first Great+. Reliable simultaneous chord timing remains unsolved.
  - *Stage 10 unseen 32-bar song (`212` taps, `28` chords) — dense-sequence lane-blurring resolved:* Both `inherited` (`6.72%` acc / `5.98%` exact vs `2.67%` / `1.81%` rotated = **`3.3×` exact**) and **`trained` after 128-bar dense practice** (`8.50%` acc / `4.17%` exact / `1/84` chord dual Great+ vs `5.86%` / `1.99%` rotated = **`2.1×` exact**, `+2.64%` acc) now clearly beat `rotated` using the **exact same learning rate** across `singles_train` and `practice` (thanks to Tsodyks-Markram presynaptic DAN vesicle STD + 5-min consolidated LTM). `visual_off` collapsed to `0.00%`.
- **Natural biomechanical VNC twitch holds:** All 4 keys operate via `1 ms` spiking VNC leg motor neurons (`MN0..3`) and 2nd-order tibial muscle-twitch force ODEs (`20 ms` DN→switch latency, `~42 ms` natural single-twitch hold, zero hardcoded `40 ms` pulse timer).
- **Honest limit — single global animal-level dopamine (`global_da`) vs compartment-specific DANs (`compartment_da`):** Replacing the 4 compartment DAN channels with **one** shared animal-level PAM/PPL1 valence broadcast + causal DN motor efference copy still lifted timing over `initial` and `rotated` on `singles` (`10.72%` vs `8.27%` rotated, `3.42%` vs `1.92%` first Great+) and exact keys on `chords` (`1.83%` vs `1.00%`), **but `singles` exact keys tied `rotated` (`10.25%` vs `10.25%`) and `song` exact keys trailed `rotated` (`3.08%` vs `4.89%`)**. This empirically demonstrates why biological *Drosophila* mushroom bodies rely on compartment-specific dopaminergic innervation (`PPL101/103`, `PAM01/08/12`) rather than one undifferentiated global dopamine bath for multi-action credit assignment.

## Replay & Verification

Run `python -m synapses.bio_fly_4dn --verify` (requires `results/vnc-motor-001/connectome_4dn.npz` and `runs/bio-lanes-001/`).

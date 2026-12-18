# Four-Lane Full-Spiking Biological OD9 Study (`bio-lanes-001`)

[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](song_7201.mp4) · [Implementation](../../synapses/bio_lanes_study.py)

Tests the full-spiking biological circuit from [bio-od9-003](../bio-od9-003/README.md) across **4 independent keys (`J, D, K, F`)** on three fresh unseen seeds (`7201, 7202, 7203`), mirroring Stage 9 ([keys-001](../keys-001/README.md)) and Stage 10 ([sequence-001](../sequence-001/README.md)):
- **Shared whole-screen vision:** All 4 actors receive the **exact same whole-screen 24-type v783 FlyVis projection (`147` spiking LIF KCs ↔ GABAergic APL) and `DNp42` direct visual projection drive**—zero lane-to-key hardwiring, zero 666-pattern lookup tables.
- **Private biological credit:** Each key has its own bounded opponent PAM/PPL1 weights (`w+, w- ∈ [0, 1]`), live non-stationary real-fly resting tonic dopamine, recurrent `MBON → DAN` feedback, and spiking LIF `MBON20 → DNp42 → key down`.

## Cohort Means Across 3 Fresh Seeds (`7201–7203`)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **9.74%** | 8.58% | 2.42% | — | 2.42% | -0.755 | 1.021 | 770.3 |
| `singles` | `trained` | **24.80%** | 23.58% | 3.58% | — | 3.58% | -0.403 | 1.124 | 771.0 |
| `singles` | `rotated` | **8.99%** | 5.17% | 1.75% | — | 1.75% | -0.785 | 1.113 | 771.0 |
| `singles` | `visual_off` | **0.08%** | 0.08% | 0.08% | — | 0.08% | -0.998 | 0.000 | 3.3 |
| `chords` | `initial` | **5.20%** | 0.67% | 0.00% | 0.00% (0/600) | 1.00% | -0.857 | 0.443 | 493.0 |
| `chords` | `trained` | **15.37%** | 3.67% | 0.33% | 0.33% (2/600) | 3.67% | -0.626 | 0.537 | 492.3 |
| `chords` | `rotated` | **10.98%** | 1.67% | 0.17% | 0.17% (1/600) | 2.08% | -0.722 | 0.557 | 492.3 |
| `chords` | `visual_off` | **0.01%** | 0.00% | 0.00% | 0.00% (0/600) | 0.00% | -0.999 | 0.000 | 1.3 |
| `song` | `initial` | **1.37%** | 0.54% | 0.72% | 0.00% (0/84) | 0.63% | -0.965 | 0.035 | 60.3 |
| `song` | `inherited` | **5.66%** | 4.17% | 2.36% | 0.00% (0/84) | 2.20% | -0.860 | 0.108 | 104.3 |
| `song` | `trained` | **8.57%** | 3.62% | 2.90% | 0.00% (0/84) | 2.99% | -0.786 | 0.497 | 239.7 |
| `song` | `rotated` | **9.43%** | 4.17% | 2.72% | 0.00% (0/84) | 2.83% | -0.760 | 0.486 | 239.7 |
| `song` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0.00% (0/84) | 0.00% | -1.000 | 0.000 | 0.7 |

## Key Findings & Honest Limits

- **4-lane single-key selection emerged with zero lane-to-key hardwiring:** All 3 fresh seeds (`7201–7203`) learned which screen column belongs to which switch purely from shared whole-screen pixels and private scalar OD9 feedback. On unseen `singles`, `trained` reached **`24.80%`** osu!lazer accuracy (`21.2% / 26.4% / 26.9%`, **zero silent seeds**) and **`23.58%` exact keys** (`4.6×` higher than the `rotated` control `5.17%`; utility `−0.403` vs `−0.785` rotated). Disconnecting vision (`visual_off`) collapsed accuracy to `0.08%`.
- **Simultaneous 2-key chords beat rotated control & `keys-001` exact-key rate, but remain mostly unsolved:** On `600` unseen chords, `trained` scored **`15.37%`** accuracy (vs `10.98%` rotated), **`3.67%` (`22/600`) exact chord keys** (`2.2×` rotated `10/600`, vs `3.00%` in `keys-001`), and **`2/600` (`0.33%`) dual-key first Great+** (vs `0/600` in `keys-001`). Distributed spiking KCs enable occasional dual-key generalization, but reliable chord timing remains out of reach.
- **Dense continuous sequence practice blurred lane selectivity (`song`):** On the unseen 32-bar piece (`212` taps, `28` chords), `inherited` (`5.66%` acc, `4.17%` exact keys) and `trained` (`8.57%` acc, `3.62%` exact keys, `0/84` dual-key chord first Great+) both beat `initial` (`1.37%`), **but after 128-bar dense practice `trained` (`8.57%`) no longer beat `rotated` (`9.43%`)** because notes spaced 125–250 ms apart across lanes overlap inside the ~500 ms dopamine clearance window and blur lane-specific weights.

## Replay & Verification

Run `python -m synapses.bio_lanes_study --verify` (with `runs/bio-lanes-001` rendered via `python -m synapses.bio_lanes_streams`).

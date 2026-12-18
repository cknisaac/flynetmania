# Multi-Compartment γ1–γ5 Mushroom Body (7-MBON) & Simultaneous 2-Key Chords (`multicomp-mb-001`)

[Results](summary.json) · [Connectome matrices](gamma_mb_connectome.npz) · [Implementation](../../synapses/multicomp_mb_chords.py)

Extracts the complete FlyWire FAFB v783 **7-MBON visual-KC γ1–γ5 recurrent sub-connectome**, quantitatively diagnoses why simultaneous 2-key chords collapsed in `bio-fly-4dn-001`, and tests two strictly causal biophysical fixes across all **3 fresh unseen seeds (`7201–7203`)** on whole-screen rendered pixels (`runs/bio-lanes-001/`), with zero lane-to-key hardwiring and zero chord-label leaks.

## 1. FlyWire FAFB v783 7-MBON γ1–γ5 Recurrent Sub-Connectome

Covers **`142/147`** left visual `KCg-d` neurons (`96.6%`) with **`17` directed `MBON → MBON` cross-compartment edges (`826` total synapses)**.

| Idx | MBON (`v783`) | Compartment | NT | `KCg-d` Partners (Syn) | Consolidation `τ` | Primary Downstream Relay / DN (`v783` syn) |
|---:|---|---|---|---:|---:|---|
| 0 | `MBON11_L` | `γ1` | GABA | `38/147` (`241`) | `5 s` (fast STM) | `MBON01_R` (`12`) [fast γ1→γ5 modulator] |
| 1 | `MBON32_L` | `γ2` | GABA | `80/147` (`600`) | `120 s` | `LAL018_R` (`133`) → `DNa02_R` (`221`), direct `DNa02_R` (`48`), `DNa03_R` (`65`), `MBON27_L` (`84`), `MBON35_L` (`16`) |
| 2 | `MBON35_L` | `γ2` | ACh | `36/147` (`248`) | `120 s` | Direct `DNg13_L` (`109`), `MBON32_L` (`19`) |
| 3 | `MBON09_L1L2` | `γ3` | GABA | `123/147` (`1260`) | `60 s` | `MBON20_L` (`130`) → `DNp42_L` (`166`), `MBON01_R` (`75`), sister `MBON09` (`62`), `MBON05_R` (`10`) |
| 4 | `MBON05_R` | `γ4` | Glut | `111/147` (`965`) | `300 s` (LTM) | `MBON20_L` (`178`) → `DNp42_L` (`166`), `MBON09` (`167`), `MBON11` (`151`), `MBON01` (`38`), `MBON35` (`10`), `MBON32` (`5`) |
| 5 | `MBON27_L` | `γ5d` | ACh | `109/147` (`1046`) | `300 s` (LTM) | Direct `DNa03_R` (`90`), `LAL018_R` (`49`) |
| 6 | `MBON01_R` | `γ5` | Glut | `59/147` (`421`) | `300 s` (LTM) | Recurrent hub → `MBON32_L` (`66`), `MBON05_R` (`59`), `MBON09` (`32`), `MBON27_L` (`11`), `MBON35_L` (`9`) |

## 2. Quantitative Chord Bottleneck Diagnosis (3-Seed Means, `7201–7203`)

| Measurement (`singles` → `chords`) | `bio-fly-4dn-001` Baseline | `multicomp-mb-001` (Fix 1 + Fix 2) |
|---|---:|---:|
| Global APL inhibition peak (`mV`) | `4.91` → `7.72` (**`+57.1%`**) | `4.19` → `5.34` (**`+27.5%`**) |
| Presynaptic KC PSC gain at peak | `0.0960` → `0.0671` (**`-30.1%`**) | `0.0973` → `0.0867` (**`-10.9%`**) |
| Learned target MBON drive (`w·x_psc`) | `+0.347` → `+0.231` (**`-33.6%`**) | `+0.320` → `+0.262` (**`-19.8%`**) |
| Target − non-target MBON drive gap | `+0.283` → `+0.150` (**`-47.5%`**) | `+0.264` → `+0.181` (**`-31.2%`**) |
| Single-note mean KC active fraction | `17.34%` | `18.42%` (steady-state stripe `t>=0.5 s`: **`0` spikes**) |

Additional structural limit identified beyond APL/L2 normalization: single-note training produces negative cross-lane opponent weights (`mean ratio -0.82` of own-lane drive on non-target lanes), and adjacent left-eye lanes share up to `0.833` KC cosine overlap.

## 3. Three-Way Comparison Across All 3 Unseen Seeds (`7201–7203`)

| Task / Arm | Metric | `bio-fly-4dn-001` (4-MBON Baseline) | `fix1_4mbon` (Hill-APL + Shunt Only) | `full_7mbon_gamma` (Fix 1 + 7-MBON γ1–γ5) |
|---|---|---:|---:|---:|
| `singles` (`trained`) | osu!lazer Acc / Exact (vs Rot) | `31.26%` / `32.83%` (`9.17%`) | `29.02%` / `31.75%` (`6.08%`) | **`30.36%` / `36.25%`** (`4.75%`) |
| `singles` (`trained`) | Mean Utility / Visual-Off Acc | `-0.288` / `0.05%` | `-0.328` / `0.05%` | **`-0.286`** / `0.14%` |
| **Arm A: `chords` zero-shot** | osu!lazer Acc (vs Rot) | `15.32%` (`10.19%`) | `17.05%` (`9.61%`) | **`18.23%`** (`8.98%`) |
| **Arm A: `chords` zero-shot** | Exact Chords (vs Rot) | `18/600` (`3.00%` vs `9`) | `23/600` (`3.83%` vs `10`) | **`37/600` (`6.17%` vs `9`)** |
| **Arm A: `chords` zero-shot** | Dual First Great+ / First Great+/Note | `1/600` / `5.33%` | `2/600` / `6.25%` | `0/600` / **`6.67%`** |
| **Arm B: `chords` after `practice`** | osu!lazer Acc (vs Rot) | `26.56%` (`26.10%`) | `26.89%` (`27.16%`) | **`28.19%`** (`24.83%`) |
| **Arm B: `chords` after `practice`** | Exact Chords (vs Rot) / Dual FG+ | `40/600` (`39`) / `4/600` | `44/600` (`28`) / `3/600` | **`46/600`** (`26`) / `2/600` |
| `song` (`inherited`) | osu!lazer Acc / Exact (vs Rot) | `6.72%` / `5.98%` (`1.81%`) | `5.71%` / `4.71%` (`0.54%`) | **`6.83%`** / `5.62%` (`0.91%`) |
| `song` (`trained`) | osu!lazer Acc (vs Rot) / Exact (vs Rot) | `8.50%` (`5.86%`) / `4.17%` (`1.99%`) | `7.81%` (`6.38%`) / `4.17%` (`2.90%`) | **`9.54%`** (`6.93%`) / **`4.89%`** (`3.44%`) |

## 4. Key Findings & Honest Limits

- **Representation & normalization bottleneck confirmed and mitigated:** Replacing linear APL + global L2 division with physiological Hill-saturated APL + L2-tolerant dendritic shunting cut the chord APL inhibition surge from **`+57.1%`** to **`+27.5%`** and shrank the presynaptic PSC gain drop from **`-30.1%`** to **`-10.9%`**, while maintaining **`18.42%`** single-note KC sparsity and **`0`** steady-state stripe spikes after `500 ms`.
- **Full 7-MBON γ1–γ5 recurrence adds substantial gains beyond Fix 1 alone:** Combining Fix 1 with the real FlyWire v783 `7×7` γ1–γ5 `MBON → MBON` matrix and push-pull `γ3 MBON09_L1L2 + γ4 MBON05_R → MBON20_L → DNp42_L` readout more than **doubled zero-shot exact chord keys** (`18/600 = 3.00%` → **`37/600 = 6.17%`**, `4.1×` rotated `9/600`), lifted `singles` exact keys to **`36.25%`** (`7.6×` rotated), and lifted `song` trained accuracy to **`9.54%`** (`+2.61%` over rotated, `-0.778` utility).
- **Training distribution vs. representation limit (Arm A vs. Arm B):** Exposing the circuit to 128 bars of dense `practice` (which naturally contains both singles and chords) lifted chord accuracy from `18.23%` (Arm A zero-shot) to **`28.19%`** (Arm B, `+3.36%` over rotated) and exact chord keys to **`46/600 = 7.67%`**, demonstrating that single-note-only training imposes an additional cross-lane anti-press weight interference limit.
- **Honest remaining limit:** Tight simultaneous dual-key first-attempt timing (`±37.5 ms` on *both* keys on the first press) remains low (`0/600` zero-shot Arm A, `2/600` post-practice Arm B, `0/84` on `song`). Reliable simultaneous dual-key OD9 timing remains an open problem requiring cleaner cross-lane separation (e.g., binocular visual KCs or direct per-DN FlyVis pathways).

## Replay & Verification

Run `python -m synapses.multicomp_mb_chords --verify`.

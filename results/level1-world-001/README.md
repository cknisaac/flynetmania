# Level 1: Full Multi-Sensory Living World + Closed-Loop Ascending Feedback (`level1-world-001`)

[Results](summary.json) · [Manifest](study.json) · [DoOR 2.0 Profiles](door_odor_profiles.json) · [Implementation](../../synapses/level1_full_world.py) · [Tests](../../tests/test_level1_full_world.py)

Addresses all five Level 1 limitations diagnosed in `results/sensory-ladder-001/README.md` and `research/WORLD_SENSES.md` without modifying any existing brain, audio, or leg modules:

## 1. Fixes Verified

1. **Un-saturated `APL` (`29.40 Hz` rest / `25.00 Hz` vision -> `34.00 Hz` with DoOR odor, `+36.0%` surge):**
   - Scaled ONLY the `5,179` incoming `KC -> APL` excitatory edges by `0.1` (`149,649` -> `14,965` synapses) and applied physiological `APL` K+ AHP (`dg_ahp_apl = 0.85`, matching `dg_ahp_dn`), replacing the ~143 Hz saturation ceiling in `sensory-ladder-001`.
2. **Full Connected Peripheral Coverage (`4,056` cells, `100%` `signed_out_degree > 0`, zero `JO-A/B`, visual, or `JO-FD1` overlap):**
   - **Olfactory (`ORN_*`):** `2,271` connected ORNs across `53` FlyWire glomeruli.
   - **Gustatory (`sweet` + `bitter`):** `50` connected sweet GRNs (`29` `LB3c` sugar + `21` `LB3b` sugar/low_salt) and `16` connected bitter GRNs (`LB1a/c/d`, 100% connected, fixing the 5/12 disconnected gap).
   - **Wind (`JO-C`, `JO-E`):** `424` connected `JO-C*` / `JO-E*` wind/gravity roots.
   - **Mechanosensory Bristles (`BM_*`):** `1,295` connected `BM_*` head/eye/proboscis/taste bristles (zero `JO-FD1`).
3. **Real DoOR 2.0 Ecological Odorant Profiles (`door_odor_profiles.json`):**
   - Mapped published DoOR 2.0 (Münch & Galizia 2016) normalized receptor activations onto FlyWire `ORN_*` types for **Apple cider vinegar / Ethyl acetate**, **Geosmin / CO2** (`DA2` + `V`), and **Benzaldehyde / 1-Octen-3-ol**, with strictly causal chart-independent 1 ms spike trains and isolated single-sense distractor arms.
4. **Closed-Loop MuJoCo Leg -> Brain Ascending Neuron (`AN`) Feedback (`131` connected `super_class == 'ascending'`):**
   - `AN` tactile channels (`39` L + `49` R across `AN_GNG_WED, AN_GNG_IPS, AN_VES_GNG`) receive MuJoCo tarsus `<touch>` contact forces (Campaniform Sensilla).
   - `AN` proprioceptive channels (`21` L + `22` R across `AN_IPS_GNG, AN_IPS_LAL`) receive MuJoCo `femur_tibia` joint velocities (FeCO).
   - Coupled in exact **5 ms** chunks with a strict **`>= 5 ms` ascending neck conduction delay** (`t_AN = t_sensor + 5 ms`); these `AN`s form `442` direct synapses onto our 4 target DNs and `24,664` onto all DNs.

## 2. Pooled 6-Arm Isolated Benchmark (`7201, 7202, 7203` × 2 Shared Noise Draws = 6 Paired Replicates, Unseen `song`)

| Arm | osu!lazer Acc | First Great+ / 1272 | Median `|dt|` | Misses | Exact Keys | Utility |
|---|---:|---:|---:|---:|---:|---:|
| `level2_baseline` | **31.67%** | 110 (8.65%) | 68.8 ms | 562 | 8.33% | -0.194 |
| `odor_door_only` | **32.04%** | 111 (8.73%) | 63.8 ms | 569 | 10.05% | -0.196 |
| `taste_grn_only` | **32.72%** | 124 (9.75%) | 63.8 ms | 545 | 8.42% | -0.175 |
| `wind_bristle_only` | **32.91%** | 113 (8.88%) | 68.8 ms | 538 | 7.97% | -0.165 |
| `level1_full_world` | **32.72%** | 109 (8.57%) | 66.2 ms | 549 | 8.42% | -0.174 |
| `level1_closed_an` | **35.27%** | 114 (8.96%) | 63.8 ms | 512 | 9.60% | -0.124 |

## 3. Downstream Population Firing Rates (`Hz`, Mean Across 6 Paired Replicates)

| Population | `level2_baseline` | `odor_door_only` | `taste_grn_only` | `wind_bristle_only` | `level1_full_world` | `level1_closed_an` |
|---|---:|---:|---:|---:|---:|---:|
| `ORN` | 1.99 | 9.75 | 1.99 | 1.99 | 9.75 | 9.75 |
| `PN` | 14.44 | 16.37 | 14.44 | 14.44 | 16.37 | 16.36 |
| `KC_olf` | 1.02 | 1.38 | 1.02 | 1.02 | 1.38 | 1.38 |
| `KCg_d` | 35.71 | 35.69 | 35.71 | 35.71 | 35.70 | 35.69 |
| `APL` | 24.45 | 26.09 | 24.33 | 24.37 | 26.07 | 26.11 |
| `MBON` | 15.30 | 15.13 | 15.27 | 15.26 | 15.10 | 15.15 |
| `GF` | 8.53 | 8.29 | 8.34 | 8.30 | 8.11 | 7.94 |
| `aDN` | 2.02 | 2.02 | 2.02 | 2.02 | 2.02 | 2.02 |
| `MDN` | 2.83 | 2.83 | 2.84 | 2.82 | 2.93 | 2.95 |
| `MN9_candidate` | 30.18 | 30.26 | 30.45 | 29.70 | 29.91 | 29.89 |
| `DNa03_L` | 10.46 | 10.30 | 10.30 | 10.49 | 10.46 | 10.07 |
| `AN` | 1.99 | 1.99 | 1.99 | 1.99 | 1.99 | 11.94 |
| `AN_targets` | 3.60 | 3.60 | 3.61 | 3.89 | 3.89 | 4.48 |
| `AN_target_DNs` | 4.31 | 4.29 | 4.32 | 4.82 | 4.81 | 5.06 |
| `sweet_GRN` | 1.98 | 1.98 | 7.71 | 1.98 | 7.71 | 7.71 |
| `bitter_GRN` | 1.99 | 1.99 | 6.08 | 1.99 | 6.08 | 6.08 |
| `wind_JO_CE` | 1.99 | 1.99 | 1.99 | 22.42 | 22.42 | 22.42 |
| `bristle_BM` | 1.99 | 1.99 | 1.99 | 5.68 | 5.68 | 5.68 |
| `JO_AB` | 33.36 | 33.36 | 33.36 | 33.36 | 33.36 | 33.36 |

## 4. Per-Seed Breakdown (`draw 0 / draw 1`)

| Seed · Draw | `level2_baseline` Acc / FG+ | `odor_door_only` Acc / FG+ | `taste_grn_only` Acc / FG+ | `wind_bristle_only` Acc / FG+ | `level1_full_world` Acc / FG+ | `level1_closed_an` Acc / FG+ |
|---|---:|---:|---:|---:|---:|---:|
| `7201 · d0` | 31.91% / 14 | 34.48% / 17 | 31.50% / 21 | 31.99% / 14 | 32.31% / 14 | 32.12% / 14 |
| `7201 · d1` | 30.51% / 17 | 30.88% / 20 | 30.85% / 24 | 30.60% / 18 | 30.44% / 18 | 35.15% / 25 |
| `7202 · d0` | 35.35% / 21 | 33.61% / 16 | 34.27% / 21 | 34.86% / 18 | 32.91% / 17 | 38.00% / 24 |
| `7202 · d1` | 31.99% / 19 | 31.65% / 20 | 31.73% / 17 | 32.15% / 20 | 34.13% / 17 | 35.46% / 22 |
| `7203 · d0` | 29.53% / 20 | 28.86% / 21 | 33.10% / 22 | 31.56% / 16 | 30.24% / 17 | 36.44% / 13 |
| `7203 · d1` | 30.74% / 19 | 32.76% / 17 | 34.84% / 19 | 36.27% / 27 | 36.31% / 26 | 34.44% / 16 |

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level1_full_world --verify
.\.venv\Scripts\pytest.exe tests/test_level1_full_world.py -q
```

# Phase 2 Miss-Rate Reduction (`osu-miss-reduction-001`, `S = 28`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Miss-Reduced Weights](miss_reduced_s28_weights.npz) · [Implementation](../../synapses/osu_miss_reduction.py) · [Tests](../../tests/test_osu_miss_reduction.py)

100% biologically grounded miss-rate reduction campaign on the user's 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `14,262` notes: `12,473` taps / `1,789` LNs, `16,051` total judgments) at `S = 28` (`approach_ms = 490.00 ms`) using `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = 0.4225 s`). Zero backprop, zero lookahead, zero unseen leakage.

## 1. Biophysical Integrity & `19/19` Gate Verification (`MISS_REDUCED_CFG`)

- **`verify_all_v2_gates(MISS_REDUCED_CFG)`**: **19/19 PASS** (`v2_coupled_zero_spontaneous`: 1D blank=`0`, 3D blank=`0`, steady stripe=`0`, `V in [-71.946, -8.473] mV`).
- **Tonic4 Gate**: `passed = True`, `04_cc_omega` hold coverage `11.7%` -> **`33.5%`**.
- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `51.88%` vs `50.47%` (`|diff|=1.41%`); `04_cc_omega` `38.06%` vs `39.11%` (`|diff|=1.05%`).

### `MISS_REDUCED_CFG` Deltas vs `CHAMPION_V2_CFG + tonic4`

| Parameter | Baseline (`champion-001`) | `MISS_REDUCED_CFG` | Biological Role |
|---|---|---|---|
| `dn4_scales` | `[0.0035, 0.0045, 0.0060, 0.0045]` | `[0.00040, 0.0038, 0.0085, 0.00060]` | Match `FlyVis` per-lane contrast (`L1/D` & `L2/K` un-starved) |
| `dn4_own_mix` / `g_vis_dn_ns` / `g_vpn_dn_drive_ns` | `0.92 / 0.58 / 1.35` | `0.98 / 1.05 / 1.60` | Sharp retinotopic onset drive overcoming `M20` & `LAL/PS` inhibition |
| `g_vpn_ad` / `tau_vpn_ad_s` / `dg_vpn_sfa_ns` | `1.15 / 0.10 / 0.55` | `0.90 / 0.045 / 0.30` | Faster `<220 ms` visual onset recovery with 0 steady-stripe drift |
| `dg_ahp_dn_ns` / `ref_steps` | `0.65 / 10` | `0.45 / 10` | Faster DN burst recovery while preserving `19/19` COBA-2C gates |
| `g_lc10_dn_ns` / `g_lc10_vnc_sustain` / `tonic_hold_thresh` | `5.5 / 0.035 / 0.29` | `12.0 / 0.12 / 0.24` | Full-length `LC10 -> DN` LN holds (strictly gated on `pressed==1`) |

## 2. Before vs. After 7-Map Pool Scoreboard (`osu-user-pool-champion-001` vs `osu-miss-reduction-001`)

| Metric | Baseline `champion-001` | Pre-Practice (`MISS_REDUCED_CFG`) | **Winner (`miss-reduction-001`)** | Delta vs Baseline |
|---|---:|---:|---:|---:|
| **Total Misses (`of 16,051`)** | `9,785` (`60.96%`) | `6,231` (`38.82%`) | **`5,430` (`33.83%`)** | **`-4,355` (`-27.13%`)** |
| **7-Map Mean Lazer Acc** | `28.43%` | `43.72%` | **`47.58%`** | **`+19.15%`** |
| **Exact Keys** | `11.87%` | `16.29%` | **`15.61%`** | **`+3.74%`** |
| **Tap Lazer Acc** | `30.13%` | `46.75%` | **`50.05%`** | **`+19.92%`** |
| **LN Hold Coverage** | `22.21%` | `29.83%` | **`43.84%`** | **`+21.62%`** |
| **LN Head / Tail Acc** | `25.36% / 18.97%` | `31.97% / 23.90%` | **`44.89% / 34.06%`** | `+19.53% / +15.09%` |
| **Fast `<220ms` / Slow `>=220ms` Hit** | `29.21% / 53.61%` | `53.80% / 78.65%` | **`58.95% / 85.43%`** | `+29.74% / +31.82%` |
| **Singles / Chord-Notes Hit** | `45.33% / 44.08%` | `72.41% / 67.27%` | **`78.82% / 73.28%`** | `+33.49% / +29.20%` |
| **Excess/Note (`total_downs/notes`)** | `0.40` (`0.80`) | `0.97` (`1.43`) | **`1.18` (`1.62`)** | `+0.78` |
| **Rotated Acc / Exact** | `19.25% / 4.88%` | `30.89% / 4.75%` | **`31.51% / 4.53%`** | margin `+16.07%` |

### Per-Lane Hit Rate Recovery (`L0..L3`) & Judgment Totals `[300+, 300, 200, 100, 50, Miss]`

- **Baseline `[300+, 300, 200, 100, 50, Miss]`**: `[1006, 1280, 2131, 1128, 721, 9785]`
- **Winner `[300+, 300, 200, 100, 50, Miss]`**: **`[1696, 2249, 3720, 1782, 1174, 5430]`**

| Lane (`Key`, `DN`) | Baseline Hit Rate | Pre-Practice | **Winner Hit Rate** | Delta |
|---|---:|---:|---:|---:|
| `L0` (`J`, `DNa03_R`) | `80.38%` | `64.41%` | **`82.37%`** | `+1.99%` |
| `L1` (`D`, `DNp42_L`) | `17.59%` | `67.87%` | **`67.87%`** | `+50.28%` |
| `L2` (`K`, `DNa02_R`) | `32.92%` | `68.76%` | **`70.45%`** | `+37.53%` |
| `L3` (`F`, `DNg13_L`) | `52.04%` | `77.15%` | **`83.47%`** | `+31.43%` |

## 3. Parallel 8-Arm Biological Training Sweep (`Level5V2CudaSRAM`)

| Arm | Init | Passes | **7-Map Acc / Exact** | Tap | LN Cov | Misses (`Rate`) | `dn/n` | Rotated Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `missred_6pass_gentle_multi` | `multiscale` | 6 (42) | **47.24% / 15.80%** | 49.73% | 46.23% | 5,428 (33.82%) | 1.63 | 31.17% |
| `missred_6pass_gentle_champ` | `champion_pool` | 6 (42) | **47.11% / 15.00%** | 49.80% | 42.13% | 5,445 (33.92%) | 1.64 | 31.13% |
| `missred_6pass_lowom_multi` | `multiscale` | 6 (42) | **47.09% / 15.55%** | 49.85% | 41.33% | 5,408 (33.69%) | 1.64 | 31.04% |
| `missred_8pass_gentle_multi` **[WINNER]** | `multiscale` | 8 (56) | **47.58% / 15.61%** | 50.05% | 43.84% | 5,430 (33.83%) | 1.62 | 31.51% |
| `missred_8pass_lowom_multi` | `multiscale` | 8 (56) | **47.56% / 15.15%** | 50.68% | 44.98% | 5,507 (34.31%) | 1.62 | 31.33% |
| `missred_8pass_hardfocus_multi` | `multiscale` | 8 (51) | **46.90% / 15.62%** | 49.60% | 41.54% | 5,556 (34.61%) | 1.60 | 32.01% |
| `missred_8pass_lowom_champ` | `champion_pool` | 8 (56) | **47.57% / 15.61%** | 50.26% | 45.67% | 5,467 (34.06%) | 1.62 | 31.68% |
| `missred_8pass_aud_gentle_multi` | `multiscale` | 8 (56) | **47.38% / 15.67%** | 50.10% | 47.25% | 5,390 (33.58%) | 1.64 | 31.72% |

## 4. Per-Map Breakdown (`01_aiae_nm` .. `07_planet_shaper`)

| Map (`Stars`) | Base Acc / Miss | **Winner Acc / Exact** | Winner Misses | `L0 / L1 / L2 / L3` Hit % | `<220ms` / `>=220ms` | LN Cov | `dn/n` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`1.76★`) | 39.83% / 363 | **61.85% / 16.10%** | 130 | `88/100/100/97` | — / 96.14% | 65.47% | 4.26 | 36.43% | 1.10% |
| `02_fd_normal` (`2.01★`) | 37.59% / 603 | **53.33% / 16.98%** | 303 | `93/97/93/99` | 82.61% / 95.73% | 46.11% | 3.14 | 30.60% | 0.92% |
| `03_aiae_hd` (`2.89★`) | 33.60% / 856 | **49.77% / 15.76%** | 404 | `90/96/85/93` | 70.54% / 92.66% | 37.29% | 2.26 | 29.61% | 0.57% |
| `04_cc_omega` (`3.23★`) | 24.97% / 679 | **44.49% / 19.15%** | 344 | `88/74/71/87` | 74.52% / 81.38% | 41.45% | 1.31 | 28.53% | 1.15% |
| `05_fd_another` (`3.82★`) | 23.55% / 1,962 | **43.81% / 12.11%** | 1,008 | `88/65/71/92` | 60.62% / 87.12% | 42.52% | 1.35 | 34.67% | 1.12% |
| `06_cc_insane` (`4.08★`) | 16.66% / 1,322 | **40.18% / 18.11%** | 745 | `77/39/63/81` | 63.78% / 65.38% | 40.44% | 0.83 | 28.23% | 0.93% |
| `07_planet_shaper` (`6.03★`) | 22.82% / 4,000 | **39.61% / 11.06%** | 2,496 | `74/54/57/71` | 56.51% / 75.76% | 33.60% | 0.99 | 32.46% | 0.91% |

## 5. Held-Out Unseen Transfer (`unseen_human_pick.osu` at `S = 28`, Evaluated ONCE)

- **Baseline `champion-001` Unseen**: `34.10% / 13.17%` (`rotated = 22.12% / 5.37%`).
- **Winner Unseen Transfer**: Acc **`49.86%`**, Exact **`12.20%`**, Tap **`52.52%`**, LN Cov **`51.61%`**, Misses **`72`** (`dn/n=2.80`, Rotated `36.12% / 6.34%`, `visual_off` `0.33%`).

## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay

| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | **61.81% / 20.81%** | 36.68% / 2.76% | 62.03% | 16.39% / 43.72% / 60.17% | 175 | `21.74 N` | `76.8` |
| `04_cc_omega` | **38.87% / 12.54%** | 28.95% / 5.93% | 48.19% | 36.76% / 28.03% / 38.94% | 421 | `21.49 N` | `78.1` |
| `05_fd_another` | **43.77% / 10.28%** | 35.92% / 6.87% | 43.98% | 43.01% / 26.04% / 40.68% | 1,044 | `22.57 N` | `77.4` |

## 7. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_miss_reduction --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_miss_reduction.py -v
```

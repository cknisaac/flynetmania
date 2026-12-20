# Phase 1 Multi-Scroll-Speed (`S = 20–30`) Unified Fly Brain (`osu-user-pool-multispeed-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Multi-Speed Weights](multispeed_pool_20_30_weights.npz) · [Implementation](../../synapses/osu_user_pool_multispeed.py) · [Tests](../../tests/test_osu_user_pool_multispeed.py)

Unified multi-scroll-speed (`S = 20, 25, 28, 30`) biological training on the user's 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `14,262` notes/speed, `64,204` total judgments across 4 anchor speeds) using `MISS_REDUCED_CFG` + `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = 0.3568 s`). Zero backprop, zero lookahead, zero unseen leakage.

## 1. Biophysical Integrity & `19/19` Gate Verification

- **`verify_all_v2_gates(winning_cfg)`**: **19/19 PASS** (`v2_coupled_zero_spontaneous`: 1D blank=`0`, 3D blank=`0`, steady stripe=`0`, `V in [-71.946, -8.473] mV`).
- **Tonic4 Gate**: `passed = True`, `04_cc_omega` hold coverage `12.2%` -> **`40.6%`**.
- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `62.08%` vs `60.59%` (`|diff|=1.48%`); `04_cc_omega` `42.75%` vs `43.86%` (`|diff|=1.11%`).

## 2. Before vs. After 7-Map Multi-Speed Anchor Scoreboard (`S = 20, 25, 28, 30`)

| Speed | Brain | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | Tap Acc | LN Cov | `dn/n` | Rotated | `visual_off` | `[300+, 300, 200, 100, 50, Miss]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S = 20` | `miss_reduced_s28` (baseline) | 45.53% (7,308) | 36.13% | 13.90% | 38.67% | 40.41% | 1.43 | 27.93% | 0.96% | `[1671, 1720, 2541, 1593, 1218, 7308]` |
| `S = 20` | **`multispeed_20_30` (winner)** | **45.22% (7,259)** | **36.50%** | **14.53%** | **38.56%** | **41.46%** | 1.44 | 27.90% | 0.96% | `[1686, 1719, 2561, 1572, 1254, 7259]` |
| `S = 25` | `miss_reduced_s28` (baseline) | 37.99% (6,098) | 41.60% | 14.65% | 43.51% | 41.48% | 1.54 | 28.39% | 0.96% | `[1608, 1864, 3371, 1884, 1226, 6098]` |
| `S = 25` | **`multispeed_20_30` (winner)** | **37.72% (6,055)** | **41.45%** | **15.00%** | **43.63%** | **41.26%** | 1.56 | 28.39% | 0.96% | `[1597, 1854, 3373, 1911, 1261, 6055]` |
| `S = 28` | `miss_reduced_s28` (baseline) | 33.83% (5,430) | 47.58% | 15.61% | 50.05% | 43.84% | 1.62 | 31.51% | 0.96% | `[1696, 2249, 3720, 1782, 1174, 5430]` |
| `S = 28` | **`multispeed_20_30` (winner)** | **33.59% (5,392)** | **47.50%** | **15.42%** | **50.38%** | **43.00%** | 1.64 | 31.29% | 0.96% | `[1674, 2248, 3745, 1795, 1197, 5392]` |
| `S = 30` | `miss_reduced_s28` (baseline) | 33.34% (5,352) | 47.78% | 15.02% | 50.48% | 34.83% | 1.67 | 33.64% | 0.96% | `[1949, 2216, 3647, 1763, 1124, 5352]` |
| `S = 30` | **`multispeed_20_30` (winner)** | **32.72% (5,252)** | **48.33%** | **14.94%** | **50.92%** | **41.65%** | 1.69 | 33.31% | 0.96% | `[1966, 2274, 3706, 1746, 1107, 5252]` |
| **4-Speed Mean** | `miss_reduced_s28` (baseline) | 37.67% (24,188) | 43.27% | 14.80% | 45.68% | 40.14% | 1.57 | 30.37% | 0.96% | `[6924, 8049, 13279, 7022, 4742, 24188]` |
| **4-Speed Mean** | **`multispeed_20_30` (winner)** | **37.32% (23,958)** | **43.44%** | **14.97%** | **45.88%** | **41.84%** | 1.58 | 30.23% | 0.96% | `[6923, 8095, 13385, 7024, 4819, 23958]` |

## 3. Parallel 8-Arm Multi-Speed Sweep (`Level5V2CudaSRAM`)

| Arm | Init | Ordering | Passes | **4-Speed Acc / Exact** | `S=20 / 25 / 28 / 30` Acc | Miss Rate (`Misses`) | `dn/n` | Rotated |
|---|---|---|---:|---:|---|---:|---:|---:|
| `ms_8pass_rot_multi_std` | `multiscale` | `rotating_per_map` | 8 (56) | **43.13% / 14.76%** | 36.14% / 41.19% / 47.31% / 47.89% | 37.77% (24,251) | 1.56 | 30.20% |
| `ms_8pass_rot_missred_std` | `miss_reduced_s28` | `rotating_per_map` | 8 (56) | **43.11% / 14.93%** | 36.32% / 41.20% / 47.13% / 47.77% | 37.76% (24,246) | 1.56 | 30.17% |
| `ms_8pass_seq_multi_std` | `multiscale` | `seq_20_25_28_30` | 8 (56) | **42.96% / 14.73%** | 36.02% / 40.78% / 46.86% / 48.18% | 37.85% (24,303) | 1.57 | 30.08% |
| `ms_8pass_seq_missred_std` | `miss_reduced_s28` | `seq_20_25_28_30` | 8 (56) | **42.71% / 14.92%** | 35.79% / 40.87% / 46.55% / 47.65% | 38.09% (24,456) | 1.55 | 30.07% |
| `ms_6pass_rot_missred_fast` **[WINNER]** | `miss_reduced_s28` | `rotating_per_map` | 6 (42) | **43.44% / 14.97%** | 36.50% / 41.45% / 47.50% / 48.33% | 37.32% (23,958) | 1.58 | 30.23% |
| `ms_6pass_rot_multi_lowom` | `multiscale` | `rotating_per_map` | 6 (42) | **43.38% / 14.71%** | 36.52% / 41.40% / 47.47% / 48.15% | 37.52% (24,089) | 1.59 | 30.32% |
| `ms_8pass_rot_multi_clean_dn95` | `multiscale` | `rotating_per_map` | 8 (56) | **42.41% / 15.01%** | 35.63% / 40.42% / 46.56% / 47.02% | 39.17% (25,149) | 1.49 | 29.77% |
| `ms_8pass_rot_missred_clean_dn90` | `miss_reduced_s28` | `rotating_per_map` | 8 (56) | **42.02% / 15.14%** | 35.14% / 40.29% / 46.22% / 46.45% | 40.20% (25,810) | 1.43 | 29.57% |

## 4. Blind Speed Interpolation (`S = 22, 27`) on `01_aiae_nm` & `04_cc_omega`

| Map | Speed | Baseline Acc (`miss_reduced_s28`) | **Winner Acc / Exact** | Tap Acc | LN Cov | Misses | `dn/n` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | `S = 22` | 38.96% | **40.83% / 16.10%** | 40.89% | 32.23% | 210 | 4.29 | 25.98% | 0.63% |
| `01_aiae_nm` | `S = 27` | 57.60% | **58.72% / 16.10%** | 58.91% | 33.33% | 141 | 4.39 | 34.82% | 0.63% |
| `04_cc_omega` | `S = 22` | 35.78% | **35.03% / 15.25%** | 41.30% | 34.25% | 527 | 1.13 | 24.84% | 0.62% |
| `04_cc_omega` | `S = 27` | 40.58% | **40.59% / 17.46%** | 46.11% | 38.68% | 403 | 1.28 | 27.01% | 0.62% |

## 5. Blind Unseen Chart × Full Speed Ladder (`unseen_human_pick.osu`, Evaluated ONCE)

| Speed | Baseline Acc (`miss_reduced_s28`) | **Winner Acc / Exact** | Tap Acc | LN Cov | Misses | `dn/n` | Rotated | `visual_off` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | 41.65% | **41.03% / 11.71%** | 42.04% | 50.02% | 99 | 2.68 | 32.07% | 0.33% |
| `S = 22` | 44.64% | **43.51% / 18.05%** | 45.04% | 49.66% | 83 | 2.72 | 31.84% | 0.33% |
| `S = 25` | 46.60% | **47.44% / 15.12%** | 48.66% | 53.82% | 79 | 2.77 | 33.54% | 0.33% |
| `S = 27` | 50.61% | **49.26% / 13.17%** | 51.27% | 52.17% | 75 | 2.82 | 35.36% | 0.33% |
| `S = 28` | 49.86% | **48.63% / 12.68%** | 51.99% | 46.15% | 80 | 2.80 | 35.07% | 0.33% |
| `S = 30` | 48.87% | **49.48% / 9.27%** | 51.27% | 51.29% | 74 | 2.88 | 38.20% | 0.33% |

## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Multi-Speed Replay

| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Tap Acc | LN Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`S = 20`) | **40.30% / 14.96%** | 37.94% | 27.49% / 4.23% | 40.37% | 66.67% | 212 | `20.79 N` | `103.0` |
| `01_aiae_nm` (`S = 25`) | **54.18% / 17.56%** | 49.40% | 30.54% / 4.72% | 54.46% | 0.43% | 177 | `23.12 N` | `103.9` |
| `01_aiae_nm` (`S = 30`) | **64.49% / 19.84%** | 63.96% | 40.12% / 2.76% | 64.56% | 66.60% | 153 | `21.09 N` | `101.4` |
| `04_cc_omega` (`S = 25`) | **37.57% / 13.22%** | 39.14% | 26.86% / 6.61% | 46.01% | 39.88% | 432 | `22.46 N` | `111.5` |

## 7. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_user_pool_multispeed --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_multispeed.py -v
```

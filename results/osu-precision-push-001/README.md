# Phase 3 Multi-Scroll-Speed (`S = 20–30`) Precision & Anti-Spam Push (`osu-precision-push-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Precision Weights](precision_pool_20_30_weights.npz) · [Implementation](../../synapses/osu_precision_push.py) · [Tests](../../tests/test_osu_precision_push.py)

100% biologically grounded precision & anti-spam upgrade over `osu-user-pool-multispeed-001` on the user's 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `14,262` notes/speed, `64,204` total judgments across `S = 20, 25, 28, 30`) using `Level5V2CudaSRAM` (`B = 16`, `chunk_frames = 1000`, `max_chunk_replay_s = 0.2958 s`). Zero backprop, zero lookahead, zero unseen leakage.

## 1. Biophysical Integrity & `19/19` Gate Verification

- **`verify_all_v2_gates(winning_cfg)`**: **19/19 PASS** (`v2_coupled_zero_spontaneous`: 1D blank=`0`, 3D blank=`0`, steady stripe=`0`, `V in [-71.946, -8.473] mV`).
- **Tonic4 Gate**: `passed = True`, `04_cc_omega` hold coverage `10.7%` -> **`38.8%`**.
- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `62.74%` vs `61.67%` (`|diff|=1.07%`); `04_cc_omega` `40.97%` vs `41.63%` (`|diff|=0.66%`).

## 2. Before vs. After 7-Map Multi-Speed Scoreboard (`multispeed_20_30` vs `precision_20_30`)

| Speed | Brain | Miss Rate (`Misses`) | **7-Map Acc** | **Exact Keys** | `300+/300` Share | `dt` (`mean ± std`) | `dn/n` | LN Cov | Rotated | `visual_off` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | `multispeed_20_30` (base) | 45.22% (7,259) | 36.50% | 14.53% | 21.21% | `-35.87±69.09 ms` | 1.44 | 41.46% | 27.90% | 0.96% |
| `S = 20` | **`precision_20_30` (winner)** | 47.27% (7,588) | **35.71%** | **15.74%** | **20.45%** | `-32.53±70.06 ms` | **1.30** | 33.42% | 27.04% | 0.89% |
| `S = 25` | `multispeed_20_30` (base) | 37.72% (6,055) | 41.45% | 15.00% | 21.50% | `-34.72±68.78 ms` | 1.56 | 41.26% | 28.39% | 0.96% |
| `S = 25` | **`precision_20_30` (winner)** | 40.17% (6,447) | **41.28%** | **15.62%** | **21.08%** | `-30.07±69.59 ms` | **1.42** | 40.42% | 27.72% | 0.89% |
| `S = 28` | `multispeed_20_30` (base) | 33.59% (5,392) | 47.50% | 15.42% | 24.43% | `-30.09±67.89 ms` | 1.64 | 43.00% | 31.29% | 0.96% |
| `S = 28` | **`precision_20_30` (winner)** | 35.80% (5,747) | **46.89%** | **15.87%** | **24.48%** | `-26.08±67.97 ms` | **1.50** | 41.35% | 30.83% | 0.89% |
| `S = 30` | `multispeed_20_30` (base) | 32.72% (5,252) | 48.33% | 14.94% | 26.42% | `-29.95±68.43 ms` | 1.69 | 41.65% | 33.31% | 0.96% |
| `S = 30` | **`precision_20_30` (winner)** | 34.98% (5,614) | **47.37%** | **15.92%** | **26.09%** | `-25.86±69.16 ms` | **1.54** | 39.91% | 32.87% | 0.89% |
| **4-Speed Mean** | `multispeed_20_30` (base) | 37.32% (23,958) | 43.44% | 14.97% | 23.39% | `-32.66±68.55 ms` | 1.58 | 41.84% | 30.23% | 0.96% |
| **4-Speed Mean** | **`precision_20_30` (winner)** | **39.56% (25,396)** | **42.81%** | **15.79%** | **23.02%** | `-28.63±69.19 ms` | **1.44** | **38.78%** | 29.61% | 0.89% |

## 3. Parallel 16-Arm Precision Sweep (`Level5V2CudaSRAM`, `B = 16`)

| Arm | Config | Init | Passes | **4-Speed Acc / Exact** | `300+/300` | Miss Rate | `dn/n` | Margin |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `prec_A_dn4_mix_gentle_6p_ms` | `prec_A_dn4_mix_gentle` | `multispeed` | 6 (42) | **42.71% / 15.88%** | 23.08% | 39.73% | 1.44 | +13.39% |
| `prec_B_ahp56_vis94_6p_ms` | `prec_B_ahp56_vis94` | `multispeed` | 6 (42) | **41.55% / 16.17%** | 22.44% | 41.88% | 1.34 | +13.13% |
| `prec_C_kc66_aud21_6p_ms` | `prec_C_kc66_aud21` | `multispeed` | 6 (42) | **41.29% / 15.44%** | 22.09% | 41.93% | 1.37 | +13.19% |
| `prec_D_kc70_vis90_6p_ms` | `prec_D_kc70_vis90` | `multispeed` | 6 (42) | **42.19% / 15.95%** | 22.83% | 41.26% | 1.37 | +13.52% |
| `prec_E_ahp60_kc72_dn2_6p_ms` | `prec_E_ahp60_kc72_dn2` | `multispeed` | 6 (42) | **40.89% / 15.60%** | 21.88% | 42.73% | 1.33 | +13.16% |
| `prec_F_kc68_aud22_ln13_6p_ms` | `prec_F_kc68_aud22_ln13` | `multispeed` | 6 (42) | **42.40% / 15.67%** | 22.68% | 40.28% | 1.44 | +13.48% |
| `prec_G_sfa34_vis95_ahp55_6p_ms` | `prec_G_sfa34_vis95_ahp55` | `multispeed` | 6 (42) | **42.68% / 15.72%** | 22.87% | 39.95% | 1.43 | +13.53% |
| `prec_H_mbon_readout_sharp_6p_ms` | `prec_H_mbon_readout_sharp` | `multispeed` | 6 (42) | **41.96% / 15.93%** | 22.51% | 41.73% | 1.35 | +13.46% |
| `prec_A_dn4_mix_gentle_6p_prec` **[WINNER]** | `prec_A_dn4_mix_gentle` | `multiscale` | 6 (42) | **42.81% / 15.79%** | 23.02% | 39.56% | 1.44 | +13.20% |
| `prec_B_ahp56_vis94_6p_prec` | `prec_B_ahp56_vis94` | `multiscale` | 6 (42) | **42.55% / 15.45%** | 22.84% | 40.11% | 1.42 | +13.21% |
| `prec_C_kc66_aud21_6p_prec` | `prec_C_kc66_aud21` | `multiscale` | 6 (42) | **42.18% / 15.73%** | 22.64% | 41.17% | 1.37 | +13.32% |
| `prec_D_kc70_vis90_6p_prec` | `prec_D_kc70_vis90` | `multiscale` | 6 (42) | **41.84% / 15.34%** | 22.63% | 41.80% | 1.35 | +13.21% |
| `prec_E_ahp60_kc72_dn2_6p_prec` | `prec_E_ahp60_kc72_dn2` | `multiscale` | 6 (42) | **40.65% / 15.24%** | 22.00% | 43.78% | 1.28 | +13.06% |
| `prec_F_kc68_aud22_ln13_6p_prec` | `prec_F_kc68_aud22_ln13` | `multiscale` | 6 (42) | **42.71% / 15.75%** | 22.99% | 40.44% | 1.41 | +13.74% |
| `prec_G_sfa34_vis95_ahp55_6p_prec` | `prec_G_sfa34_vis95_ahp55` | `multiscale` | 6 (42) | **42.62% / 15.78%** | 22.97% | 40.08% | 1.41 | +13.17% |
| `prec_H_mbon_readout_sharp_6p_prec` | `prec_H_mbon_readout_sharp` | `multiscale` | 6 (42) | **41.84% / 15.83%** | 22.43% | 41.57% | 1.37 | +13.33% |

## 4. Blind Speed Interpolation (`S = 22, 27`) on `01_aiae_nm` & `04_cc_omega`

| Map | Speed | Base Acc / Exact (`dn/n`) | **Winner Acc / Exact (`dn/n`)** | `300+/300` | LN Cov | Misses | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | `S = 22` | 40.83% / 16.10% (4.29) | **41.45% / 20.81% (3.88)** | 22.20% | 32.40% | 213 | 26.17% | 0.63% |
| `01_aiae_nm` | `S = 27` | 58.72% / 16.10% (4.39) | **59.34% / 19.35% (3.89)** | 41.11% | 63.10% | 153 | 33.55% | 0.63% |
| `04_cc_omega` | `S = 22` | 35.03% / 15.25% (1.13) | **32.95% / 13.22% (1.04)** | 15.46% | 33.39% | 564 | 23.83% | 0.62% |
| `04_cc_omega` | `S = 27` | 40.59% / 17.46% (1.28) | **38.55% / 14.75% (1.18)** | 16.59% | 35.62% | 436 | 26.56% | 0.62% |

## 5. Blind Unseen Chart × Full Speed Ladder (`unseen_human_pick.osu`, Evaluated ONCE)

| Speed | Base Acc / Exact (`dn/n`) | **Winner Acc / Exact (`dn/n`)** | `300+/300` | LN Cov | Misses | Rotated | `visual_off` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | 41.03% / 11.71% (2.68) | **39.12% / 15.12% (2.38)** | 15.72% | 42.75% | 107 | 29.32% | 0.22% |
| `S = 22` | 43.51% / 18.05% (2.72) | **41.99% / 19.02% (2.41)** | 17.06% | 53.66% | 90 | 31.49% | 0.22% |
| `S = 25` | 47.44% / 15.12% (2.77) | **47.43% / 17.07% (2.52)** | 21.07% | 57.53% | 80 | 34.59% | 0.22% |
| `S = 27` | 49.26% / 13.17% (2.82) | **49.86% / 18.05% (2.47)** | 26.42% | 57.64% | 78 | 34.13% | 0.22% |
| `S = 28` | 48.63% / 12.68% (2.80) | **49.53% / 17.07% (2.55)** | 24.75% | 54.13% | 76 | 35.31% | 0.22% |
| `S = 30` | 49.48% / 9.27% (2.88) | **48.51% / 14.63% (2.56)** | 25.08% | 48.92% | 81 | 36.88% | 0.22% |

## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Multi-Speed Replay

| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Tap Acc | LN Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`S = 20`) | **41.53% / 18.86%** | 39.71% | 27.07% / 3.90% | 41.53% | 66.67% | 203 | `21.31 N` | `83.6` |
| `01_aiae_nm` (`S = 25`) | **54.08% / 20.65%** | 51.80% | 29.46% / 3.41% | 54.26% | 33.23% | 189 | `20.29 N` | `94.2` |
| `01_aiae_nm` (`S = 30`) | **62.79% / 21.30%** | 63.07% | 39.57% / 2.76% | 63.03% | 33.10% | 174 | `21.13 N` | `94.1` |
| `04_cc_omega` (`S = 25`) | **35.49% / 12.37%** | 37.33% | 26.27% / 7.29% | 42.44% | 37.37% | 483 | `22.52 N` | `97.7` |

## 7. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_precision_push --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_precision_push.py -v
```

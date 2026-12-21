# Phase 7: 5K-Challenger & Multi-Hundred Combo Campaign (`osu-5k-challenger-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](challenger_v7_20_30_weights.npz) · [Implementation](../../synapses/osu_5k_challenger.py) · [Tests](../../tests/test_osu_5k_challenger.py)

100% pixels-only, strictly causal *Drosophila* Optic Lobe v7 (`BoxEye` 4-strip `T4/T5 -> VS` speed compensation `vs_comp_gain_px=16.0`, `l1_w=0.105`, `dn4_w=0.01`, `tau_mi1=13.0ms`, `LC10` hold + `L2 OFF` extensor-snap `g_l2_off_ext_ns=3.5nS`, `g_lc10_vnc_sustain=0.25`, `th=0.18`) + `423-KC -> 17-MBON` Mushroom Body + premotor rebalanced VNC across all 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `14,262` notes/speed, `64,204` judgments across `S = 20, 25, 28, 30`).

## 1. Biophysical Integrity, `19/19` Gates & MB Necessity Controls

- **Winning Arm (`r14_m2_k03hi_lcdn0`)**: `l1_w=0.105`, `dn4_w=0.01`, `tau_mi1_ms=13.0`, `vs_comp_gain_px=16.0`, `g_lc10_vnc_sustain=0.25`, `g_l2_off_ext_ns=3.5`, `tonic_hold_thresh=0.18`, `dn4_scales=[0.0041, 0.0061, 0.0096, 0.0029]`, `g_mbon35L_to_dn1_ns=1.28`, `g_mbon27L_to_dn2_ns=1.12`, `g_m20_to_dn0_ns=3.8`, `g_mbon32L_to_dn3_ns=1.72`, `g_lal_to_dn3_ns=1.3`, `g_manc_lc10_hold_ns=6.0`, `g_manc_l2_off_ext_ns=6.0`.
- **`verify_all_v2_gates_fast`**: **19/19 PASS** (`v2_coupled_zero_spontaneous`: 1D blank=`0`, 3D blank=`0`, steady stripe=`0`, `V in [-69.6, -7.569] mV`).
- **Optic-Lobe v7 Blank/Steady/Ramp Gate**: `passed=True` (multistrip `<1e-6`=True, blank exact zero=`True`, blank=`0`, steady=`0`, ramp=`0`).
- **Optic-Lobe v7 `tonic4_signed` Gate (`04_cc_omega`)**: `passed=True`, hold coverage `24.6%` -> **`89.0%`** (`ln_tail_median=14.0 ms`).
- **Shared-VRAM GPU vs Fast CPU Parity**: `05_fd_another` `88.94%` vs `89.21%` (`|diff|=0.27%`); `04_cc_omega` `89.43%` vs `89.74%` (`|diff|=0.30%`).

### Mushroom Body (`423-KC -> 17-MBON`) Necessity Controls (`7-Map S = 28`)

| Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | `mean_dt` | Delta Acc vs Winner |
|---|---:|---:|---:|---:|---:|---:|
| Naive (`w = None`) | 44.89% (7,205) | **57.08%** | 46.30% | 0.56 | +5.22 ms | -31.30 pp |
| MB-Ablated (`kc_syn_scale = 0.0`) | 46.85% (7,520) | **54.64%** | 43.94% | 0.54 | +4.78 ms | -33.73 pp |
| **Trained Winner** | 11.25% (1,805) | **88.37%** | 78.92% | 1.03 | -2.98 ms | +0.00 pp |

## 2. Phase 6B vs. Phase 7 (`osu-5k-challenger-001`) Scoreboard

| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | LN Cov | `LN Tail Med` | `Conc LN` | `Tap Hold` | `Peak Combo` | `dn/n` | `mean_dt` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 6B (`S=28`) | 11.51% (1,848) | 82.65% | 74.63% | 73.02% | 72.48% | — | — | — | — | 1.13 | -8.03 ms | 28.31% | 0.74% |
| Phase 6B (4-Speed Mean) | 12.70% (8,152) | 81.73% | 73.77% | 71.55% | 71.18% | — | — | — | — | 1.14 | -12.09 ms | 28.03% | 0.74% |
| **Phase 7 (`S = 20`)** | **13.71% (2,201)** | **87.32%** | **77.17%** | 81.96% | 82.10% | +14.0 ms | 84.12% | 40.0 ms | 93 | 1.02 | -5.11 ms | 26.24% | 0.74% |
| **Phase 7 (`S = 25`)** | **11.35% (1,821)** | **88.49%** | **78.62%** | 85.06% | 80.35% | +14.0 ms | 85.80% | 40.0 ms | 107 | 1.04 | -2.79 ms | 26.36% | 0.74% |
| **Phase 7 (`S = 28`)** | **11.25% (1,805)** | **88.37%** | **78.92%** | 85.08% | 79.86% | +14.0 ms | 84.96% | 40.0 ms | 93 | 1.03 | -2.98 ms | 26.06% | 0.74% |
| **Phase 7 (`S = 30`)** | **11.43% (1,834)** | **88.15%** | **78.13%** | 84.92% | 81.07% | +14.0 ms | 85.62% | 40.0 ms | 115 | 1.03 | -2.42 ms | 26.42% | 0.74% |
| **Phase 7 (4-Speed Mean)** | **11.93% (7,661)** | **88.09%** | **78.21%** | **84.26%** | **80.84%** | **+14.0 ms** | **85.13%** | **40.0 ms** | **115** (mean 75) | **1.03** | **-3.32 ms** | 26.27% | 0.74% |

## 3. Per-Map Breakdown (4-Speed Mean & `S = 28` Combo / LN Diagnostics)

| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | `S=28` Max Combo | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `LN Cov` | `LN Tail Med` | `Conc LN` | `Tap Hold` | `dn/n` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`1.76★`) | 6.34% (56) | 91.68% / 80.98% | 93 | **6.57% (232)** | **91.21% / 80.61%** | 66.38% | +8.0 ms | 66.67% | 45.0 ms | 1.39 |
| `02_fd_normal` (`2.01★`) | 6.93% (97) | 89.94% / 78.79% | 77 | **6.54% (366)** | **90.84% / 78.37%** | 82.72% | +11.0 ms | 79.63% | 45.0 ms | 1.30 |
| `03_aiae_hd` (`2.89★`) | 7.15% (129) | 89.70% / 79.70% | 57 | **7.04% (508)** | **89.86% / 79.75%** | 83.99% | +12.0 ms | 86.54% | 45.0 ms | 1.16 |
| `04_cc_omega` (`3.23★`) | 6.11% (70) | 90.60% / 85.59% | 79 | **5.94% (272)** | **91.03% / 86.06%** | 85.60% | +14.0 ms | 88.68% | 40.0 ms | 1.06 |
| `05_fd_another` (`3.82★`) | 9.68% (296) | 88.12% / 81.87% | 46 | **9.37% (1,146)** | **88.41% / 81.48%** | 86.29% | +8.0 ms | 86.76% | 40.0 ms | 1.01 |
| `06_cc_insane` (`4.08★`) | 11.32% (204) | 86.29% / 76.93% | 63 | **12.61% (909)** | **84.96% / 75.27%** | 79.46% | +16.0 ms | 84.06% | 40.0 ms | 0.95 |
| `07_planet_shaper` (`6.03★`) | 15.99% (953) | 82.27% / 68.55% | 81 | **17.73% (4,228)** | **80.29% / 65.93%** | 81.47% | +12.0 ms | 84.39% | 40.0 ms | 0.88 |

## 4. Blind Speed Interpolation (`S = 22, 27`) & Unseen Chart (`unseen_human_pick.osu`, ONCE)

| Map | Speed | **Winner Acc / Exact** | Miss Rate (`Misses`) | Max Combo | LN Cov | `LN Tail Med` | `Conc LN` | `dn/n` | `mean_dt` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | `S = 22` | **90.59% / 80.65%** | 6.57% (58) | 64 | 100.00% | +12.0 ms | 100.00% | 1.41 | -8.90 ms | 19.63% | 0.56% |
| `01_aiae_nm` | `S = 27` | **90.99% / 82.93%** | 5.89% (52) | 75 | 100.00% | +12.0 ms | 100.00% | 1.39 | -8.00 ms | 18.88% | 0.56% |
| `04_cc_omega` | `S = 22` | **90.11% / 83.05%** | 6.64% (76) | 110 | 85.56% | +14.0 ms | 88.17% | 1.08 | -4.86 ms | 26.81% | 0.56% |
| `04_cc_omega` | `S = 27` | **89.46% / 82.37%** | 7.34% (84) | 68 | 84.69% | +14.0 ms | 87.57% | 1.07 | -4.00 ms | 25.12% | 0.56% |
| `unseen_human_pick` | `S = 20` | **92.90% / 83.90%** | 5.35% (16) | 58 | 93.84% | +5.0 ms | 91.30% | 1.27 | -3.92 ms | 26.51% | 0.22% |
| `unseen_human_pick` | `S = 22` | **92.14% / 81.95%** | 6.35% (19) | 45 | 94.09% | +5.0 ms | 91.30% | 1.27 | -4.34 ms | 26.41% | 0.22% |
| `unseen_human_pick` | `S = 25` | **93.11% / 83.41%** | 5.02% (15) | 45 | 99.34% | +10.0 ms | 100.00% | 1.25 | -3.96 ms | 25.97% | 0.22% |
| `unseen_human_pick` | `S = 27` | **92.36% / 82.44%** | 5.35% (16) | 45 | 94.23% | +10.0 ms | 91.30% | 1.23 | -4.90 ms | 26.32% | 0.22% |
| `unseen_human_pick` | `S = 28` | **94.24% / 84.39%** | 4.68% (14) | 63 | 96.84% | +10.0 ms | 95.65% | 1.22 | -1.55 ms | 25.81% | 0.22% |
| `unseen_human_pick` | `S = 30` | **92.54% / 84.39%** | 5.69% (17) | 56 | 96.61% | +7.5 ms | 95.65% | 1.22 | -1.23 ms | 25.14% | 0.22% |

## 5. Focused 2-Map `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Benchmark

| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Max Combo | LN Cov | `Conc LN` | `LN Tail Med` | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `05_fd_another` (`S = 28`) | **89.32% / 81.14%** | 89.71% | 31.02% / 0.53% | **69** | **93.09%** | **94.12%** | +3.0 ms | 260 | `27.54 N` | `83.0` |
| `04_cc_omega` (`S = 28`) | **88.76% / 83.05%** | 88.72% | 25.78% / 0.51% | **68** | **80.94%** | **87.28%** | +4.0 ms | 106 | `29.15 N` | `100.3` |

## 6. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_5k_challenger --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_5k_challenger.py -v
```

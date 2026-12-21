# Phase 8: Connectome Pinnacle Campaign (`osu-pinnacle-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](pinnacle_v8_20_30_weights.npz) · [Implementation](../../synapses/osu_pinnacle.py) · [Tests](../../tests/test_osu_pinnacle.py)

100% pixels-only, strictly causal *Drosophila* Optic Lobe v7 (`BoxEye` 4-strip `T4/T5 -> VS` + `L1/Mi1` + `LC10` + `L2 OFF`) + `423-KC -> 17-MBON` Mushroom Body + **FlyWire FAFB v783 multi-synapse convergent DN background** (`bg_inh_hz=2000.0`, `g_bg_inh_ns=0.054`, `bg_exc_hz=2000.0`, `g_bg_exc_ns=0.0065`) + ***Drosophila* `slowpoke` BK fast `K_Ca` DN AHP** (`tau_ahp_dn_ms=25.0ms`, `dg_ahp_dn_ns=0.3nS`, `tau_dn_ad_s=0.25s`) + `MANC v1.2.3` (`1,394` neurons) 3D MuJoCo across all 7 real 4K `.osu` maps (`14,262` notes/speed, `64,204` judgments across `S = 20, 25, 28, 30`).

## 1. FlyWire FAFB v783 DN Incoming Synapse Table

Queried directly from `.cache/visual-002/connections_princeton.csv.gz`:

| Descending Neuron | INH Neurons (GABA+GLUT) | INH Synapses | EXC Neurons (ACH) | EXC Synapses |
|---|---:|---:|---:|---:|
| `DNp42_L` | 58 | 1,349 | 163 | 3,370 |
| `DNg13_L` | 72 | 1,938 | 127 | 3,567 |
| `DNa03_R` | 123 | 6,482 | 201 | 7,763 |
| `DNa02_R` | 138 | 5,197 | 248 | 9,270 |
| **Mean per DN** | **98** (`1,500–2,000 Hz` @ `15–20 Hz`, `0.058 nS` IPSC — Gouwens & Wilson 2009) | — | **185** (`2,000 Hz × 0.0065 nS`) | — |

Preserves exact Phase 7 mean inhibition (`1.16 nS`) & mean excitation (`0.013 nS`) while eliminating unbiological low-rate `CV = 50%` shot noise.

## 2. Biophysical Integrity, `19/19` Gates & MB Necessity Controls

- **Winning Arm (`c1_nv10_uA_tight`, init=`naive`)**: `bg_inh_hz=2000.0`, `g_bg_inh_ns=0.054`, `bg_exc_hz=2000.0`, `g_bg_exc_ns=0.0065`, `tau_ahp_dn_ms=25.0`, `dg_ahp_dn_ns=0.3`, `tau_dn_ad_s=0.25`, `g_l2_off_ext_ns=3.5`, `g_lc10_vnc_sustain=0.25`, `g_lal_to_dn3_ns=1.3`.
- **Best From-Scratch (`w = None`) Arm (`c1_nv10_uA_tight`)**: 4-speed Acc **`98.83%`**, Miss **`1.96%`** (`1,261`), Exact **`98.49%`**, Peak Combo **`2,920`**, `S=28` MB Necessity `dNv=+46.0 pp`, `dAb=+47.7 pp`.
- **`verify_all_v2_gates_fast`**: **19/19 PASS** (`v2_coupled_zero_spontaneous`: 1D blank=`0`, 3D blank=`0`, steady stripe=`0`, `V in [-69.6, -7.569] mV`).
- **Optic-Lobe v7 Blank/Steady/Ramp Gate**: `passed=True` (blank=`0`, steady=`0`, ramp=`0`).
- **Optic-Lobe v7 `tonic4_signed` Gate (`04_cc_omega`)**: `passed=True`, hold coverage `27.5%` -> **`98.9%`** (`ln_tail_median=14.0 ms`).
- **Shared-VRAM GPU vs Fast CPU Parity**: `05_fd_another` `99.97%` vs `99.87%` (`|diff|=0.10%`); `04_cc_omega` `99.81%` vs `99.95%` (`|diff|=0.14%`).

### Mushroom Body (`423-KC -> 17-MBON`) Necessity Controls (`7-Map S = 28`)

| Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | `mean_dt` | Delta Acc vs Winner |
|---|---:|---:|---:|---:|---:|---:|
| Naive (`w = None`) | 46.82% (7,515) | **53.64%** | 41.31% | 0.54 | +3.49 ms | -45.99 pp |
| MB-Ablated (`kc_syn_scale = 0.0`) | 47.79% (7,671) | **51.91%** | 40.16% | 0.53 | +2.43 ms | -47.72 pp |
| **Trained Winner** | 0.43% (69) | **99.63%** | 99.59% | 1.00 | -0.58 ms | +0.00 pp |

## 3. Phase 7 vs. Phase 8 (`osu-pinnacle-001`) Scoreboard

| Speed / Study | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | LN Cov | `LN Tail Med` | `Conc LN` | `Tap Hold` | `Peak Combo` | `dn/n` | `mean_dt` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 7 (`S=28`) | 11.25% (1,805) | 88.37% | 78.92% | 85.08% | 79.86% | +14.0 ms | 84.96% | 40.0 ms | 93 | 1.03 | -2.98 ms | 26.06% | 0.74% |
| Phase 7 (4-Speed Mean) | 11.93% (7,661) | 88.09% | 78.21% | 84.26% | 80.84% | +14.0 ms | 85.13% | 40.0 ms | 115 | 1.03 | -3.32 ms | 26.27% | 0.74% |
| **Phase 8 (`S = 20`)** | **6.40% (1,027)** | **96.65%** | **95.35%** | 93.33% | 96.53% | +14.0 ms | 95.99% | 45.0 ms | 2,920 | 0.94 | -2.97 ms | 25.33% | 0.00% |
| **Phase 8 (`S = 25`)** | **0.76% (122)** | **99.27%** | **99.21%** | 99.07% | 98.43% | +14.0 ms | 98.44% | 40.0 ms | 1,884 | 1.00 | -0.89 ms | 25.91% | 0.00% |
| **Phase 8 (`S = 28`)** | **0.43% (69)** | **99.63%** | **99.59%** | 99.45% | 98.66% | +14.0 ms | 99.10% | 40.0 ms | 2,833 | 1.00 | -0.58 ms | 26.18% | 0.00% |
| **Phase 8 (`S = 30`)** | **0.27% (43)** | **99.79%** | **99.79%** | 99.64% | 98.65% | +15.0 ms | 99.40% | 40.0 ms | 2,713 | 1.00 | +0.11 ms | 26.23% | 0.00% |
| **Phase 8 (4-Speed Mean)** | **1.96% (1,261)** | **98.83%** | **98.49%** | **97.87%** | **98.07%** | **+14.0 ms** | **98.23%** | **40.0 ms** | **2,920** (mean 1120) | **0.98** | **-1.08 ms** | 25.91% | 0.00% |

## 4. Per-Map Breakdown (4-Speed Mean & `S = 28` Combo / Judgment Counts)

| Map (`Stars`) | `S=28` Miss (`Misses`) | `S=28` Acc / Exact | `S=28` Combo | **4-Spd Miss (`Misses`)** | **4-Spd Acc / Exact** | `4-Spd [300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `dn/n` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `01_aiae_nm` (`1.76★`) | 0.23% (2) | 99.68% / 99.84% | 438 | **0.23% (8)** | **99.70% / 99.67%** | `[3507, 14, 0, 0, 3, 8]` | 100.00% | 100.00% | 1.00 |
| `02_fd_normal` (`2.01★`) | 0.07% (1) | 99.87% / 99.80% | 856 | **0.04% (2)** | **99.92% / 99.82%** | `[5585, 10, 0, 1, 2, 2]` | 99.84% | 100.00% | 1.00 |
| `03_aiae_hd` (`2.89★`) | 0.17% (3) | 99.80% / 99.55% | 1,061 | **0.58% (42)** | **99.28% / 99.41%** | `[7083, 74, 4, 2, 7, 42]` | 97.05% | 99.15% | 1.00 |
| `04_cc_omega` (`3.23★`) | 0.00% (0) | 99.95% / 100.00% | 1,145 | **0.04% (2)** | **99.90% / 99.92%** | `[4423, 155, 0, 0, 0, 2]` | 98.69% | 100.00% | 1.00 |
| `05_fd_another` (`3.82★`) | 0.03% (1) | 99.97% / 99.96% | 2,833 | **0.05% (6)** | **99.94% / 99.88%** | `[12207, 18, 0, 1, 0, 6]` | 99.85% | 100.00% | 1.00 |
| `06_cc_insane` (`4.08★`) | 0.67% (12) | 99.07% / 98.92% | 586 | **2.03% (146)** | **97.67% / 97.76%** | `[6737, 292, 18, 11, 4, 146]` | 95.15% | 97.80% | 0.99 |
| `07_planet_shaper` (`6.03★`) | 0.84% (50) | 99.07% / 99.09% | 996 | **4.43% (1,055)** | **95.43% / 92.94%** | `[22101, 631, 38, 5, 10, 1055]` | 95.92% | 96.83% | 0.96 |

## 5. Blind Speed Interpolation (`S = 22, 27`) & Unseen Chart (`unseen_human_pick.osu`, ONCE)

| Map | Speed | **Winner Acc / Exact** | Miss Rate (`Misses`) | Max Combo | LN Cov | `LN Tail Med` | `Conc LN` | `dn/n` | `mean_dt` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | `S = 22` | **99.76% / 99.67%** | 0.23% (2) | 472 | 100.00% | +12.0 ms | 100.00% | 1.00 | -4.29 ms | 17.02% | 0.00% |
| `01_aiae_nm` | `S = 27` | **99.66% / 99.67%** | 0.34% (3) | 294 | 100.00% | +17.0 ms | 100.00% | 1.00 | -3.54 ms | 17.14% | 0.00% |
| `04_cc_omega` | `S = 22` | **99.59% / 99.32%** | 0.35% (4) | 840 | 98.63% | +14.0 ms | 99.70% | 1.00 | -1.93 ms | 25.02% | 0.00% |
| `04_cc_omega` | `S = 27` | **99.93% / 100.00%** | 0.00% (0) | 1,145 | 98.91% | +14.0 ms | 100.00% | 1.00 | -1.09 ms | 25.44% | 0.00% |
| `unseen_human_pick` | `S = 20` | **100.00% / 100.00%** | 0.00% (0) | 299 | 99.90% | +5.0 ms | 100.00% | 1.00 | -2.58 ms | 23.30% | 0.00% |
| `unseen_human_pick` | `S = 22` | **99.67% / 99.51%** | 0.33% (1) | 178 | 99.98% | +5.0 ms | 100.00% | 1.00 | -2.45 ms | 23.30% | 0.00% |
| `unseen_human_pick` | `S = 25` | **99.67% / 99.51%** | 0.33% (1) | 178 | 99.85% | +5.0 ms | 100.00% | 1.00 | -1.78 ms | 23.35% | 0.00% |
| `unseen_human_pick` | `S = 27` | **99.66% / 99.51%** | 0.33% (1) | 178 | 99.93% | +5.0 ms | 100.00% | 1.00 | -2.78 ms | 23.35% | 0.00% |
| `unseen_human_pick` | `S = 28` | **99.66% / 99.51%** | 0.33% (1) | 178 | 99.82% | +10.0 ms | 100.00% | 1.00 | -2.03 ms | 23.35% | 0.00% |
| `unseen_human_pick` | `S = 30` | **99.66% / 99.51%** | 0.33% (1) | 178 | 99.81% | +10.0 ms | 100.00% | 1.00 | -0.06 ms | 23.19% | 0.00% |

## 6. Focused 2-Map `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Benchmark

| Map (`Speed`) | `MANC 3D` Acc / Exact | `1D Ref` Acc | Rotated Acc / Exact | Max Combo | `[300+, 300, 200, 100, 50, Miss]` | LN Cov | `Conc LN` | `LN Tail Med` | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `05_fd_another` (`S = 28`) | **99.83% / 99.72%** | 99.91% | 28.85% / 0.00% | **2,833** | `[2888, 166, 2, 1, 0, 1]` | **98.88%** | **100.00%** | +3.0 ms | `29.50 N` | `91.8` |
| `04_cc_omega` (`S = 28`) | **99.94% / 100.00%** | 99.94% | 25.58% / 0.00% | **1,145** | `[1100, 45, 0, 0, 0, 0]` | **95.07%** | **100.00%** | +4.0 ms | `29.24 N` | `109.7` |

## 7. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_pinnacle --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_pinnacle.py -v
```

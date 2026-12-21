# Frontier 3A: 100% Biophysical Cellular `COBA` *Drosophila* Optic Lobe (`frontier3-coba-optic-001`)

[Summary JSON](summary.json) · [Implementation](../../synapses/coba_optic_lobe.py) · [Tests](../../tests/test_coba_optic_lobe.py)

Replaces all algebraic filter shortcuts in [`osu_optic_lobe_v7.py`](../../synapses/osu_optic_lobe_v7.py) with a strictly causal, `1 ms` exponential-Euler **Conductance-Based (`COBA`)** *Drosophila* optic-lobe microcircuit (`185` total cells) driven solely by pixels-only `BoxEye` 4-strip receptor intensities `(s_hit, s_pre, s_mid, s_hi)` and evaluated as a **zero-retraining CPU-only drop-in** into the Phase 8 Pinnacle brain ([`pinnacle_v8_20_30_weights.npz`](../osu-pinnacle-001/pinnacle_v8_20_30_weights.npz)) and `MANC v1.2.3` (`1,394` neurons) 3D MuJoCo.

## 1. Biophysical Cell Populations (`185` `COBA` Cells, `1 ms` Causal Exponential-Euler)

| Layer / Cell Type | Count | Resting `E_L` | Reversal Potentials | Mechanism |
|---|---:|---:|---|---|
| `R1–R6` Photoreceptors | `16` (`4×4`) | `-60.0 mV` | `E_dep = 0.0 mV` (`TRP/TRPL`) | `C_m = 4 pF, g_L = 1 nS` (`tau_m = 4 ms`); graded histamine release `r_hist` (`0.0` exact at rest) |
| `L1` (ON), `L2` (OFF), `L3` (Sustained) | `48` (`3×4×4`) | `-55.0 mV` | `E_Cl = -75.0 mV` (`HisCl1/Ort`), `E_h = -25.0 mV` | Sign-inverting histamine inhibition + balanced `I_h` / `C2-C3` adaptation (`tau_L1 = 13 ms`, `tau_L2 = 22 ms` / `12 ms` tap-hit); `L3` unadapted sustained hyperpolarization |
| `Mi1/Tm3` (ON), `Tm1/Tm2` (OFF), `Tm9` (Sustained) | `48` (`3×4×4`) | `-60.0 mV` | `E_exc = 0.0 mV` | `Mi1` ON disinhibition from `L1`; `Tm1/Tm2` OFF excitation from `L2` rebound; `Tm9` sustained disinhibition from `L3` |
| `T4` Velocity Subunits → `VS` | `64 + 1` | `-60.0 mV` / `-50.0 mV` | `E_exc = 0.0 mV`, `E_inh = -75.0 mV` | `16` velocity-uniform delays (`29–93 ms`) with `Mi4/CT1` onset shunting (`tau = 4 ms`) driving push-pull conductances onto slow `VS` (`tau_VS = 1.5 s`) |
| `LC4/LPLC2` Interception | `4` | `-60.0 mV` | `E_exc = 0.0 mV` | `V_VS`-modulated `1 ms` causal axonal delay compensating `Mi1_hit` latency across `S = 20..30` |
| `LC10` Spatial Bar-Length | `4` | `-60.0 mV` | `E_exc = 0.0 mV`, `E_inh = -75.0 mV` | `Tm9_hit × Tm9_pre × Tm9_mid` coincidence + `NMDA` slow unblock + `Tm9_mid` sustained hold + `Tm1/Tm2` `GABA_A` OFF quenching (`~20 ms` pre-`t_end`) |

## 2. Biophysical Sanity Gates (`verify_coba_optic_lobe_gates`)

- **All Gates Passed**: `True` (`185` `COBA` cells)
- **Blank (`0.5 + 0.15` hitline), Uniform (`0.0, 0.5, 1.0`), & Ramp-Steady (`0.2 -> 0.9`) via `BoxEye`**: `zero_screens_passed = True` (`max |dn4_eff| == 0.0`, `max |tonic4_signed| == 0.0`, all cells strictly at `E_L`)
- **Physiological Voltage Bounds (`-80.0 <= V <= +10.0 mV`)**: `V in [-74.093, -3.658] mV` (`voltage_bounds_passed = True`)
- **Sign-Inverting Histamine Physics (Bright Flash `s = 0.60`)**: `V_R = -24.0 mV` (`> -40 mV`), `r_hist_peak = 0.802`, `V_L1 = -67.517 mV` (`< -65 mV`), `V_Mi1 = -19.526 mV` (`> -40 mV`), `V_Tm1 = -13.871 mV`
- **Steady Adaptation & Strict Causality**: `steady_tail_max_abs_dn4_eff = 0.0`, `causality_passed = True`
- **Coupled Brain `0/0/0` & `04_cc_omega` Tonic Gate**: `blank = 0`, `steady >= 0.5s = 0`, `ramp >= 0.5s = 0`; `04_cc_omega` LN hold `32.3% -> 98.9%` (`acc = 99.84%`, `tail = +19.0 ms`)

## 3. Drop-In Phase 8 Parity & `Naive (w = None)` Control (Zero Re-Training, CPU-Only)

Across all `11` evaluation episodes: **`COBA` mean acc = `99.76%`** vs Phase 8 filter `v7` **`99.72%`**, **`Naive (w=None)` = `60.90%`** (`+38.86 pp` MB necessity), Peak Combo **`3,000`**, Concurrent LN Retention **`99.33%`**, max `LC10` Tap FP **`0.00%`**, min `LC10` LN Detection **`100.0%`**.

| Map | Speed | `v7` Acc (`Combo`) | **`COBA` Acc / Exact** | `COBA` Misses | `COBA` Combo | `LN Cov` | `Conc LN` | `mean_dt` | `Tail Med` | `Naive (w=None)` (`Delta`) | `LC10` Tap FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `05_fd_another` | `S=20` | 99.95% (3,000) | **99.92% / 99.96%** | 1 | **3,000** | 100.0% | 100.0% | -4.61 ms | +17.0 ms | 66.68% (+33.2 pp) | 0.00% |
| `05_fd_another` | `S=28` | 99.93% (1,830) | **99.92% / 99.92%** | 2 | **2,175** | 96.9% | 97.1% | -1.04 ms | +13.0 ms | 65.65% (+34.3 pp) | 0.00% |
| `05_fd_another` | `S=30` | 99.88% (1,939) | **99.96% / 99.84%** | 1 | **2,426** | 99.9% | 100.0% | -0.23 ms | +13.0 ms | 66.22% (+33.7 pp) | 0.00% |
| `04_cc_omega` | `S=20` | 99.85% (1,011) | **99.90% / 100.00%** | 0 | **1,145** | 99.2% | 100.0% | -5.94 ms | +16.0 ms | 59.88% (+40.0 pp) | 0.00% |
| `04_cc_omega` | `S=28` | 99.88% (1,145) | **99.84% / 100.00%** | 0 | **1,145** | 98.9% | 100.0% | -0.91 ms | +19.0 ms | 61.09% (+38.7 pp) | 0.00% |
| `04_cc_omega` | `S=30` | 99.71% (860) | **99.56% / 99.83%** | 2 | **860** | 98.6% | 99.7% | -1.29 ms | +20.0 ms | 59.62% (+39.9 pp) | 0.00% |
| `07_planet_shaper` | `S=28` | 99.13% (777) | **99.20% / 99.31%** | 41 | **979** | 96.9% | 97.9% | +0.73 ms | +19.0 ms | 55.36% (+43.8 pp) | 0.00% |
| `07_planet_shaper` | `S=30` | 99.25% (821) | **99.31% / 99.53%** | 34 | **1,677** | 96.9% | 97.9% | +0.86 ms | +20.0 ms | 55.20% (+44.1 pp) | 0.00% |
| `unseen_human_pick` | `S=20` | 100.00% (299) | **99.93% / 100.00%** | 0 | **299** | 100.0% | 100.0% | -5.15 ms | +20.0 ms | 59.39% (+40.5 pp) | 0.00% |
| `unseen_human_pick` | `S=28` | 99.66% (178) | **99.92% / 100.00%** | 0 | **299** | 99.7% | 100.0% | -2.18 ms | +20.0 ms | 60.73% (+39.2 pp) | 0.00% |
| `unseen_human_pick` | `S=30` | 99.65% (178) | **99.94% / 100.00%** | 0 | **299** | 99.6% | 100.0% | -0.52 ms | +20.0 ms | 60.07% (+39.9 pp) | 0.00% |

## 4. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Drop-In Benchmark (`S = 28`)

- **3D Blank Press Gate (`g = 6.0 nS`)**: `0` presses

| Map (`Speed`) | **`COBA MANC 3D` Acc / Exact** | `Phase 8 v7 MANC 3D` Acc / Exact | `COBA` Combo | `LN Cov` | `Conc LN` | `Tail Med` | Rotated Acc | Peak Contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `05_fd_another` (`S=28`) | **99.82% / 99.72%** | 99.83% / 99.72% | **2,833** | 99.0% | 100.0% | +3.0 ms | 28.94% | `28.78 N` |
| `04_cc_omega` (`S=28`) | **99.93% / 100.00%** | 99.94% / 100.00% | **1,145** | 95.4% | 100.0% | +6.0 ms | 25.47% | `28.06 N` |

## 5. Verification (CPU-Only)

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m pytest tests/test_coba_optic_lobe.py -v
```

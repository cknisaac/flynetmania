# Level 5 v2 Unified Biological Brain (`level5-v2-unified-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_v2_unified.py) · [Tests](../../tests/test_level5_v2_unified.py)

Integrates **ALL** validated Level 5 biological mechanisms simultaneously into **ONE 100% conductance-based (`COBA`) 1 ms causal engine** with **strict single-pass `singles_train + practice` training** and **zero ad-hoc retuning** across untouched OOS seeds `7301–7303`:

- **Base Level 5 (`level5_unified_bio.py`):** `423` bilateral visual KCs (`295 KCg-d` + `128 KCab-p`), bilateral `DPM_L/R <-> APL_L/R`, `17` `COBA-2C` MBONs (`11 gamma` + `6 alpha/beta`), `8` `COBA-2C` `FBN/SMP -> DAN` INs, `18` `LAL/PS` INs + `DNa03<->DNa02`, `24` causal `JO-A/B` audio units, `20`-neuron `COBA` VNC + NMJ STP + FeCO.
- **Upgrade A (`level5_spiking_dan_no.py`):** `323`-DAN FlyWire micro-connectome (`16 PPL1 + 307 PAM`) spiking `COBA-2C` DANs + Michaelis-Menten `dDAT` (`K_m=0.25 uM, V_max=0.19 uM/s`) + Aso et al. (2019) `NOS -> NO -> sGC -> cGMP`.
- **Upgrade B (`level5_ion_gap_channels.py`):** `APL<->DPM` (`Inx6/7`) & `KC<->KC` (`Inx5/6`, `737/1652` FlyWire contact proxy pairs) gap junctions + Rush-Larsen `Shaker I_A` (KCs & DNs) + `cacophony` (`Cav2`) bouton `Ca2+` -> `Rutabaga AC1`.
- **Upgrade C (`level5_cx_pfl3_steering.py`):** `49 FB + 156 FC2/hDelta + 24 PFL3_L/R` (`229` neurons) `COBA-2C` steering loop projecting strictly to `DNa02/DNa03 + LAL_IN18` (`0` to `DNg13/DNp42`).
- **Upgrade D Hook (`level5_embodied_closed_loop.py`):** Exact `5 ms` causal delay bridge (`embodied=True/False`) supporting both 1D `COBA` VNC and 3D articulated MuJoCo legs.

## 1. Combined Open-Loop & Coupled Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| `spiking_coba2c_dan` | **PASS** | Rest `2.75 Hz`, US burst `41.7 Hz`, FBN exc `18.5 Hz`, MBON11 inh `41.7->40.0 Hz` |
| `ddat_michaelis_menten` | **PASS** | WT rest `0.1043 uM`, `t_1/2=1.48 s` vs `fumin` KO `99.90 s` |
| `nitric_oxide_cotrans` | **PASS** | 30 s ret WT `+0.832` vs NOS-KO `+1.000`, rev WT `+0.375` vs KO `+0.408` |
| `gap_junctions` | **PASS** | `APL<->DPM=3.38%`, `KCg-d=2.04%`, `KCab-p=1.18%` |
| `shaker_ia` | **PASS** | `h_hyp=0.549` vs `h_rest=0.160`, 1st sp `WT=15.50` vs `KO=13.50 ms` |
| `cacophony_ca` | **PASS** | Fwd AP `dw=-0.1982` vs `cac` KO `-0.0319` (`100.0%` cut), `5.59x` PKA |
| `kc423_ion_gap_stability` | **PASS** | `KCg-d=0.51 Hz`, `KCab-p=5.05 Hz`, `0` post-stim, decode `423-KC=100.00%` |
| `cx_epg_resting_tone` | **PASS** | `PFL3_L/R=10.00/11.00 Hz`, `DNp42/DNg13=0.0/0.0 nS` |
| `cx_pfl3_opponent_steering` | **PASS** | `L-R` at `-90/0/+90°`: `-1.67/-0.83/+1.00 Hz` |
| `cx_mbon_fb_hdelta_recruitment` | **PASS** | `FB49: 0.00 -> 3.33 -> 0.00 Hz` |
| `coba_vnc_motor` | **PASS** | `0` rest presses (`9.80 Hz` `MN_ext`), lat `20 ms`, hold `45 ms`, `10/10` at 10 Hz |
| `rutabaga / dunce / dpm / fbn / lal` | **PASS** | All 5 Base Level 5 subcircuit gates passed (`6/6` chords in LAL, `86.8%` 30 s LTM drop w/o DPM) |
| `real_3d_keycap_actuation` | **PASS** | MuJoCo act `26 ms`, hold `55 ms` (no-FeCO `75 ms`), peak `28.229 N` |
| `chunk5ms_vs_1ms_equivalence` | **PASS** | Bit-exact 5 ms vs 1 ms: `1D=True`, `3D_tethered=True`, `3D_compliant=True` |
| `v2_coupled_zero_spontaneous` | **PASS** | 5 s blank `1D/3D=0/0` presses, stripe `t>=0.5s=0`, `V ∈ [-71.649, -8.473] mV` |

## 2. Closed-Loop 6-Seed OOS Benchmark vs Level 5 v1 (`compartment_da`, Single-Pass)

| Task | Arm | v2 Dev (`7201–7203`) Acc / Exact | **v2 Untouched OOS (`7301–7303`) Acc / Exact** | **v2 6-Seed Mean Acc / Exact** | v1 6-Seed Mean Acc / Exact | v2 6-Seed Utility |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | 18.85% / 12.17% | **18.76% / 12.17%** | **18.80% / 12.17%** | 20.23% / 12.25% | -0.519 |
| `singles` | `trained` | 43.02% / 28.42% | **39.01% / 21.83%** | **41.02% / 25.12%** | 39.66% / 21.88% | -0.112 |
| `singles` | `rotated` | 20.92% / 3.58% | **24.23% / 4.17%** | **22.58% / 3.88%** | 24.11% / 4.63% | -0.528 |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.08%** | **0.00% / 0.04%** | 0.00% / 0.04% | -1.000 |
| `chords` | `initial` | 25.07% / 12.00% | **25.99% / 12.33%** | **25.53% / 12.17%** | 27.27% / 12.58% | -0.392 |
| `chords` | `trained` | 35.58% / 8.83% | **36.19% / 15.17%** | **35.88% / 12.00%** | 40.72% / 10.75% | -0.206 |
| `chords` | `rotated` | 33.01% / 6.67% | **33.74% / 7.00%** | **33.38% / 6.83%** | 37.10% / 4.83% | -0.285 |
| `chords` | `visual_off` | 0.00% / 0.00% | **0.11% / 0.00%** | **0.05% / 0.00%** | 0.06% / 0.00% | -0.999 |
| `chords_post` | `trained` | 37.40% / 9.50% | **40.28% / 12.33%** | **38.84% / 10.92%** | 37.29% / 12.25% | -0.152 |
| `chords_post` | `rotated` | 31.56% / 5.50% | **32.20% / 3.83%** | **31.88% / 4.67%** | 33.15% / 4.58% | -0.299 |
| `chords_post` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | 0.04% / 0.00% | -1.000 |
| `song` | `initial` | 28.17% / 11.05% | **24.46% / 9.24%** | **26.31% / 10.14%** | 26.83% / 9.60% | -0.360 |
| `song` | `av_sync` | 41.54% / 17.39% | **39.43% / 19.38%** | **40.48% / 18.39%** | 41.06% / 17.84% | -0.086 |
| `song` | `av_shifted_187ms` | 41.34% / 17.57% | **38.92% / 18.48%** | **40.13% / 18.03%** | 41.24% / 17.57% | -0.092 |
| `song` | `rotated` | 28.78% / 6.52% | **29.79% / 8.33%** | **29.29% / 7.43%** | 29.54% / 7.79% | -0.356 |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | 0.00% / 0.00% | -1.000 |

### Regime B · `global_da` (1-Channel Global DA on Full v2 Brain, Seeds `[7201, 7202, 7203]`)

| Task | Arm | v2 `global_da` Acc / Exact | Utility | Downs |
|---|---|---:|---:|---:|
| `singles` | `trained` | **23.57% / 21.75%** | -0.411 | 512.3 |
| `singles` | `rotated` | **14.15% / 3.00%** | -0.710 | 512.3 |
| `singles` | `visual_off` | **0.00% / 0.00%** | -1.000 | 2.3 |
| `chords_post` | `trained` | **25.48% / 10.83%** | -0.393 | 439.3 |
| `chords_post` | `rotated` | **24.62% / 3.17%** | -0.455 | 439.3 |
| `chords_post` | `visual_off` | **0.00% / 0.00%** | -1.000 | 1.7 |
| `song` | `trained` | **31.22% / 14.86%** | -0.269 | 227.3 |
| `song` | `rotated` | **24.63% / 9.42%** | -0.468 | 227.3 |
| `song` | `visual_off` | **0.00% / 0.00%** | -1.000 | 1.3 |

## 3. Seed `7201` Unified Biophysical Knockouts (`compartment_da`)

| Condition | Singles Acc / Exact | Chords Post Acc / Exact | Song (`av_sync`) Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|
| `intact_v2` | 42.93% / 35.50% | 39.05% / 12.00% | **39.12% / 17.93%** | -0.120 |
| `fumin_ddat_ko` | 23.97% / 14.75% | 27.41% / 11.50% | **30.88% / 12.50%** | -0.247 |
| `no_nitric_oxide` | 41.10% / 29.75% | 40.81% / 14.50% | **40.58% / 19.57%** | -0.099 |
| `no_cacophony_ca` | 30.82% / 10.75% | 25.28% / 11.50% | **32.64% / 15.76%** | -0.237 |
| `no_gap_junctions` | 42.95% / 36.50% | 39.44% / 10.50% | **39.89% / 20.65%** | -0.106 |
| `no_shaker_ia` | 38.74% / 30.25% | 41.76% / 15.00% | **42.09% / 20.65%** | -0.064 |
| `no_cx_pfl3` | 40.77% / 46.25% | 37.33% / 10.00% | **38.40% / 20.65%** | -0.112 |

## 4. Seed `7201` 3D MuJoCo Hybrid Check (`tethered`)

| Task | Condition | Arm | Acc / Exact | Utility | Mean `dt` (`ms`) | Peak Contact (`N`) |
|---|---|---|---:|---:|---:|---:|
| `singles` | 1D Trained -> 3D Zero-Shot | `trained` | **40.78% / 36.00%** | -0.113 | +26.87 | 29.23 |
| `singles` | 1D Trained -> 3D Zero-Shot | `rotated` | **13.97% / 4.00%** | -0.679 | +38.27 | 29.23 |
| `singles` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 23.62 |
| `singles` | Hybrid 1D singles_train -> 3D practice -> 3D | `trained` | **40.78% / 36.00%** | -0.113 | +26.87 | 29.23 |
| `singles` | Hybrid 1D singles_train -> 3D practice -> 3D | `rotated` | **13.97% / 4.00%** | -0.679 | +38.27 | 29.23 |
| `singles` | Hybrid 1D singles_train -> 3D practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 23.62 |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `trained` | **37.13% / 11.50%** | -0.169 | +34.29 | 29.23 |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `rotated` | **29.38% / 3.50%** | -0.338 | +35.78 | 29.23 |
| `chords_post` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 22.14 |
| `chords_post` | Hybrid 1D singles_train -> 3D practice -> 3D | `trained` | **35.33% / 10.00%** | -0.206 | +31.85 | 29.23 |
| `chords_post` | Hybrid 1D singles_train -> 3D practice -> 3D | `rotated` | **28.70% / 4.50%** | -0.354 | +38.51 | 29.23 |
| `chords_post` | Hybrid 1D singles_train -> 3D practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 22.14 |
| `song` | 1D Trained -> 3D Zero-Shot | `trained` | **37.80% / 16.85%** | -0.129 | +32.79 | 29.23 |
| `song` | 1D Trained -> 3D Zero-Shot | `rotated` | **26.75% / 8.70%** | -0.403 | +25.25 | 29.23 |
| `song` | 1D Trained -> 3D Zero-Shot | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 0.00 |
| `song` | Hybrid 1D singles_train -> 3D practice -> 3D | `trained` | **37.96% / 18.48%** | -0.122 | +38.18 | 29.23 |
| `song` | Hybrid 1D singles_train -> 3D practice -> 3D | `rotated` | **25.70% / 10.33%** | -0.430 | +20.00 | 29.23 |
| `song` | Hybrid 1D singles_train -> 3D practice -> 3D | `visual_off` | **0.00% / 0.00%** | -1.000 | — | 0.00 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_v2_unified --gates-only
.\.venv\Scripts\python.exe -m pytest tests/test_level5_v2_unified.py -q
```

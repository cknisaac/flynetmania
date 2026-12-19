# Unified Flagship Level 5 Biological Brain (`level5-unified-bio-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](unified_level5_connectome.npz) · [Implementation](../../synapses/level5_unified_bio.py) · [Tests](../../tests/test_level5_unified_bio.py)

Integrates **EVERY** validated Level 5 *Drosophila melanogaster* biological mechanism simultaneously into **ONE 100% conductance-based (`COBA`) 1 ms causal brain** (FlyWire FAFB v783 + MANC + published *Drosophila* physiology) with the **exact same single-pass `singles_train + practice` budget** and **zero hyperparameter retuning on untouched OOS seeds `7301–7303`**:

## 1. Unified FlyWire FAFB v783 Micro-Connectome (`unified_level5_connectome.npz`)

- **423 Bilateral Visual Kenyon Cells:** `295` `KCg-d` (`147` L + `148` R, **`6,039`** `KCg-d<->KCg-d` syn across `966` edges) + **`128`** visual accessory-calyx `KCab-p` (`67` L + `61` R, **`15,949`** `KCab-p<->KCab-p` syn across `2,354` edges; `128` 1-hop + `1446` 2-hop paths from our active `306` VPNs covering `126/128` `KCab-p` cells).
- **Bilateral `DPM_L/R` <-> `APL_L/R`:** `DPM<->APL` (`3,170` / `2,993` syn), `KCg-d<->DPM` (`3,635` / `454` syn), `KCab-p<->DPM` (`3,322` / `859` syn), `KCab-p<->APL` (`5,047` / `4,713` syn), `DPM->MBON11_L` (`81` syn).
- **17 COBA-2C Bilateral MBONs (`11 γ1–γ5` + `6 α/β` LTM `MBON06_L/R, MBON07_L/R, MBON14_L/R`):** `KCab-p -> α/β` contacts (`MBON06_L/R=330/1626`, `MBON07_L/R=1013/1054`, `MBON14_L/R=49/198`, plus `27` syn `KCab-p->MBON11_L`) and `24` `α/β<->γ / α/β` cross-talk edges.
- **8 Real FlyWire `COBA-2C` `MBON -> FBN/SMP -> DAN` Feedback Interneurons (`MBON30_L/R, MBON06_L/R, SMP178_L/R, SMP116_L/R`)** + direct `MBON11_L -> PPL101` (`165` syn) + direct `KCg-d -> PPL103/PAM08/PPL101` (`479 / 68 / 68` syn) + `KCab-p -> DAN` (`3,824` syn), replacing phenomenological `r_mp - r_mn` RPE.
- **18 Real `COBA-2C` Inhibitory `LAL/PS/CB/AVLP` Premotor INs + Direct `DNa03_R <-> DNa02_R` (`301 / 19` syn)** (zero hand-written `6 mV` WTA).
- **100% Conductance-Based (`COBA`) VNC Premotor & Leg Motor Pool (`5 x 4 = 20` neurons) + Tsodyks-Markram NMJ STP** + FeCO proprioceptive feedback (`5 ms` neck + `5 ms` NMJ delay).
- **24 Causal `JO-A/B` 6-Band `AMMC/WED` Auditory Beat Units** (strictly causal 120 BPM percussion track, zero chart note leakage).

## 2. Eight Open-Loop Biophysical Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `coba_vnc_motor` | **PASS** | `0` rest presses (`9.80 Hz` `MN_ext`), latency **`20 ms`**, natural hold **`45 ms`** (`no_feco=60 ms`, `no_ext=70 ms`), `500 ms` hold=`525 ms`, **`10/10` at 10 Hz**, `V ∈ [-63.724, -42.665] mV` |
| 2. `423kc_stability` | **PASS** | `KCg-d = 0.58 Hz`, `KCab-p = 5.43 Hz` (`CL=7.14 Hz`), `0` post-stim spikes, decode: `KCg-d=100.00%`, `KCab-p=100.00%`, `423-KC=100.00%` |
| 3. `rutabaga_pairing_order` | **PASS** | Forward `dw=-0.1974` vs Rutabaga KO `-0.0181` (`90.8%` LTD cut); `5.58x` PKA vs `-50 ms` (`5.4x` vs `-300 ms`) |
| 4. `dunce_pde_specificity` | **PASS** | `8.9x` tonic cAMP buildup under `8.0 Hz` DA; temporal specificity `0.759 -> 0.225` |
| 5. `dpm_5ht_ab_ltm` | **PASS** | Immediate STM ratio `0.95`, 30 s LTM drops **`86.8%`** without DPM; `α/β` 120 s LTM (`0.1270`) > `γ` (`0.0678`) |
| 6. `fbn_smp_dan_feedback` | **PASS** | `MBON11->PPL101` (`165` syn): `1.000 -> 0.649`; `MBON05->MBON30->PAM08` (`0.000 -> -0.948`); `MBON14->SMP116->PPL1` (`0.000 -> -1.329`) |
| 7. `lal_ps_competition` | **PASS** | `DNa03->DNg13/DNa02 = -6.04/-3.91 mV`, `DNa02->DNa03 = -3.57 mV`, `6/6` chords, `0` post-stim runaway |
| 8. `zero_spontaneous` | **PASS** | 5 s blank: `0` presses; steady stripe (`t>=0.5 s`): `0` presses; `V ∈ [-72.241, -35.979] mV` |

## 3. Closed-Loop 6-Seed Evaluation (Single-Pass `singles_train + practice`)

### Regime A · `compartment_da` (Unified Flagship Level 5 Brain)

| Task | Arm | Dev (`7201–7203`) Acc / Exact | **Untouched OOS (`7301–7303`) Acc / Exact** | **All 6-Seed Mean Acc / Exact** | 6-Seed Utility | 6-Seed Chord FG+ |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | 20.24% / 12.25% | **20.22% / 12.25%** | **20.23% / 12.25%** | -0.490 | — |
| `singles` | `trained` | 39.26% / 24.92% | **40.06% / 18.83%** | **39.66% / 21.88%** | -0.123 | — |
| `singles` | `rotated` | 21.53% / 4.83% | **26.69% / 4.42%** | **24.11% / 4.63%** | -0.498 | — |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.08%** | **0.00% / 0.04%** | -1.000 | — |
| `chords` | `initial` | 26.39% / 12.00% | **28.14% / 13.17%** | **27.27% / 12.58%** | -0.352 | 2/1200 |
| `chords` | `trained` | 39.68% / 9.50% | **41.76% / 12.00%** | **40.72% / 10.75%** | -0.100 | 39/1200 |
| `chords` | `rotated` | 36.62% / 4.17% | **37.58% / 5.50%** | **37.10% / 4.83%** | -0.196 | 20/1200 |
| `chords` | `visual_off` | 0.01% / 0.00% | **0.11% / 0.00%** | **0.06% / 0.00%** | -0.998 | 0/1200 |
| `chords_post` | `trained` | 36.99% / 12.00% | **37.59% / 12.50%** | **37.29% / 12.25%** | -0.162 | 30/1200 |
| `chords_post` | `rotated` | 33.80% / 4.83% | **32.50% / 4.33%** | **33.15% / 4.58%** | -0.258 | 13/1200 |
| `chords_post` | `visual_off` | 0.08% / 0.00% | **0.00% / 0.00%** | **0.04% / 0.00%** | -0.999 | 0/1200 |
| `song` | `initial` | 29.20% / 11.41% | **24.46% / 7.79%** | **26.83% / 9.60%** | -0.334 | 0/168 |
| `song` | `av_sync` | 42.95% / 18.48% | **39.18% / 17.21%** | **41.06% / 17.84%** | -0.055 | 2/168 |
| `song` | `av_shifted_187ms` | 42.73% / 18.66% | **39.75% / 16.49%** | **41.24% / 17.57%** | -0.051 | 3/168 |
| `song` | `rotated` | 29.76% / 8.33% | **29.32% / 7.25%** | **29.54% / 7.79%** | -0.345 | 4/168 |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | -1.000 | 0/168 |

### Regime B · `global_da` (1-Channel Global DA, Zero Per-Key Wires & Zero Hand-WTA, Dev `7201–7203`)

| Task | Arm | 3-Seed Mean Acc / Exact | First Great+ / Note | Utility | Mean Downs |
|---|---|---:|---:|---:|---:|
| `singles` | `trained` | **33.40% / 22.08%** | 15.17% | -0.258 | 565.3 |
| `singles` | `rotated` | **21.89% / 3.42%** | 12.33% | -0.568 | 565.3 |
| `singles` | `visual_off` | **0.01% / 0.08%** | 0.00% | -0.999 | 3.7 |
| `chords_post` | `trained` | **23.43% / 9.83%** | 9.25% | -0.432 | 364.0 |
| `chords_post` | `rotated` | **20.13% / 1.67%** | 6.75% | -0.539 | 364.0 |
| `chords_post` | `visual_off` | **0.14% / 0.00%** | 0.08% | -0.997 | 3.7 |
| `song` | `trained` | **28.33% / 13.22%** | 10.69% | -0.334 | 211.0 |
| `song` | `rotated` | **22.00% / 7.43%** | 11.64% | -0.521 | 211.0 |
| `song` | `visual_off` | **0.00% / 0.00%** | 0.00% | -1.000 | 2.0 |

## 4. Seed `7201` Unified Biological Ablations (`compartment_da`)

| Condition | Singles Acc / Exact | Chords Post Acc / Dual FG+ | Song (`av_sync`) Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|
| `intact` | 40.77% / 35.25% | 35.31% / 2.50% | **42.09% / 19.57%** | -0.051 |
| `no_kcabp_ab_lobe` | 42.23% / 29.00% | 36.10% / 2.50% | **41.38% / 20.11%** | -0.068 |
| `no_dpm` | 35.82% / 25.75% | 41.66% / 4.50% | **41.22% / 20.11%** | -0.083 |
| `no_kc_kc` | 39.51% / 28.75% | 37.17% / 2.00% | **40.30% / 18.48%** | -0.074 |
| `no_lal_ps` | 40.40% / 30.00% | 38.61% / 3.50% | **42.00% / 17.93%** | -0.050 |
| `no_fbn_dan` | 40.33% / 30.25% | 37.46% / 2.00% | **39.84% / 21.20%** | -0.098 |
| `no_audio` | 37.99% / 28.00% | 36.64% / 2.00% | **40.43% / 21.74%** | -0.074 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_unified_bio --verify
.\.venv\Scripts\python.exe -m pytest tests/test_level5_unified_bio.py -q
```

# Deep Mushroom Body Biochemistry & Micro-Connectome (`deep-mb-biochem-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](deep_mb_connectome.npz) · [Implementation](../../synapses/deep_mb_biochem.py) · [Tests](../../tests/test_deep_mb_biochem.py)

Upgrades the unified bilateral adult female *Drosophila melanogaster* brain (`295` visual KCg-d, `11` γ1–γ5 COBA-2C MBONs, `2` relays, `4` real DNs, spiking VNC/FeCO) with exact FlyWire FAFB v783 deep-MB micro-anatomy and published molecular intracellular plasticity:

## 1. Exact FlyWire FAFB v783 Deep-MB Micro-Connectome

- **295 bilateral KCg-d (`147` L + `148` R) axo-axonic recurrent matrix** (Eichler et al. 2017; Manoim et al. 2022): `2,441` neuropil edges (`966` unique directed pairs), **`6,039` synapses** (`L->L: 3,474`, `R->R: 2,565`, `cross-hemi: 0`).
- **Bilateral DPM (`DPM_L = 720575940620975696`, `DPM_R = 720575940625934094`) & APL (`APL_L = 720575940624547622`, `APL_R = 720575940613583001`)** (Wu et al. 2011; Haynes et al. 2015):
  - `KC -> DPM`: `966` rows (`284` pairs), **`3,635` syn** (`L=2,125`, `R=1,510`)
  - `DPM -> KC`: `200` rows (`67` pairs), **`454` syn** (`L=324`, `R=130`)
  - `DPM -> APL`: **`3,170` syn** (`L=1,872`, `R=1,298`) · `APL -> DPM`: **`2,993` syn** (`L=1,848`, `R=1,145`)
  - `DPM -> MBON11_L`: **`81` syn** (`DPM_L=75`, `DPM_R=6`)
- **Direct `KCg-d -> DAN`** (Cervantes-Sandoval et al. 2017): `PPL103 = 479` syn, `PPL101 = 68` syn, `PAM08 = 68` syn, `PAM01 = 26` syn, `PAM12 = 25` syn.
- **Direct GABAergic `MBON11_L -> PPL101`** (Perisse et al. 2016): **`165` syn** (`PPL101_L = 82`, `PPL101_R = 83`).
- **2-Hop `MBON -> FBN/SMP -> DAN` Feedback Relays** (Eschbach et al. 2020): `MBON30` (`in=2161`, `out=325`), `CRE011` (`in=998`, `out=627`), `SMP108` (`in=131`, `out=600`), `MBON06` (`in=172`, `out=563`), `SMP178` (`in=22`, `out=698`), `SMP116` (`in=20`, `out=329`).

## 2. Six Open-Loop Biophysical Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Biophysical Measurement |
|---|---|---|
| 1. `kc_kc_stability_sparsity` | **PASS** | `295`-KC mean rate = **`2.27 Hz`** (`L=2.20`, `R=2.34` Hz), post-stimulus silence spikes = **`0`**, 5-fold 4-lane decode = **`100.00%`** |
| 2. `rutabaga_ac_coincidence` | **PASS** | Forward pairing (`+50 ms`): WT `dw = -0.1436` (`cAMP peak = 0.0861`) vs Rutabaga KO (`k_rut=0`) `dw = -0.0072` (**`95.0%`** LTD eliminated) |
| 3. `pairing_order_specificity` | **PASS** | Forward `+50 ms` `dw = -0.1974` vs Backward `-50 ms` `-0.0321` (`5.58x` PKA), Backward `-300 ms` `-0.0325` (`5.4x` PKA), DA-alone `-0.0319`, KC-alone `+0.0000` |
| 4. `dunce_pde_specificity` | **PASS** | Under `8.0 Hz` Huang & Luo tonic DA: *dunce* (`0.1x`) builds **`8.9x`** higher cAMP (`drift 0.00000 -> 0.0474`) and blurs temporal specificity (`0.759 -> 0.225`) |
| 5. `dpm_5ht_consolidation` | **PASS** | Immediate STM intact (`0.1743` intact vs `0.1655` no-DPM, ratio `0.95`); 30 s consolidated retention drops **`86.8%`** (`0.1321 -> 0.0175`) |
| 6. `mbon11_to_ppl101_feedback` | **PASS** | Real `165`-syn GABA edge monotonically suppresses PPL101 drive (`1.000 -> 0.568` at `60 Hz`, **`43.2%`** suppression) |

## 3. Closed-Loop 3-Seed OD9 Generalization (Unseen Seeds `7201–7203`)

Intact Deep-MB Biochem + DPM + KC-KC + COBA-2C + Spiking VPN + VNC/FeCO (`trained`) vs `initial`, `rotated`, and `visual_off`:

| Task | Arm | osu!lazer Acc | Exact Keys | First Great+ / Note | Mean Utility | Dual Chord FG+ |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | **25.86%** | 14.58% | 7.83% | -0.381 | — |
| `singles` | `trained` | **46.17%** | 27.67% | 19.25% | -0.004 | — |
| `singles` | `rotated` | **25.53%** | 4.75% | 7.17% | -0.445 | — |
| `singles` | `visual_off` | **0.17%** | 0.17% | 0.17% | -0.997 | — |
| `chords` | `initial` | **29.77%** | 12.00% | 9.83% | -0.306 | 0.83% (5/600) |
| `chords` | `trained` | **41.20%** | 8.67% | 17.00% | -0.097 | 4.83% (29/600) |
| `chords` | `rotated` | **40.39%** | 3.33% | 15.75% | -0.131 | 2.00% (12/600) |
| `chords` | `visual_off` | **0.00%** | 0.00% | 0.00% | -1.000 | 0.00% (0/600) |
| `chords_post` | `trained` | **40.32%** | 11.83% | 16.42% | -0.124 | 4.50% (27/600) |
| `chords_post` | `rotated` | **39.06%** | 5.67% | 11.58% | -0.169 | 1.17% (7/600) |
| `chords_post` | `visual_off` | **0.08%** | 0.00% | 0.08% | -0.998 | 0.00% (0/600) |
| `song` | `initial` | **32.35%** | 11.59% | 11.95% | -0.226 | 0.00% (0/84) |
| `song` | `trained` | **43.90%** | 15.22% | 16.04% | -0.014 | 1.19% (1/84) |
| `song` | `rotated` | **35.06%** | 6.52% | 11.48% | -0.227 | 5.95% (5/84) |
| `song` | `visual_off` | **0.18%** | 0.18% | 0.16% | -0.996 | 0.00% (0/84) |

## 4. Seed `7201` Molecular & Microcircuit Ablations

| Condition | Singles Acc / Exact | Chords Acc / Dual FG+ | Chords Post Acc / Dual FG+ | Song Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|---:|
| `intact` (Deep-MB Biochem+DPM+KC-KC) | 43.81% / 37.00% | 34.72% / 2.5% | 37.66% / 3.5% | 41.46% / 16.85% | -0.076 |
| `no_kc_kc` (`kc_kc_scale = 0`) | 43.70% / 37.00% | 34.34% / 1.5% | 38.19% / 4.0% | 39.61% / 20.11% | -0.130 |
| `no_dpm` (`dpm_scale = 0`, no GABA/5-HT) | 39.93% / 28.00% | 35.03% / 2.5% | 31.98% / 1.5% | 33.37% / 12.50% | -0.270 |
| `no_rutabaga` (`k_rut = 0`, AC1 KO) | 26.29% / 14.75% | 31.88% / 0.5% | 30.46% / 0.0% | 30.62% / 9.78% | -0.261 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.deep_mb_biochem --verify
.\.venv\Scripts\python.exe -m pytest tests/test_deep_mb_biochem.py -q
```

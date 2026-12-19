# Level 5 Upgrade A: Spiking `COBA-2C` DANs + Michaelis-Menten `dDAT` + Nitric Oxide (`NO`)

[Summary JSON](summary.json) · [Manifest](study.json) · [DAN Connectome NPZ](dan_micro_connectome.npz) · [Implementation](../../synapses/level5_spiking_dan_no.py) · [Tests](../../tests/test_level5_spiking_dan_no.py)

Replaces the external rate/multiplier DAN approximation in `synapses/level5_unified_bio.py` with:
1. **Real 1 ms spiking `COBA-2C` `PPL1` & `PAM` DANs** (`~2 Hz` resting pacemaking + Tsodyks-Markram vesicular DA release + FlyWire `MBON17/FBN8/KC/DAN <-> DAN` conductances),
2. **Saturable Michaelis-Menten `dDAT` reuptake** (`K_m = 0.25 uM`, `V_max = 0.19 uM/s`; Shin et al. 2020 *eLife*; Vickrey et al. 2009; `fumin` KO), and
3. **Slow opponent Nitric Oxide (`NOS -> NO -> sGC -> cGMP`) co-transmission** (`tau_cgmp = 18.0 s`; Aso et al. 2019 *eLife*).

## 1. FlyWire FAFB v783 DAN Micro-Connectome (`dan_micro_connectome.npz`)

- **Total FlyWire v783 DANs:** `323` (`16` `PPL1` [`PPL101`–`PPL108` L/R] + `307` `PAM` [`PAM01`–`PAM15` L/R]).
- **Afferent Drive onto DANs:** `MBON17 -> DAN` = `1,741` syn (`MBON11_L -> PPL101` = `165` syn), `FBN8 -> DAN` = `1,915` syn, `KCg-d -> DAN` = `704` syn (`PPL103=479`), `KCab-p -> DAN` = `3,824` syn.
- **Direct `DAN <-> DAN` Coupling:** `1,174` syn total (`PPL101<->PPL101 = 209`, `PPL103<->PPL103 = 41`, `PPL106<->PPL106 = 59`, `PPL101<->PPL102 = 186/118`, `PPL101->PAM_other = 127`).

## 2. Open-Loop Biophysical Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `spiking_coba2c_dan` | **PASS** | Rest **`2.75 Hz`**, US burst **`41.7 Hz`**, FBN exc **`18.5 Hz`**, MBON11 inh `41.7 -> 40.0 Hz`, `V ∈ [-60.0, -15.328] mV` |
| 2. `ddat_michaelis_menten` | **PASS** | WT rest `0.1043 uM`, peak `0.2618 uM`, `t_1/2 = 1.48 s` vs `fumin` KO `t_1/2 = 99.90 s` (`+2 s`: `0.1708 -> 0.5795 uM`) |
| 3. `nitric_oxide_cotrans` | **PASS** | Acq WT/KO `+0.998/+1.000`, 30 s ret WT `+0.832` vs KO `+1.000`, post-reversal WT `+0.375` vs KO `+0.408` |
| 4. `zero_spontaneous` | **PASS** | 5 s blank: `0` presses (`PAM/PPL1=1.90/1.16 Hz`); steady stripe (`t>=0.5 s`): `0` presses |

## 3. Closed-Loop Benchmark vs `level5_unified_bio` Baseline (`compartment_da`)

| Task | Arm | Upgrade A Dev (`7201–7203`) | Baseline Dev (`7201–7203`) | Upgrade A OOS (`7301–7303`) | Upgrade A 6-Seed Mean |
|---|---|---:|---:|---:|---:|
| `singles` | `initial` | **20.24% / 12.25%** | 20.24% / 12.25% | 20.22% / 12.25% | 20.23% / 12.25% |
| `singles` | `trained` | **44.94% / 36.83%** | 39.26% / 24.92% | 44.87% / 44.75% | 44.90% / 40.79% |
| `singles` | `rotated` | **19.05% / 5.33%** | 21.53% / 4.83% | 9.64% / 5.08% | 14.35% / 5.21% |
| `singles` | `visual_off` | **0.00% / 0.00%** | 0.00% / 0.00% | 0.00% / 0.08% | 0.00% / 0.04% |
| `chords` | `initial` | **26.39% / 12.00%** | 26.39% / 12.00% | 28.14% / 13.17% | 27.27% / 12.58% |
| `chords` | `trained` | **39.33% / 15.17%** | 39.68% / 9.50% | 34.28% / 11.33% | 36.81% / 13.25% |
| `chords` | `rotated` | **32.84% / 6.17%** | 36.62% / 4.17% | 24.23% / 5.67% | 28.54% / 5.92% |
| `chords` | `visual_off` | **0.01% / 0.00%** | 0.01% / 0.00% | 0.11% / 0.00% | 0.06% / 0.00% |
| `chords_post` | `trained` | **34.01% / 10.33%** | 36.99% / 12.00% | 32.78% / 9.67% | 33.40% / 10.00% |
| `chords_post` | `rotated` | **28.93% / 5.67%** | 33.80% / 4.83% | 26.65% / 4.50% | 27.79% / 5.08% |
| `chords_post` | `visual_off` | **0.08% / 0.00%** | 0.08% / 0.00% | 0.00% / 0.00% | 0.04% / 0.00% |
| `song` | `initial` | **29.20% / 11.41%** | 29.20% / 11.41% | 24.46% / 7.79% | 26.83% / 9.60% |
| `song` | `av_sync` | **41.60% / 19.02%** | 42.95% / 18.48% | 39.52% / 17.93% | 40.56% / 18.48% |
| `song` | `av_shifted_187ms` | **41.51% / 18.84%** | 42.73% / 18.66% | 39.30% / 17.93% | 40.41% / 18.39% |
| `song` | `rotated` | **27.21% / 7.61%** | 29.76% / 8.33% | 24.45% / 7.79% | 25.83% / 7.70% |
| `song` | `visual_off` | **0.00% / 0.00%** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |

## 4. Seed `7201` Knockouts & Rate-DAN Comparison (`compartment_da`)

| Condition | Singles Acc / Exact | Chords Post Acc / Dual FG+ | Song (`av_sync`) Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|
| `intact_spiking_dan_no` | 45.13% / 51.25% | 37.24% / 2.50% | **43.10% / 21.20%** | -0.033 |
| `fumin_ddat_ko` | 21.49% / 14.50% | 27.16% / 0.50% | **29.59% / 9.78%** | -0.298 |
| `no_nitric_oxide` | 45.16% / 53.00% | 33.31% / 3.00% | **39.41% / 21.20%** | -0.128 |
| `rate_dan_baseline` | 40.77% / 35.25% | 35.31% / 2.50% | **42.09% / 19.57%** | -0.051 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_spiking_dan_no
.\.venv\Scripts\python.exe -m pytest tests/test_level5_spiking_dan_no.py -q
```

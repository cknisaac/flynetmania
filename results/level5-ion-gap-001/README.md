# Level 5 Upgrade B: Electrical Gap Junctions + Shaker `I_A` + Cacophony `Ca_V2` (`level5-ion-gap-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level5_ion_gap_channels.py) · [Tests](../../tests/test_level5_ion_gap_channels.py)

Extends the Unified Level 5 COBA Brain (`synapses/level5_unified_bio.py`, kept strictly read-only) with three published *Drosophila* biophysical mechanisms:

## 1. Grounded *Drosophila* Electrophysiology & Anatomical Proxy

1. **Electrical Gap Junctions (`Innexin`):**
   - **`APL<->DPM` (`Inx6/Inx7`):** Wu et al. (2011, *Current Biology* 21:848–854) heterotypic `Inx7` (APL) / `Inx6` (DPM) gap junctions (`I_gap = g_gap * (V_j - V_i)`, `g_gap = 0.035 nS`, `g_L = 1.0 nS`, `C_APL = 20 pF`, `C_DPM = 25 pF`, steady-state `CC = 3.38%`).
   - **`KC<->KC` (`Inx5/Inx6`):** Liu et al. (2016, *eLife* 5:e13238) axo-axonic KC gap junctions (`g_gap = 0.025 nS` for `KCg-d`, `0.015 nS` for `KCab-p`). **Anatomical proxy note:** EM (FlyWire FAFB v783) cannot resolve gap junctions directly; symmetrized FlyWire `KCg-d<->KCg-d` (`737` undirected pairs) and `KCab-p<->KCab-p` (`1,652` undirected pairs) contact adjacency in `unified_level5_connectome.npz` is used as the anatomical apposition proxy.
2. **`Shaker` (`I_A`) Transient K+ Channel:**
   - Solc & Aldrich (1988, *J. Neurosci.* 8:2556–2570); Baker & Salkoff (1990, *Neuron* 4:129–140); Gasque et al. (2005, *J. Neurosci.* 25:2348–2358); Gu & O'Dowd (2006, *J. Neurosci.* 26:265–272); Turner et al. (2008, *J. Neurophysiol.* 99:734–746).
   - `I_A = g_bar_A * m_A^3 * h_A * (V - E_K)` with `E_K = -80 mV`, `V_half,m = -40 mV`, `k_m = 8 mV` (macroscopic `m^3` midpoint `-29.2 mV`), `tau_m = 1.5 ms`, `V_half,h = -65 mV`, `k_h = 6 mV`, `tau_h = 20 ms`, `g_bar_A = 7.0 nS` in KCs (`6.0 nS` in DNs), integrated via Rush-Larsen + exponential-Euler at `dt = 1.00 ms` (verified convergent against `dt = 0.25 ms` and `0.50 ms`).
3. **`cacophony` (`Dmca1A`, `Ca_V2`) Voltage-Gated Ca2+ Channel:**
   - Kawasaki et al. (2002, *J. Neurosci.* 22:5856–5863); Ryglewski et al. (2012, *J. Physiol.* 590:809–822).
   - HVA bouton channel `I_Ca = g_bar_Ca * m_Ca^2 * (E_Ca - V_bouton)` with `V_half = -18 mV`, `k = 6 mV`, `tau_m = 1.0 ms`, `E_Ca = +80 mV`, driven by `V_bouton` (`1.0 ms` axonal AP excursion to `+15 mV` -> `2.0 ms` reset at `-60 mV`), feeding intracellular `Ca2+` (`tau_Ca = 50 ms`) into `Ca2+/CaM -> Rutabaga AC1`.

## 2. Five Open-Loop Biophysical Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `gap_junctions` | **PASS** | `APL->DPM=3.38%`, `DPM->APL=3.38%`, `KCg-d=2.04%`, `KCab-p=1.18%` (KO `0.00%`) |
| 2. `shaker_ia` | **PASS** | `h_hyp=0.549` vs `h_rest=0.160`; 1st spike `WT_hyp=15.50 ms` vs `KO=13.50 ms`; burst `WT=1` vs `KO=2` |
| 3. `cacophony_ca` | **PASS** | `Ca(-55)=0.0002` -> `Ca(0)=16.991`; fwd AP `dw=-0.1982` vs `cac` KO `-0.0319` (`100.0%` pairing LTD cut); `5.59x` PKA order |
| 4. `423kc_ion_gap_stability` | **PASS** | `KCg-d=0.51 Hz`, `KCab-p=5.05 Hz`, `0` post-stim spikes, decode `423-KC=100.00%`, `V in [-77.2334, -37.6226]` |
| 5. `zero_spontaneous` | **PASS** | 5 s blank: `0` presses; steady stripe (`t>=0.5 s`): `0` presses; `V in [-71.649, -8.473]` |

## 3. Closed-Loop Benchmark vs Baseline `level5_unified_bio.py` (Single-Pass `singles_train + practice`)

| Task | Arm | Baseline Dev (`7201–7203`) Acc / Exact | **Upgrade B Dev (`7201–7203`) Acc / Exact** | Dev Utility (Base -> UpgB) |
|---|---|---:|---:|---:|
| `singles` | `initial` | 20.24% / 12.25% | **18.70% / 12.33%** | -0.491 -> -0.516 |
| `singles` | `trained` | 39.26% / 24.92% | **39.17% / 19.75%** | -0.135 -> -0.142 |
| `singles` | `rotated` | 21.53% / 4.83% | **27.47% / 7.33%** | -0.550 -> -0.428 |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | -1.000 -> -1.000 |
| `chords` | `initial` | 26.39% / 12.00% | **24.64% / 12.00%** | -0.368 -> -0.411 |
| `chords` | `trained` | 39.68% / 9.50% | **39.03% / 10.00%** | -0.114 -> -0.113 |
| `chords` | `rotated` | 36.62% / 4.17% | **37.87% / 3.50%** | -0.204 -> -0.181 |
| `chords` | `visual_off` | 0.01% / 0.00% | **0.00% / 0.00%** | -0.999 -> -1.000 |
| `chords_post` | `trained` | 36.99% / 12.00% | **38.05% / 11.33%** | -0.163 -> -0.155 |
| `chords_post` | `rotated` | 33.80% / 4.83% | **32.67% / 5.67%** | -0.247 -> -0.280 |
| `chords_post` | `visual_off` | 0.08% / 0.00% | **0.00% / 0.00%** | -0.998 -> -1.000 |
| `song` | `initial` | 29.20% / 11.41% | **27.90% / 11.05%** | -0.292 -> -0.332 |
| `song` | `av_sync` | 42.95% / 18.48% | **41.12% / 16.12%** | -0.022 -> -0.066 |
| `song` | `av_shifted_187ms` | 42.73% / 18.66% | **41.52% / 16.67%** | -0.028 -> -0.057 |
| `song` | `rotated` | 29.76% / 8.33% | **29.42% / 6.88%** | -0.343 -> -0.341 |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | -1.000 -> -1.000 |

## 4. Seed `7201` Upgrade B Knockouts (`compartment_da`)

| Condition | Singles Acc / Exact | Chords Post Acc / Exact | Song (`av_sync`) Acc / Exact | Song Utility |
|---|---:|---:|---:|---:|
| `intact` | 41.42% / 27.50% | 38.39% / 14.50% | **38.36% / 17.39%** | -0.108 |
| `no_gap_junctions` | 41.15% / 28.00% | 39.48% / 11.50% | **40.41% / 19.57%** | -0.094 |
| `no_shaker_ia` | 41.13% / 27.25% | 39.33% / 18.00% | **40.00% / 20.11%** | -0.100 |
| `no_cacophony_ca` | 19.38% / 13.00% | 23.52% / 9.50% | **29.14% / 14.67%** | -0.302 |

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_ion_gap_channels --gates-only
.\.venv\Scripts\python.exe -m pytest tests/test_level5_ion_gap_channels.py -q
```

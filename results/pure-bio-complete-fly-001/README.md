# Pure-Biology Complete Digital Fly (`pure-bio-complete-fly-001`, `140,843` Neurons)

[Summary JSON](summary.json) · [Implementation](../../synapses/pure_bio_complete_fly.py) · [Tests](../../tests/test_pure_bio_complete_fly.py)

Eliminates **ALL FOUR final biological shortcuts (`P1-1`, `P1-7`, `P0-5`, `P1-2`)** simultaneously inside the complete `140,843`-neuron Digital *Drosophila* nervous system (`201` core COBA optic cells [`205` compartments with true OFF `Tm9`, true ON `Mi4`, physiological `20 ms` `VS`] + `139,248` FlyWire FAFB v783 GPU brain [+ `8` COBA spiking central-brain hold/extensor DNs] + `1,394` unmodified Janelia `MANC v1.2.3` VNC + free-standing `compliant` 2-DoF 3D MuJoCo legs + all `4,546` live multi-sensory afferents) on RTX 3080 (`use_cuda_graph=True` bit-exact):

1. **`P1-1` — Non-Spiking Graded-Potential `APL_L/R` & `DPM_L/R`:** `apl_spikes == 0`, `dpm_spikes == 0` exact; continuous graded `V_APL` drives GABAergic inhibition across all `5,574` real FlyWire `APL -> post` edges; continuous graded `V_DPM` drives `5-HT` modulation and `3,165` real FlyWire `DPM -> post` edges.
2. **`P1-7` — Live Native Fast `5 ms` `17-MBON -> DN` + Slow Metabotropic + `t_ref_dn = 3.0 ms` + Split `BK (3 ms)` / `dSK (25 ms)` AHP:** `100%` of native `5 ms` FlyWire `17-MBON -> DN` edges remain LIVE alongside slow `mAChR-A`/`GABA_B`, physiological `3.0 ms` absolute refractory (down from `14.0 ms`), split `slowpoke` BK fAHP (`3.0 ms`) + `dSK` mAHP (`25.0 ms`), and strict Dale's Law non-negative `KC -> MBON` CSR (`gi_from_kc == 0.0`).
3. **`P0-5` — ZERO Direct Optic-Lobe -> VNC Bypass (`5 ms` Cervical Neck Delay via Spiking DNs):** `direct_optic_to_vnc_bypass == False`; `Mi4 -> LC10` bar-hold and `L2 -> Tm1` OFF-release are encoded by `8` real `COBA` spiking central-brain DNs (`4 DN_hold + 4 DN_ext`, `V_rest = -52 mV, V_th = -45 mV, t_ref = 3.0 ms`) transmitted strictly across a `5 ms` cervical neck buffer.
4. **`P1-2` — `100%` Motor-Neuron-Only (`MN`-Only, `0` Interneurons at NMJ) Actuation in `MANC v1.2.3`:** `n_in_at_nmj == 0` exact; muscle NMJ reads strictly from real `MANC` `Ti_flex`/`Ti_pt_dep` MNs (`17, 14, 17, 13` per leg) and `Ti_ext` MNs (`2, 2, 2, 2` per leg), recruited strictly through real `MANC` premotor INs -> real `MANC` `IN -> MN` EM synapses with ALL `11,681` L↔R commissural & `5,443` T1↔T2 tripod edges intact!

> [!NOTE]
> **Scope Note:** All **5 / 5 Pure-Biology biophysical gates** and the closed-loop `04_cc_omega` (`3.23★`) smoke probe are verified live on the RTX 3080 below. The full multi-map `--run-study` benchmark sweep was skipped per user request (`--run-study` remains available in `synapses/pure_bio_complete_fly.py`).

## 1. All 5 Mandatory Pure-Biology Biophysical Gates (`5/5 PASS`, `140,843` Neurons)

| # | Biophysical Gate | Audit Item | Result | Verified Quantitative Proof |
|---|---|---|:---:|---|
| 1 | `graded_nonspiking_apl_dpm` | `P1-1` | **PASS** | `apl_spikes=0`, `dpm_spikes=0`, `V_APL`: `-36.128 -> -35.172 mV` (`5,574` real FlyWire edges), `KC_olf` suppressed `1.744 -> 0.887 Hz`, `all_139k_neurons_bit_exact=True` (`max_diff=0`) |
| 2 | `native_fast_plus_slow_mbon_dn_and_3ms_ref` | `P1-7` | **PASS** | `native_fast_mbon_edges_intact=True` (`12` edges, sum=`1206.0`), `t_ref_dn=[3.0, 3.0, 3.0, 3.0] ms`, split `BK 3ms` (`0.36788`) + `dSK 25ms` (`0.36788`), `gi_from_kc=0.0`, `pure_bio_l5` transplant `>50Hz=0/1303` |
| 3 | `zero_optic_vnc_bypass_5ms_neck_delay` | `P0-5` | **PASS** | `direct_optic_to_vnc_bypass=False`, `neck_delay_ms=5`, frame `t` VNC `dV=0.0 mV` & `dCtrl=0.0` (EXACT ZERO!), frame `t+1` (`+5 ms`) VNC `dV=16.3491 mV`, unprimed tonic downs=`0` |
| 4 | `pure_mn_only_nmj` | `P1-2` | **PASS** | **`n_in_at_nmj=0`** (`Ti_flex MNs=[17, 14, 17, 13]`, `Ti_ext MNs=[2, 2, 2, 2]`), `5s rest=0`, `10 Hz` taps=`[10, 10, 10, 9]` (`0` cross-leg false taps `[0, 0, 0, 0]`), `L<->R=11,681` & `T1<->T2=5,443` intact |
| 5 | `full_5level_pure_bio_rest_gate` | All 4 | **PASS** | Dark teth/comp downs=`0/0`, 5-level live rest downs=`0` (`[0, 0, 0, 0]`), `0/1,303` DNs `>50 Hz` (`max=35.2 Hz`), `apl_spikes=0`, `V_APL=[-38.861, -30.161] mV`, `V=[-74.96, -15.96] mV`, `1.46x` RT |

## 2. Closed-Loop `04_cc_omega` (`3.23★`) Smoke Probe (`compliant` 2-DoF, ALL 5 Senses Live, Zero Re-Training)

| Condition | Lazer Acc | Exact Keys | Tap Acc | LN Head Acc | LN Hold Cov | Max Combo | Misses | `APL_sp` | `n_in_at_nmj` | `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior `unified-complete-fly-001` (`140,827`, 4 shortcuts) | 97.56% | 95.25% | — | — | 93.88% | 392 | 17 | ~32 Hz | 246 | 0/1303 |
| **Pure-Bio (`140,843`, `cns_winner` Dale CSR, ALL 4 fixed)** | **60.31%** | 62.88% | 79.43% | 76.63% | 74.31% | 31 | 255 | `0` | `0` | `0/1303` |
| Pure-Bio (`140,843`, `pure_bio_l5` transplant `wf,ws>=0`) | **56.75%** | 58.81% | 73.55% | 72.80% | 70.97% | 35 | 304 | `0` | `0` | `0/1303` |
| Pure-Bio Control (`140,843`, Naive `w=None`) | **49.50%** | 47.29% | 63.37% | 63.59% | 61.46% | 14 | 413 | `0` | `0` | `0/1303` |

## 3. Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.pure_bio_complete_fly --verify
.\.venv\Scripts\python.exe -m pytest tests/test_pure_bio_complete_fly.py -v
```

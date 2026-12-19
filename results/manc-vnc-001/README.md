# Literal `MANC v1.2.3` Ventral Nerve Cord (`manc-vnc-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](manc_v12_leg_connectome.npz) · [Implementation](../../synapses/manc_v12_vnc.py) · [Tests](../../tests/test_manc_v12_vnc.py)

Replaces the 20-neuron stylized `COBA` VNC in `level5_unified_bio.py` with a **1,394-neuron 100% conductance-based (`COBA`, 1 ms) Janelia FlyEM `MANC v1.2.3`** VNC sub-connectome (`https://pdb.virtualflybrain.org/db/neo4j/tx/commit`, dataset `Takemura2023a`, 23,665 total VNC neurons) using uniform global synaptic conductance scaling (**zero per-neuron hand-tuned weights**).

## 1. Exact MANC v1.2.3 Connectome Census (`manc_v12_leg_connectome.npz`)

- **Extracted VNC Graph (`1,394` neurons, `56,023` directed `synapsed_to` edges; `31,145` excitatory + `22,353` inhibitory CSR edges):**
  - **`8` Descending Neurons (`DNs`):** `DNa02_L/R`, `DNa03_L/R`, `DNg13_L/R`, `DNp42_L/R` (all `acetylcholine`).
  - **`796` VNC Interneurons (`INs`):** `ACh=389`, `GABA=232`, `Glu=135` (plus dual-NT `38`, UNK `2`); neuromeres `T1=373`, `T2=353`, `T3=36`, `Abd=34`.
  - **Ipsilateral vs Commissural / Inter-Leg IN Connectivity:** `IN->IN` = `32,296` edges (`480,750` syn), of which **`11,681` edges (`168,084` syn) cross `L <-> R`** and **`5,443` edges (`79,885` syn) cross `T1 <-> T2`**; `IN->MN` = `7,434` edges (`115,572` syn), of which **`1,850` (`18,577` syn) cross `L <-> R`** (`56` INs synapse onto BOTH L and R MNs).
  - **`265` Identified `T1` & `T2` Leg MNs:** `T1_L=72`, `T1_R=72`, `T2_L=60`, `T2_R=61` (`primary=36`, `secondary=176`, `unspec=53`; muscles: `Ti_flex=53`, `Ti_ext=8`, `Tr=66`, `Cx=38`, `Fe=26`, `Ta=30`, `Ti_pt_dep=8`, `Other=36`).
  - **`204` `T1`/`T2` `FeCO` & Campaniform Sensilla -> VNC `IN` -> `121` Ascending Neurons (`ANs`):** `FeCO_club=101`, `FeCO_claw=59`, `FeCO_hook=38`, `CS_trochanter=6` (`SN->IN=37,460` syn, `IN->AN=46,211` syn, direct `SN->AN=10,045` syn).

## 2. Honest `MANC v1.2.3` Anatomy Check for Our 4 Playing DNs

| Brain Key | DN (`MANC ID`, Type) | 1-Hop Targets / Syn | 1-Hop MN Syn (`T1/T2/T3/Wing/Abd`) | Top 2-Hop Excitatory MN Neuromeres (`sum w1*w2`) | Biological Interpretation |
|---|---|---:|---|---|---|
| `L1 (J)` | `DNp42_L` (`11136`, `DNxn076_CvC_L`) | 642 / 8,123 | none | Wing_L:429,972, Wing_R:367,322, T3_R:82,201, Abd_R:63,496 | 0 direct MNs; overwhelmingly bilateral `Wing` + `AN` + `T3`, weak `T1/T2` leg MNs (backing-up/escape & wing-posture coordination) |
| `L2 (D)` | `DNg13_L` (`11048`, `DNxl005_CvC_L`) | 392 / 6,444 | T1_L:58, Abd_L:6, T2_L:3, T3_L:3 | T1_L:201,391, T3_R:119,916, Abd_R:98,794, T2_L:67,796 | Strong ipsilateral `T1_L` & `T2_L` leg MNs + contralateral `T1_R`/`T3_R` steering coordination |
| `R1 (K)` | `DNa03_R` (`26462`, `DNit001_CvC_R`) | 69 / 628 | Abd_R:12, Wing_R:2 | Wing_R:22,849, T1_R:5,469, Wing_L:5,230, Neck:4,058 | ~11x fewer synapses (`628`); `IntTct`/wing/neck steering + weak `T1_R` (`DNa03` drives `DNa02` in brain LAL [301 syn]) |
| `R2 (F)` | `DNa02_R` (`10118`, `DNxl002_CvC_R`) | 355 / 6,812 | T3_R:345, T1_R:219, Abd_R:141, T2_R:114 | T3_R:128,141, T1_R:119,165, Neck:84,368, Abd_R:61,691 | Massive direct + 2-hop ipsilateral `T1_R/T2_R/T3_R` leg MNs + commissural `T2_L/T3_L` |

## 3. Seven Open-Loop Biophysical Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| 1. `zero_spontaneous_rest` | **PASS** | `0` rest presses, `0` IN/AN/flexor spikes, `Ti_ext = 9.50 Hz`, `V in [-59.276, -45.004] mV` |
| 2. `single_pulse_latency_hold` | **PASS** | Selective ensemble lat=`[20, 20, 20, 20] ms`, hold=`[65, 65, 55, 55] ms` (no-ext=`[70, 75, 65, 65] ms`) |
| 3. `sustained_500ms_hold` | **PASS** | 500 ms@60 Hz continuous holds: `{'DNp42_L': 550, 'DNg13_L': 550, 'DNa03_R': 545, 'DNa02_R': 540}` ms |
| 4. `frequency_ceiling` | **PASS** | 10 Hz taps: `{'DNp42_L': 10, 'DNg13_L': 10, 'DNa03_R': 10, 'DNa02_R': 10}` vs 16 Hz taps: `{'DNp42_L': 1, 'DNg13_L': 1, 'DNa03_R': 11, 'DNa02_R': 14}` (fused holds up to `1050 ms`) |
| 5. `commissural_crosstalk` | **PASS** | `DNg13_L` contralateral `R` `IN+MN` spikes: intact **`304`** -> cross-LR ablated **`12`** (MN `1->0`) |
| 6. `feco_to_an_recruitment` | **PASS** | Active flexion (`2765` FeCO/CS sp): `AN` spikes `538` intact vs `499` FeCO-ablated (`+39` AN spikes) |
| 7. `zero_runaway` | **PASS** | 500 ms@100 Hz tetanus final-100ms non-extensor spikes = `{'DNp42_L': 0, 'DNg13_L': 0, 'DNa03_R': 0, 'DNa02_R': 0}`, `V in [-69.853, -44.505] mV` |

## 4. Apples-to-Apples Dev 3-Seed (`7201–7203`) Benchmark (Identical Level 5 DN Spikes, Zero Brain Retraining)

| Phase | Arm | `stylized_coba_20` Acc / Exact | `manc_literal_mn` Acc / Exact | `manc_selective_ensemble` Acc / Exact |
|---|---|---:|---:|---:|
| `singles` | `trained` | 39.26% / 24.92% | 20.51% / 1.42% | **39.36% / 25.00%** |
| `singles` | `rotated` | 21.53% / 4.83% | 36.85% / 12.92% | **21.70% / 4.92%** |
| `singles` | `visual_off` | 0.00% / 0.00% | 0.00% / 0.00% | **0.00% / 0.00%** |
| `chords_post` | `trained` | 36.99% / 12.00% | 28.73% / 13.83% | **37.51% / 12.17%** |
| `chords_post` | `rotated` | 33.80% / 4.83% | 34.61% / 14.00% | **34.04% / 4.67%** |
| `chords_post` | `visual_off` | 0.08% / 0.00% | 0.00% / 0.00% | **0.08% / 0.00%** |
| `song` | `av_sync` | 42.95% / 18.48% | 26.10% / 3.44% | **42.97% / 19.02%** |
| `song` | `rotated` | 29.76% / 8.33% | 37.83% / 15.40% | **29.78% / 8.51%** |
| `song` | `visual_off` | 0.00% / 0.00% | 0.00% / 0.00% | **0.00% / 0.00%** |

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.manc_v12_vnc --verify
.\.venv\Scripts\python.exe -m pytest tests/test_manc_v12_vnc.py -q
```

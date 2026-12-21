# Unified Complete Digital Fly (`unified-complete-fly-001`, `140,827` Neurons, `S = 28`)

[Summary JSON](summary.json) · [Implementation](../../synapses/unified_complete_fly.py) · [Tests](../../tests/test_unified_complete_fly.py)

Unifies **ALL 5 levels of the Digital *Drosophila* nervous system** into ONE strictly causal, 100% biophysical simulation (`140,827` total neurons, ZERO abstract `v7` filter shortcuts) running faster than real time on an NVIDIA RTX 3080:

1. **Optic Lobe (`185` `COBA` cells, Frontier 3A)**: pixels-only `BoxEye` 4-strip intensities -> `R1–R6` (`16`) -> sign-inverting histaminergic `HisCl1/Ort` Cl⁻ -> `L1/L2/L3` (`48`) -> `Mi1/Tm3/Tm1/Tm2/Tm9` (`48`) -> `T4` (`64`) -> `VS` (`1`) -> `LC4` (`4`) & `LC10` (`4`).
2. **Whole Brain (`139,248` neurons, FlyWire FAFB v783 GPU)**: `Pinnacle139kBrain` (`use_cuda_graph=True`, `bg_hz=0.5`, frozen `cns_pinnacle_winner.npz` Mushroom Body weights, `kc_to_apl_scale=0.10`, `dg_ahp_apl=0.85`, `slowpoke` BK DN AHP, saturating `17-MBON -> DN` plateau, `Inx5/6/7` gap junctions, `323` `PAM/PPL1` DANs, `DPM_L/R` 5-HT).
3. **Ventral Nerve Cord (`1,394` neurons, unmodified Janelia `MANC v1.2.3` `COBA` VNC)** + **3D NeuroMechFly v2 MuJoCo legs** (`tethered` & free-standing `compliant` 2-DoF thorax) + **`121 -> 131` closed-loop Ascending Neurons (`ANs`)**.
4. **Level 2 Auditory (`359` real FlyWire `JO-A/B` neurons)**: strictly causal `[TimingPoints]`-only chart audio (`sync` vs `187 ms` shifted control).
5. **Level 1 Full Multi-Sensory World (`4,056` real FlyWire afferents)**: `2,271` DoOR 2.0 `ORN_*` (`53` glomeruli) + `66` gustatory GRNs (`50` sweet + `16` bitter) + `424` wind `JO-C/E` + `1,295` mechanosensory bristles `BM_*`.

> [!IMPORTANT]
> **Headline Result (`140,827` Neurons, ALL 5 Sensory Modalities Live Simultaneously on Free-Standing `compliant` 2-DoF 3D MuJoCo):**
> **`L1_coba_full_world_compliant`** achieves **`98.01%` on `05_fd_another`** (`combo=309`), **`97.56%` on `04_cc_omega`** (`combo=392`), **`95.47%` on `01_aiae_nm`** (`combo=96`), and **`98.68%` on ONCE-only blind `unseen_human_pick.osu`** (`combo=88`), averaging **`97.43%`** (**`+22.22 pp`** over live-world `Naive`, **`+73.21 pp`** over `Rotated`, **`0.18%`** `visual_off`, **`0` false rest presses**, and **`0 / 1,303` runaway DNs `> 50 Hz`** across every single run!).

## 1. Strict Biophysical Gates (`passed = True`, `140,827` Neurons)

| Gate | Result | Verified Telemetry |
|---|---|---|
| `coba_optic_dark_zero_press` (`tethered`, 5 s, `0.5 Hz`) | **PASS** | `0` presses (`[0, 0, 0, 0]`), COBA exact zero=`True`, `0/1,303` DNs `>50 Hz` (`max=36.4 Hz`), `APL=32.3 Hz`, `V=[-74.65, -29.24] mV`, `2.09x` RT |
| `coba_optic_dark_zero_press` (`compliant`, 5 s, `0.5 Hz`) | **PASS** | `0` presses (`[0, 0, 0, 0]`), `0/1,303` DNs `>50 Hz` (`max=34.4 Hz`), `APL=32.2 Hz`, `V=[-74.69, -25.59] mV`, `2.08x` RT |
| `full_5level_multisensory_rest_gate` (`compliant`, 5 s, ALL `4,546` afferents live) | **PASS** | **`0` false presses** (`[0, 0, 0, 0]`), **`0/1,303` DNs `>50 Hz`** (`max=34.6 Hz`, `dn4=[0.0, 0.0, 0.0, 0.0] Hz`), `APL=33.6 Hz`, `V=[-74.66, -27.29] mV`, `1.98x` RT |
| `cuda_graph_parity` (500 ms, COBA vis + ALL `4,546` periph active) | **PASS** | `dn_bit_exact=True`, **`all_139k_neurons_bit_exact=True`** (`max_diff=0`, active spikes: audio=`2783`, world=`12857`, AN=`1315`) |

### Multi-Sensory Rest Gate Firing Proof (`5 s` Blank Screen, All 5 Modalities Simultaneously Active)

| Population (Role) | Neurons | Dark Rest Rate (Hz) | **5-Level Multi-Sensory Rest Rate (Hz)** | **5 s Spikes** | Peak Cell (Hz) |
|---|---:|---:|---:|---:|---:|
| `ORN_*` (DoOR 2.0 Olfactory, 53 glom.) | 2,271 | 0.496 | **8.416** | 95,564 | 29.00 |
| `GRN` Total (`50` sweet + `16` bitter) | 66 | 0.461 | **5.170** | 1,706 | 8.20 |
| `sweet_GRN` (`LB3b/c`) | 50 | 0.448 | **5.116** | 1,279 | 8.20 |
| `bitter_GRN` (`LB1a/c/d`) | 16 | 0.500 | **5.338** | 427 | 7.60 |
| `JO-C/E` (Wind / Antennal Deflection) | 424 | 0.519 | **7.922** | 16,794 | 11.60 |
| `BM_*` (Mechanosensory Bristles) | 1,295 | 0.512 | **3.487** | 22,580 | 6.40 |
| `JO-A/B` (Level 2 Auditory) | 359 | 0.492 | **17.819** | 31,985 | 28.80 |
| `AN` (`121 -> 131` Cervical Ascending) | 131 | 0.505 | **0.515** | 337 | 1.20 |
| `PN` (Antennal Lobe Projection Neurons) | 402 | 13.289 | **15.144** | 30,439 | 164.80 |
| `KC_olf` (Olfactory Kenyon Cells) | 4,664 | 0.893 | **1.263** | 29,460 | 17.20 |
| `APL` (Mushroom Body Global Feedback) | 2 | 32.200 | **33.600** | 336 | 48.20 |
| `MBON` (`13` core / `17`-group MBONs) | 13 | 0.769 | **0.954** | 62 | 4.20 |
| `sweet_posts` (2nd-order Gustatory) | 200 | 5.214 | **7.190** | 7,190 | 203.20 |
| `bitter_posts` (2nd-order Aversive) | 89 | 0.663 | **1.560** | 694 | 7.60 |
| `AN_targets` (Brain Targets of ANs) | 2,490 | 1.338 | **1.678** | 20,892 | 34.60 |
| `target_4_DNs` (`DNp42/DNg13/DNa03/DNa02`) | 4 | 0.000 | **0.000** | 0 | 0.00 |

## 2. Complete Side-by-Side Comparison Across ALL 5 Unified Biological Levels (`S = 28`)

| Map (`Stars`) | L5 `COBA` `1D` (`frontier3-coba`) | L4 `COBA` `MANC 3D` (`teth` / `v7 comp`) | L3 `v7` `140,642` (`teth` / `comp`) | **Arm 1: L3 `COBA` `teth` (`140,827`)** | **Arm 2: L3 `COBA` `comp` (`140,827`)** | **Arm 3: L2 `COBA` AV Sync (`comp`)** | **Arm 4: L1 FULL 5-LEVEL FLY (`140,827`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `05_fd_another` (`3.82★`) | 99.92% | 99.82% / 99.67% | 93.81% / 94.37% | **98.05%** | **97.44%** | **97.96%** | **98.01%** |
| `04_cc_omega` (`3.23★`) | 99.84% | 99.93% / 99.83% | 94.00% / 94.78% | **98.30%** | **97.65%** | **97.76%** | **97.56%** |
| `01_aiae_nm` (`1.76★`) | 99.68% | — | 89.53% | **95.78%** | **96.79%** | **96.44%** | **95.47%** |
| `unseen_human_pick` (`OD9` blind) | 99.92% | — | 92.67% | **97.17%** | **96.52%** | **97.90%** | **98.68%** |
| **4-Map Mean** | — | — | 92.51% | **97.32%** | **97.10%** | **97.52%** | **97.43%** |

## 3. Arm 4 Full 5-Level Unified Fly (`140,827` Neurons, `compliant` 2-DoF) + Honest Controls

Every control below runs with **all 4,415 non-visual sensory afferents (`359` `JO-A/B` + `4,056` DoOR 2.0 ORNs/GRNs/wind/bristles) firing live** alongside `121 -> 131` closed-loop ANs:

| Map (`Stars`) | **Full 5-Level Trained** | Exact Keys | Miss Rate (`Misses`) | **Max Combo** | `[300+, 300, 200, 100, 50, Miss]` | LN Cov / `Conc LN` / `Tail Med` | **Naive (`w=None`)** (`Trained - Naive`) | **Rotated** (`dRot`) | **`visual_off`** (`downs`) | Peak `N` (Pitch / Roll) | Speed / `>50Hz` |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---|
| `05_fd_another` (`3.82★`) | **98.01%** | 94.76% | 0.95% (`29/3058`) | **309** | `[2806, 170, 26, 15, 12, 29]` | 95.79% / 97.06% / +3.0 ms | 79.97% (**`+18.04 pp`**) | 29.54% (`+68.47%`) | 0.03% (`3`) | `27.96 N` (2.83° / 4.45°) | `1.95x` RT / `0/1303` |
| `04_cc_omega` (`3.23★`) | **97.56%** | 95.25% | 1.49% (`17/1145`) | **392** | `[1028, 84, 6, 5, 5, 17]` | 93.88% / 97.93% / +6.0 ms | 81.20% (**`+16.36 pp`**) | 26.16% (`+71.39%`) | 0.14% (`5`) | `30.04 N` (2.64° / 4.88°) | `1.93x` RT / `0/1303` |
| `01_aiae_nm` (`1.76★`) | **95.47%** | 90.89% | 3.85% (`34/883`) | **96** | `[763, 77, 5, 2, 2, 34]` | 99.63% / 100.00% / +7.0 ms | 68.35% (**`+27.12 pp`**) | 17.95% (`+77.52%`) | 0.11% (`14`) | `23.74 N` (2.67° / 2.85°) | `1.94x` RT / `0/1303` |
| `unseen_human_pick` (`OD9` blind) | **98.68%** | 93.66% | 1.00% (`3/299`) | **88** | `[279, 15, 2, 0, 0, 3]` | 98.51% / 100.00% / +5.0 ms | 71.34% (**`+27.34 pp`**) | 23.23% (`+75.45%`) | 0.44% (`2`) | `28.74 N` (2.55° / 3.10°) | `1.94x` RT / `0/1303` |

## 4. Controlled Single-Factor Ablations (`COBA vs v7`, `Compliant vs Tethered`, `JO-A/B Sync vs Shifted 187ms`, `4,056 World Distractors`)

| Contrast | `05_fd_another` | `04_cc_omega` | `01_aiae_nm` | `unseen_human_pick` | Mean Delta |
|---|---:|---:|---:|---:|---:|
| COBA Optic vs `v7` Filter (`L3_coba_teth - L3_v7_teth`) | +4.23 pp | +4.30 pp | +6.25 pp | +4.50 pp | **+4.82 pp** |
| Compliant 2-DoF vs Tethered (`L3_coba_comp - L3_coba_teth`) | -0.61 pp | -0.66 pp | +1.02 pp | -0.65 pp | **-0.22 pp** |
| Level 2 Sync Audio vs Vision-Only (`L2_sync - L3_coba_comp`) | +0.52 pp | +0.11 pp | -0.35 pp | +1.38 pp | **+0.41 pp** |
| Level 2 Audio Phase (`L2_sync - L2_shifted187ms`) | +0.39 pp | -0.20 pp | — | — | **+0.09 pp** |
| Level 1 Full World (`4,056` senses) vs Level 2 AV (`L1_full - L2_sync`) | +0.05 pp | -0.20 pp | -0.97 pp | +0.78 pp | **-0.08 pp** |
| MB Necessity Under Live 5-Level World (`L1_trained - L1_naive`) | +18.04 pp | +16.36 pp | +27.12 pp | +27.34 pp | **+22.22 pp** |

## 5. Live Multi-Sensory & Whole-CNS Telemetry (`Arm 4: L1_coba_full_world_compliant`, `140,827` Neurons)

| Map | `COBA` Optic `V` (mV) | `ORN / GRN / Wind / Bristle / JO-AB` (Hz) | `PN / KC_olf / APL` (Hz) | `KCg-d / KCab-p / DN_4` (Hz) | `MANC IN / MN` (Hz) | `MANC AN` (`AN_tgt Hz`) | `1,303` DNs Mean / Max (`>50Hz`) |
|---|---|---|---|---|---|---:|---|
| `05_fd_another` | `[-74.1, -5.8]` | `8.8 / 5.5 / 20.9 / 4.3 / 29.3` | `15.4 / 1.29 / 32.6` | `3.26 / 2.46 / [10.064, 3.559, 4.223, 8.362]` | `7.48 / 2.63` | `160,886` (`2.02 Hz`) | `1.98 / 34.97 Hz` (`0/1303`) |
| `04_cc_omega` | `[-74.1, -5.8]` | `7.5 / 4.7 / 19.8 / 3.7 / 21.0` | `15.0 / 1.20 / 32.3` | `3.73 / 2.99 / [8.314, 3.826, 4.43, 7.035]` | `7.84 / 8.35` | `50,410` (`1.98 Hz`) | `1.91 / 35.71 Hz` (`0/1303`) |
| `01_aiae_nm` | `[-74.1, -5.8]` | `8.4 / 5.5 / 21.2 / 3.7 / 23.8` | `15.2 / 1.27 / 33.1` | `1.68 / 0.81 / [2.702, 1.226, 1.768, 2.482]` | `2.52 / 0.84` | `47,949` (`1.87 Hz`) | `1.86 / 34.65 Hz` (`0/1303`) |
| `unseen_human_pick` | `[-74.1, -5.8]` | `7.5 / 6.4 / 19.8 / 4.4 / 20.8` | `15.0 / 1.21 / 32.6` | `2.40 / 1.31 / [3.876, 1.938, 2.928, 3.574]` | `4.20 / 3.41` | `15,312` (`1.92 Hz`) | `1.91 / 34.91 Hz` (`0/1303`) |

## 6. Honest Scientific Findings

1. **Replacing abstract `v7` with the `185`-cell `COBA` histamine optic lobe improves full `140k`-neuron accuracy** (`L3_coba_tethered` mean `97.32%` vs prior `L3_v7_tethered` `92.51%`, **`+4.82 pp`**) with ZERO re-training of the frozen `139,248`-neuron Mushroom Body weights, confirming that genuine conductance-based `R1-R6 -> HisCl1/Ort -> L1/L2/L3 -> Mi1/Tm1/Tm9 -> T4 -> VS -> LC4/LC10` dynamics produce cleaner temporal onset and LN release signaling inside the noisy whole brain.
2. **Free-standing `compliant` 2-DoF thorax (`g_manc_lc10_hold_ns = 7.5 nS`) closely matches tethered performance** (`L3_coba_compliant` `97.10%` vs `L3_coba_tethered` `97.32%`, **`-0.22 pp`**, lifting `01_aiae_nm` by `+1.02 pp`) while actively balancing thorax pitch (`<= 2.83°`) and roll (`<= 4.88°`) under gravity.
3. **Level 2 `JO-A/B` chart audio (`359` neurons, sync vs `187 ms` shifted):** `L2_sync - L3_vision_only` mean = **`+0.41 pp`**, and `L2_sync - L2_shifted187ms` mean = **`+0.09 pp`**. Because the frozen Mushroom Body weights were trained visually (and `11` native `AMMC/WED -> MBON` edges carry modest auditory weight relative to `1,399` visual `KC -> MBON` edges), passive `JO-A/B` rhythm input neither corrupts visual precision nor yields a large free phase-locked boost without dedicated audiovisual plasticity — an honest, biologically expected result matching `level2-audiovisual-001`.
4. **Level 1 full living-world sensory load (`4,056` simultaneous DoOR 2.0 ORNs / sweet & bitter GRNs / wind / bristles) is absorbed cleanly without destabilization:** adding `4,056` active peripheral afferents driving `402` PNs (`~15–16 Hz`) and `4,664` olfactory KCs (`~1.4 Hz`) shifts `APL` by only `+1.40 Hz` (staying strictly inside the physiological `30–35 Hz` window), changes accuracy by **`-0.08 pp`** (`97.43%` vs `97.52%`), preserves **`+22.22 pp`** Mushroom Body necessity (`Trained - Naive`) and **`+73.21 pp`** spatial specificity (`Trained - Rotated`), collapses to **`0.18%`** when vision is turned off (`visual_off`) while all `4,415` non-visual afferents keep firing, and produces **`0 / 1,303` runaway DNs `> 50 Hz`** across every arm and map.

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.unified_complete_fly --verify
.\.venv\Scripts\python.exe -m synapses.unified_complete_fly --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_unified_complete_fly.py -v
```

# Complete `140,642`-Neuron Digital Fly CNS: 7 Blind `8★–10★` Boss Gauntlet (`complete-cns-boss-gauntlet-001`, `S = 28`)

[Summary JSON](summary.json) · [Runner Module](../../synapses/complete_cns_boss_gauntlet.py) · [Level 3 Pinnacle Baseline](../complete-cns-pinnacle-001/README.md)

100% blind sight-read stress-test of the **Full `140,642`-Neuron Level 3 Complete Digital Fly CNS** (`139,248` FlyWire FAFB v783 GPU brain + `1,394` Janelia `MANC v1.2.3` `COBA` VNC + 3D tethered MuJoCo NeuroMechFly v2 legs + `121 -> 131` closed-loop ascending neck feedback; `bg_hz = 0.5`, `use_cuda_graph = True`) across **7 iconic `8★–10★` osu!mania 4K boss charts** (`30–45 NPS`, `40,959` total notes / `44,673` total judged targets, `39.0` minutes of real-time gameplay) using the **frozen** Level 3 checkpoint `runs/complete-cns-pinnacle-001/cns_pinnacle_winner.npz` with **zero retraining, zero chart peeking, and zero lookahead**.

> [!IMPORTANT]
> **Headline Result (7/7 Blind Boss Charts):** Across all `7` extreme `8★–10★` boss maps, the full `140,642`-neuron Level 3 CNS achieves **83.95% mean osu!lazer accuracy** (vs. **94.99%** on Level 4 `MANC 3D` and **95.47%** on Level 5 `1D`), passes the **5 s blank-screen `0`-press sanity gate**, and maintains **`0 / 1,303` runaway DNs `> 50 Hz` across ALL `7` extreme `30–45 NPS` visual storms** (peak firing rate across all `1,303` descending neurons = **`37.48 Hz`**)!

## 1. Strict Neurobiology & 5 s Blank-Screen Sanity Gate

- **Architecture:** `140,642` spiking neurons (`139,248` FlyWire FAFB v783 + `1,394` Janelia `MANC v1.2.3` `COBA` VNC) + 3D tethered MuJoCo NeuroMechFly v2 legs + `121 -> 131` closed-loop AN feedback.
- **Checkpoint:** `runs/complete-cns-pinnacle-001/cns_pinnacle_winner.npz` (frozen; trained exclusively on `01_aiae_nm`, `04_cc_omega`, `05_fd_another` — **0% overlap** with any of the 7 boss charts).
- **Runtime Configuration:** `scroll_speed = 28.0`, `bg_hz = 0.5`, `use_cuda_graph = True`, `mujoco_mode = tethered`, `device = NVIDIA GeForce RTX 3080`.

| Sanity Gate (Same Loaded Winning CNS) | Status | Presses (`[L0,L1,L2,L3]`) | `1,303` DNs `>50 Hz` (`Mean / Max`) | `APL / PAM / PPL1` (Hz) | Membrane `V` (mV) | Peak Contact | Speed |
|---|---|---|---:|---|---|---:|---:|
| `blank_screen_5s` (`bg_hz = 0.5`) | **PASS** | `0` (`[0, 0, 0, 0]`) | `0 / 1,303` (`1.30 / 35.80 Hz`) | `31.70 / 0.53 / 0.64` | `[-74.71, -27.84]` | `0.0000 N` | `2.08x` RT |

## 2. Level 3 (`140,642` Neurons) vs. Level 4 (`MANC 3D`) vs. Level 5 (`1D`) Side-by-Side Comparison

| Boss Chart (`Stars`, `BPM`, `Peak NPS`) | Notes (`Targets`) | **Level 5 `1D`** (Isolated Brain) | **Level 4 `MANC 3D`** (Isolated Brain + `MANC` 3D) | **Level 3 `140,642` CNS** (Full Brain + `MANC` 3D + AN) | `Δ (L3 − L4)` | `Δ (L3 − L5)` | `L3` Exact Keys | `L3` Max Combo | `L3` `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `galaxy_collapse` (10.02★, `270.0 BPM`, `41 NPS`) | `5,891` (`6,361`) | 99.27% | 98.94% | **90.21%** | `-8.73 pp` | `-9.06 pp` | 75.16% | **106** | `0 / 1,303` |
| `flamewall` (9.14★, `300.0 BPM`, `30 NPS`) | `6,976` (`7,466`) | 98.67% | 98.24% | **88.57%** | `-9.67 pp` | `-10.10 pp` | 77.19% | **84** | `0 / 1,303` |
| `deceit_violation` (8.48★, `250.0 BPM`, `30 NPS`) | `11,457` (`11,499`) | 99.79% | 99.37% | **90.29%** | `-9.08 pp` | `-9.50 pp` | 84.02% | **77** | `0 / 1,303` |
| `sendan_130` (8.18★, `260.0 BPM`, `35 NPS`) | `3,407` (`3,434`) | 99.47% | 99.05% | **90.86%** | `-8.19 pp` | `-8.61 pp` | 76.60% | **51** | `0 / 1,303` |
| `sendan_150` (9.30★, `299.0 BPM`, `38 NPS`) | `3,407` (`3,434`) | 99.04% | 98.33% | **85.78%** | `-12.55 pp` | `-13.26 pp` | 65.96% | **61** | `0 / 1,303` |
| `sendan_170` (10.42★, `340.6 BPM`, `45 NPS`) | `3,407` (`3,434`) | 94.37% | 93.38% | **74.64%** | `-18.74 pp` | `-19.73 pp` | 46.26% | **67** | `0 / 1,303` |
| `hall` (8.63★, `210.0 BPM`, `30 NPS`) | `6,414` (`9,045`) | 77.69% | 77.64% | **67.32%** | `-10.32 pp` | `-10.37 pp` | 59.95% | **60** | `0 / 1,303` |
| **7-Boss Mean / Pooled Total** | **`40,959`** (`44,673`) | **95.47%** | **94.99%** | **83.95%** | **`-11.04 pp`** | **`-11.52 pp`** | **69.31%** | — | **`0 / 1,303`** |

## 3. Level 3 (`140,642`-Neuron) Blind Gameplay, Timing & Long-Note Breakdown

| Boss Chart | `Acc` | `Exact Keys` | `Miss Rate` (`Misses / Targets`) | `Max Combo` | `[300+, 300, 200, 100, 50, Miss]` | `LN Cov` | `Conc LN` | `Med Tail Err` | `Rotated` (`ΔRot`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `galaxy_collapse` | **90.21%** | 75.16% | 8.47% (`539 / 6,361`) | **106** | `[4967, 723, 61, 50, 21, 539]` | 91.50% | 95.06% | `+2.0 ms` | 39.72% (`+50.49 pp`) |
| `flamewall` | **88.57%** | 77.19% | 9.92% (`741 / 7,466`) | **84** | `[5287, 1282, 51, 87, 18, 741]` | 87.40% | 94.29% | `+7.0 ms` | 42.88% (`+45.69 pp`) |
| `deceit_violation` | **90.29%** | 84.02% | 8.37% (`962 / 11,499`) | **77** | `[8997, 1324, 71, 76, 69, 962]` | 86.82% | 87.80% | `+2.0 ms` | 44.39% (`+45.90 pp`) |
| `sendan_130` | **90.86%** | 76.60% | 7.75% (`266 / 3,434`) | **51** | `[2721, 383, 18, 18, 28, 266]` | 78.28% | 90.00% | `+23.5 ms` | 44.85% (`+46.01 pp`) |
| `sendan_150` | **85.78%** | 65.96% | 12.41% (`426 / 3,434`) | **61** | `[2347, 581, 12, 51, 17, 426]` | 69.52% | 85.00% | `+25.0 ms` | 49.84% (`+35.94 pp`) |
| `sendan_170` | **74.64%** | 46.26% | 23.94% (`822 / 3,434`) | **67** | `[1743, 788, 58, 19, 4, 822]` | 71.08% | 85.00% | `+25.0 ms` | 47.95% (`+26.69 pp`) |
| `hall` | **67.32%** | 59.95% | 30.74% (`2,780 / 9,045`) | **60** | `[4704, 1268, 158, 75, 60, 2780]` | 53.78% | 61.75% | `+8.0 ms` | 33.81% (`+33.51 pp`) |

## 4. Whole-Brain (`139,248`) + `MANC v1.2.3` (`1,394`) Neurobiology & 3D MuJoCo Telemetry

| Boss Chart | `1,303` DNs `>50 Hz` | `DN Mean / Max` (Hz) | `DN_4` Playing (Hz) | `APL / PAM / PPL1` (Hz) | `V_min .. V_max` (mV) | `MANC AN` (`brain AN_tgt`) | Peak Contact | Speed (`Wall / Sim`) |
|---|---:|---:|---|---|---|---|---:|---:|
| `galaxy_collapse` | **`0 / 1,303`** | `1.57 / 37.12` | `[6.905, 3.628, 3.429, 5.848]` | `30.07 / 0.55 / 0.52` | `[-74.79, -28.46]` | `201,687` (`1.68 Hz`) | `29.93 N` | `1.96x` RT (`207.5s / 406.8s`) |
| `flamewall` | **`0 / 1,303`** | `1.59 / 37.38` | `[8.384, 3.918, 3.606, 7.139]` | `29.94 / 0.56 / 0.49` | `[-74.94, -28.60]` | `228,690` (`1.70 Hz`) | `29.86 N` | `1.97x` RT (`206.9s / 407.3s`) |
| `deceit_violation` | **`0 / 1,303`** | `1.57 / 37.10` | `[9.347, 4.479, 3.787, 7.356]` | `30.05 / 0.56 / 0.51` | `[-74.89, -28.24]` | `369,400` (`1.68 Hz`) | `29.60 N` | `1.97x` RT (`315.8s / 622.5s`) |
| `sendan_130` | **`0 / 1,303`** | `1.54 / 37.19` | `[8.287, 4.119, 3.66, 6.769]` | `30.22 / 0.54 / 0.54` | `[-74.74, -28.61]` | `106,324` (`1.64 Hz`) | `28.30 N` | `1.97x` RT (`102.9s / 203.0s`) |
| `sendan_150` | **`0 / 1,303`** | `1.56 / 37.10` | `[9.021, 4.287, 3.641, 7.158]` | `30.18 / 0.55 / 0.53` | `[-74.75, -28.42]` | `98,414` (`1.65 Hz`) | `28.09 N` | `1.98x` RT (`89.3s / 176.6s`) |
| `sendan_170` | **`0 / 1,303`** | `1.57 / 37.48` | `[8.271, 3.565, 3.681, 7.575]` | `29.73 / 0.56 / 0.51` | `[-74.72, -28.90]` | `80,516` (`1.67 Hz`) | `28.01 N` | `1.97x` RT (`78.9s / 155.1s`) |
| `hall` | **`0 / 1,303`** | `1.59 / 37.30` | `[7.201, 3.57, 3.079, 5.994]` | `29.63 / 0.57 / 0.51` | `[-74.96, -27.87]` | `203,860` (`1.71 Hz`) | `29.72 N` | `1.97x` RT (`188.7s / 370.9s`) |

## 5. Scientific Highlights

1. **Zero Whole-Brain Runaway Under `30–45 NPS` Visual Storms:** Across all `2342.2 s` (`39.0` min) of extreme `8★–10★` note density (up to `45 NPS` on `sendan_170` and `289` SV changes on `hall`), **`0 / 1,303` descending neurons** ever exceeded `50 Hz` (global peak DN rate across all 7 charts: **`37.48 Hz`**), APL tonic inhibition held tightly at `29.63–30.22 Hz`, PAM/PPL1 dopamine remained basal (`~0.5 Hz`), and membrane voltages stayed strictly biophysical (`[-74.96, -27.87] mV`).
2. **True Sight-Read Generalization Inside `140,642` Spiking Neurons:** Frozen weights trained only on `1.76★–3.82★` charts generalized 100% blind to `8★–10★` human boss maps with a mean **`+40.60 pp`** margin over circularly lane-rotated controls (`Trained >> Rotated`) and **0** blank-screen false presses.
3. **Faster-Than-Real-Time Full CNS Simulation:** With CUDA Graph replay (`use_cuda_graph = True`), the entire `140,642`-neuron brain + `MANC v1.2.3` `COBA` VNC + 3D MuJoCo physics + closed-loop AN feedback ran all `7` boss charts in **`1189.9 s`** (`1.97x` real-time overall).

## Reproduction

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.complete_cns_boss_gauntlet --help
.\.venv\Scripts\python.exe -m synapses.complete_cns_boss_gauntlet
```

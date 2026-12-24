# Rhythm Swarm `v1` Final Frozen-Biology (`3b80878`) Milestone — `S = 34` Blind `Alpha → Zeta` & Stage 3 Level 1 Push

**Date:** 2026-12-24 · **Frozen Biology Baseline:** `3b80878` (zero edits to plasticity math, connectomes, VNC gains, optic lobe physics, audio physics, or any file in `synapses/`) · **Author:** `@cknisaac`

This archive permanently locks the final `v1` results under the legacy 4-DN quartet `(DNp42_L, DNg13_L, DNa03_R, DNa02_R)` before exploring `v2` symmetric bilateral native-leg descending pathways (`DNg13_L/R` + `DNa02_L/R` or `DNa01_L/R`).

---

## 1. Root-Cause Bottleneck Discovery (`S = 28` vs `S = 34`)

A 3-part forensic miss & ablation audit proved that the primary accuracy wall on `Epsilon` and `Zeta` at `S = 28` was **not** synaptic plasticity or AHP — it was **display pixel merging**: at `S = 28`, a `34 px` note bar spans `~62 ms`, leaving `< 20 ms` dark gaps on `180–200 BPM` jacks (shorter than `L1/L2/Tm1/Tm9` decay). Raising scroll speed to human high-Dan `S = 34` (`404 ms` approach, zero retraining, zero biological changes) immediately restored visual contrast separation and unlocked **100% blind `Alpha → Zeta` clears across BOTH Reform Zeta courses**.

---

## 2. Level 5 `Pure-Bio v2` — Blind `Alpha → Zeta` (`S = 34`, Zero Retraining)

Evaluated frozen `results/overnight-pinnacle-alpha-zeta-001/pure_bio_l5_zpd_weights.npz` (strict Dale's Law, Handler 2019 `Dop1R1/Dop1R2`, `mAChR-B`, `201`-COBA optic, `0` blank presses) across all canonical Reform Dans plus modern **Emik SAMPLE Pack 4 Zeta** (*Vertex BETA / Weird Autumn 1.4× / Finixe 1.1× / Angel dust*):

| Blind Dan Marathon (`OD9`, `S = 34`) | Notes / Targets | Peak NPS | Overall OD9 | Verdict | Misses | Jack | Tech | Speed | Stamina |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Alpha (`α`)** | `9,420 / 9,487` | `30` | **`99.20%`** | **CLEAR** | `55` | `99.18%` | `99.13%` | `99.24%` | `99.23%` |
| **Beta (`β`)** | `8,624 / 8,700` | `38` | **`99.12%`** | **CLEAR** | `51` | `99.22%` | `99.37%` | `99.27%` | `98.76%` |
| **Gamma (`γ`)** | `9,338 / 9,392` | `39` | **`99.07%`** | **CLEAR** | `65` | `98.97%` | `99.21%` | `98.99%` | `99.09%` |
| **Delta (`δ`)** | `10,474 / 10,517` | `40` | **`98.83%`** | **CLEAR** | `86` | `98.54%` | `98.84%` | `99.29%` | `98.70%` |
| **Epsilon (`ε`)** | `9,703 / 9,706` | `42` | **`97.20%`** | **CLEAR** | `237` | `96.52%` | `95.65%` | `98.55%` | `98.06%` |
| **Zeta Legacy (`ζ`, 3rd Pack)** | `11,056 / 11,390` | `48` | **`96.76%`** *(render seed: `96.92%`)* | **CLEAR** | `330` | `94.75%` | `89.25%` | `99.13%` | `99.12%` |
| **Zeta Emik (`ζ`, SAMPLE Pack 4)** | `10,824 / 11,186` | **`50`** | **`96.89%`** | **CLEAR** | `306` | **`96.06%`** | **`94.80%`** | **`97.81%`** | **`97.81%`** |

- **Canonical 5-Dan (`α–ε`) Mean:** **`98.68%` (`5 / 5` CLEAR)**
- **Canonical 6-Dan (`α–ζ`) Mean:** **`98.36%` (`6 / 6` CLEAR, `824 / 59,192` = `1.39%` miss rate)**
- **Emik Modern Zeta (`S = 28 → S = 34`):** `92.30%` (`830`m) → **`96.89% CLEAR`** (`306`m, **`-63.1%` fewer misses**, only `14` excess presses across `10,824` notes, `ΔRot = +44.59 pp`, `+7.98 ± 8.25 ms` timing).
- **Full `7:46` `720p60` 3D MuJoCo Emik Zeta `S = 34` CLEAR Replay:** https://cknisaac.github.io/rhythm-swarm/#dan-zeta-emik-l5-s34

---

## 3. Stage 3 Level 1 (`163,194`-Slot Living Fly) `S = 34` + `compartment_da` Push & Diagnostics

All runs strictly frozen `3b80878` biology (`139,248` FlyWire brain + `23,665` MANC cord + 6 Hill-muscle 3D legs + `359` Arista `JO-A/B` + `4,056` DoOR 2.0 world afferents; `0 / 1,303` runaway DNs; `0 / 0 / 0 / 0` presses during `5 s` live rest):

| Stage 3 Level 1 Model | `dan_epsilon` (`S=28`) | `dan_epsilon` (`S=34`) | `dan_zeta` legacy (`S=34`) | `dan_zeta_emik` (`S=34`) | Live Rest `5s` / Runaway |
|---|---:|---:|---:|---:|---|
| Baseline `1-ch global_da` (`stage3-motor-global-da-001`) | `92.63%` (`556`m) | `94.50%` (`433`m, `+1.87 pp`) | `94.97%` (`483`m, `+0.61 pp`) | — | `0` / `0` |
| **Pure `compartment_da` K2/K3 Push** (`stage3_l1_comp_da_pushed_weights.npz`) | **`92.89%`** | **`94.82%`** (**`386`m**, `+2.19 pp`) | **`95.14%`** (**`454`m**, `+0.78 pp`) | **`92.26%`** (`734`m, `pk=[43,101,320,270]`) | **`0 / 0 / 0 / 0`** / **`0`** |

### Why Right Legs (`K2`, `K3`) Bottlenecked `v1` Stage 3 Level 1 (`80.4%` of Emik Zeta misses)
1. **Brain-side (`FlyWire v783`):** `v1` mapped 4 *different* DN cell types (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`). Steering DNs `DNa03_R` and `DNa02_R` sit in noisier LAL steering circuits requiring higher resting `gk` (`4.10`, `3.35` vs `1.55` on `DNp42_L`), firing `~30%` fewer spikes/note under `dSK` mAHP (`1.9–2.0` vs `2.5–3.1` on Left).
2. **Cord-side (`MANC v1.2.3`):** `DNa03_R` has only `628` total VNC synapses (`97` 2-hop onto `T1_R`), and real individual left/right `IN → MN` EM synapse asymmetry caused `sqrt(median / syn_sum)` normalization in `stage3_cord.py` to scale `DN → IN` input down to `2.73 nS` (`R1`) and `3.93 nS` (`R2`) vs `4.54–4.68 nS` on Left.
3. **Read-Only Part C Biophysical Ceiling Diagnostics (`0` live rest, `0` runaway):**
   - `00_ref_S34`: Epsilon Jack `92.86%` (`152`m, `pk=[6,9,82,55]`), Zeta Tech `85.67%` (`187`m)
   - `01_dsk_0.70x`: Epsilon Jack **`94.17%`** (`124`m, **`+1.31 pp`**), Zeta Tech `86.13%` (`181`m, `+0.46 pp`)
   - `02_right_vnc_flex_1.25x`: Epsilon Jack **`94.36%`** (`120`m, **`+1.50 pp`**, Key-3 cut `-45.5%`), Zeta Tech **`86.82%`** (`172`m, **`+1.15 pp`**)
4. **Motivation for `v2`:** Real `MANC v1.2.3` + `FlyWire v783` audits revealed native mirror-symmetric leg-driving pairs (`DNg13_L/R` for front `T1` legs: `14,801 / 34,663` 2-hop flexor synapses; `DNa01_L/R` for mid `T2` legs: `25,717 / 41,334` 2-hop + direct 1-hop `T2` MN synapses; `DNa02_L/R`: strongest bilateral MBON drive).

---

## Archive Contents
- `level5_alpha_zeta_s34_summary.json` — Full blind `Alpha → Zeta` (`6/6` CLEAR) Level 5 `Pure-Bio v2` `S = 34` benchmark
- `dan_zeta_emik_l5_scores.json` — Blind Emik SAMPLE Pack 4 Zeta (`S = 28` & `S = 34` `96.89%` CLEAR)
- `dan_zeta_emik_l1_scores.json` — Blind Emik SAMPLE Pack 4 Zeta on Stage 3 Level 1 (`S = 34` `92.26%`)
- `level1_push_summary.json` — Stage 3 Level 1 `S = 34` `global_da` + `comp_da` push + Part C biophysical diagnostics
- `stage3_l1_comp_da_pushed_weights.npz` — Winning `v1` frozen-biology Stage 3 Level 1 `comp_da` checkpoint
- `l5_emik_zeta_s34_clear_preview.png` — Preview frame of the full `7:46` `720p60` 3D MuJoCo Emik Zeta `S = 34` CLEAR replay

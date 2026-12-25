# FlyNet - Mania `v2` — Final Unified Strict 1-Channel `global_da` Study (`Alpha → Emik Zeta`, `S = 34`)

**Unified Experimental Standard (Zero Missing Cells):**
- **Plasticity:** Strict **1-channel `global_da` ONLY** across all 5 levels (single animal-wide `PAM`/`PPL1` broadcast, zero per-key dopamine routing), Strict Dale's Law (`w >= 0`), Handler et al. (2019) `Dop1R1` LTD / `Dop1R2` LTP + `occ_gs` on `L5/L4`.
- **Bilateral Symmetry (`v2` Option B):** Mirror-symmetric native leg-driving quartet **`DNg13_L, DNa01_L, DNg13_R, DNa01_R`** (`T1_L, T2_L, T1_R, T2_R`) with strictly `L == R` symmetric cell-type gains (`gk = (7.0, 4.5, 7.0, 4.5)`, `visual_gain = (0.48, 0.36, 0.48, 0.36)` on `L1–L3`; uniform scalar `dn4_scale = 0.0034` & symmetric MBON/LAL/PFL3 on `L5–L4`).
- **100% Blind Evaluation:** Zero Dan (`Alpha → Emik Zeta`), `unseen_human_pick`, or Boss Gauntlet charts touched during training/selection; weights strictly frozen (`0` parameter drift verified on every marathon). Legacy 3rd-Pack Zeta permanently retired.
- **Frozen `v1` Integrity:** `0` edits to `synapses/` or any protected tracked file (`HEAD = e3275d2`).
- **Saved Event Logs:** `54` exact 1 ms key-event `.npz` files in `runs/final-global-da-alpha-zeta-001/events/`.

## 1. Master Blind 6-Dan Matrix (`S = 34`, Strict 1-Ch `global_da`)

| Model | Alpha | Beta | Gamma | Delta | Epsilon | Emik Zeta | 6-Dan Mean | Clears | Runaway DNs |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| Level 1 · Living Fly (`v2`, `motor`) | **99.77%** CLR | **99.67%** CLR | **99.25%** CLR | **99.02%** CLR | **97.56%** CLR | 95.64% | **98.49%** | **5/6** | `0 / 1,303` |
| Level 2 · Audiovisual (`v2`, `motor`) | **99.78%** CLR | **99.59%** CLR | **99.18%** CLR | **99.09%** CLR | **97.52%** CLR | 95.61% | **98.46%** | **5/6** | `0 / 1,303` |
| Level 3 · Vision-Only (`v2`, `motor`) | **99.81%** CLR | **99.68%** CLR | **99.26%** CLR | **99.30%** CLR | **98.00%** CLR | 95.12% | **98.53%** | **5/6** | `0 / 1,303` |
| Level 4 · Compact Brain + Same 6 Legs (`v2`, `motor`) | **97.90%** CLR | **97.25%** CLR | **96.39%** CLR | 93.57% | 83.31% | 80.49% | **91.48%** | **3/6** | N/A *(4 DNs)* |
| Level 5 · Compact Brain + 1D Switch (`v2`, `motor`) | **99.00%** CLR | **98.71%** CLR | **98.71%** CLR | **98.54%** CLR | **96.29%** CLR | 95.25% | **97.75%** | **5/6** | N/A *(4 DNs)* |
| Level 1 · Living Fly (`v2`, `mb_necessity`) | 79.85% | 79.26% | 77.75% | 76.99% | 74.47% | 70.90% | **76.54%** | **0/6** | `0 / 1,303` |
| *Ref · Level 4 `v2` (older 2-DoF 1,394-cell body)* | 95.51% | 94.84% | 95.02% | 92.76% | 84.18% | 81.70% | **90.67%** | **0/6** | N/A *(4 DNs)* |
| *Ref · Level 5 `v1` (`motor`, pre-Option B)* | **98.45%** CLR | **98.47%** CLR | **98.08%** CLR | **97.80%** CLR | 95.23% | 94.50% | **97.09%** | **4/6** | N/A *(4 DNs)* |
| *Ref · Level 4 `v1` (`motor`, pre-Option B)* | 95.36% | 94.81% | 94.92% | 92.26% | 85.20% | 83.96% | **91.09%** | **0/6** | N/A *(4 DNs)* |

## 2. Strict Controls & Biological Safety Gates

| Model | Pre/Post `5 s` Rest | `visual_off` (`04_cc`) | Max Peak DN Hz | Runaway DNs | Key Audit Verification |
|---|---:|---:|---:|:---:|---|
| **L1 `v2` (`motor`)** | `[0, 0, 0, 0]` → `[0, 0, 0, 0]` | `0` presses (`0.00%`) | `23.4 Hz` | `0 / 1,303` | `0` weight drift; frozen `04_cc = 98.79%` |
| **L1 `v2` (`mb_necessity`)** | `[0, 0, 0, 0]` → `[0, 0, 0, 0]` | `0` presses (`0.00%`) | `23.4 Hz` | `0 / 1,303` | 6-map open pool: `65.20% → 80.40%` (`+15.20 pp`); MB gap `+28.18 pp` |
| **L2 `v2` (Audiovisual)** | `[0, 0, 0, 0]` / `[0, 0, 0, 0]` | `0` presses (`0.00%`) | `24.7 Hz` | `0 / 1,303` | `0` weight drift; `359` Arista ON, `4,056` World OFF |
| **L3 `v2` (Vision-Only)** | `[0, 0, 0, 0]` / `[0, 0, 0, 0]` | `0` presses (`0.00%`) | `23.5 Hz` | `0 / 1,303` | `0` weight drift; Audio OFF, World OFF |
| **L4 `v2` (Compact Brain + `SixLegs`)** | `[0, 0, 0, 0]` → `[0, 0, 0, 0]` | `0` presses | — | `gi_kc = 0.0` | Exact L1–L3 `23.6k` MANC + 6 Hill-muscle legs; `5 ms` neck; Strict Dale + Handler 2019 |
| **L5 `v2` (Pure-Bio 1D)** | `[0, 0, 0, 0]` | `0` presses | — | `gi_kc = 0.0` | Strict Dale (`w_min = 0.0000`), Handler 2019, `mAChR-B` |

## 3. Level 1 `v2` `--profile mb_necessity` — Causal 1-Channel `global_da` Learning Proof

- **Symmetric sub-threshold calibration:** `scale = 0.7` → `visual_gain = [0.336, 0.252, 0.336, 0.252]` (`L == R` locked; calibration grid `0.64 → 47.53%`, **`0.70 → 66.81%`**, `0.76 → 86.53%`).
- **Causal ablation baseline (`04_cc_omega @ S=28`):** `mb_ablated = 54.71%` → Untrained Naive `66.81%` → Trained Frozen **`82.89%`** (**`+28.18 pp`** above `mb_ablated`).
- **6-Map Open-Pool Mean:** `65.20%` Naive → **`80.40%`** Frozen (**`+15.20 pp`** under strict 1-channel `global_da`).

| Open-Pool Chart (`S = 28`) | Naive Acc | Frozen Trained Acc | Delta | Frozen Misses | Frozen `[K0, K1, K2, K3]` | Excess |
|---|---:|---:|---:|---:|---|---:|
| `04_cc_omega` | 66.81% | **82.89%** | **+16.08 pp** | 191 | `[82, 0, 31, 78]` | 2 |
| `01_aiae_nm` | 68.15% | **80.38%** | **+12.23 pp** | 171 | `[85, 2, 28, 56]` | 2 |
| `05_fd_another` | 61.31% | **79.30%** | **+17.99 pp** | 623 | `[259, 1, 86, 277]` | 1 |
| `13_lagtrain_delayed` | 68.12% | **83.14%** | **+15.02 pp** | 653 | `[217, 0, 114, 322]` | 2 |
| `06_cc_insane` | 66.90% | **80.78%** | **+13.88 pp** | 332 | `[123, 1, 68, 140]` | 4 |
| `15_cyber_inductance_nb4_11x` | 59.89% | **75.91%** | **+16.02 pp** | 1191 | `[432, 6, 304, 449]` | 1 |

## 4. Whole-CNS Sensory Ablation Ladder (`Level 3 → Level 2 → Level 1`, Identical Frozen `v2` Brain)

All three `163,194`-slot whole-CNS levels evaluate the **exact same frozen checkpoint** (`trained_l1_v2_motor_global_da.npz`):

| Dan (`S = 34`) | L3 Vision-Only | L2 + `359` Arista | L1 + `4,056` World | Arista Δ (`L2-L3`) | World Δ (`L1-L2`) | Emik/Dan Jack (`L3 → L2 → L1`) |
|---|---:|---:|---:|---:|---:|---|
| **Alpha** | 99.81% | 99.78% | 99.77% | -0.02 pp | -0.01 pp | `99.63% → 99.53% → 99.43%` |
| **Beta** | 99.68% | 99.59% | 99.67% | -0.09 pp | +0.07 pp | `99.59% → 99.57% → 99.64%` |
| **Gamma** | 99.26% | 99.18% | 99.25% | -0.08 pp | +0.06 pp | `98.94% → 99.00% → 99.04%` |
| **Delta** | 99.30% | 99.09% | 99.02% | -0.21 pp | -0.06 pp | `98.43% → 97.72% → 97.43%` |
| **Epsilon** | 98.00% | 97.52% | 97.56% | -0.48 pp | +0.04 pp | `96.89% → 96.33% → 95.56%` |
| **Emik Zeta** | 95.12% | 95.61% | 95.64% | +0.50 pp | +0.03 pp | `89.23% → 92.28% → 91.99%` |

- **Key Finding 1 (Real Arista Audition on Emik Zeta):** Adding live MP3 mechanical arista hearing (`L3 → L2`) boosts **Emik Zeta** by **`+0.49 pp`** (`95.12% → 95.61%`), driven by a **`+3.05 pp` jump on Emik Zeta Jack** (`89.23% → 92.28%`) and cutting `K3` misses from `107 → 82` (`75` in L1).
- **Key Finding 2 (Multimodal Room World Resilience):** Streaming all **`4,056` live DoOR 2.0 smell/taste/wind/touch afferents** (`L2 → L1`) costs **`0.00 pp`** across all 6 marathons (`98.46% → 98.49%` mean, **`+0.03 pp`**) with `0 / 1,303` runaway DNs and `[0, 0, 0, 0]` live rest.
- **Key Finding 3 (Whole Brain vs. Compact Brain on Identical `23.6k` MANC + 6 Hill-Muscle Legs, `L4 → L3`):** Pairing the `~1,030`-neuron compact core brain with Level 1–3's exact `SixLegs` body clears **Alpha (`97.90%`), Beta (`97.25%`), and Gamma (`96.39%`)** with `0` excess presses (`3/6`, `91.48%` mean — up from `0/6` on the older 2-DoF body), but firing only ~1.04 DN spikes/note runs out of motor drive on fast `Delta–Zeta` jacks (`83.31%` ε / `80.49%` ζ). Swapping ONLY the compact brain for the full `139,248`-neuron FlyWire brain (`L4 → L3`, same exact legs!) jumps to **`5/6` CLEAR (`98.53%`, `+7.05 pp` mean, `+14.62 pp` on Emik Zeta)**.

## 5. Detailed Per-Dan Breakdown (`Jack / Tech / Speed / Stamina`, `[K0, K1, K2, K3]`, Timing, `ΔRot`)

### Level 1 `v2` (`motor`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 99.77% CLR | 6 | `[1, 0, 3, 2]` | 0 | `+6.52 ± 6.03` | +52.46 pp | 99.43% | 99.73% | 99.91% | 99.93% |
| **Beta** | 99.67% CLR | 9 | `[1, 0, 8, 0]` | 1 | `+6.73 ± 6.44` | +54.32 pp | 99.64% | 99.65% | 99.82% | 99.59% |
| **Gamma** | 99.25% CLR | 49 | `[12, 6, 20, 11]` | 0 | `+7.80 ± 6.42` | +49.24 pp | 99.04% | 98.62% | 98.89% | 99.80% |
| **Delta** | 99.02% CLR | 66 | `[1, 14, 40, 11]` | 3 | `+8.30 ± 7.50` | +47.60 pp | 97.43% | 99.30% | 99.78% | 99.06% |
| **Epsilon** | 97.56% CLR | 172 | `[8, 30, 89, 45]` | 2 | `+10.64 ± 9.56` | +46.02 pp | 95.56% | 97.19% | 99.66% | 97.78% |
| **Emik Zeta** | 95.64% | 392 | `[31, 86, 200, 75]` | 13 | `+10.86 ± 10.94` | +43.01 pp | 91.99% | 93.75% | 97.31% | 97.72% |

### Level 2 `v2` (Audiovisual, `motor`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 99.78% CLR | 6 | `[1, 0, 2, 3]` | 0 | `+6.52 ± 6.07` | +52.42 pp | 99.53% | 99.61% | 99.96% | 99.92% |
| **Beta** | 99.59% CLR | 15 | `[1, 1, 12, 1]` | 0 | `+6.72 ± 6.43` | +54.39 pp | 99.57% | 99.67% | 99.67% | 99.48% |
| **Gamma** | 99.18% CLR | 52 | `[12, 5, 24, 11]` | 1 | `+7.70 ± 6.48` | +49.21 pp | 99.00% | 98.36% | 99.08% | 99.73% |
| **Delta** | 99.09% CLR | 57 | `[1, 12, 33, 11]` | 2 | `+8.37 ± 7.51` | +47.74 pp | 97.72% | 99.09% | 99.80% | 99.27% |
| **Epsilon** | 97.52% CLR | 170 | `[8, 34, 93, 35]` | 6 | `+10.69 ± 10.02` | +46.34 pp | 96.33% | 96.68% | 99.46% | 97.66% |
| **Emik Zeta** | 95.61% | 405 | `[34, 96, 193, 82]` | 15 | `+10.92 ± 10.47` | +42.84 pp | 92.28% | 93.25% | 97.33% | 97.67% |

### Level 3 `v2` (Vision-Only, `motor`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 99.81% CLR | 3 | `[1, 0, 2, 0]` | 1 | `+6.51 ± 6.12` | +52.52 pp | 99.63% | 99.66% | 99.93% | 99.91% |
| **Beta** | 99.68% CLR | 7 | `[1, 0, 5, 1]` | 1 | `+6.73 ± 6.45` | +54.45 pp | 99.59% | 99.71% | 99.82% | 99.63% |
| **Gamma** | 99.26% CLR | 45 | `[13, 3, 18, 11]` | 0 | `+7.75 ± 6.38` | +49.36 pp | 98.94% | 98.66% | 99.08% | 99.81% |
| **Delta** | 99.30% CLR | 41 | `[2, 5, 31, 3]` | 2 | `+8.50 ± 7.35` | +47.87 pp | 98.43% | 99.42% | 99.81% | 99.22% |
| **Epsilon** | 98.00% CLR | 135 | `[9, 30, 64, 32]` | 0 | `+11.04 ± 9.06` | +46.72 pp | 96.89% | 97.38% | 99.65% | 98.10% |
| **Emik Zeta** | 95.12% | 406 | `[31, 83, 185, 107]` | 18 | `+9.47 ± 14.02` | +42.50 pp | 89.23% | 93.65% | 97.44% | 97.91% |

### Level 4 `v2` (Compact Brain + `23.6k` MANC + `SixLegs`, `motor`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 97.90% CLR | 129 | `[9, 96, 0, 24]` | 0 | `+14.91 ± 7.87` | +48.72 pp | 96.45% | 96.88% | 98.66% | 98.82% |
| **Beta** | 97.25% CLR | 171 | `[14, 102, 11, 44]` | 0 | `+15.25 ± 8.37` | +49.75 pp | 96.99% | 97.69% | 95.67% | 98.25% |
| **Gamma** | 96.39% CLR | 254 | `[54, 112, 31, 57]` | 0 | `+16.35 ± 7.82` | +45.35 pp | 95.83% | 93.02% | 96.77% | 98.25% |
| **Delta** | 93.57% | 570 | `[48, 251, 72, 199]` | 0 | `+17.29 ± 8.40` | +39.23 pp | 83.38% | 92.35% | 98.23% | 97.05% |
| **Epsilon** | 83.31% | 1493 | `[219, 608, 169, 497]` | 2 | `+18.43 ± 10.39` | +30.69 pp | 70.65% | 77.29% | 94.47% | 89.62% |
| **Emik Zeta** | 80.49% | 2029 | `[356, 764, 333, 576]` | 2 | `+18.54 ± 9.80` | +28.53 pp | 70.89% | 78.28% | 89.66% | 79.96% |

### Level 5 `v2` (`Pure-Bio 1D`, `motor`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 99.00% CLR | 81 | `[4, 77, 0, 0]` | 2 | `+8.08 ± 5.25` | +51.98 pp | 97.59% | 99.03% | 99.68% | 99.47% |
| **Beta** | 98.71% CLR | 97 | `[3, 90, 3, 1]` | 0 | `+8.29 ± 5.27` | +52.85 pp | 98.31% | 98.55% | 99.01% | 99.04% |
| **Gamma** | 98.71% CLR | 104 | `[9, 88, 5, 2]` | 0 | `+8.94 ± 5.29` | +48.61 pp | 97.29% | 99.00% | 99.00% | 99.19% |
| **Delta** | 98.54% CLR | 129 | `[6, 115, 7, 1]` | 0 | `+9.66 ± 5.62` | +47.21 pp | 98.14% | 98.67% | 99.12% | 98.01% |
| **Epsilon** | 96.29% CLR | 328 | `[35, 253, 27, 13]` | 0 | `+10.66 ± 6.06` | +45.60 pp | 95.91% | 95.04% | 97.15% | 97.03% |
| **Emik Zeta** | 95.25% | 486 | `[53, 329, 77, 27]` | 1 | `+10.98 ± 6.39` | +42.44 pp | 94.96% | 94.77% | 96.21% | 94.84% |

### Level 1 `v2` (`mb_necessity`, `global_da`)

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 79.85% | 1867 | `[650, 6, 357, 854]` | 2 | `+12.09 ± 7.93` | +38.58 pp | 81.81% | 82.30% | 79.73% | 77.48% |
| **Beta** | 79.26% | 1758 | `[606, 8, 418, 726]` | 0 | `+12.45 ± 8.00` | +39.51 pp | 78.99% | 78.78% | 80.60% | 79.01% |
| **Gamma** | 77.75% | 2039 | `[627, 23, 530, 859]` | 0 | `+12.92 ± 7.84` | +34.74 pp | 78.81% | 78.44% | 77.94% | 76.79% |
| **Delta** | 76.99% | 2361 | `[732, 59, 637, 933]` | 0 | `+13.10 ± 8.34` | +30.69 pp | 76.63% | 77.58% | 79.10% | 74.16% |
| **Epsilon** | 74.47% | 2400 | `[670, 151, 655, 924]` | 5 | `+14.64 ± 9.75` | +28.10 pp | 69.40% | 73.59% | 79.60% | 75.10% |
| **Emik Zeta** | 70.90% | 3165 | `[838, 287, 951, 1089]` | 10 | `+14.59 ± 10.08` | +25.05 pp | 66.32% | 69.12% | 74.58% | 71.71% |

### *Ref · Level 4 `v2` (older 1,394-cell 2-DoF legs, `motor`, `global_da`)*

| Dan | Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | `ΔRot` | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | 95.51% | 328 | `[40, 121, 9, 158]` | 0 | `+15.93 ± 7.93` | +46.85 pp | 92.06% | 91.27% | 98.01% | 98.08% |
| **Beta** | 94.84% | 348 | `[41, 136, 34, 137]` | 0 | `+16.16 ± 8.60` | +47.44 pp | 92.13% | 94.52% | 95.21% | 97.55% |
| **Gamma** | 95.02% | 345 | `[64, 121, 18, 142]` | 1 | `+17.60 ± 8.55` | +43.19 pp | 92.64% | 91.59% | 96.68% | 97.37% |
| **Delta** | 92.76% | 571 | `[82, 188, 49, 252]` | 5 | `+18.53 ± 9.98` | +37.74 pp | 85.49% | 91.59% | 96.46% | 95.11% |
| **Epsilon** | 84.18% | 1288 | `[272, 326, 137, 553]` | 21 | `+18.75 ± 12.35` | +30.03 pp | 76.83% | 79.36% | 91.68% | 88.23% |
| **Emik Zeta** | 81.70% | 1621 | `[337, 479, 214, 591]` | 39 | `+16.62 ± 19.04` | +27.92 pp | 77.09% | 78.68% | 88.68% | 80.15% |

## 6. Explicitly Documented `modeled_neck = True` Assumption & Empirical Raw-Neck Ablations

Because *Drosophila melanogaster* evolved descending neurons for walking, steering, and takeoff — not independent 4-key tapping — Levels 3–1 use `modeled_neck = True` to route spikes from the 4 real brain DNs (`DNg13_L, DNa01_L, DNg13_R, DNa01_R`) after a `5 ms` neck delay directly into each leg's selective premotor interneuron pools inside the full `23,665`-neuron `MANC v1.2.3` VNC.

### A. Isolated Single-DN Raw-MANC Synergy Sweep (`modeled_neck = False`, `runs/v2-bilateral-probe/option_b_raw_neck_sweep.json`)
- At `g_dn = 0.02 nS/syn`: only `1 / 4` DNs (`DNa01_L`) reaches 3D MuJoCo keycap threshold.
- At uniform `g_dn = 0.06 nS/syn` (where all 4 legs physically depress keys), 3 of 4 real steering DNs fire natural **2-leg walking synergies** straight through raw `23,665` MANC:
  - `DNg13_L` (3-spike burst) → key downs `[1, 0, 1, 0]` *(both front legs `T1_L + T1_R`)*
  - `DNa01_L` (3-spike burst) → key downs `[0, 1, 0, 0]` *(clean single leg `T2_L`)*
  - `DNg13_R` (3-spike burst) → key downs `[1, 0, 2, 0]` *(both front legs `T1_L + T1_R`)*
  - `DNa01_R` (3-spike burst) → key downs `[0, 0, 1, 1]` *(both right legs `T1_R + T2_R`)*

### B. Full-Song `04_cc_omega @ S = 28` Side-by-Side (`modeled_neck = True` vs. `False`, Identical Frozen `v2` Level 1 Weights)

| Condition | `5 s` Live Rest | Acc | Exact Keys | Misses | `[K0, K1, K2, K3]` | Presses | Excess (`ExP`) | Timing (`mean ± std ms`) | Rotated Acc | Runaway |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|:---:|
| **`modeled_neck = True`** *(standard `v2` L1)* | `[0, 0, 0, 0]` | **98.79%** | 99.83% | 9 | `[3, 0, 4, 2]` | 810 | 3 (`0.004`) | `+1.78 ± 4.72` | 25.96% | `0` |
| `modeled_neck = False` *(raw MANC, default `g_dn = 0.010`)* | `[0, 0, 0, 0]` | **0.80%** | 0.68% | 1135 | `[289, 267, 286, 293]` | 7 | 0 (`0.000`) | `+24.00 ± 6.41` | 0.43% | `0` |
| `modeled_neck = False` *(raw MANC, uniform `g_dn = 0.060`)* | `[0, 0, 0, 0]` | **53.80%** | 19.49% | 329 | `[78, 27, 91, 133]` | 990 | 306 (`0.379`) | `-7.06 ± 45.47` | 35.19% | `0` |

**Direct takeaway:** On raw `MANC` at uniform `g_dn = 0.060`, the frozen `v2` brain genuinely actuates the 3D legs (`53.80%` acc, `+18.61 pp` above rotated chance, `0` rest presses, `0` runaway DNs), but 2-leg steering synergies cause **`306` excess presses (`0.379 / note`)** and collapse exact-chord accuracy from `99.83% → 19.49%` — quantitatively validating `modeled_neck = True` as a clean, necessary experimental assumption for 4-key independent tapping.

## 7. Brutally Honest Scientific Notes
- **Natural Connectome Handedness (`K2 = DNg13_R`):** Under strictly `L == R` locked cell-type parameters (`gk = [7.0, 4.5, 7.0, 4.5]`, `vg = [0.48, 0.36, 0.48, 0.36]`), `K2 (DNg13_R)` still accounts for ~51% of Emik Zeta misses (`200 / 392` in Level 1) due to genuine `FAFB v783` L/R synapse asymmetry (absence of `MBON35_R` in the frozen 17-MBON visual set + stronger native `LAL073_R` inhibition) and `MANC` `T1_R` hold/extensor pool asymmetry. We intentionally kept `L == R` locked rather than adding per-lane hacks.
- **Level 4 Physical Rebound Wall (`1,394`-cell MN-only 2-DoF legs):** Upgrading Level 4 from `v1 → v2` improved Alpha–Delta (`95.51% / 94.84% / 95.02% / 92.76%`, `0` excess on Alpha/Beta), while `25–50 NPS` Epsilon (`84.18%`) & Emik Zeta (`81.70%`) remain bounded by `PureBioMancBody`'s 2-DoF compliant thorax pitch (`~3.1°–3.4°`) and slower leg rebound vs Stage 3's full `23,665` MANC + 6 Hill-muscle legs (`98.49%` 6-Dan mean).
- **Level 5 `v1 → v2` Turnaround:** Fixing `v1`'s `K3` (`DNa02_R`, 3 inhibitory γ-MBONs) + leftover asymmetric `dn4_scales` with `v2` Option B + 1 uniform scalar `dn4_scale = 0.0034` lifted strict 1-ch `global_da` Level 5 from `4/6 CLEAR` (`97.09%`, `95.23%` Epsilon FAIL) to **`5/6 CLEAR` (`97.75%`, `96.29%` Epsilon CLEAR with `0` excess!)** and `95.25%` Emik Zeta (`1` excess).

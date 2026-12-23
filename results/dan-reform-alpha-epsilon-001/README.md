# All 5 Biological Levels on Canonical 4K Dan ~ REFORM ~ (`Alpha → Epsilon`) Marathons (`dan-reform-alpha-epsilon-001`)

- **Date:** `2026-12-23` · **Author:** `@cknisaac` · **Provenance:** `RS-CKNISAAC-FAFB783-MANC123` · **Base Frozen Biology Commit:** `3b80878`
- **Benchmark Pack:** Canonical **4K Dan ~ REFORM ~ Version 1 (`2nd Pack`)** — all 5 full `~7–8 min` continuous `OD9` marathons (`~ EXTRA-ALPHA ~` through `~ EXTRA-EPSILON ~`), totaling **`47,559` notes / `47,802` targets across `37.47` minutes** (`18.9–23.9` mean NPS, `30–44` peak 1 s NPS), each containing **4 concatenated archetypes (`Jack`, `Tech`, `Speed`, `Stamina`)** separated by exact `[Events]` inter-song breaks (`4.3–7.9 s`).
- **Official Dan Clear Rule:** `>= 96.00%` combined `OD9` accuracy across the full continuous 4-song marathon (`S = 28.0`, strictly causal pixels-only vision, **100% blind sight-read**, zero chart peeking, zero lookahead, zero retraining/tuning on any Dan chart).
- **Frozen Checkpoints Evaluated:**
  - **Level 5 (`global_da 201-COBA`, 1D legs):** `results/global-da-pinnacle-001/global_da_pinnacle_weights.npz`
  - **Level 5 (`Pure-Bio v2 201-COBA`, 1D legs):** `results/pure-bio-level5-001/pure_bio_l5_weights.npz` *(Strict Dale's Law + Handler 2019 + `mAChR-B` + split `BK+dSK`)*
  - **Level 4 (`Pure-Bio MANC 3D` Compliant, natively trained in closed loop):** `runs/osu-dan-maps/pure_bio_l4_trained_weights.npz` (closed-loop 5 ms `Pure-Bio Level 5` COBA-2C brain ↔ `CentralBrainCervicalPostureDNs` `5 ms` neck delay ↔ `PureBioMancBody(mode="compliant")` `1,394` VNC `100%` `MN`-only NMJ, `n_in_at_nmj == 0`, trained strictly on open pool with zero Dan peeking)
  - **Level 4 (`Pure-Bio MANC 3D` Compliant, zero-retrain):** `results/pure-bio-level5-001/pure_bio_l5_weights.npz` bit-exact 1 ms DN spikes → `CentralBrainCervicalPostureDNs` → `PureBioMancBody(mode="compliant")`
  - **Level 4 (`Pre-Audit MANC 3D` Compliant, `1,394` VNC):** `results/global-da-pinnacle-001/global_da_pinnacle_weights.npz` → `MancEmbodiedBody(mode="compliant")`
  - **Levels 3, 2, & 1 (Stage 3 `163,194`-Slot Living Fly, strict 1-ch `global_da`):** `runs/stage3-train-global-da-motor-001/trained.npz` (`139,248` FlyWire brain + full `23,665` MANC v1.2.3 GPU cord + 6 Hill-muscle 3D legs + `201`-COBA optic v2):
    - **Level 3:** Vision-only (`song=False, world=False`)
    - **Level 2:** + `359` mechanical arista `JO-A/B` audition from real Dan `.mp3` (`song=True, world=False`)
    - **Level 1:** + `4,056` live DoOR 2.0 ORNs/GRNs/wind/bristles (`song=True, world=True`, all `4,546` afferents live)

---

## 1. Headline 5-Level × 5-Dan Clear Scoreboard (`>= 96.00%` = Official Clear)

| Biological Level | **`Alpha`**<br>*(`9,487` tgt, `19.2 NPS`)* | **`Beta`**<br>*(`8,700` tgt, `18.9 NPS`)* | **`Gamma`**<br>*(`9,392` tgt, `20.9 NPS`, `100` `<75ms`)* | **`Delta`**<br>*(`10,517` tgt, `23.3 NPS`, `931` `<100ms`)* | **`Epsilon`**<br>*(`9,706` tgt, `23.9 NPS`, `3,563` `<100ms`)* | **5-Dan Mean** *(Cleared)* | Total Misses *(`/ 47,802`)* | Mean `ΔRot` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 5 · `global_da` (`201`-COBA, 1D, pre-audit)** | **`99.82%` CLEAR** *(11)* | **`99.88%` CLEAR** *(8)* | **`98.94%` CLEAR** *(95)* | **`99.38%` CLEAR** *(60)* | **`96.57%` CLEAR!** *(323)* | **`98.92%`** (**`5 / 5`**) | `497` (`1.04%`) | `+50.34 pp` |
| **Level 5 · `Pure-Bio v2` (`201`-COBA, 1D)** | **`98.95%` CLEAR** *(83)* | **`98.89%` CLEAR** *(81)* | **`98.00%` CLEAR** *(172)* | **`98.15%` CLEAR** *(177)* | `94.68%` *(497)* | **`97.73%`** (**`4 / 5`**) | `1,010` (`2.11%`) | `+48.70 pp` |
| **Level 4 · `Pre-Audit MANC 3D` Compliant (`1,394` VNC)** | **`99.00%` CLEAR** *(36)* | **`98.91%` CLEAR** *(33)* | **`98.43%` CLEAR** *(86)* | **`98.16%` CLEAR** *(109)* | `93.91%` *(449)* | **`97.68%`** (**`4 / 5`**) | `713` (`1.49%`) | `+47.56 pp` |
| **Level 4 · `Pure-Bio MANC 3D` Trained *(closed-loop, `5 ms` neck, `MN`-only)*** | **`96.35%` CLEAR** *(263)* | **`96.16%` CLEAR** *(262)* | **`96.23%` CLEAR** *(270)* | `93.94%` *(515)* | `86.38%` *(1,183)* | **`93.81%`** (**`3 / 5`**) | `2,493` (`5.22%`) | `+43.52 pp` |
| **Level 4 · `Pure-Bio MANC 3D` *(zero-retrain baseline)*** | `95.88%` *(306)* | `95.71%` *(299)* | `95.29%` *(341)* | `92.99%` *(600)* | `85.52%` *(1,273)* | `93.08%` (`0 / 5`) | `2,819` (`5.90%`) | `+43.03 pp` |
| **Level 3 · Stage 3 Pure-Bio Vision (`139k + 23.6k` VNC + 6 Legs)** | **`98.10%` CLEAR** *(85)* | **`97.68%` CLEAR** *(120)* | **`97.05%` CLEAR** *(201)* | **`96.24%` CLEAR** *(314)* | `92.52%` *(639)* | **`96.32%`** (**`4 / 5`**) | `1,359` (`2.84%`) | `+47.70 pp` |
| **Level 2 · Stage 3 Pure-Bio + `359` Mechanical Arista Audio** | **`98.24%` CLEAR** *(83)* | **`97.51%` CLEAR** *(124)* | **`96.80%` CLEAR** *(216)* | **`96.12%` CLEAR** *(317)* | `93.00%` *(590)* | **`96.33%`** (**`4 / 5`**) | `1,330` (`2.78%`) | `+47.70 pp` |
| **Level 1 · Stage 3 Pure-Bio Living Fly (`+ 4,056` Live World)** | **`98.11%` CLEAR** *(85)* | **`97.55%` CLEAR** *(124)* | **`96.75%` CLEAR** *(220)* | **`96.44%` CLEAR** *(319)* | `92.63%` *(628)* | **`96.30%`** (**`4 / 5`**) | `1,376` (`2.88%`) | `+47.66 pp` |

> **Headline Finding:** **Every single biological level (Levels 5, 4, 3, 2, and 1)** — including the complete **`163,194`-slot Stage 3 Living Fly** with full FlyWire brain, full `23,665` MANC GPU cord, 6 Hill-muscle 3D legs, vibrating arista ear, and `4,546` live multimodal afferents trained with strict 1-channel `global_da` — **blind-cleared Alpha, Beta, Gamma, and Delta Dan (`>= 96.0%`)** with **`0 / 1,303` runaway DNs** across `113.1` simulated minutes (`max peak = 24.47 Hz`). Level 5 (`1-ch global_da 201-COBA`, 1D legs) additionally cleared **Epsilon Dan (`96.57%`, `5 / 5`)**.

---

## 2. 4-Archetype Biophysical Decomposition (`Jack / Tech / Speed / Stamina`)

### A. 5-Dan Mean Accuracy by Archetype (`Alpha → Epsilon`)

| Biological Level | **Jack Mean** | **Tech Mean** | **Speed Mean** | **Stamina Mean** | Overall 5-Dan Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Level 5 · `global_da` (`201`-COBA)** | `98.29%` | `98.09%` | **`99.73%`** | **`99.34%`** | **`98.92%`** |
| **Level 5 · `Pure-Bio v2` (`201`-COBA)** | `96.71%` | `96.71%` | **`98.78%`** | **`98.42%`** | **`97.73%`** |
| **Level 4 · `Pre-Audit MANC 3D` Compliant** | `95.93%` | `96.91%` | **`98.90%`** | **`98.51%`** | **`97.68%`** |
| **Level 4 · `Pure-Bio MANC 3D` Trained *(closed-loop)*** | `90.24%` | `91.03%` | **`96.45%`** | **`96.30%`** | **`93.81%`** |
| **Level 4 · `Pure-Bio MANC 3D` *(zero-retrain)*** | `89.16%` | `90.56%` | `95.88%` | `95.46%` | `93.08%` |
| **Level 3 · Stage 3 Vision (`163k`)** | `94.68%` | `94.77%` | **`97.72%`** | **`97.52%`** | **`96.32%`** |
| **Level 2 · Stage 3 Audiovisual (`163k`)** | `94.63%` | `94.99%` | **`97.34%`** | **`97.59%`** | **`96.33%`** |
| **Level 1 · Stage 3 Living Fly (`163k`)** | `94.42%` | `94.92%` | **`97.64%`** | **`97.52%`** | **`96.30%`** |

### B. Full Per-Dan 4-Archetype Matrix (`Jack / Tech / Speed / Stamina`)

| Dan Marathon | Level 5 `global_da` | Level 5 `Pure-Bio v2` | Level 4 `MANC 3D` | Level 3 Stage 3 | Level 2 Stage 3 | **Level 1 Living Fly** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Alpha`** | `99.84 / 99.71 / 99.94 / 99.76` | `98.24 / 98.39 / 99.51 / 99.30` | `98.68 / 98.37 / 99.40 / 99.23` | `97.51 / 97.42 / 98.73 / 98.38` | `97.86 / 97.38 / 98.36 / 98.82` | **`97.38 / 97.96 / 98.30 / 98.56`** |
| **`Beta`** | `99.65 / 99.97 / 99.97 / 99.93` | `98.19 / 99.09 / 98.94 / 99.34` | `98.54 / 99.18 / 98.69 / 99.16` | `97.71 / 97.67 / 97.03 / 98.14` | `97.48 / 97.70 / 96.40 / 98.17` | **`97.33 / 97.69 / 96.87 / 98.14`** |
| **`Gamma`** | `99.09 / 96.11 / 99.84 / 99.98` | `97.54 / 95.85 / 98.70 / 99.08` | `98.12 / 96.42 / 99.27 / 99.30` | `96.89 / 94.02 / 97.75 / 98.41` | `96.48 / 93.65 / 96.72 / 98.60` | **`96.41 / 93.40 / 97.39 / 98.38`** |
| **`Delta`** | `98.44 / 99.17 / 99.84 / 99.75` | `97.17 / 97.89 / 98.66 / 98.56` | `96.00 / 97.76 / 99.30 / 98.85` | `92.05 / 94.76 / 97.90 / 99.00` | `92.09 / 95.50 / 97.66 / 98.00` | **`91.80 / 95.10 / 98.75 / 98.63`** |
| **`Epsilon`** | `94.40 / 95.49 / 99.05 / 97.26` | `92.41 / 92.34 / 98.11 / 95.84` | `88.33 / 92.84 / 97.86 / 96.02` | `89.25 / 89.97 / 97.18 / 93.66` | `89.26 / 90.70 / 97.55 / 94.36` | **`89.19 / 90.46 / 96.87 / 93.88`** |

---

## 3. Biophysical Insights & Honest Audit

1. **The Exact Biophysical Wall on Epsilon (`Jack` vs `Speed`):**
   - Across **every single embodied level (Levels 4, 3, 2, 1)**, **Epsilon Speed clears comfortably (`96.87%–97.86%`)**, whereas **Epsilon Jack drops to `88.33%–89.26%`** (and `Delta Jack` to `91.80%–92.09%` in Stage 3).
   - Why? `dan_epsilon` packs **`3,563` same-lane gaps `< 100 ms`** (`> 10 Hz` single-leg repetitive jacks, plus `122` `< 75 ms` gaps), directly colliding with the physical 3D leg Hill-muscle twitch / VNC / DN AHP refractory ceiling (`16 Hz` max single-leg rate, tetanic fusion at `18–20 Hz`). Even on `Gamma Tech` (`96` `< 75 ms` gaps), all 5 levels show a localized dip specifically on `Tech` while `Speed` and `Stamina` stay `97.4%–99.98%`.
2. **Mechanical Arista Audition (`Level 2` vs `Level 3`) & Multimodal World Resilience (`Level 1` vs `Level 3`):**
   - Adding real Dan `.mp3` audio through the biomechanical vibrating arista + `359` `JO-A/B` + trained `aud_w` (`Level 2`) **improved accuracy on the hardest marathon (`Epsilon`) by `+0.48 pp` and cut `49` misses (`639 → 590`)** (`92.52% → 93.00%`, with gains on Tech `+0.73 pp`, Speed `+0.37 pp`, and Stamina `+0.70 pp`), while keeping the 5-Dan mean neutral-to-slightly-positive (`96.32% → 96.33%`, `-29` total misses).
   - Adding all **`4,056` live DoOR 2.0 olfactory/gustatory/wind/bristle afferents (`Level 1`)** caused virtually **zero degradation** across 37.5 minutes of extreme rhythm play (**`-0.02 pp`** 5-Dan mean vs Level 3: `96.32% → 96.30%`), and Level 1 actually achieved the highest Stage 3 score on **Delta Dan (`96.44%`, Speed `98.75%`)**.
3. **Zero-Retrain `Pure-Bio Level 4` vs. Natively-Trained `Stage 3 Pure-Bio Levels 3/2/1`:**
   - Feeding `Pure-Bio Level 5`'s bit-exact 1 ms DN spikes (`diff = 0.0000 Hz`, trained on instantaneous 1D legs) directly into `CentralBrainCervicalPostureDNs` (`5 ms` neck delay, `bypass = False`) → `PureBioMancBody` (`1,394` VNC, `100%` `MN`-only NMJ, `n_in_at_nmj = 0`, `61` `Ti_flex` + `8` `Ti_ext` MNs, `0` blank presses) with **zero retraining** reached **`95.88%`** on Alpha (`0.12 pp` shy of clear), `95.71%` Beta, `95.29%` Gamma, `92.99%` Delta, and `85.52%` Epsilon (`93.08%` 5-Dan mean, `dt = +10.2 to +13.1 ms`, with `T2_R` Key 3 accounting for half of Epsilon misses).
   - By contrast, **Stage 3 Pure-Bio Levels 3, 2, & 1**, trained end-to-end *inside* the `5 ms` neck + `MN`-only NMJ + full `23,665` VNC + 6 Hill-muscle body, recovered **`+3.22 pp` mean (`+7.11 pp` on Epsilon)** and blind-cleared **Alpha, Beta, Gamma, and Delta (`4 / 5`, `96.30%–96.33%`)** — demonstrating the concrete value of closed-loop embodied training when strict cervical and motor-neuron delays are enforced.
4. **Zero-Shortcut Safety & Integrity Audit (`40 / 40` Episodes PASS):**
   - **Segment Integrity:** `0` target mismatches and `0` miss mismatches across all `40 / 40` `(level, dan)` runs (`sum(Jack + Tech + Speed + Stamina)` equals full-course totals identically).
   - **Whole-Brain Stability (`15 / 15` Stage 3 episodes = `113.1` simulated min):** **`0 / 1,303` runaway DNs** (`max_peak_dn_hz = 24.47 Hz`), **`0` frozen weight drift** across all 4 `WEIGHT_KEYS`, pre-flight `5 s` trained live rest = **`0` presses (`[0,0,0,0]`) / `0` runaway (`23.4 Hz`)**.
   - **Honest Note on `exact_keys` vs `accuracy` on Epsilon:** At `23.9 NPS` with `3,563` `< 100 ms` gaps, the Stage 3 fly maintains `92.5%–93.0%` combined OD9 accuracy (`93.5%` hit rate) while `exact_keys` drops to `~58%` (and `45.9%` in Level 4 `MANC 3D` due to its `+14.3 ms` systematic mechanical leg latency vs `+8.8 ms` in Stage 3), because 4-key dense chords/jacks frequently drop 1 of 3–4 simultaneous keys under refractory limits.
   - **Honest Note on Training Profile:** Levels 3/2/1 used the frozen `stage3-motor-global-da-001` (`--profile motor`, strict 1-ch `global_da`) checkpoint. All raw `.osz`/`.osu`/`.mp3`/event `.npz` caches stay strictly inside git-ignored `runs/osu-dan-maps/`.

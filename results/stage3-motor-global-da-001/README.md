# Stage 3 Level 1 (`163k`-Slot Living Fly) — Multi-Speed `--profile motor` 1-Ch `global_da` Study (`stage3-motor-global-da-001`)

- **Date:** `2026-12-23` · **Author:** `@cknisaac` · **Provenance:** `RS-CKNISAAC-FAFB783-MANC123` · **Base Frozen Biology Commit:** `3b80878`
- **Architecture:** `139,248`-neuron FlyWire FAFB v783 GPU brain + full `23,665`-neuron Janelia `MANC v1.2.3` GPU VNC + 6-leg Hill-muscle 3D MuJoCo body (`100%` MN-only NMJ, `5 ms` neck delay, `t_ref = 3.0 ms` zero-masking posture DNs, graded non-spiking 2-compartment `APL`/`DPM`) + `201`-cell `COBA` optic lobe + `359` mechanical arista `JO-A/B` auditory neurons + `4,546` live DoOR 2.0 multimodal world afferents.
- **Operating Point (`--profile motor`, `--da-mode global_da`):** Full native visuomotor drive `visual_gain = (0.20, 0.31, 0.37, 0.23)` with strict **1-channel scalar `global_da`** dopamine broadcast (no per-lane reward wires), trained across a 2-pass multi-speed curriculum (`Pass 1 @ S=24`: 4 maps; `Pass 2 @ S=28`: 6 maps; `10` songs total with `15 s` quiet dark-rest `DPM 5-HT` consolidation between songs; `2.49 hrs` wall-clock on RTX 3080).
- **Strict Blind & Boss Discipline:** `unseen_human_pick.osu`, Boss Gauntlet charts, and future Dan collections remained **100% closed and untouched**. All local checkpoints and replays live inside git-ignored `runs/stage3-train-global-da-motor-001/`.

---

## 1. Headline Results (`S = 28` Core + Zero-Shot Held-Out Open Generalization)

| Map (`S=28`, Stage 3 Full `23,665` VNC) | Role | Naive Acc / Exact *(Misses, Mean `dt`)* | **1-Ch `global_da` Frozen** *(Misses, Excess, Mean `dt`)* | Delta Acc / Misses | Per-Key Misses `[D,F,J,K]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`04_cc_omega`** (`9.4 NPS`, `42%` LN) | Trained | `97.32%` / `96.10%` *(26, `+4.15 ms`)* | **`98.41%`** / `95.93%` *(12, `21` ex, `+2.88 ms`)* | **`+1.09 pp`** / **`-14`** | `[3, 0, 9, 0]` |
| **`01_aiae_nm`** (`3.7 NPS`, chords) | Trained | `97.92%` / `96.26%` *(18, `+3.43 ms`)* | **`99.09%`** / `96.42%` *(7, `21` ex, `+2.20 ms`)* | **`+1.17 pp`** / **`-11`** | `[0, 0, 5, 2]` |
| **`05_fd_another`** (`11.5 NPS`, streams) | Trained | `98.56%` / `97.80%` *(33, `+4.33 ms`)* | **`98.42%`** / `97.11%` *(22, `47` ex, `+2.43 ms`)* | `-0.14 pp` / **`-11`** | `[2, 0, 11, 9]` |
| **`13_lagtrain_delayed`** (`10.7 NPS`, `50%` LN) | **Held-Out** | `98.33%` / `95.80%` *(48, `+4.36 ms`)* | **`97.95%`** / `95.09%` *(43, `56` ex, `+2.47 ms`)* | `-0.37 pp` / **`-5`** | `[5, 0, 27, 11]` |
| **`06_cc_insane`** (`12.4 NPS`, `69%` LN) | **Held-Out** | `96.57%` / `95.51%` *(36, `+4.76 ms`)* | **`96.10%`** / `94.27%` *(41, `21` ex, `+3.51 ms`)* | `-0.47 pp` / `+5` | `[11, 1, 26, 3]` |
| **`15_cyber_inductance_nb4_11x`** (**`18.4 NPS`**) | **Held-Out** | `97.34%` / `95.09%` *(121, `+6.32 ms`)* | **`98.11%`** / `95.51%` *(70, `32` ex, `+4.69 ms`)* | **`+0.77 pp`** / **`-51`** | `[0, 2, 31, 37]` |
| **3-Map Core Mean** | Trained | `97.93%` / `96.72%` *(77 misses, `3.97 ms`)* | **`98.64%`** / `96.49%` *(**41 misses**, `2.50 ms`)* | **`+0.71 pp`** / **`-36` (`-46.8%`)** | — |
| **3-Map Held-Out Mean** | **Held-Out** | `97.41%` / `95.47%` *(205 misses, `5.15 ms`)* | **`97.39%`** / `94.96%` *(**154 misses**, `3.56 ms`)* | `-0.02 pp` / **`-51` (`-24.9%`)** | — |
| **All-6 `S=28` Mean** | Combined | `97.67%` / `96.09%` *(282 misses, `4.56 ms`)* | **`98.01%`** / `95.72%` *(**195 misses**, `3.03 ms`)* | **`+0.34 pp`** / **`-87` (`-30.9%`)** | — |

### Comparison Against Previous Level 1 Milestones

| Level 1 Milestone | VNC & Body | DA Mode | `01_aiae_nm` | `04_cc_omega` | `05_fd_another` | 3-Map Core Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unified `140,827` Pinnacle (`unified-complete-fly-001`) | `1,394` MANC + 4-leg | `comp_da` | `95.47%` | `97.56%` | `98.01%` | `97.01%` |
| Unified `140,827` `global_da` (`global-da-pinnacle-001`) | `1,394` MANC + 4-leg | **1-ch `global_da`** | `94.75%` | `96.84%` | `98.18%` | `96.59%` |
| Stage 3 `mb_necessity` (`stage3-mb-necessity-001`) | Full `23,665` MANC + 6-leg | **1-ch `global_da`** | `83.21%` | `88.58%` | `88.55%` | `86.78%` *(+15.96 pp vs naive)* |
| **Stage 3 `motor` (`stage3-motor-global-da-001`, this study)** | **Full `23,665` MANC + 6-leg** | **1-ch `global_da`** | **`99.09%`** | **`98.41%`** | **`98.42%`** | **`98.64%`** *(**+2.05 pp** vs Unified `global_da`)* |

---

## 2. Multi-Speed Transfer (`04_cc_omega`) & Strict Controls

| Metric / Control (`04_cc_omega`) | Result | Notes |
| :--- | :---: | :--- |
| **Frozen `S=24`** *(trained in Pass 1)* | **`97.68%`** (`95.59%` exact, `18` misses, `22` ex, `+1.26 ms`) | `[3, 2, 5, 8]` misses |
| **Frozen `S=28`** *(trained in Pass 2)* | **`98.41%`** (`95.93%` exact, `12` misses, `21` ex, `+2.88 ms`) | `[3, 0, 9, 0]` misses (**`0`** on Key 3!) |
| **Frozen `S=30`** *(**zero-shot speed**, never trained at S=30)* | **`97.65%`** (`96.27%` exact, `16` misses, `22` ex, `+0.68 ms`) | `[3, 2, 6, 5]` misses |
| **`mb_ablated` (`S=28`, KC+WED→MBON zeroed)** | `94.33%` (`93.22%` exact, `60` misses, `2` ex) | Trained MB cuts misses **`5×`** (`60 → 12`, **`+4.08 pp`**) |
| **`visual_off` (`S=28`, live audio + live world)** | **`0.01%`** (`0.00%` exact, `1,144/1,145` misses, `1` total press) | Confirms strict pixels-only visual causation |
| **`rotated` (`S=28`, lane-permuted)** | `26.37%` (**`+72.04 pp`** above chance) | Strong lane-specific sensory-motor mapping |
| **Trained 5 s Live Rest (`vis=None`, all `4,546` afferents + audio)** | **`0` presses (`[0,0,0,0]`), `0 / 1,303` runaway (`23.4 Hz`)** | Zero spontaneous false taps |

---

## 3. Audit, Consolidation & Honest Scientific Boundaries

- **100% Checkpoint & Replay Audit (`27 / 27` Episodes Verified):**
  - Run directory: `runs/stage3-train-global-da-motor-001` (`27/27` replay round-trips passed, `0` divergences, `0` frozen weight drift across all 4 `WEIGHT_KEYS`, `0 / 1,303` runaway DNs, `max_peak_dn_hz = 24.44 Hz`, total wall time `8,953.3 s` = `2.49 hrs`).
  - Consolidated `trained.npz` (strict Dale's Law `[0.0, 1.5]`, all finite): `kc_w` mean `0.8622` (`[0.6149, 1.1706]`), `kc_w_slow` mean `0.8642` (`[0.6116, 1.2852]` — virtually 1:1 `DPM 5-HT` consolidation), `aud_w` mean `0.8414`, `aud_w_slow` mean `0.8108`.
- **Honest Trade-off Between `--profile motor` and `--profile mb_necessity`:**
  - Because `--profile motor` starts at a high `97.67%` naive visuomotor baseline, Mushroom Body plasticity acts as a **miss-reduction & timing-sharpening booster** (cutting total misses across all 6 maps by **`-30.9%`**, `282 → 195`, sharpening `|mean_dt|` from `4.56 → 3.03 ms`, and lifting held-out `18.4 NPS` `15_cyber_inductance_nb4_11x` by `+0.77 pp` / `-51` misses).
  - The honest trade-off of strengthening `KC → MBON` (`0.675 → 0.862`) on an already near-ceiling `motor` fly is a slight rise in excess presses (`0.009 → 0.019` excess/note) and timing spread (`std_dt` `6.9 → 9.1 ms`), which slightly lowers combined OD9 accuracy on LN-heavy maps (`05_fd_another` `-0.14 pp`, `13_lagtrain_delayed` `-0.37 pp`, `06_cc_insane` `-0.47 pp`) even while raw misses drop on `5 / 6` maps.
  - Together, [stage3-mb-necessity-001](../stage3-mb-necessity-001/README.md) (`71.3% → 88.2%–90.3%`, `+33.8–37.0 pp` vs `mb_ablated`) establishes **causal Mushroom Body learning necessity**, while `stage3-motor-global-da-001` (`98.64%` core / `98.01%` 6-map mean, `99.09%` AiAe, `98.41%` CC, `98.42%` FD, `98.11%` held-out 18.4 NPS) establishes the **peak full-organism Stage 3 `163k` embodied performance** under strict 1-channel `global_da`.
  - Single training seed (`seed=8100`); blind/boss/Dan benchmarks remain strictly sealed.

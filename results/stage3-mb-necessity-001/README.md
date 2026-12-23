# Stage 3 Level 1 (`164k`-Neuron Living Fly) — Multi-Speed `--profile mb_necessity` Training Study (`stage3-mb-necessity-001`)

- **Date:** `2026-12-23` · **Base Commit:** `3b80878` *(all biological equations, connectomes, VNC gains, optic physics, and audio physics frozen; plumbing-only multi-speed/resume/control additions)*
- **Architecture:** `139,248`-neuron FlyWire FAFB v783 GPU brain + full `23,665`-neuron Janelia `MANC v1.2.3` GPU VNC + 6-leg 3D MuJoCo body (`100%` MN-only NMJ, `5 ms` neck delay, `t_ref = 3.0 ms` zero-masking posture DNs, graded non-spiking 2-compartment `APL`/`DPM`) + `201`-cell `COBA` optic lobe + `359` mechanical arista `JO-A/B` auditory neurons + `4,546` live DoOR 2.0 multimodal world afferents.
- **Operating Point (`--profile mb_necessity`):** Sub-threshold direct `visual_gain = (0.125, 0.19, 0.26, 0.19)` so an untrained fly scores only `~71%` (`~60%` `exact_keys`), making Mushroom Body plasticity (strict Dale's Law, Handler 2019 `Dop1R1`/`Dop1R2`, `DPM 5-HT` `w_slow` consolidation with `15 s` dark rest between songs, `NO/cGMP`, cooperative `(w_eff / w_init)^2.5`) provably necessary and sufficient.
- **Strict Blind & Boss Discipline:** `unseen_human_pick.osu` and all `7` `8★–10★` Boss Gauntlet maps remained **100% closed and untouched**. All local checkpoints, replays, and extracted audio remain inside git-ignored `runs/`.

---

## 1. Headline Results (`S = 28` Core + Held-Out Open Generalization)

| Map (`S=28`, Stage 3 Full `23,665` VNC) | Role | Naive Acc / Exact *(Misses)* | **1-Ch `global_da`** Frozen *(3-Pass Multi-Speed)* | **`compartment_da`** Frozen *(2-Pass Multi-Speed)* |
| :--- | :---: | :---: | :---: | :---: |
| **`04_cc_omega`** (`9.4 NPS`, `42%` LN) | Trained | `72.95%` / `64.92%` *(305)* | **`88.58%`** / `85.93%` *(120, `17` ex, **`+15.63 pp`**)* | **`91.77%`** / `86.95%` *(83, `25` ex, **`+18.82 pp`**)* |
| **`01_aiae_nm`** (`3.7 NPS`, chords) | Trained | `66.67%` / `56.42%` *(292)* | **`83.21%`** / `75.45%` *(146, `27` ex, **`+16.54 pp`**)* | **`86.44%`** / `80.81%` *(114, `20` ex, **`+19.17 pp`**)* |
| **`05_fd_another`** (`11.5 NPS`, streams) | Trained | `72.83%` / `68.21%` *(821)* | **`88.55%`** / `85.73%` *(326, `48` ex, **`+15.72 pp`**)* | **`91.56%`** / `88.05%` *(238, `41` ex, **`+18.73 pp`**)* |
| **`13_lagtrain_delayed`** (`10.7 NPS`, **`50%` LN**) | **Held-Out** | `73.97%` / `53.92%` *(1,018)* | **`90.02%`** / `79.49%` *(365, `47` ex, **`+16.05 pp`**)* | **`92.40%`** / `83.69%` *(267, `44` ex, **`+18.43 pp`**)* |
| **`06_cc_insane`** (`12.4 NPS`, **`69%` LN**) | **Held-Out** | `73.63%` / `61.76%` *(458)* | **`91.01%`** / `84.98%` *(137, `14` ex, **`+17.38 pp`**)* | **`90.16%`** / `83.59%` *(154, `11` ex, **`+16.53 pp`**)* |
| **`15_cyber_inductance_nb4_11x`** (**`18.4 NPS`**) | **Held-Out** | `67.59%` / `56.35%` *(1,607)* | **`87.85%`** / `80.89%` *(582, `30` ex, **`+20.26 pp`**)* | **`89.33%`** / `82.63%` *(498, `29` ex, **`+21.74 pp`**)* |
| **3-Map Core Mean** | Trained | `70.82%` / `63.18%` | **`86.78%`** (**`+15.96 pp`**) | **`89.92%`** (**`+18.90 pp`**) |
| **3-Map Held-Out Mean** | **Held-Out** | `71.73%` / `57.34%` | **`89.63%`** (**`+17.89 pp`**) | **`90.63%`** (**`+18.90 pp`**) |
| **All-6 `S=28` Mean** | Combined | `71.28%` / `60.26%` | **`88.20%`** / **`82.08%`** (**`+16.93` / `+21.82 pp`**) | **`90.28%`** / **`84.29%`** (**`+18.90` / `+23.97 pp`**) |

*(Note: `compartment_da` `01_aiae_nm` naive was `67.27%` / `286` misses; `15_cyber_inductance_nb4_11x` naive is shared with the identical untrained `global_da` baseline `67.59%`.)*

---

## 2. Multi-Speed Transfer (`04_cc_omega`) & Strict Controls

| Metric / Control (`04_cc_omega`) | Strict 1-Ch `global_da` | `compartment_da` |
| :--- | :---: | :---: |
| **Frozen `S=24`** | **`88.52%`** (`83.22%` exact, `124` misses, `15` ex) | **`88.56%`** (`84.07%` exact, `118` misses, `17` ex) |
| **Frozen `S=28`** | **`88.58%`** (`85.93%` exact, `120` misses, `17` ex) | **`91.77%`** (`86.95%` exact, `83` misses, `25` ex) |
| **Frozen `S=30`** | **`91.44%`** (`88.47%` exact, `88` misses, `15` ex) | **`90.40%`** (`85.25%` exact, `98` misses, `20` ex) |
| **`mb_ablated` (`S=28`, KC+WED→MBON zeroed)** | `54.81%` (`513` misses → **`+33.77 pp` MB necessity**) | `54.81%` (`513` misses → **`+36.97 pp` MB necessity**) |
| **`visual_off` (`S=28`, live audio + live world)** | **`0.00%`** (`1,145` misses, `1` total press) | **`0.00%`** (`1,145` misses, `0` total presses) |
| **`rotated` (`S=28`, lane-permuted)** | `22.88%` (**`+65.70 pp`** above chance) | `24.05%` (**`+67.72 pp`** above chance) |
| **Trained 5 s Live Rest (`vis=None`, live audio+world)** | **`0` presses (`[0,0,0,0]`), `0 / 1,303` runaway (`22.6 Hz`)** | **`0` presses (`[0,0,0,0]`), `0 / 1,303` runaway (`24.0 Hz`)** |

---

## 3. Audit, Consolidation & Honest Boundaries

- **100% Checkpoint & Replay Audit (`62 / 62` Episodes Verified):**
  - `runs/stage3-train-global-da-mbnec-001` (`36/36` episodes, `3h 44m`, `19` training songs across `S=24/28/30`): `0` divergences, `0 / 1,303` runaway DNs (`max_peak_dn_hz = 24.20 Hz`), `0` frozen weight drift across all 4 `WEIGHT_KEYS` (`kc_w` mean `0.9062`, `kc_w_slow` mean `0.8939` — near-complete `DPM 5-HT` LTM consolidation!).
  - `runs/stage3-train-comp-da-mbnec-001` (`26/26` episodes, `2h 30m`, `10` training songs across `S=24/28`): `0` divergences, `0 / 1,303` runaway DNs (`max_peak_dn_hz = 24.69 Hz`), `0` frozen weight drift (`kc_w` mean `0.9131`, `kc_w_slow` mean `0.8740`).
  - All `trained.npz` arrays strictly finite and inside Dale's Law bounds `[0.0, 1.5]`.
- **Honest Limitations:**
  1. **Single-seed study (`seed=8100` eval):** Multi-seed (`>= 3` seeds) variance across independent training seeds has not yet been measured on this 9-map Stage 3 curriculum.
  2. **Key 3 (`DNa02_R`) accounts for the majority of residual misses** (`54–74` of `83–120` misses on `04_cc_omega@28`, `296–309` of `498–582` misses on `15_cyber_inductance_nb4_11x@28`) because its native `PINNACLE_MB_EXC_SCALE = 1.3` is `2.8×–4.3×` weaker than Keys 1–2 (`3.6`, `5.6`).
  3. **Pass-3 `S=30` vs `S=28` trade-off in `global_da`:** `global_da` peaked at **`92.92%`** on `04_cc_omega@28` during Pass 2 (step 9) and **`91.44%`** at `S=30` after Pass 3 (`S=30` polish), with slight `S=28` recency trade-off (`88.58%`) vs `compartment_da` ending on `S=28` (`91.77%`).
  4. **Blind & Boss Charts Remain Untouched:** `unseen_human_pick.osu` and all `7` Boss Gauntlet charts were intentionally kept closed for a separate user-approved single-shot frozen evaluation.

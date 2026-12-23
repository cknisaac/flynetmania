# Rhythm Swarm

Rhythm Swarm investigates whether a biologically grounded simulation of a fruit fly’s nervous system can learn to play a four-key rhythm game through sensory input, motor control and dopamine-dependent synaptic plasticity.

[Watch the Level 5 model play](https://cknisaac.github.io/rhythm-swarm/#watch-level5-unified) · [Explore the interactive demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [Browse all recordings](https://cknisaac.github.io/rhythm-swarm/) · [Read the project state](PROJECT_STATE.md)

---

## How a real fruit fly works

Before building the simulation, we traced how a real *Drosophila melanogaster* turns photons hitting its compound eyes into coordinated leg movements — walking step-by-step from the retina, lamina, medulla, and `T4`/`T5` motion detectors through lobula/lobula-plate visual projection neurons, the mushroom body and central complex, premotor hubs, descending neurons, and the ventral nerve cord.

- **[Read the full walkthrough: How a fruit fly converts visual input to motor output](research/HOW_A_REAL_FLY_WORKS.md)**
- [How `T4` and `T5` figure out direction and space](research/T4_T5_DIRECTION_EXPLAINED.md)

---

## What we do

The model sees a 416 × 416 grayscale screen every 5 ms and hears causal audio (real song PCM or `[TimingPoints]`-only percussion through a biomechanical vibrating-arista ear in Levels 1–2, or 6-band percussion in the original Level 5 baseline). The game keeps note timestamps, target keys and documentary overlays outside the sensory inputs.

```mermaid
flowchart TD
    Screen[Screen pixels] --> Vision[FlyVis optic lobes]
    Vision --> VPN[Visual projection signals]
    VPN --> KC[423 Kenyon cells]
    KC <--> APL[APL inhibition]
    KC <--> DPM[DPM memory modulation]
    Sound[Percussion waveform] --> Ear[24 auditory units]
    Ear --> Syn[Modifiable synapses]
    KC --> Syn
    Syn --> MBON[17 mushroom body output neurons]
    MBON --> Premotor[Relays and premotor circuits]
    Premotor --> DN[4 descending neurons]
    VPN -->|Direct visual input| DN
    DN --> VNC[Ventral nerve cord]
    VNC --> Joint[Simulated leg movement]
    Joint -->|Position and velocity feedback| VNC
    Joint --> Keys[4 virtual keys]
    Keys --> Judge[OD9 game judgment]
    Judge -.->|Training feedback| DA[Dopamine signals]
    MBON -.->|Feedback neurons| DA
    DA -.->|Update synaptic strength| Syn
```

1. **Vision and hearing.** FlyVis processes motion and contrast. Visual projection neurons (VPNs) carry signals to the learning and motor circuits. Six audio frequency bands drive a simplified model of the fly’s antennal hearing pathway.
2. **Memory.** Kenyon cells (KCs) encode patterns of visual activity. The anterior paired lateral (APL) neuron limits activity through inhibition. The dorsal paired medial (DPM) neuron helps stabilize learned changes.
3. **Action selection.** Mushroom body output neurons (MBONs) combine learned visual and auditory inputs. Premotor circuits regulate competition between actions. Descending neurons (DNs) send commands to the ventral nerve cord (VNC).
4. **Movement.** Motor neurons drive simulated joints. The femoral chordotonal organ (FeCO) supplies movement feedback. A virtual switch registers a press or release when the joint crosses its threshold.
5. **Learning.** During training, the game converts judgments into reinforcement signals. Dopamine acts on recently active synapses. The model uses fixed update rules to change connection strengths. Evaluation freezes these learned weights.

[Level 5 source code](synapses/level5_v2_unified.py) · [Model assumptions](research/ASSUMPTIONS.md) · [Comparison with a living fly](research/BIOLOGICAL_COMPARISON.md)

---

## The 5 levels

The levels describe which biological systems the simulation includes, building bottom-up from the isolated learning circuit to a full multi-sensory brain and embodied fly — culminating in the **`140,923`-neuron Wave 2 Level 1 Fly** and opt-in **`163,194`-slot Stage 3 Fly** (full `23,665`-cell `MANC v1.2.3` GPU cord + 6 actuated Hill-muscle legs).

| Level | Main research question | Latest Pinnacle & Baseline Evidence |
|---|---|---|
| **5 · Learning circuit** | Can biophysical visual, auditory, and mushroom-body pathways learn 4-key timing and speed invariance? | [Pure-Bio Level 5 (Dale + Handler 2019)](results/pure-bio-level5-001/README.md) · [Phase 8 Pinnacle](results/osu-pinnacle-001/README.md) · [`201`-cell `COBA` optic](results/frontier3-coba-optic-001/README.md) · [Pure 1-ch `global_da`](results/global-da-pinnacle-001/README.md) · [Level 5 v2](results/level5-v2-unified-001/README.md) |
| **4 · Articulated legs** | Can the same DN spike trains drive a `1,394`-neuron `MANC v1.2.3` VNC and 3D articulated legs over spring-loaded keys? | [Pure-Bio `MN`-only `5 ms` neck](results/pure-bio-complete-fly-001/README.md) · [Phase 8 `MANC 3D`](results/osu-pinnacle-001/README.md) · [Free-standing `compliant` thorax](results/frontier3-embodied-hyperacuity-001/README.md) · [MuJoCo leg model](results/embodied-leg-001/README.md) |
| **3 · Whole brain** | What happens when learned `KC → MBON` connections run inside a full `139,248`-neuron FlyWire brain + `1,394`-neuron `MANC` VNC? | [Pure-Bio `140,843` CNS (Graded `APL`)](results/pure-bio-complete-fly-001/README.md) · [`140,642` CNS Pinnacle](results/complete-cns-pinnacle-001/README.md) · [7-Map `8★–10★` Blind Boss Gauntlet](results/complete-cns-boss-gauntlet-001/README.md) · [FlyWire `139k` network](results/whole-brain-139k-001/README.md) |
| **2 · Vision and hearing** | How does adding causal `JO-A/B` (`359`-neuron) antennal beat input affect whole-brain timing? | [Unified 5-Level `JO-A/B`](results/unified-complete-fly-001/README.md) · [Audio timing controls](results/level2-audiovisual-001/README.md) |
| **1 · Additional senses** | Can the complete fly stay stable and accurate while `4,056` DoOR 2.0 ORNs, GRNs, wind, bristles, and `121 → 131` ascending leg feedback fire live? | [Pure-Bio `140,843` Whole Fly](results/pure-bio-complete-fly-001/README.md) · [Unified `140,827`-Neuron Fly](results/unified-complete-fly-001/README.md) · [Pure 1-ch `global_da` Fly](results/global-da-pinnacle-001/README.md) · [Multisensory study](results/level1-world-001/README.md) |

**Does hearing the beat help?** In the dedicated [audiovisual plasticity study](results/level2-audiovisual-001/README.md), a smaller circuit trained with audio-visual plasticity scored higher with synchronized audio than with a `187 ms` delay in all `6/6` runs (`44.25%` vs. `41.80%`, `p = 0.03125`), while frozen transfer into the `139k` whole brain showed no phase advantage (`30.30%` sync vs. `32.40%` shifted). In the latest [Unified `140,827`-Neuron Fly](results/unified-complete-fly-001/README.md), live `359`-neuron `JO-A/B` chart audio similarly neither degrades visual precision nor adds a large free phase-locked boost without dedicated audiovisual plasticity (`L2_sync − L3_vision_only = +0.41 pp`, `L2_sync − L2_shifted187ms = +0.09 pp`).

---

## Results (latest)

### Wave 2 & Stage 3 · Level 1 with native posture, full `23,665` `MANC` cord & post-sweep hardening

The [140,923-neuron Wave 2 evaluation](results/wave2-native-003/README.md) averaged **97.23% on four Easy maps** and **85.31% on seven bosses** (blind synthetic chart 96.87%; all 23 runs `< 50 Hz` across `1,303` DNs). A subsequent end-to-end audit ([CAVEAT_SWEEP_2026_12_22.md](research/CAVEAT_SWEEP_2026_12_22.md)) resolved all 7 Tier-1 and 5 Tier-2 caveats (`124/124` CPU + `17/17` GPU tests PASS), lifting the `163,194`-slot Stage 3 full-cord fly (`23,665` `MANC` + 6 actuated legs + causal AGC arista + localized `APL`) from `58.02% → 96.59%` on untrained `04_cc_omega` (`0` under-keycap traps, `0/1,303` runaway DNs, peak `22.90 Hz` at `t_ref = 3.0 ms`). See the [Level 1 walkthrough](research/LEVEL1_COMPLETE_FLY_DETAILED.md) and [Stage 3 qualification](research/STAGE3_QUALIFICATION.md).

### Earlier evaluations

All headline evaluations below are strictly causal, pixels-only (`BoxEye` receptor intensities, zero chart peeking or lookahead), graded with native [osu!mania OD9 timing windows](research/PIPELINE.md#timing-reference), and paired with **`Naive` (`w = None`)**, **`MB-Ablated` (`kc_syn_scale = 0`)**, circularly lane-**`Rotated`**, and **`visual_off`** controls.

### 1. All 5 Biological Levels Unified (`Level 5 → 1` · `140,827`-Neuron Complete Digital Fly)

| Level & System | Benchmark Scope | **Trained Acc** (`Exact`) | Key Controls (`Naive` / `MB-Ablated` / `Rotated` / `visual_off`) | Biophysical Stability & Notes | Study |
|---|---|---:|---|---|---|
| **Level 5 · Isolated Circuit** (`423` KC → `17` MBON + FlyWire `2 kHz` DN bg + `slowpoke` BK AHP) | `7` real `.osu` maps × `4` speeds (`S=20, 25, 28, 30`; `64,204` judgments) | **98.83%** *(98.49%)* · `S=28`: **99.63%** | `S=28`: Naive `53.64%` (`+45.99 pp`), MB-Abl `51.91%` (`+47.72 pp`), Rot `26.18%`, `vis_off` `0.00%` | `19/19` biophysical gates PASS; peak combo **`2,920`**; blind `unseen_human_pick`: **`100.00%`** (`S=20`), **`99.66%`** (`S=28–30`) | [osu-pinnacle-001](results/osu-pinnacle-001/README.md) |
| **Level 5 · `185`-Cell `COBA` Optic Lobe** (`R1–R6 → HisCl1/Ort → L1/L2/L3 → Mi1/Tm1/Tm9 → T4 → VS → LC4/LC10`) | `11` episodes across `S=20, 28, 30` (zero retraining drop-in) | **99.76%** *(peak combo `3,000`)* | Naive `60.90%` (`+38.86 pp` MB necessity); `0.00%` `LC10` tap FP; `0/0/0` blank/steady/ramp | `V ∈ [-74.09, -3.66] mV`; `99.33%` concurrent LN retention; blind unseen **`99.92%–99.94%`** | [frontier3-coba-optic-001](results/frontier3-coba-optic-001/README.md) |
| **Level 5 · Microsaccadic Retinal Hyperacuity** (Juusola 2017 `ks = 13 → 5 px` rhabdomere contraction) | `07_planet_shaper` (`6.03★`, `S=20` optical crowding, zero retraining) | **96.30%** *(93.98%)* vs `84.59%` baseline (**`+11.71 pp`**) | Naive `47.86%` (`+48.44 pp`), MB-Abl `48.38%` (`+47.92 pp`), Rot `43.97%` | Misses cut `900 → 206`; zero regression across `04_cc_omega` (`99.94%`) & `07_planet_shaper S=28` (`99.26%`) | [frontier3-embodied-hyperacuity-001](results/frontier3-embodied-hyperacuity-001/README.md) |
| **Level 4 · `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo Legs** (`tethered` & free-standing `compliant` 2-DoF thorax) | `05_fd_another` (`3.82★`) & `04_cc_omega` (`3.23★`) at `S=28` (zero retraining) | **99.83% / 99.94%** `teth` · **99.67% / 99.83%** `comp` | Rotated `28.85%–29.73%` (FD) / `25.13%–25.58%` (CC); `0` blank presses across all gains | `04_cc_omega` **Full Combo** (`1,145`, `0` misses); `05_fd_another` `2,833` combo (`1` miss); `185`-COBA `MANC 3D`: **`99.82%` / `99.93%`** | [osu-pinnacle-001](results/osu-pinnacle-001/README.md) · [frontier3-embodied-hyperacuity-001](results/frontier3-embodied-hyperacuity-001/README.md) |
| **Level 3 · Complete `140,642`-Neuron Fly CNS** (`139,248` FlyWire brain + `1,394` `MANC` + 3D MuJoCo + `121 → 131` ANs) | `05_fd_another`, `04_cc_omega`, `01_aiae_nm`, blind `unseen_human_pick` (`S=28`) | **93.81%** (`94.37%` comp) FD · **94.00%** (`94.78%` comp) CC · **92.67%** unseen | `+28.65 pp` mean over Naive; `+69.39 pp` over Rotated; `visual_off` `0.00%–0.39%` | **`0/1,303` runaway DNs `> 50 Hz`**; `0` blank presses (`0 & 0.5 Hz`); native from-scratch `139k` learning: **`93.04%`** CC (vs Naive `68.17%`) | [complete-cns-pinnacle-001](results/complete-cns-pinnacle-001/README.md) |
| **Levels 5–1 Unified · Complete `140,827`-Neuron Digital Fly** (`185` COBA optic + `139,248` brain + `359` `JO-A/B` + `4,056` DoOR 2.0 ORNs/GRNs/wind/bristles + `1,394` `MANC` + `compliant` 2-DoF 3D legs + `121 → 131` ANs) | `4`-map suite (`05_fd_another`, `04_cc_omega`, `01_aiae_nm`, ONCE-only blind `unseen_human_pick`) at `S=28` | **97.43%** 4-map mean (**98.01%** FD · **97.56%** CC · **95.47%** AiAe · **98.68%** unseen) | Live-world Naive `75.21%` (`+22.22 pp`), Rotated (`+73.21 pp`), `visual_off` `0.18%` | **`0/1,303` runaway DNs `> 50 Hz`**; `0` false rest presses with all `4,546` afferents live; **`1.94×` real time** (CUDA Graph bit-exact, RTX 3080) | [unified-complete-fly-001](results/unified-complete-fly-001/README.md) |

### 2. Pure 1-Channel `global_da` (Zero Lane-Specific Dopamine Wires) vs. `compartment_da`

In [global-da-pinnacle-001](results/global-da-pinnacle-001/README.md), every `PAM` compartment receives the **exact same scalar reward burst** and every `PPL1` compartment receives the **exact same scalar punishment burst** (`r_4 == r_4[:, :1]`, `p_4 == p_4[:, :1]`, `h17 == 0`, trained 100% from scratch `w = None` strictly on the 3 `TRAIN_SLUGS` `01_aiae_nm`, `04_cc_omega`, `05_fd_another`). Shortening local tap eligibility (`30 ms`) and removing delayed cross-lane miss pulses eliminates the old `global_da` deficit:

| Benchmark Level & Metric | Prior `global_da` (`level5-v2-accuracy-001`) | **Pure 1-Ch `global_da` Pinnacle** | `compartment_da` Pinnacle | Gap (`global_da − comp_da`) | Controls & Stability |
|---|---:|---:|---:|---:|---|
| Level 5 · `v7` Optic (`7` Maps × `4` Speeds) | `32.40%` (`song`) | **98.78%** *(S=28: `99.59%`)* | `98.83%` *(S=28: `99.63%`)* | `-0.05 pp` | `S=28`: Naive `53.63%`, MB-Abl `51.91%`, `vis_off` `0.00%` |
| Level 5 · `185`-COBA Optic (`7` Maps × `4` Speeds) | — | **99.33%** *(S=28: `99.69%`)* | — | — | `S=28`: Naive `61.45%`, MB-Abl `54.89%`; blind unseen **`99.95%`** (`S=20, 28`) |
| Level 4 · `185`-COBA `MANC 3D` (`05_fd_another`, `teth` / `comp`) | — | **99.85% / 99.71%** | `99.82% / 99.67%` | `+0.03 / +0.04 pp` | `2,833` combo (`1` miss), `0` blank presses (`teth` & `comp`) |
| Level 4 · `185`-COBA `MANC 3D` (`04_cc_omega`, `teth` / `comp`) | — | **99.90% / 99.69%** | `99.93% / 99.83%` | `-0.03 / -0.14 pp` | `1,145` FC (`teth`), `813` combo (`comp`), Rot `25.42%` / `25.16%` |
| **Unified 5-Level `140,827`-Neuron Fly (`L1` 4-Map Mean)** | — | **96.42%** *(unseen `95.90%`)* | `97.43%` *(unseen `98.68%`)* | `-1.01 pp` | Live Naive `75.66%` (`+20.77 pp`), Rot `23.93%`, `vis_off` `0.03%`, **`0/1,303`** runaway DNs *(note: `1` false press in 5 s `4,546`-afferent rest gate; `0` in dark rest gates)* |
| **Native From-Scratch `139,248`-Neuron `global_da`** (`04_cc_omega`, `140,827` neurons) | — | **97.86%** *(Naive `80.83%`, **`+17.03 pp`**)* | — | — | `217` combo, Rot `26.31%`, `vis_off` `0.12%`, **`0/1,303`** runaway DNs |

### 3. 7-Map `8★–10★` Blind Boss Gauntlet & Biophysical Speed Wall (`S = 28`)

In [complete-cns-boss-gauntlet-001](results/complete-cns-boss-gauntlet-001/README.md), frozen weights trained strictly on `1.76★–3.82★` maps sight-read **7 iconic `8★–10★` human boss charts** (`40,959` notes / `44,673` judged targets, `39.0` min, `30–45 NPS`, zero retraining, zero chart peeking):

| Blind Boss Chart (`Stars`, `BPM`, `Peak NPS`) | Level 5 `1D` | Level 4 `MANC 3D` | **Level 3 `140,642` CNS** | `L3` Exact / Max Combo | `L3` Rotated (`ΔRot`) | `L3` `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|
| `galaxy_collapse` (`10.02★`, `270 BPM`, `41 NPS`) | `99.27%` | `98.94%` | **90.21%** | `75.16%` / `106` | `39.72%` (`+50.49 pp`) | `0 / 1,303` |
| `flamewall` (`9.14★`, `300 BPM`, `30 NPS`) | `98.67%` | `98.24%` | **88.57%** | `77.19%` / `84` | `42.88%` (`+45.69 pp`) | `0 / 1,303` |
| `deceit_violation` (`8.48★`, `250 BPM`, `30 NPS`, `11,457` notes) | `99.79%` | `99.37%` | **90.29%** | `84.02%` / `77` | `44.39%` (`+45.90 pp`) | `0 / 1,303` |
| `sendan_130` (`8.18★`, `260 BPM`, `35 NPS`) | `99.47%` | `99.05%` | **90.86%** | `76.60%` / `51` | `44.85%` (`+46.01 pp`) | `0 / 1,303` |
| `sendan_150` (`9.30★`, `299 BPM`, `38 NPS`) | `99.04%` | `98.33%` | **85.78%** | `65.96%` / `61` | `49.84%` (`+35.94 pp`) | `0 / 1,303` |
| `sendan_170` (`10.42★`, `340.6 BPM`, `45 NPS`) | `94.37%` | `93.38%` | **74.64%** | `46.26%` / `67` | `47.95%` (`+26.69 pp`) | `0 / 1,303` |
| `hall` (`8.63★`, `210 BPM`, `30 NPS`, `289` SVs, `1,519` `<75 ms` gaps) | `77.69%` | `77.64%` | **67.32%** | `59.95%` / `60` | `33.81%` (`+33.51 pp`) | `0 / 1,303` |
| **7-Boss Mean (`40,959` notes / `44,673` targets)** | **95.47%** | **94.99%** | **83.95%** | `69.31%` mean exact | `+40.60 pp` mean | **`0 / 1,303`** (`1.97×` RT) |

- **Biophysical Speed Wall (`< 75 ms` / `> 13.3 Hz`):** Across all `39.0` minutes of `30–45 NPS` visual storms, **`0 / 1,303` descending neurons** ever exceeded `50 Hz` (peak DN rate `37.48 Hz`, `APL` `29.63–30.22 Hz`, `0` blank presses). Accuracy drops specifically when single-lane inter-note gaps fall below **`75 ms` (`> 13.3 Hz`)** — `HALL` packs `1,519` `< 75 ms` same-lane gaps (`2,508` `< 100 ms` + `289` scroll-velocity shifts) and `sendan_170` packs `1,706` `< 100 ms` gaps, pushing directly into the fly's biophysical VNC/muscle-twitch & optic-adaptation refractory ceiling (single-leg 3D MuJoCo ceiling `16 Hz`, tetanic fusion at `18–20 Hz` in [embodied-leg-001](results/embodied-leg-001/README.md)).

### 4. Pure-Biology v2 Audit Resolution & Codebase Verification

Following a full primary-literature [Biological Fidelity Audit](results/biological-fidelity-audit-001/README.md) and [Codebase Bug Audit](results/codebase-audit-001/README.md), every `P0` and `P1` biological shortcut was implemented and verified with strict biophysical gates:

- **Optic Lobe (`coba_optic_lobe.py`, `201` core COBA cells / `205` compartments):** Separated true cholinergic sustained OFF **`L3 → Tm9`** (`-50.0 → -61.59 mV` on light / `-23.99 mV` OFF rebound) from true sustained ON **`L1 → Mi4`**, restored physiological **`VS` `tau_m = 20.0 ms`** separated from slow central speed adaptation (`7.5 s`), and cited **`Ort` (`HisCl2`)** on `L1–L3` (`99.94%` FD / `99.80%` CC FC / `99.97%` blind unseen FC drop-in).
- **Pure-Bio Level 5 ([pure-bio-level5-001](results/pure-bio-level5-001/README.md)):** Enforced **Strict Dale's Law** (`gi_from_kc == 0.0`, `w >= 0` cholinergic `KC → MBON` only), true **Handler et al. (2019)** `Dop1R1` forward-pairing LTD / `Dop1R2` backward-pairing LTP & `occ_gs` occlusion, slow inhibitory **`mAChR-B` `KC↔KC`** (*Manoim et al. 2022*), somatic `Shal` (`Kv4`) `I_A`, and split **`slowpoke` BK (`3 ms`) + `dSK` (`25 ms`)** AHP — passing **10/10 Pure-Bio gates** and reaching **`98.49%`** (`compartment_da`) / **`98.38%`** (1-channel `global_da`) 7-map `S=28` accuracy from scratch (`97.85%` 4-speed mean, **`99.97%` FC** blind unseen `S=20`, `0.00%` `visual_off`).
- **Pure-Bio `140,843`-Neuron Complete Fly ([pure-bio-complete-fly-001](results/pure-bio-complete-fly-001/README.md)):** Eliminated all four remaining whole-fly shortcuts simultaneously — **non-spiking graded-potential `APL_L/R` & `DPM_L/R`** (`0` spikes, bit-exact CUDA Graph), **native fast `5 ms` + slow `17-MBON → DN`** + physiological `t_ref_dn_ms = 3.0 ms` + split `BK+dSK`, **zero optic→VNC bypass** (verified `+5 ms` cervical neck delay through spiking central-brain hold/extensor DNs), and **`100%` `MN`-only NMJ actuation** (`n_in_at_nmj == 0`, `61` real `MANC` `Ti_flex` + `8` `Ti_ext` MNs across all 4 legs) — passing **5/5 Pure-Bio gates** (`0` downs in 5 s dark & live `4,546`-afferent multi-sensory rest, `0/1,303` runaway DNs).

### 5. Local Fly-vs-Human Arena

Play head-to-head 4K osu!mania locally against the biological fly brain (graded with the exact same `score_osu_4k` OD9 scorer, with built-in user pool + 7 `8★–10★` Boss Gauntlet charts when cached, custom `.osu` import, live **`185`-cell `COBA` optic lobe** toggle, and **`MANC 3D` free-standing `compliant` 2-DoF thorax** toggle):

```powershell
python -m synapses.fly_vs_human_match
```

> **Honest biological caveats:** The simulation (Level 5) uses real anatomical connectomes (FlyWire FAFB v783, Janelia `MANC v1.2.3`) and conductance-based cell/synapse dynamics, while several interfaces remain explicit engineering assumptions: assigning four rhythm-game keys to four specific descending neurons (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`), selective motor-neuron ensemble readout within the `1,394`-neuron `MANC` leg subset, laboratory OD9 timing-judgment reward proxies (though `global-da-pinnacle-001` removes per-lane dopamine wires via pure 1-channel `global_da`), and single-compartment LIF neurons for the `139,248`-neuron whole-brain background (vs. two-compartment `COBA-2C` in the isolated Level 5 core). Whether an actual living *Drosophila* could learn this task remains an open scientific question - I don't have a fruit fly to experiment with :(

---

## Replays

- **Watch online:** [Level 5 unified run](https://cknisaac.github.io/rhythm-swarm/#watch-level5-unified) · [3D MuJoCo articulated legs](https://cknisaac.github.io/rhythm-swarm/#watch-embodied-leg) · [Interactive browser brain demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [All recordings](https://cknisaac.github.io/rhythm-swarm/)
- **Play Undertow:** Open [game/index.html](game/index.html) from a local checkout in Chrome or Edge. Use **D F J K** to play the included track or import a four-key `.osz` beatmap. See the [game guide](game/README.md) for controls and file support.
- **Inspect a local replay:** Open [the replay viewer](tools/sensory_replay.html) locally and select [7201_audio.json](results/sensory-ladder-001/7201_audio.json) to inspect key presses and judgments beside the simulated screen.
- **Reproduce the research:** Start with [environment setup](results/vision-001/README.md#evidence-and-reproduction), [behavioral replay](behavior/README.md) and the [research requirements](AGENTS.md). Individual study reports list their data dependencies and verification commands.

---

## Author & Attribution

This repository (**Rhythm Swarm**, `https://github.com/cknisaac/rhythm-swarm`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/rhythm-swarm`.

<details>
<summary>Earlier experiments & milestones</summary>

The original one-key controller improved first-attempt Great or better from 5.2% to 32.1% on familiar notes and from 4.1% to 31.6% on unfamiliar speeds and rhythms. It missed about half the notes. Shuffled wiring performed better. [Read the evidence](results/local-001/README.md) · [Watch before and after](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) · [Watch a failed run](https://cknisaac.github.io/rhythm-swarm/#watch-failure)

- **Early circuit & plasticity studies:** [Descending map](results/descending-001/README.md) · [Visual KCs](results/synapse-001/README.md) · [Pairing order](results/pairing-001/README.md) · [Spike probe](results/transmission-001/README.md) · [Visual delay](results/visual-delay-001/README.md) · [Recorded DA physiology](results/physiology-001/README.md) · [Clearance](results/clearance-001/README.md) · [Specificity](results/specificity-001/crossed/README.md) · [Tonic DA](results/tonic-001/README.md)
- **Visual & behavioral milestones:** [Vision](results/vision-001/README.md) · [50 models](results/vision-002/README.md) · [Projection](results/projection-001/README.md) · [Crossing](results/crossing-001/README.md) · [Age control](results/age-001/README.md) · [Motor](results/motor-002/README.md) · [Prediction](results/prediction-001/README.md) · [Local OD9](results/local-001/README.md) · [Registration](results/registration-001/README.md) · [Four keys](results/keys-001/README.md) · [Continuous sequence](results/sequence-001/README.md) · [Visual interface assumptions](research/PROJECTION.md)

</details>

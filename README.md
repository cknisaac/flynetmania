# Rhythm Swarm

Rhythm Swarm investigates whether a biologically grounded simulation of a fruit fly’s nervous system can learn to play a four-key rhythm game through sensory input, motor control and dopamine-dependent synaptic plasticity.

[Watch Level 5 clear Emik Zeta Dan (S=34)](https://cknisaac.github.io/rhythm-swarm/#dan-zeta-emik-l5-s34-minimal) · [Watch Level 1 clear Delta Dan](https://cknisaac.github.io/rhythm-swarm/#dan-delta-l1) · [Explore the interactive demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [Browse Dan replays](https://cknisaac.github.io/rhythm-swarm/) · [Read the project state](PROJECT_STATE.md)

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

The levels describe which biological systems the simulation includes, building bottom-up from the isolated learning circuit to a full multi-sensory brain and embodied fly — culminating in the **`163,194`-slot Stage 3 Living Fly** (`201`-COBA optic v2 + `139,248` FlyWire FAFB v783 GPU brain + `359` mechanical arista `JO-A/B` + `4,056` DoOR 2.0 multimodal world afferents + full `23,665` Janelia `MANC v1.2.3` GPU cord + 6 actuated Hill-muscle 3D MuJoCo legs).

| Level | Biological Scope | Latest Verified Studies |
|---|---|---|
| **5 · Learning circuit** | `201`-COBA optic + `423` FlyWire KCs + `Inx5/6/7` + inhibitory `mAChR-B` + Strict Dale's Law + Handler 2019 `Dop1R1`/`Dop1R2` + `dDAT`/`NO` + `17` MBONs + `229` CX `PFL3` + split `BK+dSK` (`1D` legs) | [Pure-Bio Level 5](results/pure-bio-level5-001/README.md) · [Dan `Alpha→Epsilon`](results/dan-reform-alpha-epsilon-001/README.md) · [Pure 1-ch `global_da`](results/global-da-pinnacle-001/README.md) · [`201`-COBA optic](results/frontier3-coba-optic-001/README.md) |
| **4 · Articulated 3D legs** | Level 5 brain + `5 ms` spiking cervical posture DNs (`0` optic→VNC bypass) + `1,394`-cell `MANC v1.2.3` VNC (`100%` `MN`-only NMJ, `n_in_at_nmj = 0`) + free-standing `compliant` 3D MuJoCo legs | [Trained Pure-Bio L4 Dan](results/dan-reform-alpha-epsilon-001/README.md) · [Pure-Bio `MN`-only `5 ms` neck](results/pure-bio-complete-fly-001/README.md) · [Compliant thorax](results/frontier3-embodied-hyperacuity-001/README.md) |
| **3 · Whole CNS + 6 legs** | Entire `139,248`-neuron FlyWire FAFB v783 GPU brain (graded 2-comp `APL`/`DPM`, all `1,303` DNs live) + full `23,665` `MANC v1.2.3` GPU cord + 6 Hill-muscle 3D legs + closed-loop ANs | [Dan `Alpha→Epsilon`](results/dan-reform-alpha-epsilon-001/README.md) · [Stage 3 `motor global_da`](results/stage3-motor-global-da-001/README.md) · [7-Map Boss Gauntlet](results/complete-cns-boss-gauntlet-001/README.md) |
| **2 · Vision and hearing** | Level 3 + biomechanical vibrating arista + `NOMPC`/`Nanchung` hair-cell transduction + causal AGC driving all `359` real FlyWire `JO-A/B` neurons + `11` plastic `WED → MBON` edges | [Dan `Alpha→Epsilon` (`+0.48 pp` on `ε`)](results/dan-reform-alpha-epsilon-001/README.md) · [Audio timing controls](results/level2-audiovisual-001/README.md) |
| **1 · Full living fly** | **All 5 levels simultaneously:** Level 2 + `4,056` live DoOR 2.0 ORNs, sweet/bitter GRNs, `JO-C/E` wind, and `BM_*` bristles (`4,546` live afferents total) + strict 1-channel `global_da` | [Stage 3 `mb_necessity`](results/stage3-mb-necessity-001/README.md) · [Stage 3 `motor global_da`](results/stage3-motor-global-da-001/README.md) · [Dan `Alpha→Epsilon`](results/dan-reform-alpha-epsilon-001/README.md) · [Level 1 walkthrough](research/LEVEL1_COMPLETE_FLY_DETAILED.md) |

---

## Results (latest)

![Level 1 163k Living Fly clearing Reform Delta Dan at 96.44%](results/dan-reform-alpha-epsilon-001/l1_delta_clear_preview.png)

*Full `163,194`-slot Stage 3 Living Fly (`139,248` FlyWire brain + `23,665` MANC cord + 6 Hill-muscle 3D legs + vibrating arista + `4,546` live multimodal afferents, strict 1-channel `global_da`) blind-clearing **4K Dan ~ REFORM ~ Delta** (`96.44%` CLEAR, `Speed 98.75%`, `Stamina 98.63%`, `0 / 1,303` runaway DNs).*

All evaluations below are **100% strictly causal, pixels-only** (`BoxEye` receptor intensities, zero chart peeking or lookahead, zero backpropagation/surrogate gradients), graded with native [osu!mania OD9 timing windows](research/PIPELINE.md#timing-reference), and verified against `Naive`, `MB-Ablated`, lane-`Rotated`, `visual_off`, and `5 s` live-rest (`0` press) controls.

### 1. Blind 4K Dan ~ REFORM ~ (`Alpha → Zeta`) Across All 5 Pure-Bio Levels

In [dan-reform-alpha-epsilon-001](results/dan-reform-alpha-epsilon-001/README.md), [overnight-pinnacle-alpha-zeta-001](results/overnight-pinnacle-alpha-zeta-001/README.md), and [s34-alpha-zeta-v1-final](results/s34-alpha-zeta-v1-final/README.md), frozen checkpoints (never trained or tuned on any Dan chart) sight-read all **6 canonical `~7–8 min` continuous `OD9` marathons** (`Alpha → Epsilon` from Reform 2nd Pack + modern **Emik SAMPLE Pack 4 Reform Zeta**: *Vertex BETA / Weird Autumn 1.4× / Finixe 1.1× / Angel dust*, `58,383` notes / `58,988` judged targets across `45.2 min`, `18.9–23.9` mean NPS, `30–50` peak 1 s NPS; official clear = **`>= 96.00%`**):

| Pure-Bio Biological Level | **`Alpha`**<br>*(`19.2 NPS`)* | **`Beta`**<br>*(`18.9 NPS`)* | **`Gamma`**<br>*(`20.9 NPS`)* | **`Delta`**<br>*(`23.3 NPS`)* | **`Epsilon`**<br>*(`3,563` `<100ms`)* | **`Zeta` (Emik)**<br>*(`50 NPS`, `4,014` `<100ms`)* | **`α–ε` Mean** *(Clears)* | **`α–ζ` Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 5 · `Pure-Bio v2` (`S = 34`, Zero Retrain)** | **`99.20%` CLR** | **`99.12%` CLR** | **`99.07%` CLR** | **`98.83%` CLR** | **`97.20%` CLR** | **`96.89%` CLR** | **`98.68%`** (**`5/5`**) | **`98.39%` (`6/6`)** |
| **Level 5 · `Pure-Bio v2` (ZPD Pinnacle, `S = 28`)** | **`99.38%` CLR** | **`99.20%` CLR** | **`98.55%` CLR** | **`98.68%` CLR** | `95.86%` | `92.30%` | **`98.33%`** (`4/5`) | `97.33%` |
| **Level 5 · `Pure-Bio v2` (Baseline, `S = 28`)** | **`98.95%` CLR** | **`98.89%` CLR** | **`98.00%` CLR** | **`98.15%` CLR** | `94.68%` | — | `97.73%` (`4/5`) | — |
| **Level 4 · `Pure-Bio Trained`** *(5ms neck, `MN`-only, `S=28`)* | **`96.35%` CLR** | **`96.16%` CLR** | **`96.23%` CLR** | `93.94%` | `86.38%` | — | **`93.81%`** (`3/5`) | — |
| **Level 3 · Stage 3 Vision** *(`139k + 23.6k` + 6 Legs, `S=28`)* | **`98.10%` CLR** | **`97.68%` CLR** | **`97.05%` CLR** | **`96.24%` CLR** | `92.52%` | — | **`96.32%`** (`4/5`) | — |
| **Level 2 · Stage 3 + Arista Audio** *(+ `359` `JO-A/B`, `S=28`)* | **`98.24%` CLR** | **`97.51%` CLR** | **`96.80%` CLR** | **`96.12%` CLR** | `93.00%` | — | **`96.33%`** (`4/5`) | — |
| **Level 1 · Stage 3 Living Fly** *(+ `4,056` Live World, `S=28`)* | **`98.11%` CLR** | **`97.55%` CLR** | **`96.75%` CLR** | **`96.44%` CLR** | `92.63%` | — | **`96.30%`** (`4/5`) | — |
| **Level 1 · Stage 3 Living Fly** *(`v1 comp_da` push, `S=34`)* | — | — | — | — | **`94.82%`** | **`92.26%`** | — | — |

*(Pre-audit reference checkpoints: Level 5 `global-da-pinnacle-001` cleared all **`5/5`** `α–ε` at `S=28` including **Epsilon `96.57%`** [`98.92%` mean]; Pre-audit Level 4 `MANC 3D` cleared **`4/5`** [`97.68%` mean].)*

- **`v1` Final `S = 34` Milestone ([`s34-alpha-zeta-v1-final`](results/s34-alpha-zeta-v1-final/README.md)):** Forensic miss audits proved the `S = 28` wall was **display pixel merging** (`34 px` bars spanning `~62 ms` at `S = 28`). At human high-Dan scroll speed **`S = 34`** (zero retraining, frozen `3b80878`), **Level 5 `Pure-Bio v2`** blind-cleared **ALL `6 / 6` Reform Dans (`Alpha → Emik Zeta`, `98.39%` mean, `96.89%` Emik Zeta CLEAR** with `306` misses and `14` excess across `10,824` notes; [watch full `7:47` minimalist 3D replay](https://cknisaac.github.io/rhythm-swarm/#dan-zeta-emik-l5-s34-minimal)). **Stage 3 Level 1 (`163k` Living Fly)** reached **`94.82%` Epsilon** (`+2.19 pp`) and **`92.26%` Emik Zeta** (`0` live rest, `0/1,303` runaway; Left legs `~99.2%` on *Angel dust*, `80.4%` of misses on Right-leg `DNa03_R/DNa02_R` asymmetry).

- **Exact Biophysical Speed Wall on Epsilon (`Jack` vs `Speed`):** Every level clears **Epsilon Speed (`96.87%–98.11%`)**, while **Epsilon Jack (`89.19%` in Level 1)** collides directly with the physical 3D leg Hill-muscle twitch / refractory ceiling across `3,563` `< 100 ms` same-lane gaps (`16 Hz` single-leg ceiling, tetanic fusion at `18–20 Hz`).
- **Audition & Multimodal World Resilience:** Adding real song PCM through the vibrating arista (`Level 2`) boosted **Epsilon** by **`+0.48 pp` and cut `49` misses** vs vision-only `Level 3` (`92.52% → 93.00%`); adding `4,056` live DoOR 2.0 world afferents (`Level 1`) cost only **`-0.02 pp`** across all 5 marathons (`0 / 1,303` runaway DNs across `113.1` simulated min, `max peak = 24.47 Hz`).
- **Closed-Loop Embodied Training vs. Zero-Retrain:** Natively training **Pure-Bio Level 4** in 5 ms closed loop lifted blind Dan clears from `0/5` (`93.08%`) → **`3/5`** (`Alpha 96.35% / Beta 96.16% / Gamma 96.23%`, `-326` misses, `04_cc_omega = 99.21%` with `1` miss), while full `163k` Stage 3 embodied training pushed **Levels 3, 2, & 1** to **`4/5` (`Alpha → Delta` CLEAR)**.

### 2. Stage 3 `163,194`-Slot Living Fly Training: Causal `mb_necessity` vs. Peak `motor` (Strict 1-Ch `global_da`)

Starting from frozen post-audit biology (`3b80878`, after resolving all Round-1 `C1–C7`/`M1–M5` and Round-2 `R1–R6` caveats with `96/96` CPU + `18/18` GPU tests PASS), we ran two full multi-speed (`S = 24, 28, 30`) recorded Stage 3 studies with `15 s` quiet dark-rest `DPM 5-HT` consolidation between songs:

| Stage 3 `163k` Living Fly Study | DA Mode | Naive `S=28` (6-Map) | **Trained Frozen `S=28`** | Held-Out Zero-Shot (3 Open Maps) | Zero-Shot `S=30` (`04_cc_omega`) | Strict Controls (`04_cc_omega@28`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`stage3-mb-necessity-001`](results/stage3-mb-necessity-001/README.md)** *(Sub-threshold direct vision — causal MB proof)* | **1-Ch `global_da`**<br>`compartment_da` | `71.28%`<br>`71.38%` | **`88.20%`** *(+16.93 pp)*<br>**`90.28%`** *(+18.90 pp)* | **`89.63%`** *(+17.89 pp)*<br>**`90.63%`** *(+18.90 pp)* | **`91.44%`**<br>**`90.40%`** | `mb_ablated = 54.81%` (**`+33.8–37.0 pp`** MB necessity); `vis_off = 0.00%`; `5 s` live rest = **`0` presses**, **`0/1,303`** runaway |
| **[`stage3-motor-global-da-001`](results/stage3-motor-global-da-001/README.md)** *(Full visuomotor drive — peak organism)* | **1-Ch `global_da`** | `97.67%` *(282 misses)* | **`98.64%`** core / **`98.01%`** 6-map *(-30.9% misses)* | **`97.39%`** (`98.11%` `18.4 NPS` Cyber Inductance 1.1x) | **`97.65%`** *(+0.68 ms dt)* | `mb_ablated = 94.33%` (**`5×`** fewer misses: `60 → 12`); `vis_off = 0.01%`; `5 s` live rest = **`0` presses**, **`0/1,303`** runaway |

- **3-Map Core Records (`stage3-motor-global-da-001`, strict 1-ch `global_da`):** `01_aiae_nm` **`99.09%`** (`7` misses), `04_cc_omega` **`98.41%`** (`12` misses, `0` on Key 3), `05_fd_another` **`98.42%`** (`22` misses) — beating the earlier Unified `140,827` `global_da` (`96.59%`) by **`+2.05 pp`** despite adding the full `23,665` MANC cord, 6 Hill-muscle legs, mechanical arista ear, and zero biological shortcuts.

### 3. Pure-Biology v2 Audit Resolution & Verification

Following full primary-literature [Biological Fidelity](results/biological-fidelity-audit-001/README.md), [Codebase Bug](results/codebase-audit-001/README.md), and [End-to-End Caveat](research/CAVEAT_SWEEP_2026_12_22.md) audits, every `P0`/`P1` biological shortcut was eliminated and verified with strict biophysical gates:

- **Optic Lobe (`coba_optic_v2.py`, `201` core COBA cells):** True cholinergic sustained OFF **`L3 → Tm9`** separated from sustained ON **`L1 → Mi4`**, unbiased `T4+T5` motion detectors (`≤3.1%` speed error across `S=15..35`, `0.0 ms` `LC4` drift), physiological **`VS` `tau_m = 20.0 ms`**, and **`Ort` (`HisCl2`)** on `L1–L3`.
- **Pure-Bio Level 5 ([pure-bio-level5-001](results/pure-bio-level5-001/README.md)):** **Strict Dale's Law** (`gi_from_kc == 0.0`, `w >= 0`), true **Handler et al. (2019)** `Dop1R1` LTD / `Dop1R2` LTP + `occ_gs` occlusion, inhibitory **`mAChR-B` `KC↔KC`** (*Manoim et al. 2022*, `E_K = -80 mV` + lateral `Cav2` suppression), somatic `Shal` (`Kv4`) `I_A`, and split **`slowpoke` BK (`3 ms`) + `dSK` (`25 ms`)** AHP (`10/10` gates PASS; `98.49%` `comp_da` / `98.38%` `global_da` 7-map `S=28`, **`99.97%` FC** blind unseen `S=20`).
- **Pure-Bio Complete Fly ([pure-bio-complete-fly-001](results/pure-bio-complete-fly-001/README.md) & [Stage 3 Qualification](research/STAGE3_QUALIFICATION.md)):** Non-spiking **graded 2-compartment `APL`/`DPM`** (`0` spikes, bit-exact CUDA Graph), native fast `5 ms` + slow `17-MBON → DN` + physiological `t_ref = 3.0 ms` zero-masking posture DNs, **zero optic→VNC bypass (`+5 ms` cervical neck DNs)**, **`100%` `MN`-only NMJ** (`n_in_at_nmj == 0`), mechanical vibrating arista (`NOMPC`/`Nanchung` + causal AGC), and full **`23,665`-neuron `MANC v1.2.3` GPU cord** (`3.1M` edges) + 6 Hill-muscle 3D legs.

### 4. Local Fly-vs-Human Arena

Play head-to-head 4K osu!mania locally against the biological fly brain (graded with the exact same `score_osu_4k` OD9 scorer, with built-in user pool + cached Boss charts, custom `.osu` import, live `COBA` optic lobe toggle, and `MANC 3D` free-standing `compliant` 2-DoF thorax toggle):

```powershell
python -m synapses.fly_vs_human_match
```

> **Honest biological caveats:** The simulation uses real anatomical connectomes (FlyWire FAFB v783, Janelia `MANC v1.2.3`) and conductance-based cell/synapse dynamics, while several interfaces remain explicit engineering assumptions: assigning four rhythm-game keys to four specific descending neurons (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`), cross-specimen female-brain/male-VNC neck matching with normalized premotor gains (`86` actuating tibial MNs), laboratory OD9 timing-judgment reward proxies (even when broadcast via lane-agnostic 1-channel `global_da`), 4 high-resolution visual strips rather than full `~1,500`-ommatidia compound eyes, and single-compartment `COBA` LIF neurons for the `139,248`-neuron whole-brain background + `23,665`-neuron VNC (vs. two-compartment `COBA-2C` in the isolated Level 5 core). Whether an actual living *Drosophila* could learn this task remains an open scientific question - I don't have a fruit fly to experiment with :(

<details>
<summary>Pre-Stage-3 Pinnacle, 1-Ch global_da & 7-Map 8★–10★ Boss Gauntlet Benchmarks</summary>

#### 1. Earlier Unified `140,827`-Neuron Fly & 1-Ch `global_da` Pinnacle (`Level 5 → 1`)

| Level & System | Benchmark Scope | **Trained Acc** (`Exact`) | Key Controls (`Naive` / `MB-Ablated` / `Rotated` / `visual_off`) | Biophysical Stability & Notes | Study |
|---|---|---:|---|---|---|
| **Level 5 · Phase 8 Pinnacle** | `7` maps × `4` speeds (`64,204` judgments) | **98.83%** *(S=28: `99.63%`)* | `S=28`: Naive `53.64%`, MB-Abl `51.91%`, Rot `26.18%`, `vis_off` `0.00%` | `19/19` gates PASS; peak combo `2,920`; blind unseen `100.00%` (`S=20`) | [osu-pinnacle-001](results/osu-pinnacle-001/README.md) |
| **Level 5 · Pure 1-Ch `global_da` COBA** | `7` maps × `4` speeds (from scratch `w=None`) | **99.33%** *(S=28: `99.69%`)* | `S=28`: Naive `61.45%`, MB-Abl `54.89%`, `vis_off` `0.00%` | Blind unseen **`99.95%`** (`S=20, 28`), `0/0/0` blank/steady/ramp | [global-da-pinnacle-001](results/global-da-pinnacle-001/README.md) |
| **Level 4 · `MANC 3D` (`teth` / `comp`)** | `05_fd_another` & `04_cc_omega` (`S=28`) | **99.85% / 99.71%** FD · **99.90% / 99.69%** CC | Rot `25.16–29.43%`, `0` blank presses (`teth` & `comp`) | `04_cc_omega` FC (`1,145`, `0` misses), `2,833` combo FD | [global-da-pinnacle-001](results/global-da-pinnacle-001/README.md) · [frontier3-embodied-hyperacuity-001](results/frontier3-embodied-hyperacuity-001/README.md) |
| **Unified `140,827`-Neuron Fly (`comp_da` / `global_da`)** | `4`-map suite (`FD`, `CC`, `AiAe`, blind `unseen`) | **97.43%** `comp_da` / **96.42%** `global_da` | Live Naive `75.21–75.66%`, `vis_off` `0.03–0.18%` | **`0/1,303`** runaway DNs, `1.94×` RT; native `139k` `global_da` `97.86%` CC | [unified-complete-fly-001](results/unified-complete-fly-001/README.md) · [global-da-pinnacle-001](results/global-da-pinnacle-001/README.md) |
| **Wave 2 `140,923`-Neuron Native Fly** | `4` Easy + `7` Bosses | **97.23%** Easy / **85.31%** Bosses | Blind synthetic `96.87%`, `0` rest presses | `0/1,303` runaway DNs across all 23 final runs | [wave2-native-003](results/wave2-native-003/README.md) |

#### 2. Legacy 7-Map `8★–10★` Blind Boss Gauntlet (`S = 28`, `40,959` Notes / `39.0 min`)

| Blind Boss Chart (`Stars`, `BPM`, `Peak NPS`) | Level 5 `1D` | Level 4 `MANC 3D` | **Level 3 `140,642` CNS** | `L3` Exact / Max Combo | `L3` Rotated (`ΔRot`) | `L3` `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|
| `galaxy_collapse` (`10.02★`, `270 BPM`, `41 NPS`) | `99.27%` | `98.94%` | **90.21%** | `75.16%` / `106` | `39.72%` (`+50.49 pp`) | `0 / 1,303` |
| `flamewall` (`9.14★`, `300 BPM`, `30 NPS`) | `98.67%` | `98.24%` | **88.57%** | `77.19%` / `84` | `42.88%` (`+45.69 pp`) | `0 / 1,303` |
| `deceit_violation` (`8.48★`, `250 BPM`, `30 NPS`) | `99.79%` | `99.37%` | **90.29%** | `84.02%` / `77` | `44.39%` (`+45.90 pp`) | `0 / 1,303` |
| `sendan_130` (`8.18★`, `260 BPM`, `35 NPS`) | `99.47%` | `99.05%` | **90.86%** | `76.60%` / `51` | `44.85%` (`+46.01 pp`) | `0 / 1,303` |
| `sendan_150` (`9.30★`, `299 BPM`, `38 NPS`) | `99.04%` | `98.33%` | **85.78%** | `65.96%` / `61` | `49.84%` (`+35.94 pp`) | `0 / 1,303` |
| `sendan_170` (`10.42★`, `340.6 BPM`, `45 NPS`) | `94.37%` | `93.38%` | **74.64%** | `46.26%` / `67` | `47.95%` (`+26.69 pp`) | `0 / 1,303` |
| `hall` (`8.63★`, `210 BPM`, `289` SVs, `1,519` `<75ms`) | `77.69%` | `77.64%` | **67.32%** | `59.95%` / `60` | `33.81%` (`+33.51 pp`) | `0 / 1,303` |
| **7-Boss Mean (`44,673` targets)** | **95.47%** | **94.99%** | **83.95%** | `69.31%` exact | `+40.60 pp` mean | **`0 / 1,303`** ([report](results/complete-cns-boss-gauntlet-001/README.md)) |

</details>

---

## Replays

- **Watch online (Dan ~ REFORM ~ 3D Replays):** [Level 1 Delta CLEAR (`96.44%`)](https://cknisaac.github.io/rhythm-swarm/#watch-dan-delta-l1) · [Level 1 Alpha CLEAR (`98.11%`)](https://cknisaac.github.io/rhythm-swarm/#watch-dan-alpha-l1) · [L1 vs L5 Epsilon Speed](https://cknisaac.github.io/rhythm-swarm/#watch-dan-l1-vs-l5-epsilon) · [Interactive brain demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [All Dan replays](https://cknisaac.github.io/rhythm-swarm/)
- **Play Undertow:** Open [game/index.html](game/index.html) from a local checkout in Chrome or Edge. Use **D F J K** to play the included track or import a four-key `.osz` beatmap. See the [game guide](game/README.md) for controls and file support.
- **Inspect a local replay:** Open [the replay viewer](tools/sensory_replay.html) locally and select [7201_audio.json](results/sensory-ladder-001/7201_audio.json) to inspect key presses and judgments beside the simulated screen.
- **Reproduce the research:** Start with [environment setup](results/vision-001/README.md#evidence-and-reproduction), [behavioral replay](behavior/README.md) and the [research requirements](AGENTS.md). Individual study reports list their data dependencies and verification commands.

---

## Author & Attribution

This repository (**Rhythm Swarm**, `https://github.com/cknisaac/rhythm-swarm`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/rhythm-swarm`.

<details>
<summary>Earlier experiments & milestones</summary>

The original one-key controller improved first-attempt Great or better from 5.2% to 32.1% on familiar notes and from 4.1% to 31.6% on unfamiliar speeds and rhythms. It missed about half the notes. Shuffled wiring performed better. [Read the evidence](results/local-001/README.md)

- **Early circuit & plasticity studies:** [Descending map](results/descending-001/README.md) · [Visual KCs](results/synapse-001/README.md) · [Pairing order](results/pairing-001/README.md) · [Spike probe](results/transmission-001/README.md) · [Visual delay](results/visual-delay-001/README.md) · [Recorded DA physiology](results/physiology-001/README.md) · [Clearance](results/clearance-001/README.md) · [Specificity](results/specificity-001/crossed/README.md) · [Tonic DA](results/tonic-001/README.md)
- **Visual & behavioral milestones:** [Vision](results/vision-001/README.md) · [50 models](results/vision-002/README.md) · [Projection](results/projection-001/README.md) · [Crossing](results/crossing-001/README.md) · [Age control](results/age-001/README.md) · [Motor](results/motor-002/README.md) · [Prediction](results/prediction-001/README.md) · [Local OD9](results/local-001/README.md) · [Registration](results/registration-001/README.md) · [Four keys](results/keys-001/README.md) · [Continuous sequence](results/sequence-001/README.md) · [Visual interface assumptions](research/PROJECTION.md)

</details>

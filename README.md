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

The model sees a 416 × 416 grayscale screen every 5 ms. It also hears a generated 120 BPM percussion track. The game keeps note timestamps, target keys and documentary overlays outside the sensory inputs.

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

The levels describe which biological systems the simulation includes, building bottom-up from the isolated learning circuit to a full multi-sensory brain and embodied fly.

| Level | Main research question | Evidence |
|---|---|---|
| **5 · Learning circuit** | Can selected visual, auditory and motor pathways learn key timing? | [Level 5 v2 circuit](results/level5-v2-unified-001/README.md) · [Accuracy push](results/level5-v2-accuracy-001/README.md) · [Unified v1](results/level5-unified-bio-001/README.md) |
| **4 · Articulated legs** | Can the same motor signals press spring-loaded keys in a 3D simulation? | [MuJoCo leg model](results/embodied-leg-001/README.md) |
| **3 · Whole brain** | What changes when learned connections operate within a network of 139,248 neurons? | [FlyWire network](results/whole-brain-139k-001/README.md) |
| **2 · Vision and hearing** | Does training with a synchronized beat improve timing in the whole brain with articulated legs? | [Audio timing controls](results/level2-audiovisual-001/README.md) |
| **1 · Additional senses** | How do smell, taste, wind, touch and feedback from the legs affect performance? | [Multisensory study](results/level1-world-001/README.md) · [Complete 140,642-neuron CNS](results/complete-fly-cns-001/README.md) |

**Does hearing the beat help?** In a [separate audiovisual study](results/level2-audiovisual-001/README.md), a smaller circuit scored higher with synchronized audio than with a 187 ms delay in all six runs. The benefit did not transfer to the whole-brain model with articulated legs, which scored 30.30% with synchronized audio and 32.40% with delayed audio.

The model uses anatomical data from fruit flies. The key assignments, game feedback and parts of the sensory and motor pathways are engineering assumptions. Whether a living fly could learn this task remains an open question.

---

## Results (latest)

Across six seeds (`7201–7203` dev + untouched `7301–7303` out-of-sample), the latest [Level 5 v2 accuracy study](results/level5-v2-accuracy-001/README.md) (3-stage shaping with compartment-specific dopamine, 19/19 biophysical gates passing) improved **single-note accuracy from 21.56% to 47.55%** (cutting miss rate to 24.3%, `+0.134` utility) and **unseen song accuracy from 22.06% to 41.40%** (`51.1%` first-hit rate, vs. `18.79%` rotated and `0.84%` visual-off).

| Task (6-seed mean, OD9) | Before training | Single-pass v2 | Shaped v2 (latest) |
|---|---:|---:|---:|
| Single notes | 21.56% | 41.02% | **47.55%** *(49.29% exact)* |
| Two-key chords (post-practice) | 19.43% | 38.84% | **33.22%** *(15.42% exact)* |
| Continuous song | 22.06% | 40.48% | **41.40%** *(23.19% exact)* |

- **Single global dopamine channel (`global_da`):** Without per-key reinforcement wires, the shaped Level 5 v2 brain reached **32.40%** on unseen songs (vs. `23.30%` rotated and `0.62%` visual-off).
- **Zero-shot 3D embodied transfer (`Seed 7201`):** Dropping the exact same trained brain onto a **1,394-neuron `MANC v1.2.3` VNC + 3D compliant MuJoCo legs** preserved **48.07%** single-note accuracy and **41.87%** song accuracy with zero retraining.
- **Complete End-to-End Fly CNS (`140,642` neurons):** Coupling the full `139,248`-neuron FlyWire brain to the `1,394`-neuron MANC VNC and 3D MuJoCo legs runs at `2.25×` real time on an RTX 3080 (`32.04%–35.11%` closed-loop song accuracy, `0/1,303` DNs `> 50 Hz`). See [complete-fly-cns-001](results/complete-fly-cns-001/README.md).

Accuracy weights each note by its timing judgment and includes misses using [osu!mania Overall Difficulty 9 (OD9) timing windows](research/PIPELINE.md#timing-reference) at a fixed scroll speed of 800 pixels per second. Transfer across scroll speeds remains an open test.

---

## Replays

- **Watch online:** [Level 5 unified run](https://cknisaac.github.io/rhythm-swarm/#watch-level5-unified) · [3D MuJoCo articulated legs](https://cknisaac.github.io/rhythm-swarm/#watch-embodied-leg) · [Interactive browser brain demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [All recordings](https://cknisaac.github.io/rhythm-swarm/)
- **Play Undertow:** Open [game/index.html](game/index.html) from a local checkout in Chrome or Edge. Use **D F J K** to play the included track or import a four-key `.osz` beatmap. See the [game guide](game/README.md) for controls and file support.
- **Inspect a local replay:** Open [the replay viewer](tools/sensory_replay.html) locally and select [7201_audio.json](results/sensory-ladder-001/7201_audio.json) to inspect key presses and judgments beside the simulated screen.
- **Reproduce the research:** Start with [environment setup](results/vision-001/README.md#evidence-and-reproduction), [behavioral replay](behavior/README.md) and the [research requirements](AGENTS.md). Individual study reports list their data dependencies and verification commands.

<details>
<summary>Earlier experiments & milestones</summary>

The original one-key controller improved first-attempt Great or better from 5.2% to 32.1% on familiar notes and from 4.1% to 31.6% on unfamiliar speeds and rhythms. It missed about half the notes. Shuffled wiring performed better. [Read the evidence](results/local-001/README.md) · [Watch before and after](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) · [Watch a failed run](https://cknisaac.github.io/rhythm-swarm/#watch-failure)

- **Early circuit & plasticity studies:** [Descending map](results/descending-001/README.md) · [Visual KCs](results/synapse-001/README.md) · [Pairing order](results/pairing-001/README.md) · [Spike probe](results/transmission-001/README.md) · [Visual delay](results/visual-delay-001/README.md) · [Recorded DA physiology](results/physiology-001/README.md) · [Clearance](results/clearance-001/README.md) · [Specificity](results/specificity-001/crossed/README.md) · [Tonic DA](results/tonic-001/README.md)
- **Visual & behavioral milestones:** [Vision](results/vision-001/README.md) · [50 models](results/vision-002/README.md) · [Projection](results/projection-001/README.md) · [Crossing](results/crossing-001/README.md) · [Age control](results/age-001/README.md) · [Motor](results/motor-002/README.md) · [Prediction](results/prediction-001/README.md) · [Local OD9](results/local-001/README.md) · [Registration](results/registration-001/README.md) · [Four keys](results/keys-001/README.md) · [Continuous sequence](results/sequence-001/README.md) · [Visual interface assumptions](research/PROJECTION.md)

</details>

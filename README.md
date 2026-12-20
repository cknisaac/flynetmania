# Rhythm Swarm


update (19/12/2026):
level 5 (the most simplified fly wiring - designed to find the learning and processing limits of this fruit fly) is bascially completely biologically recreated*! now currently training and crafting a non-vibecoded report :)

*~95% recreated, trying to go further would lead to massive diminishing returns. although if anyone with more experience in this does come across this repo, please contact me about anything I missed c:



Rhythm Swarm investigates whether a biologically grounded simulation of a fruit fly’s nervous system can learn to play a four-key rhythm game through sensory input, motor control and dopamine-dependent synaptic plasticity.

[Watch the Level 5 model play](https://cknisaac.github.io/rhythm-swarm/#watch-level5-unified) · [Explore the interactive demo](https://cknisaac.github.io/rhythm-swarm/demo.html) · [Browse all recordings](https://cknisaac.github.io/rhythm-swarm/) · [Read the project state](PROJECT_STATE.md)

## What did the model learn?

Across six runs, the [unified Level 5 model](results/level5-unified-bio-001/README.md) improved its **song accuracy from 26.83% to 41.06%**. Coordinated presses remain difficult. In the separate two-key chord test, the model earned Great or better on both first presses for only 39 of 1,200 chords.

| Task | Before training | After training |
|---|---:|---:|
| Single notes | 20.23% | 39.66% |
| Two-key chords before chord practice | 27.27% | 40.72% |
| Continuous song | 26.83% | 41.06% |

Accuracy weights each note by its timing judgment and includes misses. The game uses [osu!mania Overall Difficulty 9 (OD9) timing windows](research/PIPELINE.md#timing-reference). These results use separate reinforcement signals for each key and a fixed scroll speed of 800 pixels per second. Transfer to other scroll speeds remains untested for this model.

## How Level 5 works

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

[Level 5 source code](synapses/level5_unified_bio.py) · [Model assumptions](research/ASSUMPTIONS.md) · [Comparison with a living fly](research/BIOLOGICAL_COMPARISON.md)

## Five levels of simulation

The levels describe which systems the simulation includes. Each study specifies its own training conditions and controls.

| Level | Main research question | Evidence |
|---|---|---|
| 5 · Learning circuit | Can selected visual, auditory and motor pathways learn key timing? | [Unified circuit](results/level5-unified-bio-001/README.md) |
| 4 · Articulated legs | Can the same motor signals press spring-loaded keys in a 3D simulation? | [MuJoCo leg model](results/embodied-leg-001/README.md) |
| 3 · Whole brain | What changes when learned connections operate within a network of 139,248 neurons? | [FlyWire network](results/whole-brain-139k-001/README.md) |
| 2 · Vision and hearing | Does training with a synchronized beat improve timing in the whole brain with articulated legs? | [Audio timing controls](results/level2-audiovisual-001/README.md) |
| 1 · Additional senses | How do smell, taste, wind, touch and feedback from the legs affect performance? | [Multisensory study](results/level1-world-001/README.md) |

**Does hearing the beat help?** In a [separate audiovisual study](results/level2-audiovisual-001/README.md), a smaller circuit scored higher with synchronized audio than with a 187 ms delay in all six runs. The benefit did not transfer to the whole-brain model with articulated legs. It scored 30.30% with synchronized audio and 32.40% with delayed audio.

The model uses anatomical data from fruit flies. The key assignments, game feedback and parts of the sensory and motor pathways are engineering assumptions. Whether a living fly could learn this task remains an open question.

## Run the game or inspect a replay

- **Play Undertow.** Open [game/index.html](game/index.html) from a local checkout in Chrome or Edge. Use **D F J K** to play the included track or import a four-key `.osz` beatmap. See the [game guide](game/README.md) for controls and file support.
- **Inspect a recorded run.** Open [the replay viewer](tools/sensory_replay.html) locally and select [7201_audio.json](results/sensory-ladder-001/7201_audio.json). The viewer displays key presses and judgments beside the simulated screen.
- **Reproduce the research.** Start with [environment setup](results/vision-001/README.md#evidence-and-reproduction), [behavioral replay](behavior/README.md) and the [research requirements](AGENTS.md). Individual study reports list their data dependencies and verification commands.

## Earlier experiments

The original one-key controller improved first-attempt Great or better from 5.2% to 32.1% on familiar notes and from 4.1% to 31.6% on unfamiliar speeds and rhythms. It missed about half the notes. Shuffled wiring performed better. [Read the evidence](results/local-001/README.md) · [Watch before and after](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) · [Watch a failed run](https://cknisaac.github.io/rhythm-swarm/#watch-failure)

<details>
<summary>Early circuit and plasticity studies</summary>

**From memory to movement.** The [descending circuit map](results/descending-001/README.md) traces three tracked outputs to DNp42 through MBON20 and to the landing neuron DNp10 through VES013.

**Biological plasticity study.** We traced [visual Kenyon cells to identified outputs](results/synapse-001/README.md) and tested how [the order of two signals changes transmission](results/pairing-001/README.md). [Watch the synapse test](https://cknisaac.github.io/rhythm-swarm/#watch-pairing).

**Can plasticity change timing?** A controlled [spike probe](results/transmission-001/README.md) switched an output neuron off and back on. With actual [moving-note inputs](results/visual-delay-001/README.md), changing the timing of stimulation changed the strength of the response. Its peak failed to shift consistently in all 18 conditions. [Watch the comparison](https://cknisaac.github.io/rhythm-swarm/#watch-delay).

**Recorded dopamine activity.** We [reconstructed 474 voltage recordings](results/physiology-001/README.md) and measured how the recorded spike times would affect [two modeled outputs](results/recorded-001/README.md). In four feeding conditions the group average passed both checks. Each had just one passing individual out of ten. [Watch the individual results](https://cknisaac.github.io/rhythm-swarm/#watch-recorded).

**Dopamine before the note.** When the [release model](results/clearance-001/README.md) carried activity into the movie, none of the timing effects passed across the observed range of resting rates. [Watch the empty-history control](https://cknisaac.github.io/rhythm-swarm/#watch-clearance).

**Why a response peaked before the note.** Replaying both screens through each learned state [separated the stripe from the moving cue](results/specificity-001/crossed/README.md). With immediate coincidence, eight of nine conditions showed ordered peaks for a one-frame intervention and none did for the full train. [Watch the comparison](https://cknisaac.github.io/rhythm-swarm/#watch-specificity).

**What happens without feedback?** The [steady dopamine control](results/tonic-001/README.md) produced temporary strengthening. Changing only the assumed firing after the recording could reverse the later result. [Watch both continuations](https://cknisaac.github.io/rhythm-swarm/#watch-tonic).

</details>

<details>
<summary>Visual processing and behavioral milestones</summary>

| Stage | Evidence | Finding |
|---|---|---|
| [Screen and optic lobe](results/vision-001/README.md) | [72 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-vision) | Seven of eight channels passed the first motion checks. |
| [50 models and visibility](results/vision-002/README.md) | [40 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-followup) | T4d polarity depends on speed. Model 000 retains direction and speed information. |
| [Projection to Kenyon cells](results/projection-001/README.md) | [Saved activity](results/projection-001/states.npz) | Visual information survives an approximate interface. Shuffled connections perform similarly. |
| [Crossing a stripe](results/crossing-001/README.md) | [32 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-crossing) | A weak onset cue appeared in the control. |
| [Matched onset duration](results/age-001/README.md) | [Corrected scores](results/age-001/scores.json) | Mixed-speed separation survives. Slow-speed timing remains inconsistent. |

### From vision to a virtual key

| Milestone | Evidence | Finding |
|---|---|---|
| 1 · Visual signal | Visual studies above | The modeled cells retain motion and location cues. Fast bright-edge polarity remains unresolved. |
| 2 · Control a key | [Motor test](results/motor-002/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-motor) | Opposite weight changes raised and lowered actual press counts. Disconnecting visual inputs restored baseline. |
| 3 · Reverse a preference | [Prediction study](results/prediction-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-prediction) | All three seeds learned the reversal. Extra taps and long-delay feedback remain problems. |
| 4–5 · Learn and transfer timing | [First OD9 study](results/timing-001/README.md) · [Compare](https://cknisaac.github.io/rhythm-swarm/#watch-early-comparison) | The first player learned to tap early and often. Both precision criteria failed. |
| 4 · Acquire timing with local memory | [Fresh OD9 study](results/local-001/README.md) · [Training footage](https://cknisaac.github.io/rhythm-swarm/#watch-training) | The model improved judgment utility and first-attempt precision while reducing excess presses. |
| 5 · Transfer timing | [Transfer results](results/local-001/transfer.json) · [Paired clip](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) | The same criteria passed on new speeds and syncopations. Results varied sharply across seeds. |
| 6 · Memory interference | [Repeat study](results/repeat-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-repeat) | Reduced updates after repeats improved precision and reduced silence. Early and extra presses exceeded adoption limits. |
| 7 · Left-eye anatomy | [Registration](results/registration-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-fields) | Native visual fields retained position and direction information. Localization missed the one-spacing target. |
| 8 · Plasticity | [Order sensitivity](results/order-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-order) | The local update reversed sign with stimulus order. The transfer utility criterion failed. |
| 9 · Four independent keys | [Key selection](results/keys-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-keys) | All three runs learned to select single keys. None transferred that skill to accurate pairs. |
| 10 · Continuous sequence | [Full results](results/sequence-001/README.md) · [Watch](https://cknisaac.github.io/rhythm-swarm/#watch-sequence) | Two runs improved with sequence practice and one regressed. The practiced players missed 495 of 636 notes. |

The [first](results/reversal-001/README.md) and [second](results/reversal-002/README.md) reversal attempts also failed. All recordings are retained. See [behavioral playback and reproduction](behavior/README.md) for commands.

[Watch the run that regressed](https://cknisaac.github.io/rhythm-swarm/#watch-regression) · [Visual interface assumptions](research/PROJECTION.md)

</details>

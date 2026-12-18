# Rhythm Swarm

Can a fly-inspired model learn to time a virtual key press from screen pixels and accuracy feedback? The experiment uses [fixed research requirements](AGENTS.md) and [bounded validation checks](research/ASSUMPTIONS.md).

**Yes, with substantial limits.** Across 12 runs the final model improved first-attempt Great or better from 5.2% to 32.1% on familiar notes and from 4.1% to 31.6% on unfamiliar speeds and rhythms. It missed about half the notes. Shuffled wiring performed better. [Read the evidence](results/local-001/README.md) · [Watch before and after](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) · [Watch a failed run](https://cknisaac.github.io/rhythm-swarm/#watch-failure)

**Four-key update.** All three players learned to select individual keys. Accurate chords and reliable full-piece performance remain out of reach. [Watch a complete piece](https://cknisaac.github.io/rhythm-swarm/#watch-sequence) · [Watch the run that regressed](https://cknisaac.github.io/rhythm-swarm/#watch-regression)

[Compare the modeled player with a living fruit fly](research/BIOLOGICAL_COMPARISON.md) · Side-by-side diagrams of vision, learning and timing.

**From memory to movement.** The [descending circuit map](results/descending-001/README.md) traces all three tracked outputs to DNp42 through MBON20 and to the landing neuron DNp10 through VES013. Both are candidates for a virtual switch. Movement and repeated timing remain untested.

**Biological plasticity study.** We traced [visual Kenyon cells to identified outputs](results/synapse-001/README.md) and tested how [the order of two signals changes transmission](results/pairing-001/README.md). [Watch the synapse test](https://cknisaac.github.io/rhythm-swarm/#watch-pairing). The previous player still uses engineered memory.

**Can plasticity change timing?** A controlled [spike probe](results/transmission-001/README.md) switched an output neuron off and back on. With actual [moving-note inputs](results/visual-delay-001/README.md), changing the timing of stimulation changed the strength of the response. Its peak failed to shift consistently in all 18 conditions. [Watch the comparison](https://cknisaac.github.io/rhythm-swarm/#watch-delay).

**Recorded dopamine activity.** We [reconstructed 474 voltage recordings](results/physiology-001/README.md) and measured how the recorded spike times would affect [two modeled outputs](results/recorded-001/README.md). In four feeding conditions the group average passed both checks. Each had just one passing individual out of ten. [Watch the individual results](https://cknisaac.github.io/rhythm-swarm/#watch-recorded).

**Dopamine before the note.** When the [release model](results/clearance-001/README.md) carried activity into the movie, none of the timing effects passed across the observed range of resting rates. [Watch the empty-history control](https://cknisaac.github.io/rhythm-swarm/#watch-clearance).

**Why a response peaked before the note.** Replaying both screens through each learned state [separated the stripe from the moving cue](results/specificity-001/crossed/README.md). With immediate coincidence, eight of nine conditions showed ordered peaks for a one-frame intervention and none did for the full train. [Watch the comparison](https://cknisaac.github.io/rhythm-swarm/#watch-specificity).

**What happens without feedback?** The [steady dopamine control](results/tonic-001/README.md) produced temporary strengthening. Changing only the assumed firing after the recording could reverse the later result. [Watch both continuations](https://cknisaac.github.io/rhythm-swarm/#watch-tonic).

## Recorded experiments

[▶ Watch all recordings](https://cknisaac.github.io/rhythm-swarm/) · Select a clip to play it in your browser.

| Stage | Evidence | Finding |
|---|---|---|
| [Screen and optic lobe](results/vision-001/README.md) | [72 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-vision) | Seven of eight channels passed the first motion checks. |
| [50 models and visibility](results/vision-002/README.md) | [40 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-followup) | T4d polarity depends on speed. Model 000 retains direction and speed information. |
| [Projection to Kenyon cells](results/projection-001/README.md) | [Saved activity](results/projection-001/states.npz) | Visual information survives an approximate interface. Shuffled connections perform similarly. |
| [Crossing a stripe](results/crossing-001/README.md) | [32 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-crossing) | A weak onset cue appeared in the control. |
| [Matched onset duration](results/age-001/README.md) | [Corrected scores](results/age-001/scores.json) | Mixed-speed separation survives. Slow-speed timing remains inconsistent. |

## From vision to a virtual key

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

**Scope.** A fly-inspired simulation combines a pretrained optic lobe, an approximate projection onto published connectivity, synthetic learning rules and one or four virtual switches. Only rendered screen pixels enter vision. Learning uses scalar feedback per switch. Timestamps and labels stay in the environment and offline audit. These experiments cannot establish how a live fly would play.

[Environment and reproduction](results/vision-001/README.md#evidence-and-reproduction) · [Pipeline and OD9 reference](research/PIPELINE.md) · [Visual interface assumptions](research/PROJECTION.md)

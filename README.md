# Rhythm Swarm

Can a fly-inspired model learn to time a virtual key press from screen pixels and accuracy feedback? The experiment uses [fixed research requirements](AGENTS.md) and [bounded validation checks](research/ASSUMPTIONS.md).

## Recorded experiments

| Stage | Evidence | Finding |
|---|---|---|
| [Screen and optic lobe](results/vision-001/README.md) | [72 s replay](results/vision-001/vision.mp4) | Seven of eight channels passed the first motion checks. |
| [50 models and visibility](results/vision-002/README.md) | [40 s replay](results/vision-002/followup.mp4) | T4d polarity depends on speed. Model 000 retains direction and speed information. |
| [Projection to Kenyon cells](results/projection-001/README.md) | [Saved activity](results/projection-001/states.npz) | Visual information survives an approximate interface. Shuffled connections perform similarly. |
| [Crossing a stripe](results/crossing-001/README.md) | [32 s replay](results/crossing-001/crossing.mp4) | A weak onset cue appeared in the control. |
| [Matched onset duration](results/age-001/README.md) | [Corrected scores](results/age-001/scores.json) | Mixed-speed separation survives. Slow-speed timing remains inconsistent. |

## From vision to a virtual key

| Milestone | Evidence | Finding |
|---|---|---|
| 1 · Visual signal | Visual studies above | The modeled cells retain motion and location cues. Fast bright-edge polarity remains unresolved. |
| 2 · Control a key | [Motor test](results/motor-002/README.md) · [Watch](results/motor-002/motor.mp4) | Opposite weight changes raised and lowered actual press counts. Disconnecting visual inputs restored baseline. |
| 3 · Reverse a preference | [Prediction study](results/prediction-001/README.md) · [Watch](results/prediction-001/reversal.mp4) | All three seeds learned the reversal. Extra taps and long-delay feedback remain problems. |
| 4–5 · Learn and transfer timing | [First OD9 study](results/timing-001/README.md) · [Compare](results/timing-001/comparison.mp4) | The first player learned to tap early and often. Both precision criteria failed. |

The [first](results/reversal-001/README.md) and [second](results/reversal-002/README.md) reversal attempts also failed. All recordings are retained. See [behavioral playback and reproduction](behavior/README.md) for commands.

**Scope.** A fly-inspired simulation combines a pretrained optic lobe, an approximate projection onto published connectivity, synthetic learning rules and one virtual switch. Only rendered screen pixels enter vision. Learning uses scalar feedback. Timestamps and labels stay in the environment and offline audit. These experiments cannot establish how a live fly would play.

[Environment and reproduction](results/vision-001/README.md#evidence-and-reproduction) · [Pipeline and OD9 reference](research/PIPELINE.md) · [Visual interface assumptions](research/PROJECTION.md)

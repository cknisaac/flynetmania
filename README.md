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

**Current boundary.** The sensory front end and offline diagnostics run on recorded pixels. No game policy has been trained. The fast-edge fidelity check remains failed. The spatial interface to measured connectivity is synthetic and the model cannot establish how a live animal would play. The experiments do not justify adjusting weights to improve the diagnostic.

[Environment and reproduction](results/vision-001/README.md#evidence-and-reproduction) · [Pipeline and OD9 reference](research/PIPELINE.md) · [Visual interface assumptions](research/PROJECTION.md)

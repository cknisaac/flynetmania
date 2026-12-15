# Projection 001 · Can the visual signal reach Kenyon cells?

**Yes in the engineered spatial model.** This experiment cannot establish a uniquely effective wiring arrangement or anatomical correspondence to the monitor. [Assumptions and sources](../../research/PROJECTION.md) · [All scores](results.json) · [Saved projection and states](states.npz)

The synthetic alignment covered 249 of the 250 unique visual fields with numerical metadata. The median distance from a field center to the peak sampled position was 5.19 pixels. This measures registration to our own assumed geometry. Of the 79 input rows in the published matrix, 51 had mapped direct or relay routes reaching 142 of the 147 target columns. Between 129 and 138 columns had activity above 1e−7 at least once on these trajectories.

| Channel mixture seed | Position | Direction | Speed | KCs active |
|---|---:|---:|---:|---:|
| 818 | 96.5% | 100% | 96.5% | 129 |
| 819 | 97.5% | 100% | 97.5% | 130 |
| 820 | 97% | 98.5% | 96% | 138 |

All three passed the engineering screen for position and direction. Rewiring while preserving both degrees produced 95.5–96.5% position, 100% direction and 96.5–98% speed. Random inputs produced 95.5–98%, 100% and 96–98% respectively. Scores overlap. These simple tasks provide no compelling evidence that the measured connectivity is required. No extra results were used to choose a seed.

These are the same 1,200 [paired movies](../vision-002/README.md) and splits, with new offline linear probes. Responses are simultaneous projections of the final visual state. The relay is instantaneous. Neither a synaptic time course nor a policy has been validated. Reconstruct using the baseline and visibility recordings and `python -m vision.projection runs/visibility-001 runs/new-projection`. The first run downloads three checksum-pinned public CSVs. The archive contains ordered IDs, pooling matrix, gains, masks encoded as zero contacts, mixtures, control wiring and per-trial states in position, direction and speed order.

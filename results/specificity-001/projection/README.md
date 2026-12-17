# Reinforcement duration changes the timing result

[Protocol](../../../research/SPECIFICITY.md) · [Inputs](study.json) · [Results](summary.json) · [Archive origin](../../visual-delay-001/README.md)

A local coincidence rule reduced the modeled strength of 40 eligible inputs onto MBON05 in proportion to simultaneous activity and reinforcement. All reductions are per unit learning rate, measured before saturation. We varied the time of an external signal while replaying the same recorded screen. Each of the three interventions started from the same state.

| Speed | Projection | One frame, peak times in ms | Five pulses, peak times in ms |
|---:|---:|---|---|
| 650 | 818 | 865 / 1050 / 1180 | 1245 / 1245 / 1255 |
| 650 | 819 | 5 / 80 / 85 | 80 / 80 / 80 |
| 650 | 820 | 950 / 1015 / 1160 | 1090 / 1160 / 1165 |
| 800 | 818 | 720 / 1055 / 1155 | 1225 / 1230 / 1235 |
| 800 | 819 | 5 / 80 / 85 | 80 / 80 / 80 |
| 800 | 820 | 860 / 1020 / 1140 | 1140 / 1145 / 1145 |
| 950 | 818 | 765 / 1055 / 1145 | 1220 / 1220 / 1225 |
| 950 | 819 | no unique positive peak / 80 / 85 | 80 / 80 / 80 |
| 950 | 820 | 880 / 1030 / 1125 | 1125 / 1125 / 1130 |

The triplets give the peak reduction in input after matched stripe subtraction for 900, 1,000 and 1,100 ms interventions. The single 5 ms sample is a diagnostic limit. The train spans 580 ms including four gaps. With no threshold the peaks advanced in order for 8/9 and 2/9 conditions respectively. **Ordering alone is insufficient.** Two apparent single-frame successes occurred before the first visible note, at 560 and 640 ms. Across both durations, no shared gate worked for all nine. The highest simultaneous counts were eight of nine over 1,002 partitions and three over 49,630. No cutoffs were selected.

The subtraction compares note training followed by note replay against stripe training followed by stripe replay. Different learned weights can change the response to the common stripe even while the pixels are identical. This comparison cannot isolate a response specific to the moving cue.

The archives contain zero initial loss, the sampled frames, both sets of ungated synaptic changes and input reductions, every distinct local threshold and peak triplet, and pass flags on the shared threshold grid. A cutoff excludes values equal to it. Zero activity makes zero contribution. Values within 1e-12 of the maximum count as ties. A missing unique positive peak is encoded as −1. Run `python -m synapses.coincidence --verify` from the repository root to reconstruct all values from the verified movie streams. This is a stimulation study without a player, key presses or OD9 scores.

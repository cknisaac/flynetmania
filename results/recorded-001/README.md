# Recorded dopamine spikes changed the timing result, with low consistency

[Watch the 36 s comparison](https://cknisaac.github.io/rhythm-swarm/#watch-recorded) · [Design](../../research/RECORDED.md) · [Animal recordings and attribution](../physiology-001/README.md) · [Study](study.json) · [Measurements](summary.json)

**No combination passed both checks across all three baseline choices.** When we used only preceding spikes to estimate each fly's baseline, the five-second model's transmitted effect passed both checks for 4 of 18 feeding conditions. In each of those four cases only 1 of the 10 individual recordings passed both checks. The two punishment alignments yielded 0 of 18 each for this rule. A population-average effect is weak evidence for a single animal.

This is a first-order sensitivity experiment. We replayed the [same pixel-driven visual activity](../visual-delay-001/README.md) with the original millisecond spike detections from 12 punishment and 10 feeding trials of the PPL103 type. The animal recordings were acquired separately from the simulated movie. We measured how each proposed rule would initially change transmission per unit coupling. No absolute gain, calibrated voltage response, learned policy, game reward or motor command is inferred.

## What counted as success?

Each clock, rule and baseline had 18 comparisons covering three speeds, three projections and two MBON12 outputs. Each comparison required the expected sign of the mean drive change over the entire 2 s replay at all three alignments, and a unique positive peak in the expected direction that moved strictly later at 900, 1,000 and 1,100 ms. Expected change is a reduction for punishment and an increase for feeding. Stripe-only changes were subtracted during analysis. These conditions share flies and stimuli and are not independent estimates of performance.

Table entries give **expected sign / ordered peak / both**, each out of 18. Prior uses the fly's recorded history before the segment. Rest subtracts the mean of 20 independently recorded flies. Raw uses no subtraction.

| Stimulus clock | Rule or state | Prior | Rest | Raw |
|---|---|---|---|---|
| Punishment 4 s | Coincidence | 6 / 3 / 3 | 6 / 4 / 3 | 6 / 0 / 0 |
| | Transmitted | 3 / 3 / 0 | 3 / 3 / 0 | 3 / 0 / 0 |
| | Fast | 3 / 3 / 0 | 3 / 4 / 0 | 3 / 3 / 0 |
| Punishment 5 s | Coincidence | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| | Transmitted | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| | Fast | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| Feeding 5 s | Coincidence | 9 / 1 / 0 | 12 / 4 / 4 | 12 / 0 / 0 |
| | Transmitted | 15 / 4 / 4 | 4 / 2 / 2 | 6 / 0 / 0 |
| | Fast | 13 / 11 / 6 | 15 / 5 / 5 | 9 / 0 / 0 |

The coincidence reference is an extrapolation. The other two rows describe different states of the same model. The fast state is the eventual effect if both inputs are shut off and induction finishes. It is not the effect transmitted at 2 s. The rate of activity at an axon does not uniquely determine dopamine at each bouton. Neither baseline subtraction nor the conversion from spikes to brief rate inputs has been established in these cells.

The alignment matters. At 800 px/s, mixture 818 and output index 1, the prior-adjusted coincidence reference gave peaks at 1,085 / 1,150 / 1,155 ms with the 4 s clock and 700 / 700 / 695 ms with the 5 s clock. Only 2 of the 12 recordings passed both checks in the first case. [Independent timing evidence](../physiology-001/README.md#cross-check-of-the-1-s-discrepancy) favors 4 s, but no exact trigger is available. The 2 s movie stops before much of the recorded response to feeding. Avoid interpreting these results as a failure of learning in animals.

## Replay

The [clip](recorded.mp4) shows the 10 feeding recordings, the first fly's 4–6 s segment applied to the 800 px/s, mixture 818 movie, and every group passing both checks for the transmitted, prior-adjusted feeding condition. Cell numbers 1 and 2 denote output indices 0 and 1. The activity bars give the sensitivity of transmitted weights at each time. Use `python -m synapses.recorded_playback runs/new-recorded.mp4` for a new rendering.

Run `python -m synapses.recorded --verify`. The script recomputes all 486 comparisons from source events and sensory activity, checks every change array and replays the first fly's central alignment stepwise against the integrated solution. Each of the 36 archives stores all 47 distinct visual slots contributing 53 eligible connections across two outputs. The last two dimensions of `mean_drive_change` are output and 5 ms frame. The `changes` axes follow [study.json](study.json). The 800 px/s, 818 files also retain all 2,001 states from zero change for the first fly, prior baseline and 1,000 ms alignment. Call `history` in [the implementation](../../synapses/recorded.py) to reconstruct any other trajectory. [Tests](../../tests/test_recorded.py) check the causal baseline and compare the sensitivity result to small changes in the bounded dynamics at two gains. Nominal stimuli have no special representation inside either local update.

Animal event data adapted from [Huang, Luo et al., 2024](https://doi.org/10.5281/zenodo.10998457) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include conversion to zero-based milliseconds, segment selection, baseline comparisons and combination with simulated visual inputs.

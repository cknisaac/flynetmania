# Stage 6 · Credit for a second press

[Watch the comparison](https://cknisaac.github.io/rhythm-swarm/#watch-repeat) · [Locked comparison](../../research/REPEAT.md) · [Per-seed measurements](measurements.json) · [All intervals](summary.json) · [Configuration](study.json)

**Weakening updates after an unrewarded repeat improved timing but increased premature and extra presses.** Keep the original rule for the next comparison. Each row below averages 12 matched chart seeds with the original fly-derived wiring, 400 unfamiliar notes per seed. Intervals resample whole seeds. Changes in percentages are percentage points.

| Transfer measure | Original | Attenuated | 95% interval for change |
|---|---:|---:|---:|
| First Great or better | 37.27% | 75.58% | +25.71 to +50.21 |
| Mean utility | −0.089 | 0.747 | +0.569 to +1.091 |
| No press | 46.54% | 4.94% | −54.48 to −28.25 |
| First press over 37.5 ms early | 14.15% | 19.00% | +1.15 to +9.19 |
| Extra presses per note | 0.035 | 0.092 | +0.040 to +0.074 |
| Notes with a strong visual code within reach of Great+ | 44.71% | 95.13% | +33.19 to +66.90 |

Both side effects exceeded the 0.02 adoption ceiling on the upper confidence bound. Familiar first Great+ also improved from 43.17% to 76.77%. On transfer, the average of three independent shuffles rose from 46.01% to 81.89%. The change in the shuffled advantage spanned −12.79 to +7.60 points. We cannot say the wiring gap shrank.

A strong code has nonnegative local action logit. During training, 195 of 772 eligible repeat updates erased a strong code under the original rule, versus 266 of 3,510 under attenuation. Fewer losses per eligible update coincided with many more repeats. The two controllers generated different experiences, so this ratio alone cannot establish the mechanism. The result concerns interference in an engineered memory. It gives no time course of forgetting in real flies.

## Reproduction

Follow the [environment instructions](../../behavior/README.md). From the repository root, run `python -m behavior.repeat_analysis results/repeat-001` for the CPU audit. It checks the pixel recipes, actions, outcomes, checkpoints and reconstructed local weights for all 96 training and 288 evaluation episodes, including untrained controls. The initial analysis stopped while combining two measurement dictionaries. The corrected audit ran on the same saved files. Every recording was also replayed against its dense sensory history during capture. The clip decoded through frame 2,640 at 25 fps.

For a fresh reproduction, run `python -m behavior.repeat_inputs`, then `python -m behavior.repeat_inputs --codes` in a clean cache, `python -m behavior.repeat repeat-reproduction` and `python -m behavior.repeat_analysis results/repeat-reproduction`. Preserve the originals. Individual NPZ histories replay via `python -m behavior.playback results/repeat-001/3201_transfer_combined_original.npz example.mp4`.

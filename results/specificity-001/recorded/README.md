# Crossing the screens leaves the recorded reinforcement failure intact

[Protocol](../../../research/CROSSED_CLEARANCE.md) · [Configuration](study.json) · [Measurements](summary.json) · [Original test](../../clearance-001/README.md) · [Animal data and attribution](../../physiology-001/README.md)

We replayed each visual stream through both sets of learned states. At each of the two checkpoints we measured how much more input changed for the moving note than the stripe after note training, relative to stripe training. The same separately recorded PPL103 events drove both conditions. No player received these differences.

**All 108 group comparisons failed.** The mean change in input to MBON12 was positive for both feeding and punishment. The expected punishment decrease was absent for every combination of the two measured resting-rate endpoints, three alignments, two clocks, two checkpoints, nine visual streams and two outputs (432 means). All 216 feeding means had the expected positive sign. These are repeated comparisons from 12 punishment and 10 feeding records. The stored means use the sign of the expected change, so negative punishment values indicate increases.

| Recording | Checkpoint | Correct sign at both rates | Ordered at both rates | Pass across range | Pass from empty state |
|---|---|---:|---:|---:|---:|
| Punishment, 4 s | 2 s | 0/18 | 0/18 | 0/18 | 0/18 |
| Punishment, 4 s | End | 0/18 | 0/18 | 0/18 | 0/18 |
| Punishment, 5 s | 2 s | 0/18 | 0/18 | 0/18 | 0/18 |
| Punishment, 5 s | End | 0/18 | 0/18 | 0/18 | 3/18 |
| Feeding | 2 s | 18/18 | 0/18 | 0/18 | 0/18 |
| Feeding | End | 18/18 | 0/18 | 0/18 | 0/18 |

All 216 group triplets at the rate endpoints had unique positive peaks. In 198 of them the peak occurred at an identical time for all three alignments. None of the 1,224 individual comparisons passed across the range. The empty state is a control with the prior resting activity removed. The signed mean failure could reflect how the existing model responds when the visual stream begins during ongoing reinforcement. The effect of ongoing activity alone has yet to be isolated.

Run `python -m synapses.crossed_clearance --verify`. This checks all 36 archive hashes, the original responses and measurements, all four replay combinations against the calculation using differences, and every new summary including whole-record omissions. The analysis uses the same first-order release approximation and uncalibrated coupling as before. It measures a modeled synaptic effect, without new training or a key press.

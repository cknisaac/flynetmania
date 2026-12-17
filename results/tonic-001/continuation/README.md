# The direction depends on what follows the recording

[Protocol](../../../research/RECOVERY.md) · [Scenario inputs](study.json) · [Results](summary.json) · [Original matched-rate test](../README.md)

The group mean had the expected direction in all 54 comparisons when simulated release returned to the same steady rate used at the start. **Only three retained it across independently varying initial and final rates.** All three involved feeding. None held for all 160 possible recorded continuations.

| Cohort and clock | Same constant rate at start and end | All four independent endpoint pairs | All 160 resting trials | All 20 donor averages |
|---|---:|---:|---:|---:|
| Punishment at 4 s | 18/18 | 0/18 | 0/18 | 0/18 |
| Punishment at 5 s | 18/18 | 0/18 | 0/18 | 0/18 |
| Feeding | 18/18 | 3/18 | 0/18 | 3/18 |

Each entry requires the expected sign for all three stimulus alignments and both starting rates. In separate donor averages the direction held in 232/360, 181/360 and 324/360 comparisons respectively. No donor average or single resting continuation passed both the sign and invariant timing tests. These are dependent sensitivity checks, with 20 resting donors. The initial and final rate extremes may belong to different flies. The same punishment records are reused at two alignments. These results cannot estimate how likely an animal is to retain a memory.

This check uses the eventual change after the residual visual trace decays. For matched backgrounds this agreed with the five-minute result within 1e-11 per slot. A later spike affects the remaining visual trace, so its effect depends on when it occurs. Each candidate future starts at the recording boundary and preserves the existing concentration. We appended a five-second resting sequence, then used the rate from the donor's other seven trials. We have no observation of the actual animal after the experiment in this assay.

Run `python -m synapses.continuation_study --verify`. The archives include the mean fast changes, visual trace differences, concentrations, signed raw mean changes and sign-adjusted peak times. Rate pairs cover a rectangle because the unsaturated model is affine in the two rates. A separate differential equation test checks the spike continuation with a common post-record visual input. The future activity is an experimental uncertainty. It is never provided to the player.

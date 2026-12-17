# A reproduced receptor effect with a failed timing prediction

[Protocol](../../research/LATERAL.md) · [Input record](study.json) · [Source-style fit](source.json) · [Separate fit](holdout.json) · [Errors and step checks](summary.json)

**The model reproduced inhibition during odor exposure but predicted too little activity afterward.** The receptor mAChR-B detects acetylcholine released by neighboring Kenyon cells. Activity in a cell can make it less sensitive to that inhibition. This process can help select which cells learn. It does not identify a mechanism for detecting a dopamine change above a steady background.

## Prediction after the cue

We fitted the published calcium equations to 259 successive mean samples through odor offset, then compared predictions to the last 240 without further adjustment. The first fit started the decay time at 1.5 s and used only the earlier observations. These are later samples from the same animals. The comparison does not establish generalization to independent animals or visual inputs.

| Comparison against measured calcium | Root mean square error through offset | Error after offset |
|---|---:|---:|
| Wild type with inhibition | 0.0455 | 0.1476 |
| Same wild type observations, inhibition omitted | 0.3074 | 0.1317 |
| Knockdown observations, knockdown model | 0.0219 | 0.3155 |

One second after the nominal 8.6 s offset, mean wild type activity was 0.264 in the source units. The model predicted zero. The knockdown trace was 0.593 and the prediction 0.028. The problem therefore extends beyond the inhibition term. The input is an idealized step. Odor transport, ongoing neural responses and calcium reporter dynamics are distinct possible contributors. The measurements do not identify which one is responsible. We preserved the failed prediction.

## Reproduction

The second fit followed the authors' procedure, using a decay estimate from the tail to initialize optimization. It recovered an inhibitory time constant of 1.00469 s, a per-step midpoint of 1.28250 and width 0.16795, close to their rounded 1.005, 1.282 and 0.168. This second fit has no independent holdout. Both fits used the same seeded inputs, no noise, 700 modeled cells and the reported fitting penalty.

The [authors' numerical correction](https://github.com/NawrotLab/KC_KC_lateral_interactions/blob/f3c03787f52de8c743b6b5b80c76964b5c31bd0d/LI_gate_correction.txt) matters. At the project's 200 Hz, a direct port would move the effective halfway point from 0.71048 to 0.39185. The correction kept it at 0.71048 across all five rates. Time courses still differed. Across cells sampled every 100 ms, the corrected 200 Hz simulation differed from the corrected 1,000 Hz simulation by 0.00093 RMS. Without the correction the difference was 0.17610.

At unit drive from rest, dropping both adaptation and inhibition gives an upper envelope for activity in the continuous model. Its earliest possible arrival at the steady-state halfway level is 121.3 ms. This is a lower bound on crossing that model level, **not** a measured reaction time or a minimum press error. The visual movies provide 300–440 ms from first visibility to stripe center. Whether the actual visual cells receive enough input is unknown. We made no conversion from the normalized visual projection into calcium units.

## Cross-check against Figure 2B

After fitting, a retry retrieved the [2026 workbook](https://zenodo.org/records/18045004). Its 499 observations in each group match the 2022 means within 1e-12. The timing and stimulus also match. These columns reuse the same evidence.

The authors' own fit misses the post-odor signal too. Its post-offset errors are 0.1471 for wild type and 0.3128 for knockdown. Across the full record our source-style reconstruction differs from the authors' fit by 0.0023 and 0.0042 RMS respectively. This makes a mistake in our port an unlikely explanation for the large post-offset errors. Save the workbook as `.cache/switch.xlsx` and run `python -m synapses.lateral_reference` after replay to verify the Zenodo checksum, inputs and comparisons.

## Replay

Download [the authors' 2022 data file](https://raw.githubusercontent.com/NawrotLab/KC_KC_lateral_interactions/f3c03787f52de8c743b6b5b80c76964b5c31bd0d/data/gamma_mch_responses_manoim_supplement.xlsx) to `.cache/lateral/gamma_mch_responses_manoim_supplement.xlsx`. Both Git blob and SHA-256 are checked. Run `python -m synapses.lateral_study --verify` for replay from the saved parameters, or `python -m synapses.lateral_study --refit` to repeat optimization as well. See the [2022 study](https://doi.org/10.1016/j.cub.2022.09.007) and [2026 model](https://doi.org/10.1016/j.cub.2026.01.014).

Each archive includes both full trajectories from the zero state for the 140 driven cells and ten matched transient comparisons. Silent cells still count in the inhibition denominator. The comparison uses a half-open five-second step for equal physical duration, while the fitting script includes the offset bin to match the source. The [implementation](../../synapses/lateral.py) is checked against a dense matrix update in [tests](../../tests/test_lateral.py). This is a calcium calibration. No rhythm-game training, key mapping or scoring occurred.

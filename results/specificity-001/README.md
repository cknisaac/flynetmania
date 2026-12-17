# Active sensory populations retain a reinforcement signal

[Watch the visual test](https://cknisaac.github.io/rhythm-swarm/#watch-specificity) · [Coincidence and thresholds](projection/README.md) · [Crossed replay](crossed/README.md) · [Recorded reinforcement](recorded/README.md)

[Protocol](../../research/SPECIFICITY.md) · [Recorded configuration](study.json) · [Measurements](observations.json) · [Figure 6](https://doi.org/10.1016/j.cub.2026.01.014) · [Data](https://zenodo.org/records/18045004)

In the presence of odor the group retained more of its dopamine-evoked cAMP signal after acetylcholine was added. This is a population readout in olfactory experiments. It cannot identify a threshold at individual visual synapses, the latency of the switch, or the amount of downstream depression.

| G-Flamp1 comparison | No odor | With IAA | Two-sided permutation p |
|---|---:|---:|---:|
| Mean of the five reported combined / dopamine ratios | 0.0330 | 0.8952 | 0.0159 |
| Ratio calculated separately for each record from whole blocks, then averaged | 0.0372 | 0.8997 | 0.0159 |
| Dopamine above baseline | 0.7438 | 0.7125 | 0.8571 |
| Combined above baseline | 0.0603 | 0.5562 | 0.0079 |
| Combined minus dopamine | −0.6836 | −0.1563 | 0.0556 |

All ten published ratios match the phase summaries to within 0.000006. Four of 252 allocations of the ten records to equal groups had an absolute mean difference at least as large as observed. Omitting any one observation left a difference of 0.709 to 0.991. The unnormalized change has a less decisive permutation result. These are descriptive checks with no multiplicity adjustment. The paper used an unpaired t test for the ratio. We follow its independent group design, with no individual IDs to check across conditions. Negative measurements were retained.

The basal, dopamine and combined blocks contain 100, 139 and 200 frames per record. Whole-block means differed from the reported ones by up to 0.000005, 0.0435 and 0.0071 respectively. Exact averaging windows are unclear. The acquisition rate is 30 Hz. The sheet has two breaks, including one over the puff. We did not estimate onset or fill missing time.

The separate calcium summaries for 3-octanol, methylcyclohexanol, geranyl acetate and isoamyl acetate showed lower on peaks, off peaks and areas in both voltage-insensitive and overexpression groups than in controls for all four odors. Each group contains 9–11 values. The 24 directions share recordings and measures. They are not independent replications. Overexpression also lowers the gross response, so mean calcium alone cannot identify voltage dependence.

Download the workbook from Zenodo as `.cache/switch.xlsx`. Run `python -m synapses.specificity --verify` to check both source hashes and repeat the comparisons.

# Ongoing dopamine activity removes an apparent timing effect

[Design](../../research/CLEARANCE.md) · [Study](study.json) · [Full results](summary.json) · [Recorded inputs](../physiology-001/README.md) · [Visual streams](../visual-delay-001/README.md)

**None of the 54 group comparisons at either checkpoint passed the sign and timing checks across the observed range of resting rates.** At two seconds, 102 of 108 group-by-rate endpoint curves had a unique positive peak for each of the three alignments. All 102 had exactly the same peak time across those alignments. Six lacked a valid peak for at least one alignment. At the end of the recording, 91 of 102 valid triplets still had identical times. None moved strictly later across all three alignments at either rate endpoint. The model can change the amount of input sent to MBON12 without shifting its peak as required.

At the end, four comparisons passed with the empty-history control, each moving just 10 ms for a 200 ms shift. All four lost the effect with both observed initial rates. This makes a reset to zero an unreliable starting point for this model. This test does not establish that flies cannot learn precise timing.

## Results

Each row covers three movie speeds, three visual mixtures and two anatomical output neurons. The same 12 punishment recordings were used for the two possible clocks. The feeding arm uses 10 recordings. These comparisons share data. They are not independent animals.

| Clock | Checkpoint | Expected direction at both rate limits | Passed across interval | Passed starting empty |
|---|---|---:|---:|---:|
| Punishment 4 s | 2 s of screen | 12 / 18 | 0 | 0 |
| Punishment 4 s | Recording end | 12 / 18 | 0 | 3 |
| Punishment 5 s | 2 s of screen | 12 / 18 | 0 | 0 |
| Punishment 5 s | Recording end | 12 / 18 | 0 | 1 |
| Feeding 5 s | 2 s of screen | 6 / 18 | 0 | 0 |
| Feeding 5 s | Recording end | 6 / 18 | 0 | 0 |

None of the 1,224 individual comparisons or 1,224 single-fly omission checks passed throughout the interval. These counts include both checkpoints. A failure across the interval leaves open a possible effect for particular initial states.

The [earlier result](../recorded-001/README.md) treated action potentials as unfiltered pulses. This study also changes prehistory and the duration of stimulation. The comparison with the older experiment cannot attribute a change to clearance alone. Within this study, only prehistory differs between the empty and resting controls at a given checkpoint. No game training, key, reward mapping or calibrated synaptic gain was added.

## What constrains the kinetics?

For the [adult fly heel](https://pmc.ncbi.nlm.nih.gov/articles/PMC7902153/), transporter-limited clearance gives a 1.537 s half-time from the reported 0.05 µM optical peak. For the medial tip the calculated half-time is 0.991 s from 0.03 µM. In the heel, even the fastest local exponential relaxation in this model retains 90.09% of a small perturbation after 200 ms. These estimates depend on regional measurements and an uptake model. They are not receptor response times.

We rejected treating one light pulse as one neuron's spike. With the 20 observed resting rates that conversion implies 3.26 to 7.53 times the maximum transporter uptake. Instead the model propagates the derivative at zero release per spike. This gives the response shape per unit coupling without fixing the dose. The time course remains sensitive to saturation, diffusion, release adaptation and receptor dynamics omitted here.

## Calculation and verification

[Watch the 32 s replay](https://cknisaac.github.io/rhythm-swarm/#watch-clearance). We selected one of the four empty-history passes to illustrate the discrepancy. It uses the 4 s clock, 800 px/s, mixture 818 and the first MBON12. The first two sections show fly 01. The final comparison uses all 12 recordings. With no prior activity the mean peaks came at 1,170 / 1,175 / 1,180 ms. At both observed rate bounds they came at 785 / 785 / 785 ms. Use `python -m synapses.clearance_playback runs/new-clearance.mp4` to render another copy.

Use `python -m synapses.clearance_study --verify` to replay all 36 archives. The [solver](../../synapses/clearance.py) integrates one millisecond at a time. The release state jumps at each detected spike, then decays continuously. For constant KC input x, filtered input p, release c and filtered release m, the local derivative is x m − c p. Both trace filters and induction retain the five-second time constant. The visual pathway receives only the saved monitor pixels through the pre-existing projection. The experimenter aligns each display externally, then analyzes the matched stripe-only control after replay.

The unobserved firing rate before recording is represented by a common constant from 7.825 through 18.075 spikes/s. All changes are affine in that parameter at this order. If the unique maximum at both endpoints has the same index, it remains unique throughout. A different winning sample at the endpoints forces a tie somewhere in between. Individual animals may have different prehistories. No baseline is subtracted inside the update. Presence of activity before the display matters even when concentrations are never negative.

Archive axes are listed in [study.json](study.json). Each `changes` array stores the sensitivity of fast and transmitted weights at 2 s after screen onset and at the end of the 10 s or 15 s recording. `raw_mean` stores the mean matched replay before stripe subtraction, indexed by rate, alignment, checkpoint, output, then frame. For 800 px/s and mixture 818, `release_1/2` and `path_1/2` store both rate limits for the first fly at the middle alignment. They start before the first spike and include each millisecond of release, filtered release, fast state, transmitted state and filtered KC activity. Reconstruct any other trajectory with `run(..., record=True)`. Peak times of −1 mark a nonpositive or ambiguous maximum. [Independent tests](../../tests/test_clearance.py) compare all states with a numerical ODE solution, check causal prefixes, half-times, a forced peak tie and whole-fly deletion.

Derived in part from [Huang, Luo et al. (2024)](https://doi.org/10.5281/zenodo.10998457), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Recorded spikes were aligned offline with simulated visual inputs and transformed using the release and plasticity equations.

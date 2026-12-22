# Stage 3 motor readouts and ethology

## Findings from the CPU audit

The [probe runner](../synapses/stage3_assays.py) records only the tibial flexor and extensor pools exposed by [the cord](../synapses/stage3_cord.py). The [six-leg mechanics](../synapses/stage3_legs.py) uses those counts to drive a fixed coxa/knee synergy. Neither coxa MN spikes nor other MN spikes are recorded in the probe summary. Zero reported tibial spikes therefore cannot establish silence across the cord or absence of grooming or steering.

The saved local `runs/stage3-probes-001` records contain 16 injected spikes each for left and right grooming, and 15 each for odor and swapped odor. Reported tibial counts are 0, 2, 0 and 0 respectively. Looming has 18 spikes per GF and 6 reported tibial spikes. Rest has 72 total network spikes and zero reported tibial spikes. These are short 300 ms trials, and total network spikes include activity outside the measured pools.

Inspection of the full v1.2.3 graph and census identifies the following **direct anatomical edges**. Synapse counts are structural counts, not evidence that the target fired.

| Source | Selected targets |
|---|---|
| GF L, MANC 10002 | MANC 10068, left mesothoracic tergotrochanter muscle MN, 135 synapses; contralateral 10110, 4 |
| GF R, MANC 10000 | MANC 10110, right mesothoracic tergotrochanter muscle MN, 146 |
| aDN1 L, MANC 24753 | MANC 12686, left dorsal prothoracic nerve MN, 128; 13397, left tibial depressor, 3; 11657, left tibial levator, 2 |
| aDN1 R, MANC 152849 | MANC 16250, right dorsal prothoracic nerve MN, 34; 11706, right tibial levator, 3 |
| DNa02 L, MANC 10126 | MANC 26566 and 17176, left prothoracic sternal anterior rotators, direct projections present; MANC 14949, left femoral reductor, 68 |
| DNa02 R, MANC 10118 | MANC 11022 and 11562, right metathoracic sternal anterior rotators, 119 and 60; 11529, right mesothoracic sternal posterior rotator, 57; 11226, right prothoracic femoral muscle MN, 57 |

The [classifier](../synapses/manc_v12_vnc.py) labels the GF target MNs as `Wing` because their short labels contain `MNwm`, while their class annotations explicitly identify mesothoracic tergotrochanter muscle MNs. Resolve these targets using muscle annotations before interpreting GF behavior. The left/right aDN1 direct dorsal prothoracic targets have unspecified muscle identities in the census, so do not assign them to a specific muscle without additional tracing. The `Other` category also hides their outputs from the current motor readout.

## Primary evidence

- [Giant fibre thoracic anatomy](https://pubmed.ncbi.nlm.nih.gov/6782199/) describes the ipsilateral jump muscle and a flight-muscle branch through the PSI. [Giant fiber and TLM](https://pubmed.ncbi.nlm.nih.gov/8486998/) reports an additional intrinsic mesothoracic muscle response. [Electrical synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC2663713/) show why a chemical-only graph can miss important fast transmission. GF should be assessed on identified jump/flight outputs and body motion.
- [Descending neurons coordinate anterior grooming](https://www.sciencedirect.com/science/article/pii/S0960982221017425) distinguishes head sweeps and leg rubs. [Inhibitory circuits during grooming](https://pmc.ncbi.nlm.nih.gov/articles/PMC11185647/) describes aDN input to 13A interneurons, proximal extensor and medial flexor MNs, and inhibitory coordination. A single tibial pool is insufficient to characterize grooming.
- [Fine-grained descending control of steering](https://pmc.ncbi.nlm.nih.gov/articles/PMC12778575/) reports that DNa02 stimulation shortens ipsilateral strides and DNg13 lengthens contralateral strides, with phase-dependent effects. [The MANC circuit analysis](https://elifesciences.org/articles/96084) discusses their distinct pathways to rotator muscles. Measure stride length, direction, and body turning during walking. A stationary unilateral odor contrast alone does not establish chemotaxis.
- [Bilateral odor motion](https://doi.org/10.1038/s41586-022-05423-4) provides independent evidence for temporal comparisons between antennae. The current odor-to-DNa02 projection is a hypothesis, and the probe does not simulate upstream olfactory navigation circuitry.

## Recommended next checks

1. Extend **diagnostics only** to count individual MNs and anatomically annotated muscle groups, retaining source spike counts, time courses and signed incoming paths. Include coxa rotators, femoral muscles, trochanter/jump and unknown-label targets. Separate primary from secondary MNs and avoid interpreting the current largest-input size proxy as a measured speed class.
2. Repeat matched rest, source-on and source-silenced probes for each DN at physiologically justified rates and sufficient duration. Record direct and interneuron-mediated responses. Compare raw MN counts and voltage against the source-off case. Unknown transmitter signs are silent in the current cord, so inspect sign coverage before attributing missing spikes to anatomy. Do not adjust gains to force a desired result.
3. For grooming, add the relevant proximal and medial muscle actions, physical head contact and leg rub geometry before scoring head sweeps and rub alternation. Test unilateral aDN activation and 13A silencing with matched controls. Establish actual motion independently of game keys.
4. For steering, provide a walking condition and free body or a calibrated treadmill readout. Measure per-leg stride and rotation under left/right DNa02 and DNg13 perturbations, then introduce bilateral plume motion and wind. Validate the odor-to-DN path separately through source swapping, odor removal and DN silencing.
5. For escape, inspect GF→TTMn and PSI→flight branches and test fast transmission against the literature. The present rigid torso and limited muscle actuation cannot demonstrate a jump or takeoff. Report these as pending if mechanics are held fixed.

These findings do not establish full ethological behavior. The existing key-tap probes remain useful for the working player. Preserve them and the saved Stage 3 probes while developing independent tests.

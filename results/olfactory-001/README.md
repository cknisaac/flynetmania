# Experiment 1 · Recorded reinforcement fails the odor gate

[Design](../../research/OLFACTORY.md) · [Configuration](study.json) · [All states](states.npz) · [Fit and gates](summary.json) · [Huang, Luo et al. data and attribution](../physiology-001/README.md)

The assay presents one five-second unit pulse to the current unsaturated rule. It uses real PPL103 firing before, during and after the proposed cue. The cue is a standardized probe. There are no paired KC and PPL103 training observations in this benchmark.

**Drift fails.** With a prior estimated from each animal's other seven resting trials, we tested 160 matched continuations, 320 constant endpoint continuations and 25,600 spliced resting continuations. Four independent initial/final endpoint pairs per trial contributed another 640. Only 483 of 26,720 outcomes were within 5% of the reference punishment magnitude. Zero were within 1e−10 of zero. Maximum drift was 83.93 per unit coupling, compared with a punishment reference of 9.90. Even within one donor the maximum spliced drift was 46.70. These stress tests reuse 20 animals.

**Direction fails.** Each stimulus cohort has two initial rates and 163 recoveries. The expected population sign held in 197/326 cases for punishment at 4 s, 162/326 at 5 s, and 326/326 for feeding. The two clocks use the same 12 shock recordings. Ten flies contributed feeding records.

**Calibration fails.** The recorded five-minute paired-minus-unpaired contrast relative to pre-training was −9.47 spikes/s (SE 2.38, 12 MBON12 flies). A single fitted nonnegative gain of 0.7084 predicted −10.49 and −7.23 at the low and high matched resting rates for the 4 s clock, then +2.35 and −4.84 for 5 s. Only two of four were within one SE. Leave-one-output-fly-out RMSE was 10.52 spikes/s versus 12.33 for zero change. The synthetic control uses matched resting traces. The calibration cannot identify an absolute gain from the biology.

Run `python -m synapses.olfactory --verify`. Archive axes are trial, initial rate and columns in the manifest. F and W denote fast and transmitted changes, p the residual cue trace and c the end concentration per unit release. Five-minute matched recovery is compared with the exact limit. Other continuations use the analytic limit, with a numerical 300 s check for a spliced test case. No visual stimuli, key actions or scoring entered this experiment.

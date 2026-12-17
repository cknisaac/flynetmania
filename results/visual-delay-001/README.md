# Moving the pulse changed the response more reliably than its timing

[Watch the 40 s comparison](https://cknisaac.github.io/rhythm-swarm/#watch-delay) · [Protocol written before the test](../../research/VISUAL_DELAY.md) · [Sensory capture](capture.json) · [Inputs](inputs.json) · [Study](study.json) · [Measurements](summary.json)

**0 of 18 conditions passed the timing test.** In 14, the peak stayed in exactly the same 5 ms sample across the three prespecified interventions. In four, it moved inconsistently or tied. This result concerns the largest reduction in input to one output neuron, with stripe-only changes subtracted. It leaves open other ways a circuit might encode time.

We held the screen movie fixed while varying when the dopamine neurons were stimulated in the model. Each trial started afresh, with no pattern dictionary, controller, key, OD9 reward, game training or behavioral score. A moving note crossed the stripe at 1 second. For each of three visual projections and two starting strengths, we tested three speeds and a stripe-only control. The 201 independent onsets from 500 to 1,500 ms give **3,618 note trials and 1,206 controls**. Each train was five 100 ms pulses with 20 ms gaps. The projected activity ran continuously for the full 23 seconds. The stationary stripe can keep driving visual cells long after the note disappears.

## When did input change most?

Each triplet gives peak times in milliseconds for stimulation starting at 900, 1,000 and 1,100 ms, in that order. Every adjusted trace had a unique positive maximum within the 2 s replay. The peak is an offline measurement. The synaptic update receives no information about the crossing or these measurements.

| Speed in px/s | Mixture | Half strength | Maximum strength |
|---:|---:|---|---|
| 650 | 818 | 680 / 680 / 680 | 660 / 660 / 660 |
| 650 | 819 | 770 / 770 / 770 | 945 / 1210 / 1210 |
| 650 | 820 | 775 / 775 / 770 | 770 / 770 / 770 |
| 800 | 818 | 750 / 750 / 750 | 730 / 730 / 730 |
| 800 | 819 | 830 / 830 / 830 | 1180 / 1180 / 1180 |
| 800 | 820 | 825 / 825 / 825 | 830 / 830 / 830 |
| 950 | 818 | 800 / 800 / 795 | 775 / 775 / 775 |
| 950 | 819 | 875 / 875 / 1155 | 1160 / 1160 / 1160 |
| 950 | 820 | 860 / 860 / 860 | 865 / 865 / 865 |

At 800 px/s with mixture 818 and half strength, the three adjusted peaks were 0.09945, 0.09815 and 0.09679 model units. In the middle trial **22 connections strengthened and 18 weakened**. All 40 started at 0.025. The remaining 16 connected visual cells kept their original weights. The fixed visual representation still delivered a different signal to MBON05. The peak of that difference remained 250 ms before the stripe crossing in all three trials.

The stripe alone matters. Across half-strength controls the raw reduction ranged from −0.10634 to −0.000076, meaning stronger transmission. At the ceiling it ranged from +0.00000049 to +0.00189. The subtraction compares the changes on each trial's own input. It does not isolate a pure note response in this nonlinear network.

## Did the visual cells distinguish the two moments?

Yes, in this simulation. The [retrospective comparison](../../research/OVERLAP.md) contrasts 900 and 1,100 ms. Cosine similarity is 1 for vectors pointing the same way, 0 for perpendicular vectors and −1 for opposite directions. The table gives medians across the nine movies. The last column follows the recording.

| Measurement | Half strength | Maximum strength | Filmed trial |
|---|---:|---:|---:|
| Activity of the 40 eligible cells at pulse onset | 0.162 | 0.162 | 0.047 |
| First change rate across the 40 fast weights | 0.967 | 0.967 | 0.967 |
| Final changes in the fast weights | 0.990 | 0.918 | 0.992 |
| Resulting changes across 40 weights | 0.990 | 0.916 | 0.992 |
| Change in drive across the 2 s replay | 0.997 | 0.971 | 0.989 |
| Change after stripe subtraction | 0.990 | 0.971 | 0.984 |

The two snapshots differ substantially. Similarity is already high at the first instant dopamine can change a synapse. In the [model rule](../../synapses/plasticity.py), each visual cell leaves a fading trace. When the first unit pulse begins, the dopamine trace is still zero. The fast weight's initial rate of change is exactly the negative of the visual cell's accumulated trace. A sample from 200 ms earlier retains 96.1% of its original contribution with this model's five-second time constant. Both interventions share most of their visual history.

The [independent trace calculation](onset.json) matched the stepwise simulation using only samples preceding the pulse. Subtracting the stripe-only trace offline gave a median similarity of 0.936. The stripe alone cannot account for the overlap. The pulse envelope, saturation and subsequent activity can still affect the final result. None of the 18 raw responses passed the timing test either. Run `python -m synapses.onset --verify` to repeat the calculation.

Summing the 40 individual contributions recovered every probe response. Omitting a single contribution produced ordered times in 9 of 720 arithmetic checks. No single omission did so in all conditions. We kept all contacts. The [arrays](overlap.json) store pairwise comparisons in 900–1000, 900–1100, 1000–1100 order. Omitted terms follow the slot order in [study.json](study.json). Run `python -m synapses.overlap --verify` to check every entry.

## Limits on a downstream spike

In the [single-volley model](../transmission-001/README.md), even with the most connected cells first, at least 40 of 56 visual inputs would have to spike together once at full strength to fire MBON05 from rest. With all 56 participating, the half-strength baseline began at 91 equivalent contacts and finished between 97.93 and 115.25 across note trials. The maximum baseline began at 182 and finished between 176.84 and 181.97. **No trial switched sides of the 162-contact threshold** under this probe. Other inputs, repeated spikes and spontaneous activity could change the result. Normalized projected activity does not establish a spike count.

The [six-second discrepancy](../transmission-001/README.md) can partly be explained analytically. At small input amplitudes the ratio of late to short-delay fast changes approaches exp(−5.5/5) = 0.33287. With the full stimulus it reaches 0.59819. These ratios concern the fast state, before slow induction. Changing the numerical time step alone cannot repair the broad time window.

## Replay

The [recording](delay.mp4) shows conditioning from 0:00, identical input before and after from 0:14, and the three interventions from 0:24. The graphs are added only during playback. Use `python -m synapses.visual_playback runs/new-delay.mp4` to render a fresh copy on Windows with Segoe UI installed.

Run `python -m synapses.visual_delay --verify` from the project root. This regenerates the screens and checks their hashes, validates the saved sensory streams, recomputes every intervention and compares the stored arrays and summary. To generate new data use `python -m synapses.visual_input runs/new-visual` in the configured GPU environment, followed by `python -m synapses.visual_delay runs/new-visual`. Keep the original directory intact.

Each speed's activity archive contains 4,600 samples × 147 outputs per mixture. Each condition archive stores the starting drive from all selected contacts (`before`), raw reduction on replay (`delta`), equivalent contacts (`upper`) and final transmitted and fast weights (`states`) for all onsets. The 1,000 ms trial includes all 4,601 transmitted weight states (`history`) and the input from eligible contacts during training (`training_drive`). Time stamps refer to sample ends. The recording protocol and array order are in [the implementation](../../synapses/visual_delay.py).

# Visual onset temporarily changes weights under steady dopamine

[Watch the 36 s comparison](https://cknisaac.github.io/rhythm-swarm/#watch-tonic) · [Independent continuation tests](continuation/README.md)

[Plan](../../research/TONIC.md) · [Inputs and axes](study.json) · [Per-fly and group results](summary.json) · [Animal data and attribution](../physiology-001/README.md) · [Previous failure](../specificity-001/recorded/README.md)

The order-sensitive model predicts a temporary increase when a visual input starts against steady dopamine. This happens without a feedback event. It is large enough to mask a later punishment-related decrease under one explicit recovery assumption.

## No reinforcement

With constant dopamine B, the fast change is exactly B times the visual trace times its time constant. The transmitted change follows through a second low-pass filter. Both vanish after the projected input returns to zero. At 2 s, the median ratio of constant-only to actual spike-driven mean change was 0.999 for the 4 s punishment clock, 0.981 for 5 s and 0.867 for feeding. At recording end the corresponding ratios were 2.035, 1.252 and 0.639. These are matched hypothetical controls at the two resting-rate endpoints, not known fractions of an animal response.

Separately, we used 160 resting recordings from 20 flies. Each recording started with a rate estimated from that fly's other seven trials. For both outputs and all nine visual streams, every resting trial yielded a positive average change at 2 s and 5 s. Five minutes after each record, 1,491 of 2,880 were positive. Averaging within each fly first gave 220 of 360 positive. The resting spike trains fluctuate, unlike the constant control. Repeated streams and trials do not increase the animal count.

## After the reinforcement recordings end

We carried the existing states forward, set projected visual drive to zero and resumed a steady rate equal to the prior resting rate. We applied the same offline crossed-screen test at five minutes. This continuation is simulated. The stimulation recordings do not extend through this interval. All effects are first-order changes per unit coupling, without an absolute release dose.

| Recorded events | At 2 s, average input | Recording end | After five minutes | Correct sign across rate range | Ordered at both rate endpoints |
|---|---|---|---|---:|---:|
| Punishment, 4 s clock | Increase | Increase | Decrease | 18/18 | 0/18 |
| Punishment, 5 s clock | Increase | Increase | Decrease | 18/18 | 0/18 |
| Feeding | Increase | Increase | Increase | 18/18 | 0/18 |

The directions above hold for all group means at three alignments, both rate endpoints and every projection, speed and output. None of the 612 individual comparisons passed both sign and timing. Both punishment clocks reuse the same 12 flies. The 10 feeding records cover a different cohort. The five-minute readout is motivated by an independent odor test. Its sign is insufficient to establish individual synaptic strength, action selection or game performance.

## Reproduction

Run `python -m synapses.tonic_study --verify` and `python -m synapses.tonic_summary`. The run checks the prior 36 archives, events, contacts, visual streams and original group means. Each new archive contains note minus stripe changes for resting trials, constant release and delayed replay with the two original rate limits and the empty control. The saved mean changes use the raw transmission sign. The delayed evaluation in the JSON uses the expected sign, including a sign flip for punishment. Tests compare analytic filtering and recovery to independent differential equation solutions. The mean change is the contact-weighted difference of transmitted changes applied to the difference between note and stripe activity in the two-second replay. No key or game-training event occurred.

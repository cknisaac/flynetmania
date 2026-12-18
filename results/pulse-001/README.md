# Experiment 2 · Is the steady update unbalanced?

[Protocol and derivation](../../research/OLFACTORY.md) · [Recorded inputs](study.json) · [States](states.npz) · [Summary](summary.json)

For a five-second unit pulse, the transmitted change at offset was positive at all 20 measured PPL103 resting rates. In the continuous unsaturated model **the retained change is zero at every constant rate**. As the KC trace falls, the delayed depression exactly cancels the initial potentiation. At a release switch the retained change equals 4.38 times the initial minus final rate, per unit coupling (see the exact expression in the protocol). Of 400 ordered combinations, 190 ended positive, 190 negative and 20 zero. Peak absolute retained change was 44.89 with uptake and 62.09 for an instantaneous concentration switch. These are model sensitivities, not absolute weights.

At 300 s the independent ODE check differed from the analytical limits by less than 4e−12. A first execution stopped on an array shape error before any results were written. The corrected execution reused the unchanged configuration. Replay with `python -m synapses.pulse --verify`. No player or feedback was involved.

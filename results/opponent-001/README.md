# Experiment 4 · Opponent and recurrent controls

[Plan](../../research/OPPONENT.md) · [Manifest](study.json) · [Trajectories](states.npz) · [Statistics](summary.json) · [Spike attribution](../physiology-001/README.md)

Identical responses cancel exactly, even when both represent a genuine event. Pairing 160 resting histories in all orders produced differences from −45.96 to +45.96 per unit coupling. With a steady comparison arm during the trial and a shared future, later activity canceled to numerical precision. The 4 s shock clock and feeding then gave correct signs for 326/326 group comparisons each. The 5 s shock clock still gave only 163/326. Using each resting response instead gave 30,765, 52,160 and 23,053 respectively out of 52,160. These are sensitivity cases, not independent samples.

For the trial-level opponent feedback model, the largest absolute ninth-trial resting output decreased in all six comparisons.

| Gain | Forward open → feedback | Reverse open → feedback |
|---|---:|---:|
| 1 | 106.40 → 43.77 | 122.03 → 44.14 |
| 0.5 | 53.20 → 24.32 | 61.02 → 26.34 |
| 0.125 | 13.30 → 9.49 | 15.25 → 10.70 |

No tested feedback setting passed the 5% resting criterion or maintained both expected directions across backgrounds. The second arm uses PPL103 as a stand-in. We do not have simultaneous PAM activity. The recurrence is a signed linear perturbation of a one-cue feedback circuit. This does not establish that intact fly feedback fails.

Replay with `python -m synapses.opponent --verify`. Names identify order, feedback off (0) or on (1), and gain. Paths start at zero, contain eight updates, then fork to the extra resting or event probe. No new player training.

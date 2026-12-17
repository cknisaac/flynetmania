# Does changing one synapse affect the next cell?

[Watch the two activity orders and the visual replay](https://cknisaac.github.io/rhythm-swarm/#watch-pairing) · [Criteria](../../research/PAIRING.md) · [Anatomy](../synapse-001/README.md) · [Results](summary.json)

**Yes for the modeled input current. The effect says nothing yet about firing or key presses.** We tested the 93 eligible KC to MBON edges independently with identical pulses. No lookup table, familiarity term, action probability, reward from another player or motor command entered these updates. A single active cell was paired with one compartment's dopamine activity. Other eligible synapses from that same KC in the same compartment were allowed to change. All inactive, absent and untargeted controls stayed fixed. Simultaneous identical stimulation produced zero effect.

Each entry gives percentage change in transmitted efficacy at 10 seconds from a half-strength baseline. The unit pulses lasted one second each with onsets 1.5 seconds apart. These are controlled numerical inputs. A value in this table is neither a measured change in a real fly nor game accuracy.

| Model and order | 500 ms step | 50 ms | 5 ms | 2.5 ms |
|---|---:|---:|---:|---:|
| Reference code · KC first | −19.00% | −6.00% | −0.595% | −0.297% |
| Reference code · dopamine first | +9.75% | +0.995% | +0.100% | +0.050% |
| Continuous equations · KC first | −77.34% | −77.34% | −77.34% | −77.34% |
| Continuous equations · dopamine first | +77.34% | +77.34% | +77.34% | +77.34% |

Both models got the sign right on separated pulses. Only the continuous solution passed the refinement test. In the code, the fast update starts afresh from the transmitted weight and its difference is then multiplied by the time step again. In the paper the fast weight has its own history. Both five-second constants come from the published model. Initializing at the published maximum prevented *all* potentiation in the backward-only trial. Starting halfway is a diagnostic of available headroom. It does not validate that starting value in a fly.

## Downstream check

The same 13,120 frames of the 5201 held-out song went through the same saved KC stream before and after each individual pairing. Across 92 of 93 isolated edges, the affected MBON received a changed summed input at least once (absolute difference above 10⁻¹² model units). The film shows the first eligible KC slot on MBON05. Its contacts contribute a maximum change of 0.02193 units to the total over the song. Contact counts weight the contributions. The simulation does not model acetylcholine molecules, receptor currents, motor neurons or action learning in this test.

## Reproduction

Run `python -m synapses.pairing --verify` and `python -m synapses.playback example.mp4`. The [configuration](study.json), [all edge baselines and endpoints](edges.npz), [representative full histories](samples.npz) and [visual responses](visual.npz) support CPU replay with no GPU cache. The published H.264 movie decoded all 900 frames. A fresh capture using the existing visual cache runs with `python -m synapses.pairing results/pairing-reproduction`. The project retains [the original behavioral player](../sequence-001/README.md) separately.

# Wave 2 native qualification

The [fourth configuration](gates.json) passed the same tests twice, including at the start of the first study. [Earlier probes](qualification-history.json) preserve failures. A 400 ms fixture excites one playing DN at a time and supplies the bar and OFF signal. It tests release mechanics independently of learned onset timing.

| Probe | False presses, live | DNs above 50 Hz, live | Graph voltages exact | Release after OFF, ms |
|---|---:|---:|---|---|
| 1 | 1 | 1 | No | 5, 45, −105, 80 |
| 2 | 0 | 1 | No | −145, 40, −105, −195 |
| 3 | 0 | 1 | Yes | 35, 40, 30, 35 |
| 4 | 0 | 0 | Yes | 35, 40, 30, 35 |

Negative values mark premature releases. Probes 1–2 started tonic input 10 ms after excitation. Probes 3–4 use the Wave 1 fixture's 25 ms interval. The changes were cumulative, so these comparisons cannot isolate an individual effect.

The final configuration uses playing-DN tonic conductances of 1.55, 4.1, 4.4 and 3.35 with a 0.115 plateau gain. The eight native posture cells retain recurrent inputs. They use a 4 ms membrane constant, 3 ms refractory period, tonic potassium conductance of 3, no independent background spikes, modeled hold and OFF drive and reciprocal inhibition. Their neck output requires recent playing-DN activity or an already maintained hold. The other 1,291 descending neurons use an adaptation increment of 0.45. These are modeling choices.

The 200 ms active parity check compares spike counts and final membrane voltage for every brain neuron and the motor spike sequence. The five-second dark and live rest tests use a compliant body. Live rest peaked at 47.6 Hz. The native model has 1,399 plastic KC edges and 11 auditory edges onto the selected MBONs (3 excitatory and 8 inhibitory). The larger auditory pathway counts in prior notes cover a different population.

For reproduction see the [protocol](../../research/WAVE2.md), [gates](../../synapses/wave2_gates.py) and [study runner](../../synapses/wave2_study.py). Preserve the blind marker. All raw media and replays remain local under `runs/`.

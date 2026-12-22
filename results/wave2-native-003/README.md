# Wave 2 · frozen Level 1 evaluation

**97.23% Easy Pool · 85.31% Boss Gauntlet** on the 140,923-neuron model. Only the Easy Pool reached the 95% target. These are equal-weight means of map accuracies using the project's OD9 arena scorer. [Full results and timing errors](scores.json) · [GPU checks](gates.json) · [Training](../wave2-native-002/README.md) · [Earlier failed probes](../wave2-native-001/README.md).

| Easy map | Frozen | Untrained | Plastic inputs removed | Rotated | Vision off | Audio delayed 187 ms |
|---|---:|---:|---:|---:|---:|---:|
| CC | 98.39% | 96.21% | 91.65% | 25.95% | 0.00% | 97.48% |
| AiAe | 96.67% | 96.09% | 94.44% | 17.70% | 0.04% | 96.59% |
| FD | 96.98% | 96.50% | 93.00% | 27.57% | 0.01% | 96.77% |
| Three training maps | 97.34% | 96.27% | 93.03% | 23.74% | 0.02% | 96.95% |
| Unseen Human Pick | 96.87% | — | — | 23.07% | — | — |

The three matched maps gained **1.08 percentage points** from training, with 54 fewer missed judgments (175 to 121). The strong calibrated untrained baseline limits claims of learned timing. Signed median head errors on successful notes changed from −3/−3/−2 ms to −4/−4/−3 ms in table order. The fly hit more notes, with successful heads landing slightly earlier. Removing the plastic KC and auditory inputs to the selected MBONs reduced mean accuracy by 4.31 points. Other mushroom body pathways remained live. Rotation rescored the same key events.

Synchronized sound gained 0.40 points over delayed sound on these three maps. This single-seed control measures sensitivity to timing. It cannot isolate the effect of learning the auditory weights. The corresponding CC contrast reversed sign under the earlier hold configuration.

| Boss | Accuracy | Misses |
|---|---:|---:|
| Sendan 130 | 95.46% | 119 |
| Sendan 150 | 89.20% | 351 |
| Sendan 170 | 73.44% | 897 |
| HALL | 59.28% | 3,403 |
| Galaxy Collapse | 93.99% | 354 |
| Flamewall | 90.28% | 680 |
| Deceit | 95.49% | 442 |

Sendan 170 missed 867 of 1,701 heads with 75 to under 100 ms since the previous same-key head. HALL also missed 1,451 of 4,583 heads at gaps of at least 150 ms. Short intervals alone cannot explain HALL. Head counts exclude tail judgments. Do not tune on these maps.

## Configuration and evidence

The [native study](../../synapses/wave2_study.py) used S28 rendered inputs, real songs through arista transduction for the ten nonsynthetic maps, a live sensory world and a compliant 1,394-neuron MANC body. The [synthetic arena chart](../../synapses/osu_mania_fly_arena.py#L2781) specifies a virtual audio file. Its first load stopped before gameplay because the real-song loader found no file. A single authorized retry used the existing timing-point percussion generator through the same ear. The chart was opened twice and scored once. No weight or model setting changed. Stage 22 preserves the incomplete attempt and stage 23 is the sole scored blind replay.

Trial 002 learned from scratch on AiAe, CC and FD with compartment dopamine. The [protocol](../../research/WAVE2.md) explains the local update rule and its assumptions. Before final evaluation, the four tonic hold cells changed from 3 to 4 ms refractory periods after a CC rate violation. Playing and release cells stayed at 3 ms. Seed 8100, frozen weights and the final configuration were fixed throughout. No training or parameter selection used the seven bosses or the blind chart.

All 23 scored runs had zero DNs above 50 Hz among 1,303 monitored, with a maximum of 47.91 Hz. Dark and live rest each produced zero presses. APL and DPM did not spike. The neck delay was 5 ms with no direct optic input to the VNC, and no interneurons at the NMJ. Single-leg release latencies were 30/40/30/30 ms. All-neuron spike counts, final voltages and motor spikes matched the eager simulation in the 200 ms probe.

Local records in `runs/wave2-native-003` include 200 Hz lossless screen tiles, key transitions, judgments, replay metadata, feedback and checkpoints. The [audit](../../synapses/wave2_report.py) reopened the records and checked weight continuity against the frozen checkpoint. The first 22 runs used code loaded at `cea5a39`. The revision field reports HEAD at stage completion. The synthetic audio fix was `98682ab`. Both blind markers must remain in place. The compact checkpoint is local at `results/wave2-native-002/trained.npz`.

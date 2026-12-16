# Stage 8 · Order-sensitive plasticity

[Watch](https://cknisaac.github.io/rhythm-swarm/#watch-order) · [Prior evidence and fixed tests](../../research/ORDER.md) · [Pairing assay](assay.json) · [Per-run measurements](measurements.json) · [Paired intervals](summary.json)

**The temporal rule passed the isolated pairing check and the familiar task. Transfer missed the utility criterion.** Keep the original rule. Six seeds each contributed 400 notes on each test. The yoked control learned from another player's pulses at the same times. The zero control retained its initial weights.

| Test and policy | First Great+ | Mean utility | Misses per 400 | Extra presses per note |
|---|---:|---:|---:|---:|
| Familiar · zero | 4.79% | −0.696 | 316.7 | 0.284 |
| Familiar · yoked | 0.33% | −0.951 | 385.0 | 0.009 |
| Familiar · original | 38.04% | 0.032 | 165.7 | 0.044 |
| Familiar · order-sensitive | 31.75% | −0.235 | 224.8 | 0.040 |
| Transfer · zero | 4.04% | −0.696 | 316.7 | 0.323 |
| Transfer · yoked | 0.25% | −0.911 | 373.2 | 0.018 |
| Transfer · original | 29.54% | −0.170 | 210.8 | 0.042 |
| Transfer · order-sensitive | 29.54% | −0.359 | 258.8 | 0.028 |

On transfer the new rule's paired first Great+ gain over zero had a 95% interval of +8.92 to +42.08 percentage points. The utility interval was −0.015 to +0.672. The comparison with the original did not exclude performance losses larger than the substitution margins on either test. Six matched seeds leave considerable uncertainty.

The controlled test changed the active value by +0.980 for a positive pulse 20 ms after activation and −0.301 for a pulse 1.2 s beforehand. An inactive value stayed at zero. This sign change is a design property motivated by fly olfaction. The representation, effort signal and mapping to a virtual action remain engineered. Local action values changed in every 250-note training interval in all 18 training histories, including the yoked ones. The 48 fixed evaluations isolate the consequences of those changes.

## Replay

Follow the [environment setup](../../behavior/README.md). The CPU audit `python -m behavior.order --audit results/order-001` reconstructs action credit, checkpoints, donor assignments, pixel hashes and OD9 events. All 66 records were also rerun exactly at capture. The video shows parts of seed 4201 at 8× slow motion. Use `python -m behavior.playback results/order-001/4201_train_ordered.npz training.mp4` for its complete training.

For fresh reproduction run `python -m behavior.screens --order`, then `python -c "from behavior.screens import ORDER_SEEDS; from behavior.repeat_inputs import dictionary; [dictionary(s,('combined',)) for s in ORDER_SEEDS]"`, then `python -m behavior.order order-reproduction`.

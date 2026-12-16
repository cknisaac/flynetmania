# First OD9 experiment • Timing criterion failed

[Compare before and after](https://cknisaac.github.io/rhythm-swarm/#watch-early-comparison) · [Watch training excerpts](https://cknisaac.github.io/rhythm-swarm/#watch-early-training) · [Seed contrasts](summary.json) · [Locked study](../../research/STUDY.md) · [Replay instructions](../../behavior/README.md)

All 12 seeds completed 2,000 training notes in each of seven arms. The 516 recorded episodes were replayed with identical decision histories, checked against independent scores and verified against regenerated pixels. The clip uses seed 1201 and decoded to 2,125 frames.

| Test | Mean judgment utility | First Meh+ | First Great+ | Extra presses per note |
|---|---:|---:|---:|---:|
| Familiar, initial | −0.689 | 15.3% | 4.8% | 0.279 |
| Familiar, trained | 0.150 | 60.7% | 1.1% | 1.261 |
| Familiar, rate matched | −0.335 | 19.5% | 5.8% | 1.340 |
| Transfer, initial | −0.702 | 15.0% | 4.6% | 0.330 |
| Transfer, trained | 0.264 | 61.5% | 9.2% | 1.353 |
| Transfer, rate matched | −0.371 | 17.8% | 5.3% | 1.434 |

The player learned to respond to the falling bar. Of 4,800 familiar notes, only one successful judgment was late. It fired far too early and repeatedly. Versus initial, mean utility increased by 0.839 (paired 95% interval 0.753 to 0.920). First Great+ declined by 3.71 percentage points (−4.42 to −2.96). Extra presses increased by 0.982 per note (0.804 to 1.151). On transfer, the first Great+ change versus rate-matched included zero and extra presses increased by 1.023 (0.864 to 1.183). Both fail the 0.02 upper limit.

Binary gave zero first Great+ on both tests. Four familiar seeds had no shared first hits with binary, preventing a complete paired precision estimate. On transfer, the mean of seed median paired absolute error differences favored graded by 39 ms. Shuffled wiring beat the anatomical approximation on familiar first Great+ and lost on utility. No consistent anatomical advantage follows.

The shifted stripe raised first Great+ to 57.7%, consistent with responses triggered by an earlier retinal location. Changing delay to 40 ms raised familiar first Great+ to 12.4%. Neither intervention counts as learning. Blank, dense and omitted-beat first Great+ were 4.7%, 15.6% and 0.9%. The omitted slots attracted 7.4 presses per 24 slots within ±125 ms exclusive. See each named JSON for all denominators, training blocks and errors. Keep this study closed. Do not use its holdouts for model selection.

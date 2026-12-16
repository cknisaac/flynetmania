# Why the shuffled model scored more Great+ hits

The strongest lead is the interaction between visual wiring and how the local memory handles a second press. The fly-derived model learned useful responses, then often weakened them when it tapped again after scoring. This retrospective analysis uses [local-001](../results/local-001/README.md) at 25cf387. See the [audit plan](WIRING_AUDIT.md). The repeat-update calculation below is an exploratory follow-up to the observed loss events.

Run `python research/wiring_audit.py > wiring.json` from the repository root with Python 3.11+ on a little-endian host. The output includes all seed summaries, paired events, training counts, checkpoint coverage, timing and interval estimates.

## Observed behavior

Each test has 4,800 notes per arm. A silent note has no DOWN in its nearest-note interval. The game also counts mistimed attempts as misses. Great+ uses the first attempt and all scheduled notes as the denominator.

| Test | Wiring | First Great+ | Silent | All misses | Strong pattern in window |
|---|---|---:|---:|---:|---:|
| Familiar | Fly-derived | 1,540 | 2,304 | 2,440 | 1,948 |
| Familiar | Shuffled | 2,820 | 1,169 | 1,207 | 3,440 |
| Familiar | Random | 1,840 | 2,083 | 2,163 | 2,379 |
| Transfer | Fly-derived | 1,519 | 2,352 | 2,505 | 1,990 |
| Transfer | Shuffled | 3,065 | 1,026 | 1,077 | 3,688 |
| Transfer | Random | 1,813 | 2,154 | 2,283 | 2,152 |

On transfer, 1,397 notes were silent with fly-derived wiring and Great+ with shuffled wiring. The converse occurred 127 times. This net difference of 1,270 accounts for 82.1% of the 1,546 extra Great+ scores. On the 1,960 notes where both scored a first hit, the net gain was 176. The balance is 100. On familiar data the corresponding silence exchange was 1,236 versus 158, or 84.2% of the gain.

Shuffling beat fly-derived wiring on 11 of 12 seeds for each test. Paired mean gains were 26.7 points (95% interval 13.4 to 40.0) and 32.2 points (16.3 to 49.0). Against random they were 20.4 (11.5 to 29.2) and 26.1 (8.6 to 43.6). The 10,000 whole-seed bootstrap draws use seed 2201. These are descriptive intervals conditional on the saved projections. Each of three visual mixes uses just one shuffle and one random matrix. All three group means favored shuffling over fly-derived wiring, but mix and rewire identity are confounded.

## What changed in memory

The saved matrices contain 365 nonzero pairs. The three shuffles retain 56, 55 and 66 original pairs respectively. They preserve each source degree and each target's contact values. The random controls preserve the target values too. The training dictionaries averaged 613, 551 and 533 used codes for fly-derived, shuffled and random wiring. None reached the 1,024 limit.

A strong code has at least 50% command probability using just the stored local value, familiarity and bias. This excludes the broad predictor. The audit looks for any strong code in the 15 decision frames that would yield Great+ at 20 ms latency. All transfer notes had at least one code that was strong at some point in training. The average number of distinct such codes per transfer window was 3.53 for fly-derived, 4.99 for shuffled and 4.27 for random. Only 18, 44 and 24 strong codes respectively survived across the 12 final dictionaries. Different codes can represent the same useful time. More redundancy is a plausible explanation for the advantage.

The fly-derived model lost a strong code 309 times after repeat presses, close to 300 for shuffled. The impact depends on which patterns remain available. Of the 2,352 silent transfer notes under fly-derived wiring, 2,165 had no final strong code. For 1,953, every formerly strong code in that window last fell below threshold on a repeat. The other 212 had a mixture of repeats and Good feedback. Many notes reuse each code.

For example, seed 2209 scored its last note at 1,870,140 ms. A second DOWN 95 ms later received zero feedback. Code 71's local logit fell from +0.76 to −7.08. Familiar coverage fell from 132/400 at the last judgment to 0/400 in the final state. Transfer coverage was already zero for that seed. This tail event cannot explain the overall transfer gap.

## Fixed-history diagnostic

At each DOWN, q moves 70% toward pulse minus 0.01. A repeat within the same note's judgment window gets zero after that note has scored. For example, q = 0.8 becomes 0.233. Familiarity keeps rising, further suppressing the next response. Reconstructing the updates from all 36 training logs reproduced every final local value and familiarity exactly. The audit also matched Great+, first hits and misses in all 72 evaluations.

For a sensitivity check, omit just those repeat updates from the local memory while keeping the original commands, codes and pulses fixed. Compute expected first attempts using both sets of local weights, independent uniform draws, the original bias, 20 ms latency and 70 ms minimum command spacing. Integrate over draws including cooldown across note boundaries. Both calculations exclude the broad predictor. The table gives expected percentages.

| Test | Wiring | Original Great+ | Omit repeats Great+ | Original early | Omit repeats early |
|---|---|---:|---:|---:|---:|
| Familiar | Fly-derived | 32.1 | 76.0 | 19.2 | 23.7 |
| Familiar | Shuffled | 57.4 | 77.1 | 18.5 | 22.9 |
| Familiar | Random | 37.1 | 74.2 | 19.9 | 25.7 |
| Transfer | Fly-derived | 31.5 | 65.0 | 17.9 | 34.5 |
| Transfer | Shuffled | 62.0 | 65.5 | 16.5 | 34.4 |
| Transfer | Random | 36.9 | 60.3 | 17.9 | 39.5 |

Early means a first DOWN more than 37.5 ms before the nearest note. The transfer gap fell from 30.5 to 0.5 points. Removing updates would also alter later commands, feedback, and broad learning during actual training. These estimates therefore identify a candidate mechanism. They cannot establish a new trained score or a biological advantage.

## Next discriminating test

On a fresh diagnostic cohort, cross independent rewires with each visual mix. Compare the unchanged rule with one that limits repeated credit using only the model's own action history and scalar feedback. Keep the broad path, training budget, pixel input and OD9 scoring fixed. Record from baseline. Require improved transfer Great+ and utility and check early attempts and excess presses. A persistent gap after matching memory retention would weaken this explanation. Keep the closed study out of tuning.

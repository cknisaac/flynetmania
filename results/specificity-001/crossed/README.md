# A learned stripe response can look like timing

[Crossed replay plan](../../../research/CROSSED.md) · [Input record](study.json) · [Measurements](summary.json) · [First comparison](../projection/README.md)

After training separately on a note and on the stationary stripe, we replayed **both** screens through **each** learned state. For each state we subtracted the loss of stripe input from the loss of note input, then compared these differences between states. In the projection this amounts to multiplying the change in synaptic loss by the difference between the visual streams, including contact counts. This is an offline test of selectivity. The animal has no access to these differences.

At 800 px/s with projection 819, three single-frame interventions at 900, 1,000 and 1,100 ms previously gave apparent peaks at 5, 80 and 85 ms. The note first entered at 640 ms. The crossed comparison moved the peaks to **965, 995 and 1,170 ms**. With the five-pulse train the crossed peaks were **1,185 ms for all three**. Across all 36 comparisons and 201 onsets the maximum ratio of pre-note magnitude to maximum full magnitude per condition fell from 1 to less than 0.000002. The checked input histories differ by less than 0.000001 in the initial identical pixels. We retained their original values.

| Rule | Ordered peaks in first comparison | Ordered and visible in first comparison | Ordered and visible after crossing |
|---|---:|---:|---:|
| Instantaneous coincidence, single 5 ms sample | 8/9 | 6/9 | 8/9 |
| Instantaneous coincidence, 580 ms train | 2/9 | 1/9 | 0/9 |
| Earlier trace model, half starting strength | 0/9 | 0/9 | 3/9 |
| Earlier trace model, maximum starting strength | 0/9 | 0/9 | 0/9 |

The three long-trace shifts all came from projection 819. Its 950 px/s single-sample result reversed order (1,160 / 1,005 / 1,155 ms). No rule passed all nine. These projections share a network and inputs. Counts are descriptive. We did not change the original failure records.

The one-frame result is a mathematical control. At the stimulated frame, the crossed effect equals 0.005 times the sum of squared differences in KC activity weighted by contacts, verified at all 1,809 onsets across streams. It compares each frame with the pattern present during reinforcement. This explains why a sharp signal can distinguish times without implying fly dopamine can deliver a 5 ms pulse. No real-time reinforcement width, spike threshold, gameplay score or motor action follows from this control.

Each archive saves the learned losses for all 201 interventions for each rule and both training conditions. These and the checked input streams are factors of all four drive matrices. It also stores all four full traces at the three probe times, plus every peak. Run `python -m synapses.crossed --verify` to reconstruct all 28,944 drive histories and compare both algebraic forms, prior results, probe traces and classifications.

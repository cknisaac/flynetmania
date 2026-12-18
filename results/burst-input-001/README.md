# Left DNp42 inputs and the PPL103 burst test

[Protocol](../../research/BURST_INPUT.md) · [Partners](inputs.json) · [Manifest](study.json) · [States](states.npz) · [Results](summary.json)

## What reaches the descending cell?

941 partners supply 5,982 contacts in the unthresholded FlyWire v783 export. The replay covers ten contacts each from LTe51, MTe28 and LT67. The other 5,952 split into 5,536 central, 179 ascending, 131 descending, 99 visual projection and seven visual centrifugal contacts. The model covers 30/129 direct visual projection contacts. MBON20 is the largest single partner (166), followed by AVLP021 (142), CL151 (139), AVLP445 (133) and CB0495 (126).

No direct sensory superclass was identified. Central partners covering 5,335 contacts lack a cell_class label even where cell_type is known. Neither ascending nor central counts identify mechanosensory or nociceptive drive. Visual input via relays is also unresolved. Contact counts cannot set a firing threshold. The [15 ms statistic](../fast-timing-001/direct/README.md) is a median absolute peak offset across movies. It supplies no synaptic latency or evidence of withdrawal on a rewarded action. Reserve DNp42 for a future intact versus MBON20-disabled visual gating probe. No ablation or motor simulation was performed.

## Does release restricted to short intervals rescue learning?

Of 75,279 detections, 32,468 belong to PPL103 and 42,811 to MBON12. Filtered all PPL103 records, with 9,461 resting, 1,985 shock and 1,648 feeding spikes before filtering in the gate cohorts. The two cue cohorts contribute descriptive counts only. Each window excludes the first spike of every recording, including after splicing. Array names prefix the [original axes](../olfactory-001/README.md) with window in ms. Prior is fly by held-out trial.

| Maximum ISI (ms) | Rest spikes retained | Shock spikes retained | Within 5% / 26,720 | Worst drift | Shock reference | Correct shock signs at 4 s / 5 s (each of 326) |
|---|---:|---:|---:|---:|---:|---:|
| All spikes | 9461 | 1985 | 483 | 83.93 | 9.90 | 197 / 162 |
| 10 | 1170 | 366 | 824 | 20.53 | 3.43 | 274 / 187 |
| 20 | 2183 | 774 | 859 | 37.73 | 6.96 | 285 / 185 |
| 30 | 3354 | 1097 | 860 | 58.15 | 10.60 | 265 / 185 |
| 50 | 5240 | 1419 | 684 | 78.39 | 12.31 | 222 / 183 |
| 100 | 7303 | 1700 | 540 | 84.41 | 11.33 | 205 / 166 |

Short intervals enrich shock relative to rest, but resting spikes also cluster. At 20 ms the worst drift is 5.42 times the reference against a permitted 0.05. Every window failed drift, shock direction and MBON12 calibration. Feeding direction passed all 326 conditions each time. Continuations reuse animals. This rejects sufficiency of these two-spike filters under the specified resets and odor model. Calcium accumulation, graded facilitation and spillover remain unmeasured.

Run `python -m synapses.burst_input --verify` with the anatomy cache to reproduce the baseline, census and five assays. No training, keys or player changes.

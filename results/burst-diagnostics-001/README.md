# Shock trains separate better than isolated windows

[Design and sources](../../research/BURST_DIAGNOSTICS.md) · [Summary and failure list](summary.json) · [Histograms and decompositions](states.npz) · [Checksums](study.json)

Use the unfiltered PPL103 shock (1,985 detections in full recordings) and rest (9,461) subsets of the 32,468 detections. Compare [4,9) s with [0,5) s. The 4 s clock is assumed. No onset trigger was measured. Each recording contributes equally within its cohort. AUC counts ties as half. Windows overlap and the 160 rest trials come from 20 flies. These comparisons describe the sample.

| ms | All windows AUC | First window AUC | Trial peak AUC | Rest max | Shock max | Shock trials above rest max |
|---|---:|---:|---:|---:|---:|---:|
|100|.598|.839|.976|8|12|8/12|
|200|.624|.952|.995|11|20|11/12|
|300|.646|.941|.999|14|24|10/12|
|400|.665|.947|.997|18|25|10/12|
|500|.682|.931|.987|23|28|7/12|
|600|.699|.934|.978|25|34|6/12|
|700|.713|.935|.977|28|38|5/12|
|800|.724|.943|.976|35|44|3/12|
|900|.731|.944|.966|37|48|4/12|
|1000|.736|.927|.945|40|52|3/12|

A 200 ms count of at least 12 (60 Hz) occurs in 11 shock recordings and zero rest trials, yet only 4.08% of shock windows. Shock peaks in fly order were 19, 13, 20, 12, 15, 14, 15, 10, 18, 18, 12, 16. This empirical cutoff uses all rest data. A causal trailing count could detect crossings without onset information. Retrospective maxima cannot set release time. Sparse release could erase the feeding pause signal. Test held-out rest donors, pre-shock false alarms and feeding direction before adding kinetic parameters.

## Where drift comes from

Absolute maxima per group. Matched returns to the initial other-seven rate immediately. Same includes self repeats.

| Future | Cases | Raw | 20 ms |
|---|---:|---:|---:|
| Matched |160|28.39|11.77|
| Constant low or high |320|72.33|27.18|
| Same fly |1280|46.70|19.26|
| Other fly |24320|79.13|30.98|
| Forced endpoint pairs |640|83.93|37.73|

The raw extreme uses fly 4 trial 2 (107 spikes, peak 9 in 200 ms). Its own prior of 17.6 Hz gives −15.72 with matched recovery. Forcing a 7.825 Hz start gives −39.04 matched. Switching to 18.075 Hz adds −28.37 over five seconds and −16.51 thereafter. Thus the largest case is a constructed rate switch. The largest actual trial splice has −22.71 matched and −56.43 from changing the future. Across 25,600 recorded splices, the future term exceeds the matched term in absolute value in 66.7%.

The raw matched extreme (fly 19 trial 8) has 11, 8, 15, 27, 26 spikes in successive seconds against an 11.2 Hz prior. A late increase within a single trial suffices. Only 9/160 raw and 14/160 filtered matched trials meet tolerance. The filtered worst case (fly 13 trial 7) gives −18.68 at a forced 0.45 Hz release prior plus −19.05 from switching to 4.8 Hz. Matched includes residual dopamine from the cue. The model discounts future input exponentially with a five-second time constant.

## Four-second shock failures

At 20 ms both initial rates yield negative group means with matched recovery immediately at cue offset (−10.22, −11.72) and after including the final recorded second (−13.00, −11.05). All 41 failures use the high initial rate. One switches to constant low and 40 splice resting trials. Holding the first five seconds of each continuation fixed and returning to the starting rate thereafter leaves zero failures (largest mean −0.170). The imposed tail is necessary for every filtered reversal. For raw spikes all 129 failures also start high and 99 remain under this counterfactual. No clock inference follows from the sign test.

## Replay

Run `python -m synapses.burst_diagnostics --verify`. Histogram keys give cohort and duration in ms. Columns are counts starting at zero, rows are trials in fly order. Multiply counts by 1000/width for Hz. The first window is stored separately. Prefix 20_ indicates filtered release for drift and shock only.

Drift columns are zero-based trial, initial index (0 donor, 1 low, 2 high), future index, start rate, tail rate, matched, first five seconds delta, subsequent delta and final value. Shock columns are initial index (0 low, 1 high), future index, start rate, tail rate, matched at offset, recorded extra second delta, first five seconds delta, subsequent delta and final value. Future 0 matches, 1 low, 2 high, 3–162 correspond to the 160 rest trials. Failure triples give initial index, future index and final mean. All decompositions sum to archived outcomes within numerical tolerance.

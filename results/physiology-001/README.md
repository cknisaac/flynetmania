# What actually fires in the γ2α′1 pathway?

[Measurement protocol](../../research/GAMMA2.md) · [Source events](events.json) · [Within-fly results](summary.json) · [Extractor](../../synapses/physiology.py)

**Animal data.** The 474 selected recordings contain 75,279 spike detections at 1 ms resolution. PPL103 and MBON12 both fire spontaneously. Measured reinforcement includes sustained suppression of a dopamine neuron. An isolated silent model receiving only positive pulses omits both properties.

## Baseline and unconditioned responses

Twenty flies per cell type contributed 8 resting trials per PPL103 fly and 5 per MBON12 fly. Across flies, PPL103 averaged 11.83 spikes/s (range 7.83–18.08) and MBON12 averaged 21.54 (15.84–29.56). Within trials, 21.45% and 37.41% respectively of spikes followed another spike within 20 ms, averaging each fly equally.

During the reported 5 s sucrose delivery interval all ten PPL103 recordings had lower rates than during the preceding 5 s. The mean fell from 16.86 to 8.18 spikes/s. Over just the first 200 ms the mean was 19.00. The feeding trial does not give the precise first ingestion time. **A five-second average cannot be treated as instantaneous reward.**

The shock protocol needs a separate clock check. Applying the paper's 5 s onset gives 15.17 spikes/s in the preceding 5 s and 19.17 in the next 200 ms. The deposited 10 s traces have prominent peaks around 4, 6 and 8 s instead. This makes the nominal baseline suspect. Preserve the nominal results for comparison. There is no stimulus timestamp channel in these files.

### Cross-check of the 1 s discrepancy

We checked 48 further recordings across four other PPL1 groups from the same [CC BY 4.0 source](https://doi.org/10.5281/zenodo.10998457). We converted each index to elapsed milliseconds in [the control records](control_events.json). The table gives the start of the largest 100 ms mean-rate bin in each successive 2 s search interval. PPL1-v1 and PPL1-a3 are positive controls based on the reported responses.

| Archive label | 3–5 s | 5–7 s | 7–9 s |
|---|---:|---:|---:|
| PPL1-v2 (target) | 4.1 | 6.1 | 8.1 |
| PPL1-v1 | 4.1 | 6.2 | 8.1 |
| PPL1-a3 | 4.2 | 6.2 | 8.2 |
| PPL1-a2 | 4.2 | 5.1 and 6.5 | 8.3 |
| PPL1-a′3 | 4.4 | 6.2 | 8.3 |

The three PPL1-v2 rates in the first 200 ms starting at 4, 6 and 8 s were 45.83, 40.83 and 40.83 spikes/s. At 5, 7 and 9 s they were 19.17, 18.33 and 18.33. Using 1.8 s between **onsets** from 4 s gave 45.83, 11.67 and 13.33. The 4 s candidate with 2 s spacing better aligns with repeated bursts. An exact physical trigger time remains unknown. We retain both clocks. [All binned rates](clock.json) can be checked with `python -m synapses.clock_check --verify`, optionally including `--source` with the Figure 2 archive present.

## Paired versus unpaired odors

Each group comprises 12 flies. Entries are mean evoked changes in spikes/s relative to the 5 s pre-cue period. The last column subtracts the unpaired response from the paired response and then subtracts the same difference before training, within each animal.

| Cell | Session | Paired | Unpaired | Change in difference |
|---|---|---:|---:|---:|
| MBON12 | Pre | 12.92 | 11.02 | 0 |
| MBON12 | Mid | 1.95 | 10.15 | −10.10 |
| MBON12 | 5 min | 5.48 | 13.05 | −9.47 |
| MBON12 | 1 h | 7.27 | 12.12 | −6.75 |
| PPL103 | Pre | −0.40 | 1.38 | 0 |
| PPL103 | Mid | −1.97 | −0.90 | +0.72 |
| PPL103 | 5 min | −0.28 | 1.57 | −0.07 |
| PPL103 | 1 h | −0.57 | 0.72 | +0.50 |

The MBON12 contrast decreased in 10 of 12 flies at 5 min. At 1 h the group mean had partly recovered. At 5 min the PPL103 contrast decreased in 6 of 12. Different flies contributed the two cell types. Cue-evoked responses during testing do not measure the teaching signal during conditioning. These data constrain downstream responses, without measuring individual weights or a visual learning time constant.

## Provenance and replay

[Huang, Luo et al. (2024)](https://www.nature.com/articles/s41586-024-07819-w), [data version 10998457](https://doi.org/10.5281/zenodo.10998457), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes here include selecting records, converting the authors' MATLAB indices to elapsed milliseconds from zero, and calculating statistics. Every reported event coincided with a local voltage-signal extremum after conversion. We used peaks for pAce and troughs for [negative-polarity Ace2](https://flybase.org/reports/FBto0000917.html). We did not re-detect spikes or independently validate the detector threshold. No game score or training occurred.

Run `python -m synapses.physiology --verify` to reproduce all statistics. For an independent re-extraction, put Figure1.zip, Figure2.zip and Figure3.zip from the linked dataset into `.cache/` with the prefix `huang-` on each filename. Add `--source` to check the three archives, names, voltage extrema, individual file checksums and event lists. The stimulus columns are the 5 s pre-period, first and second 200 ms, then 5 s starting at reported onset. Cue arrays follow the session order above. Within each cohort, rows are in fly number order.

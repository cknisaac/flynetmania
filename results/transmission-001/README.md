# A paired input can change whether MBON05 fires

[Fixed criteria](../../research/TRANSFER_SYNAPSE.md) · [Study](study.json) · [Recorded traces](waveforms.npz) · [Full outputs](summary.json)

**The simulated output switched off and back on. The timing window was too broad.** This test supplied controlled activity to an isolated model. It used no game state, trained key decoder, arbitrary firing offset or pattern memory. It does not establish visually triggered movement.

## Independent timing test

The reference [γ4 measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/) show potentiation with dopamine first (−1.2 s), depression at simultaneous and +0.5 s onset, and little effect at +6 s. The simulation substitutes stimulation envelopes for neural responses. The two envelopes differ in shape even at simultaneous onset.

| Starting efficacy | −1.2 s | 0 s | +0.5 s | +6 s |
|---|---:|---:|---:|---:|
| Half | +98.29% | −24.87% | −98.32% | −58.79% |
| Maximum | 0.00% | −15.44% | −88.30% | −29.39% |

Values are relative changes after a further 20 seconds. The half-strength arm passed the three sign checks. The published maximum had no headroom for potentiation. Both arms failed the six-second check. These changes in modeled efficacy cannot be quantitatively equated to the measured calcium signal.

## Matched synchronous input from rest

The [Shiu model](https://doi.org/10.1038/s41586-024-07763-9) needs 162 full-strength coincident contacts for the first spike with these constants. The two MBON12 cells have just 24 and 47 contacts in the [selected subgraph](../synapse-001/README.md). Both stayed subthreshold. The γ4 input to MBON05 can cross threshold under the same convention.

| MBON05 probe | Effective contacts | Peak without reset | First spike |
|---|---:|---:|---:|
| Before pairing | 182.00 | −44.12 mV | 7.06 ms |
| After KC then DAN | 61.03 | −49.36 mV | Silent |
| After reversed pairing | 165.54 | −44.83 mV | 9.04 ms |

The exact same simultaneous volley reached MBON05 in every probe. The second conditioning episode carried the original traces through the intervening delay. Only the eligible KC to MBON05 efficacies changed. Contact scaling between two published models is an unvalidated bridge. With inhibitory glutamate, CRE011 receives a hyperpolarizing input when MBON05 fires and stays at rest after pairing. With excitatory glutamate the recipient fires, becomes silent and fires again. The sign is unresolved. No resting drive, other presynaptic partners, movement, virtual keys or OD9 score are included. This is a single-volley bound. It does not measure the synchrony, spontaneous firing or background input of living cells.

Run `python -m synapses.transfer --verify` to replay 30 waveform arrays and all transitions. The file includes stimulus traces, the weight trajectory during conditioning, probe time and unreset membrane trajectories. First-spike crossing times are calculated continuously. Numerical integration and independent threshold checks are in [the tests](../../tests/test_transfer.py).

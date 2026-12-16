# Stage 10 · A complete four-key piece

[Watch seed 5201](https://cknisaac.github.io/rhythm-swarm/#watch-sequence) · [Watch the regression in 5203](https://cknisaac.github.io/rhythm-swarm/#watch-regression) · [Design](../../research/SEQUENCE.md) · [Full measurements](measurements.json) · [Summary](summary.json)

**Two players improved with practice. The third regressed, so both all-seed criteria failed.** The first 16 seconds of each video show early and late practice. The next 65.6 seconds show a complete unseen 32-bar piece at 120 bpm with 212 taps across 184 onsets, including 28 two-note chords. The soundtrack was synthesized after recording for the viewer. Each player had the same rhythm with different lane assignments. The display and learning loop run at 200 Hz. The real-time viewing copy samples at 50 fps and flashes a key for 80 ms per press.

| Seed | First Great+ from zero | From single-note training | After sequence practice | Final misses | Median absolute error on hits |
|---|---:|---:|---:|---:|---:|
| 5201 | 9 / 212 | 29 / 212 | 46 / 212 | 140 | 30 ms |
| 5202 | 16 / 212 | 18 / 212 | 20 / 212 | 166 | 45 ms |
| 5203 | 12 / 212 | 14 / 212 | 7 / 212 | 189 | 55 ms |

| Across three held-out arrangements | First Great+ per note | Utility | Exact keys within ±60 ms | All requested notes first Great+ | Extra presses per note |
|---|---:|---:|---:|---:|---:|
| Zero weights | 5.82% | −0.677 | 7.43% | 5.07% | 0.491 |
| Inherited | 9.59% | −0.652 | 16.67% | 9.78% | 0.080 |
| Further practice | 11.48% | −0.635 | 13.77% | 9.78% | 0.079 |
| Same presses rotated | 2.99% | −0.849 | 2.36% | 1.45% | 0.121 |

The practiced players missed 495 of 636 notes. Only one of 84 chords earned first Great+ on both keys. Mean first-attempt timing improved while exact key choice declined relative to the inherited state. Seed 5203 produced only 67 presses, down from 96 before sequence practice. This experiment shows the controllers can run through the piece. Reliable sequence learning remains unresolved. These results cover ordinary taps, with no holds or overlapping same-key judgment windows.

## Recording and reproduction

Each player inherited all four [Stage 9](../keys-001/README.md) states and the same unsupervised dictionary. Practice updated the action weights through 128 bars with 800 notes, including bursts, chords and gaps. Each evaluation used fixed weights and identical random draws across conditions. All 48 individual key histories replayed exactly at capture. The audit rechecked inherited and final states, local plasticity, images by hash, actions and OD9 outcomes. The independent action streams reconstruct 12 simultaneous four-key episodes.

From the repository root run `python -m behavior.keys --verify results/sequence-001` and `python -m behavior.key_analysis results/sequence-001` for CPU verification. For a viewing copy run `python -m behavior.key_video results/sequence-001 5201 sequence example.mp4`. Substitute `practice/plastic`, `song/zero`, `song/inherited` or `song/trained` for `sequence` for the full silent episode. For fresh training, first follow the [Stage 9 reproduction](../keys-001/README.md#reproduction), then run `python -m behavior.keys sequence-reproduction results/keys-reproduction` followed by `python -m behavior.key_analysis results/sequence-reproduction`. Always choose an unused output directory.

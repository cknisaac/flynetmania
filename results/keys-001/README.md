# Stage 9 · Can the player select the right key?

[Watch training and evaluation](https://cknisaac.github.io/rhythm-swarm/#watch-keys) · [Study design and sources](../../research/KEYS.md) · [Results by seed and key](measurements.json) · [Group means](summary.json)

**Each of the three runs learned to select individual keys. None passed the chord test.** From left to right, the screen columns correspond to J, D, K and F. The four actors all receive the same whole-screen visual signal. Only their action weights, random draws, recovery and scalar outcomes differ. The extra key labels in the footage are outside the input.

| Held-out task | Policy | Exact keys | All first Great+ | First Great+ per note | Misses / 400 | Total presses, mean |
|---|---|---:|---:|---:|---:|---:|
| Single | Initial | 10.42% | 1.75% | 1.75% | 315 | 1,227.7 |
| Single | Trained | 51.58% | 32.75% | 32.75% | 188 | 279.7 |
| Single | Rotated outputs | 1.00% | 0.08% | 0.08% | 395 | 279.7 |
| Pair | Initial | 4.33% | 0.33% | 3.58% | 313 | 589.7 |
| Pair | Trained | 3.00% | 0.00% | 8.25% | 296 | 178.3 |
| Pair | Rotated outputs | 0.33% | 0.00% | 1.25% | 365.3 | 178.3 |

Exact keys counts onsets where the set of keys pressed within ±125 ms matched the target set, independent of timing grade. All first Great+ requires the first attempt on every requested key to earn Great or Perfect. Per-key first attempts are defined by midpoint intervals between notes on that key. The rotated control reassigns each press to the next switch without changing press times or volume. Three optical mixtures each received 4,000 single notes for training, then 400 new singles and 200 new pairs during fixed evaluation.

Trained isolated first Great+ rates varied from 21.75% to 46%. Across all 600 pairs the trained controllers never earned two first Great+ judgments together. The first dictionary held 666 visual patterns. The other two reached the 1,024 limit about 15% and 33% into training. The failed generalization also occurred in the uncapped run. No comparison here establishes whether the sensory representation, memory, credit rule or training distribution limits chord performance.

## Reproduction

After [environment setup](../../behavior/README.md), run `python -m behavior.lanes` to generate visual histories for both four-key studies on the GPU. Run `python -m behavior.keys keys-reproduction`, then `python -m behavior.key_analysis results/keys-reproduction`. The archived study has 60 individual key logs across 15 four-key histories. Each was re-executed at capture and checked against independent scoring, pixel hashes, local weight reconstruction and checkpoint states. The CPU audit is `python -m behavior.keys --verify results/keys-001`.

Replay the published montage with `python -m behavior.key_video results/keys-001 5201 keys example.mp4`. For a complete episode substitute `singles_train/plastic`, `singles/zero`, `singles/trained`, `chords/zero` or `chords/trained` for `keys`. The montage covers the start, midpoint, held-out singles and held-out pairs.

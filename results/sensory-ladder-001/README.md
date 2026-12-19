# Hearing the beat and adding background senses

**No clear timing advantage from a synchronized beat.** Across 636 scheduled notes the fly earned three more first-attempt Great-or-better judgments with audio than without. Delaying the same impulse stream by 187 ms earned four more than silence. All three conditions had the same median absolute error among hits. Background stimuli changed activity and scores, with no consistent degradation across measures.

[Protocol](../../research/SENSORY_LADDER.md) · [Pooled results, per-seed scores and checksums](summary.json) · [Replay viewer](../../tools/sensory_replay.html) · [Audio pathways](auditory_paths.json.gz) · [World inputs and paths](world_7201.json)

## Frozen development comparison

Each row pools the same three 65.6-second development songs. First Great+ counts all scheduled notes, including misses. Median error uses successful judgments only. Exact keys requires the right set within ±60 ms of an onset. The OD9 accuracy column uses the project’s existing research scorer.

| Stage | OD9 accuracy | First Great+ / 636 | Median absolute error | Misses | Exact keys |
|---|---:|---:|---:|---:|---:|
| 5 · COBA circuit, virtual keys | 42.04% | 113 | 50 ms | 262 | 21.38% |
| 4 · Same circuit, compliant legs | 40.67% | 110 | 55 ms | 260 | 18.30% |
| 3 · Whole brain, virtual keys | 31.52% | 56 | 60 ms | 296 | 10.14% |
| Whole brain, compliant legs, vision alone | 30.57% | 58 | 65 ms | 300 | 9.06% |
| 2 · Add synchronized audio | 32.89% | 61 | 65 ms | 280 | 7.79% |
| Control · Delay audio 187 ms | 33.80% | 62 | 65 ms | 271 | 8.33% |
| 1 · Synchronized audio and background senses | 33.86% | 57 | 60 ms | 281 | 8.15% |

Only compare one change at a time. Levels 4 and 3 change both brain and motor model. The vision-only whole-brain leg row isolates embodiment. Level 3 here uses fresh common random draws across four paired arms, so its result differs from the earlier eight-arm noise sweep. Level 5 uses the archived COBA reference, without later experimental circuit variants.

| Seed | Vision | Synchronized | Delayed | Background |
|---|---:|---:|---:|---:|
| [7201](metrics_7201.json) | 14 / 60 | 22 / 65 | 16 / 65 | 16 / 65 |
| [7202](metrics_7202.json) | 21 / 67.5 | 22 / 67.5 | 23 / 65 | 22 / 60 |
| [7203](metrics_7203.json) | 23 / 65 | 17 / 65 | 23 / 55 | 19 / 55 |

Each entry is first Great+ count out of 212 / median absolute error in ms. Synchronized audio improved the count in two seeds and hurt it in the third. The background arm lost four first Great+ judgments relative to synchronized audio even though its accuracy rose. Three development seeds cannot distinguish a reproducible effect from sensitivity to stochastic network activity. These frozen evaluations do not test learning to use sound.

## What was simulated

- All four whole-brain conditions use the same per-seed practice checkpoint, pixel-derived bilateral drive, 1,000 transplanted connections, 139,248 neurons, 2 Hz nominal background with the original population mask and shared random draws. Only 7201 has the additional raw VPN stream. Four 1 ms DN trains drive compliant MuJoCo legs and spring keys. FeCO feedback closes in the VNC. No leg signal returns to the whole brain.
- There is no matching archived music recording. An original 8 kHz backing track follows a fixed 120 BPM grid independent of which notes appear. A causal filter bank drives 359 JO-A/B roots. The delayed arm shifts the spike train with silent padding and truncates the final 187 ms. The saved WAV is a 16-bit listening copy. The model uses the float waveform. The AMMC and WED audit counts 6,314 and 15,553 anatomical contact rows with 527 intermediate roots. Neuropil membership alone cannot identify dedicated auditory relays.
- The background arm adds 132 annotated afferents in 11 groups for odor, sweet and bitter taste, wind, bristles and grooming-related stimulation. These are synthetic plumes and contacts with illustrative rates. The pilot does not cover every peripheral receptor, use calibrated DoOR odor responses, or model physical wind or feeding. Only 251/359 auditory and 124/132 background roots have nonzero outgoing edges in the signed network. The generator never injects a motor command. See [audio](../../research/JON_AUDIO.md) and [world](../../research/WORLD_SENSES.md) assumptions.

## Off-target audit

Mean firing rates in Hz across each named population and all three seeds. The two CB0701 ingestion neurons are putative MN9 candidates. The aDN row uses the inherited SMP029 annotations. These rates are proxies. They do not demonstrate an escape, feeding, grooming or walking movement.

| Population | Vision | Synchronized | Delayed | Background |
|---|---:|---:|---:|---:|
| GF | 9.24 | 8.47 | 8.57 | 8.44 |
| aDN | 1.99 | 1.99 | 1.99 | 1.99 |
| MDN | 2.84 | 2.87 | 2.82 | 2.90 |
| MN9 candidates | 29.85 | 30.18 | 30.11 | 30.05 |
| DNa03 left | 10.45 | 10.47 | 10.56 | 10.38 |
| APL | 143.26 | 142.50 | 142.81 | 143.98 |
| Auditory JO-A/B | 1.99 | 33.52 | 33.42 | 33.52 |
| AMMC–WED relay candidates | 2.54 | 5.23 | 5.23 | 5.25 |

The high APL rates merit checking before attributing any score change to olfactory competition. Next, pre-register matched phase controls and repeated noise draws on fresh development charts before any audio-specific learning study.

## Watch and verify

Open [the viewer](../../tools/sensory_replay.html) locally, then select [7201_audio.json](7201_audio.json) or [7201_world.json](7201_world.json). Each of the 21 files includes a screen reconstruction timeline, physical key transitions, judgments, four DN trains, score and checkpoint reference. Metadata and overlays stay outside sensory input. Each seed has a frozen post-practice checkpoint. The other arms are circuit, legs, brain, vision and shifted.

From the project root, check hashes and re-score the archive with the configured environment.

```powershell
python -m synapses.sensory_summary results/sensory-ladder-001
python -m synapses.sensory_records --verify
```

To reproduce with the local v783, visual stream and checkpoint caches, use new directories. The generators reject existing output files.

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
python -m synapses.sensory_ladder --cache runs/sensory-repeat
python -m synapses.sensory_records --cache runs/sensory-repeat --out runs/sensory-repeat-recordings
python -m synapses.sensory_summary runs/sensory-repeat-recordings
```

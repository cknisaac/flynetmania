# Vision 001 · Partial validation

**Hold before learning.** Seven of eight central motion subtypes passed the [planned check](../../research/VISION.md) at both integration rates. T4d failed contrast selectivity on downward edges. This is a result for one published optic-flow model, one field location and the tested stimuli. No model selection, plasticity, key presses or game judgments occurred.

[Watch the 72-second replay](https://cknisaac.github.io/rhythm-swarm/#watch-vision) · [Full metrics](metrics.json) · [Follow-up checks](diagnostics.json) · [Manifest](manifest.json) · [Central traces](central.npz)

![Downward edge, trial 7](vision.png)

The replay slows 200 Hz input to 25 fps. Each column shows the source, the 721 measured receptor samples, then eight response changes relative to a grey trial at the same instant. Bars extend right for increases and left for decreases, clipped at ±1.5. Arrows denote expected preferences. Bars average the seven central locations at 5 ms integration. The dots depict sampling locations, not a subjective fly's-eye reconstruction.

## What the model registered

- **Geometry.** A square moving in all four directions reached the expected sampled positions within seven pixels. The 721 receptor values matched direct 13 × 13 pixel means on the tested frames. The hexagonal footprint leaves corners outside the field.
- **Steady image.** During the last 75 ms of square presentation, maximum central change across ten channels versus matched blank was 0.879 units at both steps. Peak blank drift was below 0.003.
- **Flash.** Both L1 and L2 responded to bright and dark flashes. The original measurement peaked at the 100 ms window boundary. Extending through the entire trial and subtracting blank gave 105 ms for all four comparisons at both steps, within the one-frame tolerance. This is a peak for a 100 ms pulse, not a reaction time.
- **History.** At frame 50 the same pixels and receptor samples occurred for a downward square at 500, 1,000 and 1,500 px/s, and for the upward square at 1,000 px/s. Relative to the middle downward speed, RMS differences across T4/T5 positions were 0.086, 0.060 and 0.110 respectively for slow, fast and reversed motion at 5 ms. At 2.5 ms they were 0.079, 0.052 and 0.103. This establishes sensitivity to history. It does not test decoding accuracy or generalization.
- **Continuity.** Splitting a movie at frame 47 preserved responses within numerical tolerance. Replacing later pixels left earlier activity unchanged.

## Moving edges

For each subtype, measure peak central activity during frames 25–89 minus the mean of the first eight frames. Direction margin compares expected and opposite motion with expected contrast. Contrast margin compares expected and opposite contrast moving in the expected direction. Both must be positive. Units are model activity.

| Subtype | Expected | Direction, 5 ms | Contrast, 5 ms | Direction, 2.5 ms | Contrast, 2.5 ms |
|---|---|---:|---:|---:|---:|
| T4a | bright left | 0.718 | 1.214 | 0.662 | 1.146 |
| T4b | bright right | 0.573 | 0.959 | 0.534 | 0.897 |
| T4c | bright up | 0.614 | 0.815 | 0.575 | 0.763 |
| **T4d** | **bright down** | <0.001 | **−0.137** | <0.001 | **−0.134** |
| T5a | dark left | 0.708 | 0.658 | 0.664 | 0.623 |
| T5b | dark right | 0.391 | 0.435 | 0.359 | 0.397 |
| T5c | dark up | 0.664 | 0.811 | 0.626 | 0.765 |
| T5d | dark down | 0.762 | 1.291 | 0.693 | 1.231 |

The apparent T4d direction margin is smaller than blank drift. Against a time-matched blank the bright downward edge suppressed T4d by up to 0.166 while the dark edge increased it by 0.137 at 5 ms. The sign mismatch persists at 2.5 ms. No axis remapping, retraining or checkpoint replacement was applied. Other channels still carry information about falling stimuli. The failure limits claims about T4d fidelity.

## Evidence and reproduction

The local run under `runs/baseline-001` contains complete receptor and ten-channel response arrays for 18 movies at two integration rates (about 94 MB). All 36 recordings and their regenerated input pixels were hash-checked. The repository includes the seven central locations for each recording in `central.npz`, indexed by manifest recording key with shape [100 frames, 10 channels, 7 locations]. The manifest's Git field is the parent commit at capture. The three source hashes were verified against the working files, with the recorder committed as 4b2c2e3. The replay was decoded end to end, 1,800 frames at 1280 × 720.

On Windows with Python 3.12, uv and a CUDA 12.8 compatible driver, run from the repository root. The replay uses Segoe UI. Use a fresh destination to preserve previous recordings.

```powershell
uv venv --python 3.12 .venv
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
Get-Content requirements-vision.txt | Where-Object { $_ -notmatch '^(torch|torchvision)==' } | uv pip install --no-deps -r -
$env:FLYVIS_ROOT_DIR = "$PWD\.flyvis"
.venv\Scripts\python -m flyvis_cli.download_pretrained_models --skip_large_files
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m vision.validate runs/replica
.venv\Scripts\python -m vision.validate runs/replica --verify-only
.venv\Scripts\python -m vision.replay runs/replica results/replica
```

The official downloader checks the archive checksum. The front end checks the individual checkpoint hash and temporarily substitutes a Windows-compatible cache writer during model initialization. Numerical results may vary slightly across GPU runs. Hashes verify saved arrays against their own manifest.

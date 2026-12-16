# Vision 002 · Which visual cues survive?

[Watch the 40-second replay](https://cknisaac.github.io/rhythm-swarm/#watch-followup) · [Protocol and research](../../research/VISION_FOLLOWUP.md) · [First baseline](../vision-001/README.md)

![Held-out visual comparisons](comparison.png)

**Model 000 retains information about position, direction and speed. Its fidelity depends on stimulus speed.** This is a screen-space diagnostic. No game controller, reinforcement, policy training or model replacement occurred.

## Checkpoint audit

Across 50 archived checkpoints, 11 movies and two integration steps, **none** met every original edge requirement. Slots 000, 025, 033 and 037 failed the T4d contrast comparison at one or both steps. Seven models missed just one subtype. The most frequently failing subtype was T5b (38/50 on direction or contrast). No secondary checkpoint qualified. The official archive hash matched. Directly loading 001 through NetworkView reproduced the reused-architecture edge traces to within 0.000001. Model 000 reproduced the original traces to within 0.0001.

[All 800 channel comparisons](margins.csv) · [Checkpoint IDs and stimulus hashes](ensemble.json) · [Selection record](summary.json)

## One speed diagnostic

T4d contrast margins after time-matched blank subtraction, with the same model and display throughout.

| Pixel speed per second | 5 ms integration | 2.5 ms integration | Channels passing both steps |
|---:|---:|---:|---:|
| 169 | +0.0495 | +0.0498 | 8/8 |
| 325 | −0.0816 | −0.0784 | 7/8 |
| 1,000 | −0.1371 | −0.1335 | 7/8 |

The lowest tested speed recovered the expected sign. This finding does not erase the original failure or establish a universal speed limit. Angular correspondence remains uncertain. [Details](report.json) · [Seven-center traces](traces.npz)

## Held-out visual information

Each offline linear probe used 100 calibration pairs and 100 unseen pairs (200 decisions). Position endpoints differed by 14 px with jitter. Up/down and slow/fast pairs had identical final images and receptor samples. Speeds within each speed pair differed by a factor of 2.33. Diagnostics read only the final state. There was no feedback to the visual network.

| Input | Position | Direction | Speed |
|---|---:|---:|---:|
| Instantaneous receptors | 98.5% | 50% | 50% |
| T4 and T5 activity | 96.5% | 98.5% | 97% |
| T4, T5, L1 and L2 | 97% | 98.5% | 96% |

**Square grid.** Direction centroids classified all six test examples in each of 36 cells. Only 28 cells also exceeded the predeclared minimum 0.01 response amplitude on every test example. Smallest passing side at 200, 500, 1,000, 2,000, 4,000 and 8,000 px/s respectively was 2, 4, 4, 4, 8 and 13 px. Those are the smallest passing **tested** squares in a deterministic central field. No sensory noise, occlusion or animal behavioral threshold is represented. The grid comparison has few samples and a separate centroid per cell.

[All cell results and individual decisions](000_results.json) · [Run and chunk hashes](visibility.json) · [Replayed example](example.json)

## Reproduction

Use the [baseline environment](../vision-001/README.md#evidence-and-reproduction) with the verified archive retained. Run from the root into fresh folders. The original local runs are under `runs/ensemble-001`, `runs/visibility-001` and `runs/edge-speed-001`. The ensemble and visibility recorders support reanalysis via `--verify-only` after the run path. Visibility verifies all 1,632 pixel sequences and recorded chunks. The replay is a selected viewing copy, 1,000 decoded frames at 25 fps.

```powershell
.venv\Scripts\python -m vision.ensemble runs/new-ensemble
.venv\Scripts\python -m vision.visibility runs/new-visibility runs/new-ensemble/summary.json
.venv\Scripts\python -m vision.edge_speed runs/new-ensemble runs/new-edges
.venv\Scripts\python -m vision.followup_replay results/vision-002
```

Copy the results directory before regenerating the film to keep the published viewing copy intact. The isolated diagnostic success permits a descriptive downstream information audit. The full biological check at 1,000 px/s remains failed.

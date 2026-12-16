# Crossing 001 · A visual diagnostic at 20 ms

[32-second replay](https://cknisaac.github.io/rhythm-swarm/#watch-crossing) · [Protocol](../../research/CROSSING.md) · [Trial recipes and hashes](manifest.json) · [All scores](scores.json) · [KC states](kc.npz)

**This measures how much timing information an offline linear diagnostic can extract.** No virtual action was issued, no OD9 judgment awarded and no policy trained. A 20 ms offset is outside the 15.5 ms Perfect window. Separating two images this far apart is a prerequisite for the proposed timing experiment, not a demonstration of accuracy.

![Mixed-speed diagnostic with the original onset schedule](crossing.png)

## First recording

At each speed, 100 calibration trajectories and 100 independent test trajectories were sampled at three times. Each binary accuracy uses two samples from each test trajectory. The mixed test trains one diagnostic across all three speeds and uses 300 held-out trajectories. Entries are percent correct for **−40 vs −20 ms / −20 vs 0 ms** relative to center alignment. KC columns average three fixed channel mixtures on the same scenes. These are not independent replicates of animals.

| Speed (px/s) | Instantaneous eye | Motion cells | KC projection | Shuffled wiring | Random wiring |
|---|---:|---:|---:|---:|---:|
| 169 | 56 / 50 | 69 / 71.5 | 70 / 71.2 | 71.8 / 70.2 | 70 / 71.2 |
| 325 | 64 / 60 | 78 / 81 | 83.5 / 83.7 | 86 / 84 | 84 / 83.5 |
| 1,000 | 79 / 77.5 | 91.5 / 92.5 | 96.8 / 98.2 | 96.8 / 98.5 | 97.3 / 97.2 |
| Mixed | 57.2 / 65 | 77.7 / 80 | 73.6 / 76.7 | 72.7 / 75.6 | 73.1 / 75.4 |

Only one of the three measured-wiring projections passed both 70% comparisons at 169 px/s. The pre-allowed [binary gain comparison](binary.json) gave 70–75% at this speed. It changes a model assumption, so the original projection remains primary. All three primary projections passed both mixed comparisons. The controls were competitive. These results do not attribute performance to the particular connection arrangement.

At 169 px/s the displacement in 20 ms is about 3.4 pixels. At 1,000 px/s it is 20 pixels. The stronger separation at the higher speed is compatible with easier spatial discrimination, even though T4d failed the earlier fast-edge check. The square and stripe can overlap. A high score could reflect local occlusion, recent motion or absolute position. It does not demonstrate the concept of a judgment line.

**Onset qualification.** The mixed blank control was 51.8 / 52.3 and the stripe-only control was 55 / 54.8. Each later sample had four more frames to settle. See the [matched-age audit](../age-001/README.md) before interpreting the recording.

## Reproduce

Use the [baseline environment](../vision-001/README.md#evidence-and-reproduction) from the project root. Use fresh output directories. Original inputs by recipe, checkpoint identity and visual samples are retained locally in `runs/crossing-001`. The KC archive linked above contains twelve arrays of 600 × 3 × 147 responses. The viewing copy uses the first held-out example of each speed with pauses at the three measured frames. Playback between pauses is slowed 16×.

```powershell
.venv\Scripts\python -m vision.crossing runs/new-crossing
.venv\Scripts\python -m vision.binary_check runs/new-crossing
.venv\Scripts\python -m vision.crossing_replay runs/new-crossing
```

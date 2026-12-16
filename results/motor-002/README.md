# Motor control · Stage 2 passed

[Watch the intervention](https://cknisaac.github.io/rhythm-swarm/#watch-motor). On each 20 s cue recording use the same uniform draws and perturb the effective difference between the outputs. Every episode has a portable NPZ event recording. Replay any using `python -m behavior.playback results/motor-002/819_wait.npz my-copy.mp4` with the project environment. Every display frame is shown and overlays are added only at viewing time.

| Projection | Initial | Favor waiting | Favor tapping | Disconnected | Tap, 10 ms delay | Tap, 40 ms delay |
|---|---:|---:|---:|---:|---:|---:|
| 818 | 14 | 1 | 263 | 14 | 305 | 206 |
| 819 | 12 | 1 | 247 | 12 | 284 | 195 |
| 820 | 20 | 0 | 262 | 20 | 305 | 207 |

Counts are actual DOWN events. Disconnecting all KC inputs exactly recovered the sequence of baseline presses. A pending command prevents new commands until 10 ms closure and 40 ms recovery are complete. Longer delays therefore lower maximum tap rate. The strong interventions probe capability only. No rewards or task-specific weights were used. The recorder and intervention code captured with parent 61bbf06 were committed at 1d2215f. The preceding setup error produced no trials.

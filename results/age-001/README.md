# Matched display duration · Post hoc control

[Protocol](../../research/CROSSING.md#post-hoc-onset-control) · [Original experiment and film](../crossing-001/README.md) · [Corrected comparison scores](scores.json) · [Projected states](kc.npz) · [Recording hashes](receipt.json)

**Motion information survived the control. Slow-speed timing was less reliable.** For each of the same 600 trajectories we kept the middle sample and generated two fresh pixel sequences. Both lasted exactly as long as the middle sequence. The square crossed four frames earlier or later. The receptor image at each sampled position matched its original sample exactly. Initial square positions and earlier paths could differ. One blank or stripe-only state per scene was reused across the three labels by construction, so their 50% results are a sanity check.

Offline accuracy percentages. First number separates 40 from 20 ms before crossing. Second separates 20 ms before from the crossing itself. KC results average three synthetic channel mixtures. Speed-specific rows use separate probes. The mixed row fits one probe per comparison across speeds.

| Pixels/s | Retina | Motion channels | KC projection | Shuffled | Random |
|---|---:|---:|---:|---:|---:|
| 169 | 56 / 50 | 72 / 73.5 | 68 / 69.3 | 71.7 / 71 | 68 / 71.5 |
| 325 | 64 / 60 | 81 / 82.5 | 81.3 / 82.8 | 86.2 / 83.3 | 82.5 / 82.3 |
| 1,000 | 79 / 77.5 | 91 / 92 | 96.7 / 98.2 | 96.5 / 98.3 | 97.3 / 97.2 |
| Mixed | 57.2 / 65 | 79 / 80.3 | 73.2 / 76.8 | 71.9 / 74.9 | 73.2 / 75.3 |

At 169 px/s, seeds 818 and 820 missed the 70% criterion on both comparisons. Only 819 cleared both. All three passed at the other speeds and in the mixed case. The 1,000 px/s result cannot count as a pass for the earlier biological criterion, which uses different stimuli and questions. Shuffled and random controls were competitive. The apparent advantage of any one arrangement here is insufficient to establish a biological explanation.

The comparison is conditional on a cue approaching the stripe. It does not require choosing when to act in an uninterrupted stream. A trial-specific temporal association, sensitivity to occlusion or differences in absolute position remain possible. The experiment tests an offline decoder and leaves actual learning open.

## Reproduction

Use the [crossing run](../crossing-001/README.md#reproduce) as the parent. Full recordings for this audit are local in `runs/age-001`. Verification regenerates all 1,200 matched-age movies, checks hashes and unchanged middle states, then recomputes the projection and scores.

```powershell
.venv\Scripts\python -m vision.age_control runs/new-crossing runs/new-age
.venv\Scripts\python -m vision.age_control runs/new-crossing runs/new-age --verify-only
```

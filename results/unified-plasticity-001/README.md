# Unified Fly Plasticity Integration (Steps 2 + 3a + 3b + 4)

[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/unified_plasticity.py)

Integrates all four validated plasticity modules into a single causal engine without modifying `behavior/`, `vision/`, `results/local-001/`, or any closed OD9 test set:
- **Step 3a:** Causal APL global inhibition + per-KC spike-frequency adaptation (`kc_adaptation.py`)
- **Step 3b:** Two-stage fast-tag (`50 ms`) / slow-capture eligibility trace (`fast_tag_trace.py`)
- **Step 2:** Asymmetric coincidence-gated Dop1R1/Dop1R2 + *dunce* PDE basal relief (`receptor_plasticity.py` Variant B)
- **Step 4:** Bounded two-compartment opponent PAM (`w+`) & PPL1 (`w-`) credit assignment (`opponent_credit.py`)

## Benchmark 1 · Biochemical Olfactory & Tonic-Drift Gate

- **`promote`:** `True` · max resting drift `2.69%` (≤ 5%), within-fly `1.45%`, post-cue continuation `0.0e+00`
- **Directions:** `shock4 = 326/326`, `shock5 = 326/326`, `sucrose5 = 326/326`
- **MBON12 5-min calibration:** `within_se = True`, `loo_rmse = 8.676`

## Benchmark 2 · Visual Timing-Shift (APL/SFA + Fast-Tag + Dop1R1/dunce + Slow DA)

**All 6 slow-DA schedules passed 18/18 raw & 18/18 adjusted?** `True`

| Slow DA waveform | Schedule | Raw ordered | Stripe-adj ordered | Mean |err| raw (ms) | Mean |err| adj (ms) | Pass |
|---|---|---:|---:|---:|---:|---|
| `train_580ms` | `post_1150` | 18/18 | 18/18 | 61.3 | 61.3 | `True` |
| `train_580ms` | `post_1200` | 18/18 | 18/18 | 61.5 | 61.5 | `True` |
| `train_580ms` | `centered_1000` | 18/18 | 18/18 | 61.1 | 61.1 | `True` |
| `clearance_filtered` | `post_1150` | 18/18 | 18/18 | 61.5 | 61.5 | `True` |
| `clearance_filtered` | `post_1200` | 18/18 | 18/18 | 61.5 | 61.5 | `True` |
| `clearance_filtered` | `centered_1000` | 18/18 | 18/18 | 61.5 | 61.5 | `True` |

## Benchmark 3 · Online Closed-Loop Reversal + Feedback Delay (`task=1`)

| Cohort | Delay | Passing seeds | Active P1 / P2 | Yoked P1 / P2 | Gate (>=2/3) |
|---|---:|---:|---|---|---|
| `primary` | 0 ms | 2/3 | 96.7% / 94.7% | 67.3% / 50.0% | `True` |
| `primary` | 25 ms | 2/3 | 94.7% / 82.7% | 66.0% / 46.0% | `True` |
| `primary` | 150 ms | 1/3 | 90.0% / 84.0% | 48.7% / 65.3% | `False` |
| `replication` | 0 ms | 2/3 | 94.7% / 96.7% | 66.7% / 52.7% | `True` |
| `replication` | 25 ms | 3/3 | 95.3% / 94.0% | 49.3% / 54.0% | `True` |
| `replication` | 150 ms | 2/3 | 91.3% / 70.0% | 48.0% / 46.0% | `True` |

## Replay

Run `python -m synapses.unified_plasticity --verify`.

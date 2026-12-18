# Milestone 3a (Step 3a): Causal KC Sparsification & Adaptation Before Plasticity

## Executive Summary

Causal APL-like global lateral inhibition (`tau_APL = 20 ms` across all 147 KCs) followed by per-KC spike-frequency adaptation (`tau_adapt = 100 ms`, `g_a = 1.1`, `dt = 5 ms`) **eliminates stationary-stripe saturation causally without any offline crossed subtraction**, while preserving moving-note selectivity and sparseness:

- **Steady-state stripe reduction (`t >= 0.5 s`)**: `99.9992%` (min across mixtures; `[0.8, 1.2) s`: `100.0000%`; gate `>= 90%`: **PASS**).
- **Raw stripe weight-change reduction (`23 s`, no offline subtraction)**: max `|dw|` reduced by `91.33%` (`0.02462 -> 0.00213`), mean `|dw|` reduced by `97.92%`, and raw `|delta_control|` reduced by `97.17%` (`0.10634 -> 0.00301`; gate `>= 90%`: **PASS**).
- **Moving-note retention & sparseness**: minimum SNR = `67028.9x` (`>= 5x`: **PASS**), max active fraction = `0.082` (`< 0.30`: **PASS**), max `900` vs `1100 ms` cosine similarity = `0.0000` (baseline median `0.162`, gate `<= 0.25`: **PASS**).
- **Plasticity timing order under `TAU = 5.0 s`**: `0/18` raw (unsubtracted) and `0/18` stripe-adjusted (**NEGATIVE RESULT preserved faithfully**).

### Separating Representation Saturation from Plasticity Decay Overlap

After causal APL + SFA eliminates the stationary stripe, **unsubtracted (`raw`) and stripe-subtracted (`adjusted`) timing profiles become identical (`raw == adj`) across all 18 conditions**. Yet under `TAU = 5.0 s`, `0/18` conditions order monotonically on `900 / 1000 / 1100 ms` because the 5 s synaptic trace integrates across the entire 0.5–1.5 s note sweep (`exp(-0.2 / 5.0) = 0.961`). Shortening the plasticity time constant `tau` diagnostically confirms this separation:

| Plasticity `tau` (s) | Raw ordered (/18) | Stripe-adjusted ordered (/18) |
|---:|---:|---:|
| 5.00s | 0 | 0 |
| 1.00s | 0 | 0 |
| 0.50s | 0 | 0 |
| 0.20s | 0 | 0 |
| 0.10s | 2 | 2 |
| 0.05s | 6 | 6 |

Even at `tau = 0.05 s`, ordering reaches `6/18` rather than `18/18` because the DAN stimulation itself is a `580 ms` pulse train (`5 x 100 ms` with `20 ms` gaps), wider than the `100 ms` probe step (addressed independently in Step 3b).

## Variant Comparison (All 147 KCs, `dt = 5 ms`)

| Variant | Stripe `[0.5, 23)` red. | Max `|dw|` red. | Max `|delta0|` red. | Min Note SNR | Max Active Frac. (`<0.30`) | Max Cos (`<=0.25`) | Rep. Gates | `TAU=5s` Timing (`raw/adj`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `divisive` (`sigma=1, g_div=5`) | 99.9994% | 89.22% | 95.06% | 178958.7x | 0.359 | 0.1799 | FAIL (active frac >= 0.30) | 0/18 / 0/18 |
| `subtractive` (`g_sub=3`) | 99.9991% | 90.07% | 96.24% | 71708.5x | 0.082 | 0.0000 | PASS | 0/18 / 0/18 |
| `combined` (`g_div=5, g_sub=3`) | 99.9992% | 91.33% | 97.17% | 67028.9x | 0.082 | 0.0000 | PASS | 0/18 / 0/18 |

Notice that purely divisive APL normalization fails the `< 0.30` active-fraction sparseness criterion (`0.330-0.367`) because division attenuates nonzero inputs without thresholding weak background cells, whereas subtractive and combined APL + SFA silence sub-threshold background activity to `< 0.085` active fraction.

## Stationary-Stripe Control Weight Drift Details (`combined`)

| Control | Raw max `|dw|` | Adapted max `|dw|` | Raw max `|delta|` | Adapted max `|delta|` |
|---|---:|---:|---:|---:|
| `0_818_middle` | 0.024590 | 0.000834 | 0.050473 | 0.000241 |
| `0_818_ceiling` | 0.000943 | 0.000834 | 0.001893 | 0.000241 |
| `0_819_middle` | 0.024620 | 0.002135 | 0.106340 | 0.003009 |
| `0_819_ceiling` | 0.000152 | 0.002135 | 0.000452 | 0.003009 |
| `0_820_middle` | 0.024567 | 0.000761 | 0.091207 | 0.000637 |
| `0_820_ceiling` | 0.000059 | 0.000761 | 0.000153 | 0.000637 |

Note on `ceiling` (`w_0 = 0.05 = MAX`): in the raw baseline, 23 s of continuous stripe LTP pins weights back against `MAX` after the DAN pulse, masking the ongoing stripe drive in `|w_end - w_0|` (`0.000059-0.000943`), whereas `middle` (`w_0 = 0.025`) saturates toward `MAX` (`|dw| = 0.02462`). Under causal adaptation, `t = 0..0.3 s` display onset causes a small (`<= 0.00213`) initial depression with zero post-pulse recovery because steady stripe drive is eliminated.

## Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"; .venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/test_kc_adaptation.py
.venv\Scripts\python.exe -m synapses.kc_adaptation --verify
```

# Fast-Tag / Slow-DA Three-Factor Timing-Shift Assay (`fast-tag-001`)

This diagnostic tests whether a two-stage causal eligibility trace—a fast presynaptic eligibility tag $e_i(t)$ ($\tau_{\mathrm{tag}} \in \{50, 75, 100\}\text{ ms}$) captured by an action/tag gate $[t_{\mathrm{action}}, t_{\mathrm{action}} + w_{\mathrm{gate}})$ into a slow-capture trace $\tilde{e}_i(t)$ ($\tau_{\mathrm{cap}} \in \{1.0, 2.0, 5.0\}\text{ s}$)—recovers monotonic sub-second timing selectivity on the archived `results/visual-delay-001` KC streams **without** requiring 5 ms dopamine pulses.

All evaluations use the exact `200 Hz` (`dt = 0.005 s`) grid, the 40 MBON05-eligible KC slots (`output = 2`, `synapses/pairing.py`), both initial weight levels (`middle = 0.025`, `ceiling = 0.05`), and the 18 moving-note conditions (`3 speeds x 3 mixes x 2 initial weights`) plus the 6 stationary-stripe (`speed = 0`) controls.

## Slow-Dopamine Verification (No 5 ms Pulse Shortcut)

Both dopamine waveforms satisfy realistic slow kinetics (`verify_slow_da()` in `synapses/fast_tag_trace.py`):
- **`train_580ms`**: 5 pulses of `100 ms` with `20 ms` gaps (`580 ms` total envelope, `500 ms` active duration; `uses_5ms_da_pulse = false`).
- **`clearance_filtered`**: Heel clearance filter (`synapses/clearance.py`, $\lambda = 0.12 / 0.23 \approx 0.5217\text{ s}^{-1}$, $\tau_{\mathrm{DA}} \approx 1.92\text{ s}$, discrete 200 Hz decay $q_{\mathrm{DA}} = e^{-0.005\,\lambda} \approx 0.997395$, FWHM $= 1635\text{ ms}$) driven by the `580 ms` train.

## Key Result: Contrast (A) vs. Contrast (B)

- **Contrast (A) — Shifting slow DA onset (`900 / 1000 / 1100 ms`) with fast tag only** fails across all settings:
  - Raw KC + `train_580ms` (`tau_tag = 50 ms`): **6/18** raw, **4/18** stripe-adjusted (`mean |err| = 216.1 ms` raw, `429.3 ms` adj).
  - Raw KC + `clearance_filtered` (`tau_tag = 50 ms`): **6/18** raw, **0/18** stripe-adjusted (`mean |err| = 639.1 ms` raw, `588.0 ms` adj).
  - Causal-onset KC (`tau_hp = 250 ms`) + `train_580ms` (`tau_tag = 50 ms`): **2/18** raw, **2/18** adj.
  - Causal-onset KC + `clearance_filtered` (`tau_tag = 50 ms`): **8/18** raw, **8/18** adj.
  - A fast eligibility tag alone cannot prevent temporal smearing when the dopamine signal itself lasts `>= 580 ms`.

- **Contrast (B) — Shifting causal action/tag capture (`t_action in {900, 1000, 1100} ms`) while holding slow DA fixed** recovers monotonic `t_peak(900) < t_peak(1000) < t_peak(1100)` (`>= 5 ms` per step) under **both** strictly post-action DA (`t_DA = 1150 ms` and `t_DA = 1200 ms`) and centered DA (`t_DA = 1000 ms`), and under **both** `train_580ms` and `clearance_filtered` dopamine:
  - **Primary (`tau_tag = 50 ms`, `w_gate = 100 ms`, `tau_cap = 2.0 s`, `t_DA = 1200 ms`)**:
    - **Raw KC (`raw`)**: **18/18** raw replay (`mean |err| = 65.9 ms`), **14/18** stripe-adjusted (`mean |err| = 363.7 ms`). The 4 adjusted failures (`650_819` and `800_819` at `middle` and `ceiling`) are preserved faithfully: offline subtraction of the raw stationary-stripe control shifts the peak to the display-onset transient at `t = 5–80 ms` (`[-820, -920, -1020] ms` errors).
    - **Causal-onset KC ablation (`causal_onset`, $\tau_{\mathrm{hp}} = 250\text{ ms}$)**: **18/18** raw replay AND **18/18** stripe-adjusted replay (`mean |err| = 56.5 ms` for both `train_580ms` and `clearance_filtered`), eliminating stationary-stripe tag interference causally.

## Ablation Summary (`tau_tag = 50 ms`, `tau_cap = 2.0 s`)

| Arm | KC Mode | DA Waveform | DA Schedule | Gate (ms) | Raw Pass | Adj Pass | Mean \|Err\| Raw (ms) | Mean \|Err\| Adj (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Contrast A | `raw` | `train_580ms` | shifted `900/1000/1100` | — | 6/18 | 4/18 | 216.1 | 429.3 |
| Contrast A | `raw` | `clearance_filtered` | shifted `900/1000/1100` | — | 6/18 | 0/18 | 639.1 | 588.0 |
| Contrast A | `causal_onset` | `train_580ms` | shifted `900/1000/1100` | — | 2/18 | 2/18 | 184.4 | 184.4 |
| Contrast A | `causal_onset` | `clearance_filtered` | shifted `900/1000/1100` | — | 8/18 | 8/18 | 468.3 | 468.3 |
| Contrast B | `raw` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 5 (discrete) | 12/18 | 10/18 | 81.7 | 354.0 |
| Contrast B | `raw` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 50 | 14/18 | 10/18 | 74.1 | 346.7 |
| Contrast B | `raw` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 100 | **18/18** | 14/18 | 65.7–65.9 | 363.0–363.7 |
| Contrast B | `raw` | `clearance_filtered` | `post_1150` / `post_1200` / `centered_1000` | 100 | **18/18** | 14/18 | 65.7–65.9 | 363.5–363.7 |
| Contrast B | `causal_onset` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 5 (discrete) | 16/18 | 16/18 | 60.0 | 60.0 |
| Contrast B | `causal_onset` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 50 | 16/18 | 16/18 | 60.0 | 60.0 |
| Contrast B | `causal_onset` | `train_580ms` | `post_1150` / `post_1200` / `centered_1000` | 100 | **18/18** | **18/18** | 56.1–56.5 | 56.1–56.5 |
| Contrast B | `causal_onset` | `clearance_filtered` | `post_1150` / `post_1200` / `centered_1000` | 100 | **18/18** | **18/18** | 56.5 | 56.5 |

## Parameter Sensitivity (`post_1200`, `tau_cap in {1.0, 2.0, 5.0} s`)

Because the non-saturating learning rate (`eta = 0.25`) keeps all weights strictly in `(0, MAX]` (`0` clipped synapses), varying $\tau_{\mathrm{cap}} \in \{1.0, 2.0, 5.0\}\text{ s}$ scales the captured trace amplitude uniformly after gate closure without altering relative synaptic weights or peak times (`18/18` raw across all three $\tau_{\mathrm{cap}}$ values at $\tau_{\mathrm{tag}} = 50\text{ ms}, w_{\mathrm{gate}} = 100\text{ ms}$). Increasing $\tau_{\mathrm{tag}}$ degrades precision as expected:
- `tau_tag = 50 ms, w_gate = 100 ms`: `18/18` raw / `14/18` adj (`raw`), **`18/18` / `18/18`** (`causal_onset`).
- `tau_tag = 75 ms, w_gate = 100 ms`: `14/18` raw / `10/18` adj (`raw`), `16/18` / `16/18` (`causal_onset`).
- `tau_tag = 100 ms, w_gate = 100 ms`: `12/18` raw / `6/18` adj (`raw`), `14/18` / `14/18` (`causal_onset`).

## Primary Per-Condition Peak Times (`post_1200`, `train_580ms`, `tau_tag = 50 ms`, `w_gate = 100 ms`, `middle = 0.025`; identical at `ceiling = 0.05`)

| Condition | Raw KC: `t_peak` Raw (ms) | Raw KC: `t_peak` Adj (ms) | Causal-Onset KC: `t_peak` Raw & Adj (ms) |
|---|---:|---:|---:|
| `650_818` | `655 / 1070 / 1190` (True) | `655 / 1070 / 1190` (True) | `850 / 1075 / 1195` (True) |
| `650_819` | `960 / 980 / 1210` (True) | `80 / 80 / 80` (**False**) | `965 / 985 / 1210` (True) |
| `650_820` | `975 / 1015 / 1160` (True) | `975 / 1015 / 1160` (True) | `975 / 1010 / 1165` (True) |
| `800_818` | `720 / 1070 / 1185` (True) | `720 / 1070 / 1185` (True) | `795 / 1070 / 1190` (True) |
| `800_819` | `910 / 995 / 1180` (True) | `5 / 80 / 80` (**False**) | `910 / 1000 / 1180` (True) |
| `800_820` | `840 / 1030 / 1140` (True) | `840 / 1030 / 1140` (True) | `845 / 1025 / 1145` (True) |
| `950_818` | `770 / 1070 / 1185` (True) | `770 / 1070 / 1185` (True) | `765 / 1070 / 1185` (True) |
| `950_819` | `930 / 1010 / 1160` (True) | `5 / 80 / 85` (True*) | `930 / 1010 / 1160` (True) |
| `950_820` | `875 / 1040 / 1125` (True) | `875 / 1040 / 1125` (True) | `875 / 1040 / 1130` (True) |

\*In `950_819` raw KC adjusted, peaks are ordered `5 < 80 < 85 ms` only at the display-onset transient (`mean |err| = 943.3 ms`) due to raw stationary-stripe subtraction, whereas `causal_onset` peaks at `930 / 1010 / 1160 ms` (`errors = +30, +10, +60 ms`).

## Verification

Run:
```powershell
.venv\Scripts\python.exe -m synapses.fast_tag_trace --verify
$env:VISUAL_KC_CACHE=".cache/visual-002"; .venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/test_fast_tag_trace.py
```

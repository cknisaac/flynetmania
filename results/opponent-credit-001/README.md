# Step 4 · Opponent Two-Compartment (PAM + PPL1) Credit Assignment

Isolated diagnostic reversal + delay study (`research/ASSUMPTIONS.md` §6, strictly separate from closed OD9).

## Circuit Summary

- **Two opponent MBON compartments**: PAM-modulated approach/tap weights $w^+ \in [0, w_{\max}]^{147}$ and PPL1-modulated avoidance/wait weights $w^- \in [0, w_{\max}]^{147}$, initialized symmetrically at $w^+(0) = w^-(0) = 0.5\,w_{\max}\mathbf{1}$ so initial net drive $(w^+ - w^-) \cdot x[f] \equiv 0$.
- **Readout**: $\text{logit}(f) = \text{BIAS} + g_{\text{out}}\big((w^+ - w^-) \cdot x[f]\big)$ with $g_{\text{out}} = 4.0$, $w_{\max} = 1.0$, $\eta = 0.175$, $c_{\text{wait}} = 0.5$, $k_{\text{inh}} = 10.0$, and exact 20/10/40 ms actuator timing.
- **Dual action-conditional eligibility traces**: $e_{\text{{tap}}}(t), e_{{\text{{wait}}}}(t)$ decay exponentially with $\tau \in \{30, 100, 300\}$ ms without `behavior/core.py`'s `motor > 0.1` cutoff, using continuous per-KC tap-tag lateral inhibition $[x_i(t) - k_{{\text{{inh}}}} e_{{\text{{tap}},i}}(t)]_+$ onto $e_{{\text{{wait}},i}}$, zero trial boundaries, zero cue labels, and zero countdowns.
- **Opponent PAM/PPL1 RPE update**: prediction $\hat{{r}} = ((w^+ - w^-) \cdot (e_{{\text{{tap}}}} - e_{{\text{{wait}}}})) / w_{{\max}}$, $\delta^+ = [\text{{pulse}} - \hat{{r}}]_+$ (PAM), $\delta^- = [\hat{{r}} - \text{{pulse}}]_+$ (PPL1), with multiplicative bounds keeping $w^+, w^- \in [0, w_{{\max}}]$.

## Primary Gate (`tau = 100 ms, delay = 0 ms`, fresh seeds `1818–1820`)

| Seed | Phase 1 / Phase 2 (Plastic) | Yoked | Frozen | Extra / All Presses | `\|\|w^+ - w^-\|\|` | Gate |
|---|---:|---:|---:|---:|---:|---|
| 1818 | 96% / 96% | 50% / 50% | 50% / 52% | 410 / 592 | 1.94 | PASS |
| 1819 | 100% / 98% | 50% / 50% | 60% / 48% | 413 / 586 | 2.21 | PASS |
| 1820 | 100% / 98% | 50% / 50% | 52% / 56% | 341 / 524 | 1.89 | PASS |

**Primary criterion (`>= 70%` and `>= 15 pp` over yoked in both phases on `>= 2/3` fresh seeds)**: `PASS` (3/3 seeds).

## Condition Sensitivity & Baseline Comparison

| Cohort | `(tau_ms, delay_ms)` | Pass Count | Mean Plastic P1 / P2 | Mean Yoked P1 / P2 | Mean Margin P1 / P2 | Mean Extra / Down | Mean `\|\|w^+ - w^-\|\|` |
|---|---|---:|---:|---:|---:|---:|---:|
| Primary (1818–1820) | (100, 0) | 3/3 | 98.7% / 97.3% | 50.0% / 50.0% | +48.7 / +47.3 pp | 388 / 567 | 2.01 |
| Primary (1818–1820) | (100, 25) | 3/3 | 99.3% / 97.3% | 50.0% / 50.0% | +49.3 / +47.3 pp | 371 / 554 | 1.89 |
| Primary (1818–1820) | (100, 150) | 3/3 | 94.0% / 80.7% | 50.0% / 48.7% | +44.0 / +32.0 pp | 260 / 404 | 1.51 |
| Primary (1818–1820) | (30, 0) | 3/3 | 89.3% / 74.0% | 50.0% / 50.7% | +39.3 / +23.3 pp | 248 / 391 | 1.37 |
| Primary (1818–1820) | (300, 0) | 3/3 | 89.3% / 92.0% | 49.3% / 44.7% | +40.0 / +47.3 pp | 279 / 434 | 1.92 |
| Replication (818–820) | (100, 0) | 3/3 | 98.0% / 97.3% | 50.0% / 50.7% | +48.0 / +46.7 pp | 357 / 537 | 2.06 |
| Replication (818–820) | (100, 25) | 3/3 | 96.7% / 97.3% | 50.0% / 50.7% | +46.7 / +46.7 pp | 346 / 521 | 1.98 |
| Replication (818–820) | (100, 150) | 2/3 | 90.0% / 79.3% | 50.7% / 52.7% | +39.3 / +26.7 pp | 231 / 372 | 1.61 |
| Replication (818–820) | (30, 0) | 2/3 | 80.0% / 71.3% | 48.7% / 54.7% | +31.3 / +16.7 pp | 202 / 337 | 1.47 |
| Replication (818–820) | (300, 0) | 3/3 | 90.7% / 94.0% | 51.3% / 50.7% | +39.3 / +43.3 pp | 252 / 414 | 1.88 |

## Direct Reference Comparison

- **`prediction-001` (`trace_mode=2`, seeds `1818–1820`)**: (100,0)=3/3, (100,25)=3/3, (100,150)=0/3, (30,0)=2/3, (300,0)=2/3; mean extra/down at (100,0)=706/918, mean `||w||`=6.50.
- **`reversal-002` (additive trace, seeds `818–820`)**: (100,0)=0/3; mean extra/down=1906/2203, max `||w||`=45.21.

## Honest Interpretation & Limits

- At `delay = 0 ms` (`tau = 100 ms`), the opponent PAM/PPL1 circuit passes **3/3** primary fresh seeds (`1818–1820`) AND **3/3** replication seeds (`818–820`), with bounded weights (`w+, w- in [0, 1.0]`) and markedly fewer extra/outside presses than `prediction-001`.
- At `delay = +25 ms` (`tau = 100 ms`): **3/3** primary, **3/3** replication; at `tau = 30 ms`: **3/3** primary, **2/3** replication; at `tau = 300 ms`: **3/3** primary, **3/3** replication.
- At **`delay = +150 ms` (`tau = 100 ms`)**: `target + 300 + 150 = 450 ms` (`4.5 * tau`) attenuates eligibility traces, yet removing `behavior/core.py`'s `motor > 0.1` cutoff and adding local tap-tag lateral inhibition preserves credit assignment on **3/3** primary seeds (mean P1/P2 `94.0%/80.7%`) and **2/3** replication seeds (mean P1/P2 `90.0%/79.3%`), compared to `0/3` in `prediction-001`.
- Frozen controls (`rate = 0`) maintain `||w^+ - w^-|| = 0.0` identically across all 30 seed×condition checks.
- Re-verify via `.venv\Scripts\python.exe -m synapses.opponent_credit --verify` and `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/test_opponent_credit.py`.

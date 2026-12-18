# Step 2 · Asymmetric, Coincidence-Gated Dop1R1 vs. Dop1R2 + *dunce* Clearance

[Configuration and kinetic citations](study.json) · [All states](states.npz) · [Gate summary](summary.json) · [Baseline odor assay](../olfactory-001/README.md) · [Huang, Luo et al. source events](../physiology-001/README.md)

This study replaces the equal-$\tau$ linear learning rule $u = x\,m - c\,p$ ($\tau = 5\text{ s}$) with an asymmetric, coincidence-gated two-receptor biochemical model at $1\text{ ms}$ resolution ($\Delta t = 0.001\text{ s}$) on the identical `results/physiology-001/events.json` PPL103/MBON12 dataset (`26,720` resting continuations, `shock4`, `shock5`, `sucrose5`, and 12-fly 5-min MBON12 contrast) plus a forward-vs-backward pairing assay.

## Primary Kinetic & Physiological Grounding

1. **Dop1R1 ($G\alpha_s \to \text{Rutabaga AC} \to \text{cAMP/PKA}$, forward coincidence-gated LTD)**:
   - **Handler et al. (2019, *Cell* 178:60–73, PMC9012144)**: Dop1R1 drives forward-pairing synaptic depression when presynaptic KC $\text{Ca}^{2+}$ ($p(t)$, $\tau_{\mathrm{pre}} = 0.7\text{ s}$, tested $0.5\text{–}1.0\text{ s}$) coincides with phasic Dop1R1 stimulation ($\sim 0.5\text{–}2\text{ s}$ forward window).
   - **Himmelreich et al. (2017, *Front. Mol. Neurosci.* 10:363, PMC6168074)** & **Sugamori et al. (1995)**: Dop1R1–$G\alpha_s$ $\text{EC}_{50} = 0.61\,\mu\text{M}$ (Sugamori: $\approx 0.30\,\mu\text{M}$, tested in sensitivity), with cooperative $\text{Ca}^{2+}\times\text{Dop1R1}$ activation ($n_1 = 2$) above basal clearance ($c_{\mathrm{basal}} = 0.20\,\mu\text{M}$).
2. **Dop1R2 / DAMB ($G\alpha_q \to \text{IP}_3/\text{ER Ca}^{2+}$, backward LTP & tonic forgetting)**:
   - **Handler et al. (2019)**, **Himmelreich et al. (2017)**, **Berry et al. (2012, *Neuron* 74:530)**, **Sabandal et al. (2021, *Nature* 591:426)**: DAMB–$G\alpha_q$ $\text{EC}_{50} = 0.0567\,\mu\text{M}$ ($\sim 10.8\times$ higher apparent potency than Dop1R1–$G\alpha_s$), fast $\text{IP}_3/\text{ER Ca}^{2+}$ engagement ($\tau_{\mathrm{Gq,up}} = 0.4\text{ s}$) and prolonged decay ($\tau_{\mathrm{Gq,dn}} = 4.5\text{ s}$, tested $4.5\text{–}6.0\text{ s}$) opposing Dop1R1 during backward pairing (DAN before KC) and mediating tonic/basal engagement.
3. ***dunce* PDE Basal Clearance & DA Uptake**:
   - **Gervasi et al. (2010, *Neuron* 65:516)** & **Tomchik & Davis (2009, *Neuron* 64:510)**: *dunce* PDE4 clears sub-threshold/basal cAMP ($\tau_{\mathrm{cAMP}}/k_{\mathrm{dnc}} = 0.8\text{ s}$, tested $0.8\text{–}1.2\text{ s}$), imposing a PKA dead-zone ($\Phi_{\mathrm{PKA}}(A) = [A - \theta_{\mathrm{dnc}}]_+$, $\theta_{\mathrm{dnc}} = 0.002$).
   - **Shin et al. (2020, *eLife*, PMC7902153)**: $\gamma 1/\gamma 2$ heel dopamine uptake $\lambda = 0.12 / 0.23 \approx 0.5217\text{ s}^{-1}$ ($\tau_{\mathrm{DA}} \approx 1.92\text{ s}$), with $\gamma = 0.005\,\mu\text{M}$ per clearance-filtered spike unit (resting $0.075\text{–}0.173\,\mu\text{M}$, shock peaks up to $0.32\,\mu\text{M}$).
4. **MBON12 Reference**: **Huang, Luo et al. (2024, *Nature*)** 5-min paired-minus-unpaired contrast $= -9.47 \pm 2.38\text{ spikes/s}$ ($12$ flies).

## Two Variants Evaluated

- **`deadzone_clamped` ($\alpha_{\mathrm{relief}} = 0$)**: Strict two-sided dead-zone around resting DA ($\Phi_{\mathrm{PKA}}(A) = [A - \theta_{\mathrm{dnc}}]_+$, $B(t) = x(t)\,[m_2(t) - m_{2,\mathrm{basal}}]_+$).
- **`tonic_basal_relief` ($\alpha_{\mathrm{relief}} = 0.0004$)**: Adds active-cue basal relief $\alpha_{\mathrm{relief}}\,x(t)\,[m_2(t) - g_2(c(t)) - \theta_{\mathrm{relief}}]_+$ when feeding suppresses DA below the fly's own slow Dop1R2 tone $m_2(t)$.

## Quantitative Comparison Against Baseline (`results/olfactory-001`)

| Metric | Baseline `olfactory-001` (`u = x*m - c*p`) | `deadzone_clamped` | `tonic_basal_relief` |
|---|---:|---:|---:|
| Reference `|mean(shock4, shock5)|` | `9.8957` | `0.005480` | `0.005476` |
| Max \|rest\| across 26,720 (`%` of `ref`) | `83.93` (`848.1%`) | `0.000000` (`0.00%`) | `0.000147` (`2.69%`) |
| Within-fly `matched` + `same_fly` max | `46.70` | `0.000000` | `0.000080` (`1.45%`) |
| Constructed `endpoints` max | `83.93` | `0.000000` | `0.000147` (`2.69%`) |
| Post-cue continuation max `|w(300s)-w(end)|` | `> 28` | `0.000000` (`26,720/26,720`) | `0.000000` (`26,720/26,720`) |
| Within `5%` of `ref` (of `26,720`) | `483` (**FAIL**) | `26,720` (**PASS**) | `26,720` (**PASS**) |
| `shock4` sign `< 0` (of `326`) | `197` (**FAIL**) | `326` (**PASS**) | `326` (**PASS**) |
| `shock5` sign `< 0` (of `326`) | `162` (**FAIL**) | `326` (**PASS**) | `326` (**PASS**) |
| `sucrose5` sign `> 0` strict (of `326`) | `326` (`> 0`) | `0` (`326 == 0`, **FAIL**) | `326` (`10/10` flies, **PASS**) |
| MBON12 5-min `within_se` (`<= 2.384`) | `False` (`max err 11.82`) | `True` (`max err 1.34`) | `True` (`max err 1.34`) |
| MBON12 `loo_rmse` (`null = 12.335`) | `10.519` | `8.676` | `8.676` |
| Forward LTD (`+0.5, +1.0 s`) / Backward LTP (`-2.0, -1.0 s`) | symmetric (`u = x*m - c*p`) | **PASS** (`-0.0124,-0.0063` / `+0.0009,+0.0016`) | **PASS** (`-0.0124,-0.0063` / `+0.0009,+0.0016`) |
| **Overall Gate (`promote`)** | **`False`** | **`False`** | **`True`** |

## Key Findings

1. **Post-cue continuation drift eliminated**: Under active coincidence gating ($p(t)$ decay $\tau_{\mathrm{pre}} = 0.7\text{ s}$) and *dunce* PKA dead-zone ($\theta_{\mathrm{dnc}} = 0.002$), residual $p(t)$ decays rapidly and $A(t)$ falls below $\theta_{\mathrm{dnc}}$, making post-cue continuation drift $|w(300\text{ s}) - w(\text{end})| = 0.0$ across all `26,720` continuations in both variants.
2. **Dead-zone trade-off on `sucrose5` faithfully preserved**: In `deadzone_clamped`, resting drift is `0.0` (`26,720/26,720` numerical zero), `shock4`/`shock5` pass `326/326`, and MBON12 calibration passes (`within_se = True`, `loo_rmse = 8.676`), **but** the two-sided basal dead-zone zeroes out feeding-pause plasticity (`sucrose5 == 0` in `326/326`, `direction_pass = False`, `promote = False`).
3. **Tonic basal relief restores `sucrose5 > 0` without breaking the 5% drift gate**: When suppression below the fly's own slow Dop1R2 tone $m_2(t)$ relieves tonic inhibition during active cue presentation ($x(t) > 0$), `sucrose5` passes `326/326 > 0` (`10/10` flies at both initial rates), while total resting excursion remains $\le 2.69\%$ of `ref` (`26,720/26,720` within `5%`) and post-cue drift remains exact zero (`0.0`).
4. **Sensitivity & numerical convergence**: All 6 sensitivity perturbations around `tonic_basal_relief` (including Sugamori's $\text{EC}_{50} = 0.30\,\mu\text{M}$, $\tau_{\mathrm{pre}} \in \{0.5, 1.0\}\text{ s}$, $\tau_{\mathrm{cAMP}} = 1.2\text{ s}$, and $\tau_{\mathrm{Gq,dn}} = 6.0\text{ s}$) pass all 4 gates (`promote = True`). Integrating at $\Delta t = 0.001\text{ s}$ vs. $0.0002\text{ s}$ agrees within `0.20%` relative difference (`max_abs_diff = 1.76e-5`).

Run `.venv\Scripts\python.exe -m synapses.receptor_plasticity --verify` to verify all saved arrays and gate metrics.

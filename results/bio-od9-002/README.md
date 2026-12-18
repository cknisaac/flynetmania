# Spiking Biological Closed-Loop OD9 Circuit (`bio-od9-002`)

[Results](summary.json) · [Manifest](study.json) · [Documentary clip (Seed 6101 transfer)](spiking_6101.mp4) · [Implementation](../../synapses/bio_od9_spiking.py)

Closes four biophysical gaps from [bio-od9-001](../bio-od9-001/README.md) on the exact same fresh rendered pixel streams (`seeds 6101–6103`, zero edits to `behavior/`, `vision/`, `results/local-001/`, or closed OD9 evaluations):
1. **Spiking LIF `MBON20` & left `DNp42` neurons** (`1 ms` integration, `V_rest = -55 mV`, `V_th = -45 mV`, `V_reset = -60 mV`, `10 ms` refractory, `60 ms` K⁺ AHP) with balanced E/I Poisson central-brain background bombardment (`200 Hz` E/I) — literal `DNp42` action potentials trigger the minimal key-down.
2. **Live 12 Hz spontaneous tonic dopamine spiking** in both PAM and PPL1 throughout closed-loop OD9 training (`gamma = 0.005 uM`, cleared at `LAMBDA = 0.5217 / s`), shielded live by Dop1R1 `c_basal = 0.20 uM` + *dunce* PDE dead-zone.
3. **Causal recurrent `MBON → DAN` firing-rate feedback** (`r_mbon_pos − r_mbon_neg`) replacing explicit eligibility dot-product RPE.
4. **Two-stage synaptic consolidation (`tau_cons = 2.0 s`) + Dop1R2 basal homeostatic relaxation** eliminating the Seed `6101` silence collapse seen in `bio-od9-001`.

## Cohort Means Across All 3 Fresh Seeds (`6101–6103`, 400 unseen notes each)

| Stage | Arm | osu!lazer Acc (per seed) | First Great+ | First Hit | Mean Utility | Excess / Note | Downs | MBON20 Hz | DNp42 Hz |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `familiar` | `initial` | **4.77%** (5.6%/4.0%/4.7%) | 1.00% | 5.67% | -0.878 | 0.058 | 226.0 | 32.3 | 0.61 |
| `familiar` | `plastic` | **26.44%** (29.4%/27.2%/22.6%) | 12.75% | 33.08% | -0.390 | 0.186 | 322.7 | 17.2 | 0.87 |
| `familiar` | `yoked` | **25.57%** (26.7%/28.3%/21.6%) | 8.25% | 26.17% | -0.372 | 0.467 | 494.7 | 12.7 | 1.40 |
| `familiar` | `rate_post` | **11.72%** (11.5%/10.5%/13.2%) | 4.33% | 14.25% | -0.712 | 0.239 | 322.7 | 0.0 | 0.00 |
| `familiar` | `visual_off` | **0.19%** (0.2%/0.4%/0.0%) | 0.08% | 0.25% | -0.996 | 0.000 | 3.3 | 32.3 | 0.01 |
| `transfer` | `initial` | **6.02%** (6.4%/5.3%/6.3%) | 1.92% | 10.08% | -0.828 | 0.051 | 230.3 | 32.3 | 0.56 |
| `transfer` | `plastic` | **32.07%** (39.4%/28.6%/28.2%) | 17.50% | 38.33% | -0.283 | 0.214 | 347.7 | 19.6 | 0.84 |
| `transfer` | `yoked` | **29.61%** (34.9%/30.2%/23.7%) | 11.33% | 31.58% | -0.288 | 0.478 | 507.0 | 15.6 | 1.29 |
| `transfer` | `rate_post` | **10.48%** (11.9%/8.6%/11.0%) | 3.83% | 13.25% | -0.738 | 0.271 | 347.7 | 0.0 | 0.00 |
| `transfer` | `visual_off` | **0.11%** (0.0%/0.3%/0.0%) | 0.08% | 0.17% | -0.998 | 0.000 | 2.3 | 32.3 | 0.01 |

## Key Findings & Honest Limits

- **Zero silence collapse across all 3 seeds:** Seed `6101` (which went silent at `0.0%` in `bio-od9-001`) now scores **`29.44%` familiar / `39.39%` transfer** osu!lazer accuracy under live 12 Hz tonic dopamine and spiking LIF neurons.
- **Stronger transfer than `bio-od9-001`:** Transfer mean osu!lazer accuracy rose from `27.78%` → **`32.07%`**, transfer first-attempt Great+ from `13.42%` → **`17.50%`** (`9.1×` over untrained, `4.6×` over `rate_post`, `+6.17 pp` over `yoked`), and transfer utility from `-0.349` → **`-0.283`**.
- **2.5× lower excess presses than `yoked`:** `plastic` made `~160–172` fewer presses than `yoked` (`excess = 0.186 / 0.214` vs `0.467 / 0.478`). On `familiar`, `yoked`'s extra `172` presses slightly edged `plastic` on raw mean utility (`-0.372` vs `-0.390`), while `plastic` beat `yoked` on first-attempt Great+ (`12.75%` vs `8.25%`), first-attempt hits (`33.08%` vs `26.17%`), osu!lazer accuracy (`26.44%` vs `25.57%`), and excess presses (`0.186` vs `0.467`). Disconnecting visual inputs (`visual_off`) collapsed `DNp42` to `0.006–0.009 Hz` (`0.1–0.2%` accuracy).

## Replay & Verification

Run `python -m synapses.bio_od9_spiking --verify`.

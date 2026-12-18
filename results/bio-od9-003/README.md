# Full-Spiking Biological OD9 Circuit + Live Real-Fly Tonic DA (`bio-od9-003`)

[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/bio_od9_full_spiking.py)

Tidies up the remaining tractable biophysical differences from [bio-od9-002](../bio-od9-002/README.md) on the exact same fresh pixel streams (`seeds 6101–6103`):
1. **Spiking LIF visual KCs (147 `KCg-d`) ↔ GABAergic APL interneuron** (`1 ms` integration, `-55/-45/-60 mV`, `3 ms` refractory, per-KC SFA) — every neuron inside the mushroom body and descending circuit is now spiking.
2. **Live non-stationary real-fly resting tonic dopamine** streamed directly from Huang, Luo et al. (2024) (`160` recorded resting `PPL103` trials from `20` living flies, wandering `7.8–18.1 Hz` with real bursts/ramps) into both PAM and PPL1 during OD9 training.
3. **Explicit `MBON12` (ACh `+1`, `53/231`) + `MBON05` (GluCl-α `-1` vs excitatory `+1`, `178/231`) pathway check** into spiking LIF `MBON20 → left DNp42` (`90 ms` K⁺ AHP).

## Cohort Means Across All 3 Fresh Seeds (`6101–6103`, 400 unseen notes each)

| Stage | Arm | osu!lazer Acc (per seed) | First Great+ | First Hit | Mean Utility | Excess / Note | KC Hz (active %) | DNp42 Hz |
|---|---|---|---:|---:|---:|---:|---|---:|
| `familiar` | `initial` | **4.17%** (4.7%/3.5%/4.4%) | 1.00% | 5.67% | -0.892 | 0.032 | 8.4 Hz (19.2%) | 0.58 |
| `familiar` | `plastic` | **20.49%** (27.3%/18.6%/15.5%) | 8.33% | 23.75% | -0.520 | 0.173 | 8.4 Hz (19.2%) | 0.85 |
| `familiar` | `yoked` | **8.46%** (0.5%/24.9%/0.0%) | 3.75% | 10.08% | -0.801 | 0.076 | 8.4 Hz (19.2%) | 0.39 |
| `familiar` | `rate_post` | **11.71%** (13.0%/12.9%/9.3%) | 4.58% | 14.17% | -0.709 | 0.236 | 0.0 Hz (0.0%) | 0.00 |
| `familiar` | `visual_off` | **0.19%** (0.2%/0.4%/0.0%) | 0.08% | 0.25% | -0.996 | 0.000 | 0.0 Hz (0.0%) | 0.01 |
| `transfer` | `initial` | **5.41%** (6.0%/5.0%/5.3%) | 1.92% | 10.08% | -0.845 | 0.028 | 7.6 Hz (17.4%) | 0.53 |
| `transfer` | `plastic` | **20.73%** (32.1%/17.4%/12.7%) | 9.17% | 28.08% | -0.500 | 0.144 | 7.6 Hz (17.4%) | 0.75 |
| `transfer` | `yoked` | **8.27%** (0.1%/24.7%/0.0%) | 3.83% | 11.33% | -0.804 | 0.055 | 7.6 Hz (17.4%) | 0.34 |
| `transfer` | `rate_post` | **9.64%** (9.2%/10.4%/9.4%) | 3.58% | 13.17% | -0.759 | 0.223 | 0.0 Hz (0.0%) | 0.00 |
| `transfer` | `visual_off` | **0.11%** (0.0%/0.3%/0.0%) | 0.08% | 0.17% | -0.998 | 0.000 | 0.0 Hz (0.0%) | 0.01 |

## `MBON05` Glutamatergic Polarity Check (`Seed 6103 familiar`)

- **`MBON05` GluCl-α inhibitory (`-1.0`, primary):** osu!lazer acc `15.53%`, first Great+ `6.25%`, excess `0.128`
- **`MBON05` excitatory (`+1.0`):** osu!lazer acc `15.53%`, first Great+ `6.25%`, excess `0.128`

## Replay & Verification

Run `python -m synapses.bio_od9_full_spiking --verify`.

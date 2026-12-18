# Milestone 1 (`burst-integrator-001`): Causal Leaky Ca2+ Integrator + Biochemical Dead-Zone on PPL103

## Outcome

- **Promote**: `False` (`0/96` configurations passed all falsification gates)
- **LOFO separation gate** (`rest_trial_fa_rate <= 0.05` & `preshock_fa < 2/12`): `48/96`
- **Within-fly 300 s drift gate** (`100%` of `1,440` `matched + same_fly` within `5%` of `ref`): `0/96`
- **Shock direction gate** (`shock4 326/326 < 0` & `shock5 326/326 < 0`): `30/96`
- **MBON12 5-min calibration gate** (`within_se == True` & `loo_rmse < 12.33`): `0/96` (`within_se`: `0/96`)
- **Feeding-pause preservation gate** (`10/10` sucrose flies negative, `sucrose5 326/326 > 0`, `< 50%` pause lost): `22/96`

## Representative Configurations

| Config | LOFO Rest FA | Pre-Shock FA | Shock Hit | Within-Fly `<=5%` | Endpoints `<=5%` | `shock4` / `shock5` `<0` | `within_se` (`LOO RMSE`) | Sucrose Neg / Zero | Pause Lost |
|---|---|---|---|---|---|---|---|---|---|
| `tau100_train_max_deadzone_relu_constant` | 1/160 (0.006) | 0/12 | 10/12 | 1439/1440 | 640/640 | 326/326, 326/326 | False (10.16) | 3/10 (6 zero) | 99.4% |
| `tau150_trial_p95_deadzone_relu_empirical` | 8/160 (0.050) | 0/12 | 11/12 | 1328/1440 | 159/640 | 326/326, 4/326 | False (10.81) | 5/10 (4 zero) | 98.2% |
| `tau200_trial_p95_deadzone_relu_empirical` | 11/160 (0.069) | 0/12 | 10/12 | 1250/1440 | 158/640 | 326/326, 3/326 | False (10.93) | 5/10 (3 zero) | 98.0% |
| `tau200_train_max_deadzone_relu_empirical` | 1/160 (0.006) | 0/12 | 10/12 | 1375/1440 | 318/640 | 326/326, 2/326 | False (10.86) | 1/10 (8 zero) | 99.0% |
| `tau200_train_max_deadzone_relu_constant` | 1/160 (0.006) | 0/12 | 10/12 | 1424/1440 | 636/640 | 326/326, 2/326 | False (10.88) | 1/10 (8 zero) | 99.0% |
| `tau200_trial_p95_deadzone_indicator_constant` | 11/160 (0.069) | 0/12 | 10/12 | 1352/1440 | 620/640 | 326/326, 326/326 | False (10.52) | 5/10 (3 zero) | -42.0% |
| `tau200_trial_p95_hill_n4_empirical` | 11/160 (0.069) | 0/12 | 10/12 | 123/1440 | 31/640 | 296/326, 191/326 | False (9.66) | 10/10 (0 zero) | -1.9% |
| `tau200_train_max_hill_n8_empirical` | 1/160 (0.006) | 0/12 | 10/12 | 632/1440 | 96/640 | 326/326, 174/326 | False (10.25) | 7/10 (0 zero) | -40.7% |

## Key Falsification Findings

1. **Dead-zone thresholding erases the feeding-pause signal**: Raising `theta` high enough to suppress resting false alarms (`train_max` or `trial_p95`) collapses `6/10` to `9/10` sucrose flies (`16.86 -> 8.18 Hz`) to zero (`delta_r = 0`), losing `> 98%` of the feeding-pause magnitude. Even where `sucrose5` appears `326/326 > 0`, population means are carried by 1–2 flies with pre-feeding bursts while most flies produce zero change.
2. **Smooth Hill nonlinearities (`n = 4, 8`) cannot contain 300 s drift**: `Hill n=4` preserves `10/10` sucrose flies with negative feeding-pause shifts, but sub-threshold resting `r_eff > 0` leaks into the 300 s continuation (`111–158/1440` within `5%` of `ref`). `Hill n=8` still leaks (`246–661/1440`) and already loses `2–3/10` sucrose flies.
3. **Equal-tau `u = x*m - c*p` fails `MBON12` `within_se` across all `tau_Ca` and nonlinearities (`0/96`)**: Simultaneous onset `shock5` (`p(5000)=0`) yields much weaker net LTD than `shock4` (`p(5000)>0`), so no single nonnegative gain puts all 4 `(clock x init_rate)` predictions within `SE = 2.384` spikes/s of `-9.47` spikes/s.
4. **Empirical vs. constant-rate baseline initialization**: Under constant-rate initialization (`C_a(0) = r_0 * tau_Ca < theta`), `constant` (320) and `endpoints` (640) continuations produce zero post-cue drive, whereas empirical resting continuations (`matched` 160, `same_fly` 1,280, `cross_fly` 24,320) still contain occasional burst threshold crossings (`1/160` at `train_max`, `8–12/160` at `trial_p95`), preventing `100%` within-fly pass (`max 1439/1440`).

# Champion Level 5 v2 7-Map Real `.osu` Pool Trainer at `S = 28` (`osu-user-pool-champion-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Champion Weights](champion_pool_s28_weights.npz) · [Implementation](../../synapses/osu_user_pool_champion.py) · [Tests](../../tests/test_osu_user_pool_champion.py)

Strictly biological Level 5 v2 `CHAMPION_V2_CFG` + pixels-only sustained tonic `L3/Tm9 -> LC10 -> DN` LN hold (`tonic4`) trained with `run_v2_fast_cpu` (`dt_kc = 1.0 ms`, `4`-worker CPU sweep, zero GPU/CUDA, zero backprop, zero lookahead) on cached `S = 28` (`approach_ms = 490.00 ms`) streams across all 7 real user `.osu` maps (`1.76★` to `6.03★`, `14,262` notes: `12,473` taps / `1,789` LNs).

## 1. Biophysical Gates & Fast CPU Parity (`CHAMPION_V2_CFG + tonic4`)

- **Zero Spontaneous & Bounded Voltage (`9301` / `9302`)**: `blank_presses = 0`, `stripe_ge05s_presses = 0`, `V in [-77.54, -8.16] mV`, `DAN PAM = [2.85, 2.6, 2.5, 2.75]`, `PPL1 = [2.75, 2.5, 2.55, 2.45]`, `PFL3 L/R = [10.05, 11.083]` Hz.
- **Real-Map `04_cc_omega` LN Hold Gate**: Hold coverage jumped from `5.5%` (`mean_hold = 43.9 ms`) to **`11.5%`** (`mean_hold = 91.5 ms`), LN Tail Acc `15.6%` -> **`12.5%`**.
- **Fast CPU (`dt_kc=1.0 ms`) Parity**: `fast_cpu` vs reference `run_osu_pool_episode` on `04_cc_omega`: `17.59%` vs `17.59%` (`|diff| = 0.000%`).
- **Starting Biological Brain Selection**: `multiscale_7201` (`results\osu-arena-001\multiscale_fly_weights.npz`).

## 2. 4-Worker Parallel Biological Training Sweep (CPU-Only)

| Arm | Passes (Episodes) | Train Wall (`s`) | **7-Map Mean Acc / Exact** | Tap Acc | LN Head / Tail / Cov | Misses | Rotated Acc / Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `champ_6pass_gentle_ppl1` **[WINNER]** | 6 (42) | 568.4s | **28.23% / 12.21%** | 30.15% | 27.33% / 18.39% / 21.55% | 9,773 | 18.76% / 4.78% |
| `champ_6pass_hitfirst_high_audio` | 6 (42) | 570.8s | **25.19% / 11.27%** | 26.52% | 29.44% / 19.67% / 24.22% | 10,469 | 16.64% / 4.15% |
| `champ_7pass_ln_focus_gentle` | 7 (43) | 574.5s | **24.48% / 11.88%** | 26.18% | 24.33% / 18.22% / 22.73% | 10,737 | 15.90% / 4.13% |
| `champ_6pass_stdtonic_high_audio` | 6 (42) | 571.0s | **22.98% / 10.88%** | 24.01% | 24.89% / 18.73% / 23.36% | 11,110 | 15.24% / 4.09% |

## 3. 7-Map Real `.osu` Pool Scoreboard: Pre vs. Prior (`osu-user-pool-001`) vs. Champion Pool (`S = 28`)

| Map (`Stars`) | Notes (`Taps / LNs`) | Pre Acc / Exact | Prior `pool-001` Acc / Exact | **Champion Acc / Exact** | Champ Tap Acc | Champ LN Head / Tail / Cov | Champ Misses | Rotated Acc / Exact | `visual_off` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`1.76★`) | 880 (`877` / `3`) | 33.33% / 17.24% | 33.06% / 17.56% | **38.82% / 20.16%** | 38.82% | 54.64% / 21.86% / 32.27% | 365 | 19.63% / 3.41% | 0.63% |
| `02_fd_normal` (`2.01★`) | 1,310 (`1,220` / `90`) | 32.38% / 17.09% | 31.72% / 15.28% | **38.70% / 17.89%** | 40.32% | 32.20% / 23.13% / 26.85% | 587 | 17.48% / 5.43% | 1.36% |
| `03_aiae_hd` (`2.89★`) | 1,642 (`1,481` / `161`) | 29.17% / 16.06% | 29.93% / 14.32% | **34.98% / 15.68%** | 37.27% | 26.07% / 22.91% / 24.09% | 832 | 18.94% / 5.61% | 1.02% |
| `04_cc_omega` (`3.23★`) | 807 (`469` / `338`) | 17.83% / 7.29% | 20.41% / 8.47% | **23.98% / 9.49%** | 28.82% | 22.24% / 19.01% / 18.94% | 706 | 18.42% / 5.08% | 0.99% |
| `05_fd_another` (`3.82★`) | 3,024 (`2,990` / `34`) | 18.02% / 7.32% | 21.21% / 8.05% | **22.29% / 8.78%** | 22.40% | 20.83% / 13.50% / 19.82% | 2,002 | 20.71% / 6.38% | 0.81% |
| `06_cc_insane` (`4.08★`) | 1,065 (`328` / `737`) | 12.20% / 5.11% | 14.79% / 5.11% | **15.94% / 6.04%** | 19.44% | 16.04% / 14.28% / 12.52% | 1,327 | 15.93% / 3.56% | 0.97% |
| `07_planet_shaper` (`6.03★`) | 5,534 (`5,108` / `426`) | 18.23% / 6.55% | 20.25% / 6.64% | **22.94% / 7.46%** | 23.99% | 19.30% / 14.01% / 16.34% | 3,954 | 20.25% / 4.01% | 0.68% |
| **7-Map Pool Mean** | **14,262** (`12,473` / `1,789`) | 23.02% / 10.95% | 24.48% / 10.78% | **28.23% / 12.21%** | 30.15% | 27.33% / 18.39% / 21.55% | 9,773 | 18.76% / 4.78% | 0.92% |

## 4. Held-Out Unseen Transfer (`unseen_human_pick.osu` at `S = 28`)

- **Pre-Practice Sight-Read**: Acc `26.73%`, Exact `17.07%`, LN Cov `19.86%`.
- **Champion Post-Practice Unseen Transfer**: Acc **`34.10%`**, Exact **`13.17%`**, LN Cov **`35.68%`** (Rotated `22.12% / 5.37%`, `visual_off` `0.60%`).

## 5. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay

| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` | **36.15% / 16.42%** | 20.67% / 3.58% | 36.30% | 21.86% / 5.46% / 25.28% | `18.93 N` | `104.6` |
| `04_cc_omega` | **23.54% / 8.64%** | 19.63% / 6.44% | 27.81% | 22.97% / 18.19% / 21.34% | `19.94 N` | `112.9` |
| `05_fd_another` | **22.97% / 7.60%** | 22.61% / 7.15% | 23.06% | 27.68% / 10.66% / 19.09% | `19.66 N` | `101.5` |

## 6. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_user_pool_champion --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_champion.py -q
```

# User's 7-Map Real `.osu` Pool Trainer at `S = 28` + Biological Sustained-Tonic LN Hold (`osu-user-pool-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Trained Weights](user_pool_s28_weights.npz) · [Implementation](../../synapses/osu_user_pool_trainer.py) · [Tests](../../tests/test_osu_user_pool_trainer.py)

End-to-end strictly causal RTX 3080 `FlyVis` (`S = 28`, `approach_ms = 490.00 ms`) + pixels-only sustained tonic `L3/Tm9 -> LC10 -> DN` hold maintenance + Level 5 v2 `COBA` (`1 ms`) / `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo across all 7 real user `.osu` beatmaps (`1.76★` to `6.03★`, `14,262` total notes: `12,473` taps / `1,789` LNs).

## 1. RTX 3080 `FlyVis` Encoding & Pixels-Only Sustained Tonic LN Gate

- **GPU Encoding (All 7 Maps @ `S = 28`)**: `394.58 s` across `316,856` frames (`1584.3 s` audio; cold RTX 3080 init `0.00 s`).
- **Zero Spontaneous / Zero Uniform Drift**: `blank_tonic4_max = 0.000000`, `uniform_bright_tonic4_max = 0.000000`, `blank_presses = 0`.
- **Open-Loop Synthetic LN (`200–600 ms`, `S = 28`)**: Hold coverage jumped from `1.2%` (`mean_hold = 45.1 ms`) to **`10.3%`** (`mean_hold = 97.5 ms`), LN Tail Acc `0.0%` -> **`7.1%`**, Combined Acc `4.94%` -> **`8.48%`**; Tap Singles stay crisp at `mean_hold = 54.2 ms` (`35.83%`).

## 2. 7-Map Real `.osu` Pool Scoreboard: Before vs. After Spaced Practice (`S = 28`)

| Map (`Stars`) | Notes (`Taps / LNs`) | Pre Acc / Exact | **Post Acc / Exact** | Post Tap Acc | Post LN Head / Tail / Cov | Post Rotated Acc / Exact | `visual_off` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`1.76★`) | 880 (`877` / `3`) | 30.46% / 15.12% | **33.06% / 17.56%** | 33.29% | 0.00% / 0.00% / 0.00% | 21.82% / 2.76% | 0.00% |
| `02_fd_normal` (`2.01★`) | 1,310 (`1,220` / `90`) | 29.73% / 13.47% | **31.72% / 15.28%** | 33.42% | 23.48% / 16.94% / 20.48% | 18.17% / 3.02% | 0.00% |
| `03_aiae_hd` (`2.89★`) | 1,642 (`1,481` / `161`) | 28.64% / 11.44% | **29.93% / 14.32%** | 31.95% | 21.06% / 20.26% / 21.06% | 20.23% / 4.62% | 0.00% |
| `04_cc_omega` (`3.23★`) | 807 (`469` / `338`) | 19.19% / 7.46% | **20.41% / 8.47%** | 25.12% | 18.32% / 15.96% / 16.48% | 18.98% / 4.92% | 0.00% |
| `05_fd_another` (`3.82★`) | 3,024 (`2,990` / `34`) | 19.78% / 7.07% | **21.21% / 8.05%** | 21.40% | 16.44% / 9.64% / 14.17% | 19.29% / 4.35% | 0.01% |
| `06_cc_insane` (`4.08★`) | 1,065 (`328` / `737`) | 14.04% / 4.64% | **14.79% / 5.11%** | 15.73% | 15.56% / 13.59% / 12.52% | 14.37% / 2.48% | 0.00% |
| `07_planet_shaper` (`6.03★`) | 5,534 (`5,108` / `426`) | 19.32% / 6.70% | **20.25% / 6.64%** | 21.37% | 14.83% / 12.28% / 13.00% | 18.27% / 3.13% | 0.01% |
| **7-Map Pool Mean** | **14,262** (`12,473` / `1,789`) | 23.02% / 9.42% | **24.48% / 10.78%** | 26.04% | 15.67% / 12.67% / 13.96% | 18.73% / 3.61% | 0.00% |

## 3. Unseen Held-Out Transfer (`unseen_human_pick.osu` at `S = 28`)

- **Pre-Practice Sight-Read**: Acc `25.78%`, Exact `11.22%`, LN Cov `15.80%`.
- **Post-Practice Unseen Transfer**: Acc **`29.42%`**, Exact **`13.17%`**, LN Cov **`20.98%`** (Rotated `20.97% / 3.90%`).

## 4. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay

| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Peak Contact (`N`) | Speed (`ms / sim_s`) |
|---|---:|---:|---:|---:|---:|---:|
| `04_cc_omega` | **19.75% / 6.44%** | 19.92% / 4.41% | 23.78% | 18.36% / 15.57% / 17.95% | `20.29 N` | `108.8` |
| `01_aiae_nm` | **31.22% / 16.75%** | 20.83% / 3.41% | 31.25% | 33.33% / 21.86% / 33.33% | `20.23 N` | `99.3` |

## 5. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_user_pool_trainer --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_osu_user_pool_trainer.py -q
```

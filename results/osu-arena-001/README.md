# Production `.osu` 4K Fly-vs-Human Arena & Multi-Scroll-Speed `FlyVis` Pipeline (`osu-arena-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Multiscale Weights](multiscale_fly_weights.npz) · [Implementation](../../synapses/osu_mania_fly_arena.py) · [Tests](../../tests/test_osu_mania_fly_arena.py)

End-to-end strictly causal RTX 3080 `FlyVis` + Level 5 v2 `COBA` (`1 ms`) / `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo pipeline capable of ingesting ANY real `.osu` 4K (`CircleSize == 4`) beatmap across scroll speeds `15–35` (`20–30` target) and all note types (`Singles / Streams / 2-3-4 Chords / Long Notes`).

## 1. RTX 3080 `FlyVis` Encoding Throughput (`200 Hz`, `416 x 416` Bilateral)

- **GPU Sight-Read Prep Throughput**: `30.66 s` per `60 s` map (`11998 frames`, `11779 unique tiles`, encoded in `30.65 s`; cold RTX 3080 init `5.45 s`).

## 2. Blind Scroll-Speed Generalization (`20, 22, 25, 27, 30`)

Single unified Level 5 v2 brain trained via 9-pass interleaved 3-stage shaping on anchor speeds `(20, 25, 30)` and evaluated blind on held-out `eval_interp_mix` across both anchors and **unseen in-between speeds (`22, 27`)**:

| Scroll Speed (`S`) | Anchor / Unseen | `approach_ms` | Trained Acc / Exact | Rotated Control Acc / Exact | Tap Acc | LN Head / Tail Acc | Hold Coverage | Mean `dt` |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | Anchor | `686.0 ms` | **18.52% / 10.84%** | 15.48% / 6.02% | 21.75% | 8.52% / 2.62% | 1.9% | `-16.2 ms` |
| `S = 22` | **Unseen Interp** | `623.6 ms` | **17.83% / 5.42%** | 17.10% / 10.24% | 21.06% | 8.52% / 1.31% | 1.7% | `-44.7 ms` |
| `S = 25` | Anchor | `548.8 ms` | **24.66% / 9.04%** | 19.27% / 6.02% | 29.68% | 9.18% / 0.00% | 0.8% | `-31.1 ms` |
| `S = 27` | **Unseen Interp** | `508.1 ms` | **29.14% / 13.86%** | 19.59% / 3.61% | 35.11% | 10.49% / 0.00% | 0.9% | `-16.2 ms` |
| `S = 30` | Anchor | `457.3 ms` | **29.30% / 10.24%** | 21.43% / 3.01% | 35.64% | 7.93% / 0.00% | 0.4% | `-8.0 ms` |

## 3. Fixed-Scroll (`S = 25`) True Note-Density (NPS) Scaling (`1D COBA` vs `MANC v1.2.3 + 3D MuJoCo`)

| Target NPS | 1D `COBA` Acc / Exact / FH% | 1D Rotated | `MANC v1.2.3 + 3D` Acc / Exact / FH% | Peak Contact (`N`) | Mean `dt` (`1D` / `MANC`) |
|---:|---:|---:|---:|---:|---:|
| `3 NPS` | **21.55% / 14.46% (30.1%)** | 10.15% / 3.61% | **22.34% / 9.64% (28.9%)** | 15.32 N | `-7.8 / -5.2 ms` |
| `6 NPS` | **29.61% / 10.84% (36.1%)** | 15.67% / 5.42% | **29.68% / 10.24% (36.1%)** | 14.76 N | `-10.6 / -5.5 ms` |
| `9 NPS` | **33.21% / 11.65% (46.6%)** | 23.93% / 6.43% | **33.72% / 14.06% (46.6%)** | 15.42 N | `-17.1 / -12.1 ms` |
| `12 NPS` | **25.84% / 9.04% (35.5%)** | 19.82% / 3.92% | **25.68% / 10.24% (35.2%)** | 15.31 N | `-14.8 / -12.2 ms` |
| `16 NPS` | **20.35% / 7.24% (28.7%)** | 19.89% / 5.43% | **20.09% / 7.47% (28.5%)** | 15.37 N | `-3.1 / -7.6 ms` |

## 4. All-Note-Types Breakdown (Unseen Charts at `S = 25`)

| Note Type | Notes (Taps / LNs) | Trained Acc / Exact | Rotated Acc / Exact | Chord `2K` / `3-4K` Exact | LN Head / Tail / Cov | Mean Hold |
|---|---:|---:|---:|---:|---:|---:|
| Singles | 77 (`77` / `0`) | **35.24% / 23.38%** | 11.99% / 2.60% | — / — | — / — / — | `44.5 ms` |
| 2-Key Chords | 126 (`126` / `0`) | **32.27% / 6.35%** | 27.17% / 3.17% | 6.3% / — | — / — / — | `44.2 ms` |
| 3/4-Key Hands & Quads | 181 (`181` / `0`) | **41.70% / 4.00%** | 40.42% / 0.00% | — / 4.0% | — / — / — | `43.7 ms` |
| Long Notes (`200–600 ms`) | 57 (`0` / `57`) | **2.30% / 0.00%** | 3.88% / 0.00% | 0.0% / — | 3.5% / 1.2% / 0.8% | `44.8 ms` |

## 5. 2-Run Tournament Demo: Practiced Pool (`pool_1..pool_3.osu`) vs Unseen Sight-Read (`unseen_human_pick.osu`)

| Run / Map | BPM | Trained Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail Acc | Mean `dt` |
|---|---:|---:|---:|---:|---:|---:|
| Run 2: Unseen Sight-Read (`unseen_human_pick.osu`, 0 practice) | `160` | **23.49% / 7.80%** | 20.34% / 7.80% | 28.23% | 16.4% / 1.8% | `-9.7 ms` |
| Run 1 Pre: Pool Mean (`pool_1..3.osu`, sight-read) | `151` | **24.46% / 10.50%** | 19.13% / 5.31% | 29.55% | 16.9% / 2.6% | `-21.5 ms` |
| Run 1 Post: `pool_1.osu` (after 3 sessions) | `128` | **25.34% / 9.15%** | 23.90% / 8.50% | 30.39% | 17.8% / 0.6% | `-32.4 ms` |
| Run 1 Post: `pool_2.osu` (after 3 sessions) | `152` | **25.92% / 10.43%** | 17.68% / 7.36% | 32.30% | 12.5% / 4.8% | `-17.6 ms` |
| Run 1 Post: `pool_3.osu` (after 3 sessions) | `172` | **23.11% / 11.05%** | 18.58% / 7.73% | 27.20% | 17.3% / 4.9% | `-29.1 ms` |
| Run 1 Post: Pool Mean (`pool_1..3.osu`, practiced) | `151` | **24.79% / 10.21%** | 20.05% / 7.86% | 29.96% | 15.9% / 3.4% | `-26.3 ms` |
| Post-Pool Transfer (`unseen_human_pick.osu`) | `160` | **24.36% / 10.24%** | 21.38% / 7.80% | 29.31% | 16.8% / 1.8% | `-14.6 ms` |

## 6. CLI Usage for Real `.osu` 4K Beatmaps

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.osu_mania_fly_arena --practice pool_1.osu pool_2.osu pool_3.osu --scroll-speed 25 --weights results/osu-arena-001/multiscale_fly_weights.npz --out runs/osu-arena-001/practiced_fly_weights.npz
.\.venv\Scripts\python.exe -m synapses.osu_mania_fly_arena --play unseen.osu --scroll-speed 25 --weights results/osu-arena-001/multiscale_fly_weights.npz [--manc-3d]
```

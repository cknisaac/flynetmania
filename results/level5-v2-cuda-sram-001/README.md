# Level 5 v2 `__shared__` SRAM + `block=512` + VRAM-Preload RTX 3080 CUDA Engine (`level5-v2-cuda-sram-001`)

[Summary JSON](summary.json) · [Study JSON](study.json)

Hardware: `NVIDIA GeForce RTX 3080` (`10239 MB`), PyTorch `2.8.0+cu128`, `all_gates_passed = True`.

## 1. Speedup Benchmark on `song` (`65.6 s`, Seed `7201`, `training=True`)

| Engine | Batch (`B`) | Wall (`s`) | Agg Speed (`x RT`) | Per-Fly (`x RT`) | Speedup vs `BatchedGPU` | Speedup vs Base `1.0 ms` | Speedup vs Base `0.5 ms` | Max Replay (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_cpu (level5_v2_unified, dt_kc=1.0ms, fp64)` | 1 | 4.8260 | **13.59x** | 13.59x | — | 1.00x | 1.28x | — |
| `baseline_cpu (level5_v2_unified, dt_kc=0.5ms, fp64)` | 1 | 6.1620 | **10.65x** | 10.65x | — | 0.78x | 1.00x | — |
| `batched_gpu (Level5V2BatchedGPU, B=1, dt_kc=1.0ms)` | 1 | 4.7990 | **13.67x** | 13.67x | 1.00x | 1.01x | 1.28x | — |
| `cuda_sram (Level5V2CudaSRAM, B=1, dt_kc=1.0ms)` | 1 | 2.3001 | **28.52x** | 28.52x | 2.09x | 2.10x | 2.68x | 0.3526 |
| `batched_gpu (Level5V2BatchedGPU, B=6, dt_kc=1.0ms)` | 6 | 5.2737 | **74.63x** | 12.44x | 1.00x | 5.49x | 7.01x | — |
| `cuda_sram (Level5V2CudaSRAM, B=6, dt_kc=1.0ms)` | 6 | 2.4368 | **161.52x** | 26.92x | 2.16x | 11.88x | 15.17x | 0.3917 |
| `batched_gpu (Level5V2BatchedGPU, B=16, dt_kc=1.0ms)` | 16 | 5.0414 | **208.20x** | 13.01x | 1.00x | 15.32x | 19.56x | — |
| `cuda_sram (Level5V2CudaSRAM, B=16, dt_kc=1.0ms)` | 16 | 2.4203 | **433.67x** | 27.10x | 2.08x | 31.90x | 40.74x | 0.3588 |
| `batched_gpu (Level5V2BatchedGPU, B=32, dt_kc=1.0ms)` | 32 | 5.0884 | **412.55x** | 12.89x | 1.00x | 30.35x | 38.75x | — |
| `cuda_sram (Level5V2CudaSRAM, B=32, dt_kc=1.0ms)` | 32 | 2.4940 | **841.70x** | 26.30x | 2.04x | 61.92x | 79.06x | 0.3565 |
| `batched_gpu (Level5V2BatchedGPU, B=64, dt_kc=1.0ms)` | 64 | 6.5094 | **644.97x** | 10.08x | 1.00x | 47.45x | 60.58x | — |
| `cuda_sram (Level5V2CudaSRAM, B=64, dt_kc=1.0ms)` | 64 | 2.9857 | **1406.17x** | 21.97x | 2.18x | 103.45x | 132.09x | 0.4303 |

## 2. Full `6-Seed` (`7201–7303`) Single-Pass GPU Run (`B = 6`)

- **Timings**: `singles_train = 136.75 s` (`max_replay = 0.3623 s`), `practice = 11.21 s`, `eval = 71.68 s`, **`total = 219.64 s`** (**1.53x** vs `Level5V2BatchedGPU`, **12.75x** vs sequential CPU).
- **Closed-Loop 6-Seed Accuracy**: `singles` trained = `40.75%` (`visual_off = 0.00%`), `chords_post` trained = `37.47%`, `song` `av_sync` = `41.17%` vs `rotated` = `26.47%` (`visual_off = 0.01%`).

## 3. Mixed-Precision `fp32` / `bfloat16` / `float16` `FlyVis` Benchmark (`04_cc_omega.osu`)

Chart: `runs/osu-user-maps/pool/04_cc_omega.osu` (`17199` frames = `85.995 s`, `16658` unique lane tiles).

| Mode | Wall (`s`) | `s / 60s chart` | Speedup vs `fp32` | `kc_l` `max_diff` (`r`) | `kc_r` `max_diff` (`r`) | `dn4` `max_diff` (`r`) | Closed-Loop `lazer_acc` (`diff`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 32.6902 | 22.8085 | 1.000x | 0.00000 (`1.000000`) | 0.00000 (`1.000000`) | 0.00000 (`1.000000`) | `20.50%` (`0.000000`) |
| `bfloat16` | 25.5433 | 17.8220 | 1.280x | 0.09499 (`0.978337`) | 0.05603 (`0.981489`) | 0.02624 (`0.968565`) | `19.42%` (`0.010882`) |
| `float16` | 28.7029 | 20.0264 | 1.139x | 0.01350 (`0.999932`) | 0.00637 (`0.999953`) | 0.00177 (`0.999917`) | `20.31%` (`0.001933`) |

## 4. Verification Gates & TDR Safety

- `zero_spontaneous_b1`: `PASS`
- `zero_spontaneous_b6`: `PASS`
- `voltage_bounds`: `PASS`
- `parity_vs_batched_gpu_song`: `PASS`
- `b6_clones_bit_identical`: `PASS`
- `heterogeneous_b6_non_contamination`: `PASS`
- `causality`: `PASS`
- `streaming_fallback_equivalence`: `PASS`
- `visual_off_0_percent`: `PASS`
- `tdr_safe_max_replay_lt_0_5s`: `PASS`

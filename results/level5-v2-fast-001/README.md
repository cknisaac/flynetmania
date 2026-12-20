# Level 5 v2 Fast CPU & Batched CUDA Engine (`level5-v2-fast-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Engine](../../synapses/level5_v2_fast_engine.py) · [Tests](../../tests/test_level5_v2_fast_engine.py)

Zero-compromise biological accelerator for [`level5_v2_unified.py`](../../synapses/level5_v2_unified.py) delivering:
- **Fast Single-Fly CPU (`run_v2_fast_cpu`):** `0.1 mV` Shaker/Cacophony voltage LUT (`[-90, +25] mV`, 1,151 floats), sparse active-edge KC->MBON plasticity (`1,161` active contacts) with sub-threshold PKA branch skipping, pre-packed CSR connectomes + AVX2 `w_shared_kcabp` row accumulation, `float32` inner state + `fastmath=True` (`float64` accumulators), configurable `kc_substeps_per_ms in {1, 2}`, plus drop-in support for 3-stage shaping `(shaping_windows_5, shaping_utility_6)` and `tonic4` LN hold maintenance.
- **Batched RTX 3080 CUDA (`Level5V2BatchedGPU`):** Runs `B = 1..32+` independent Level 5 v2 flies simultaneously in ONE fused NVRTC kernel (`CUDAGraph`-captured) with zero per-ms GPU->CPU syncs, chunked pinned-memory H2D streaming, deterministic per-lane SplitMix64+Knuth Poisson RNG, atomic-free post-CSR reductions, and per-lane configs/seeds/lengths.

## 1. Verification Gates (`all_gates_passed = True`)

- **Voltage LUT Accuracy:** `max_abs_err = 3.366e-06 < 1e-4` across `[-90, +25] mV`.
- **Blank & Steady-Stripe Zero Spontaneous:** `0` presses on 5 s blank & steady stripe (`t >= 0.5 s`) across `fast_cpu (0.5 ms & 1.0 ms)` and `Level5V2BatchedGPU (B=1 & B=6)`, voltages bounded strictly in `[E_K_MV, E_EXC_MV]`.
- **Batch Determinism & Non-Cross-Contamination (`B=6`):** 6 clones of Seed `7201` produce bit-identical `downs`, `ups`, `state` weights, and voltage bounds; mixed heterogeneous slots (`blank`, `stripe`, `short song`, `global_da`, `shaker_ko + custom shaping + tonic4 + ln_intervals`, `visual_off`) match `B=1` solo bit-for-bit.
- **Causality:** Future-cutoff tests (`f_cut = 600` / `3000 ms`) match bit-for-bit on both CPU and GPU.

## 2. Honest Wall-Clock Speedup Benchmark (`song` `65.60 s`, `training=True`, Seed `7201`)

| Engine | Flies (`B`) | Wall (`s`) | Aggregate Sim (`s`) | Throughput (`x RT`) | Per-Fly (`x RT`) | Speedup vs Baseline (`1.0 ms`) | Speedup vs Baseline (`0.5 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_cpu (level5_v2_unified, dt_kc=1.0ms, fp64)` | 1 | 3.927 | 65.6 | **16.7x** | 16.7x | **1.00x** | 1.47x |
| `baseline_cpu (level5_v2_unified, dt_kc=0.5ms, fp64)` | 1 | 5.791 | 65.6 | **11.3x** | 11.3x | **0.68x** | 1.00x |
| `fast_cpu (run_v2_fast_cpu, dt_kc=0.5ms, fp32+LUT+sparse)` | 1 | 3.570 | 65.6 | **18.4x** | 18.4x | **1.10x** | 1.62x |
| `fast_cpu (run_v2_fast_cpu, dt_kc=1.0ms, fp32+LUT+sparse)` | 1 | 2.449 | 65.6 | **26.8x** | 26.8x | **1.60x** | 2.36x |
| `batched_gpu (Level5V2BatchedGPU, B=1, dt_kc=1.0ms)` | 1 | 4.848 | 65.6 | **13.5x** | 13.5x | **0.81x** | 1.19x |
| `batched_gpu (Level5V2BatchedGPU, B=6, dt_kc=1.0ms)` | 6 | 4.991 | 393.6 | **78.9x** | 13.1x | **4.72x** | 6.96x |
| `batched_gpu (Level5V2BatchedGPU, B=16, dt_kc=1.0ms)` | 16 | 4.970 | 1049.6 | **211.2x** | 13.2x | **12.64x** | 18.64x |
| `batched_gpu (Level5V2BatchedGPU, B=32, dt_kc=1.0ms)` | 32 | 5.022 | 2099.2 | **418.0x** | 13.1x | **25.02x** | 36.90x |

## 3. Single-Pass Closed-Loop Parity Check (`singles_train -> practice -> eval`)

### Seed `7201` Parity (`level5_v2_unified.py` vs Fast CPU vs GPU)

| Engine | `singles` Acc / Exact | `chords_post` Acc / Exact | `song av_sync` Acc / Exact | `song rotated` Acc | `song visual_off` |
|---|---:|---:|---:|---:|---:|
| Baseline `level5_v2_unified.py` (`1.0 ms`, archived) | 42.93% / 35.50% | 39.05% / 12.00% | 39.12% / 17.93% | 27.27% | 0.00% |
| `run_v2_fast_cpu` (`0.5 ms`) | 43.85% / 54.25% | 35.45% / 12.50% | 39.92% / 19.02% | 24.57% | 0.00% |
| `run_v2_fast_cpu` (`1.0 ms`) | 41.25% / 44.00% | 39.32% / 12.00% | 42.32% / 22.28% | 27.05% | 0.00% |
| `Level5V2BatchedGPU` (`B=1, 1.0 ms`) | 35.69% / 37.75% | 38.14% / 12.50% | 43.94% / 23.37% | 23.01% | 0.00% |

### All 6 Seeds (`7201–7303`) Run Simultaneously in ONE `B=6` GPU Batch

- **GPU `B=6` Total Wall Time (`singles_train + practice + 6 eval arms`):** **335.78 s** (`singles_train=246.87 s`, `practice=20.59 s`, `eval=68.33 s`).
- **Sequential Baseline CPU 6-Seed Reference (`level5-v2-unified-001`):** `singles_train=1777.4 s`, `practice=131.0 s`, `total=2801.4 s` -> **`7.20x`** faster batched `singles_train` wall-clock!
- **6-Seed Mean (`B=6` GPU):** `singles` = **41.91% / 40.58%** (rot 9.38%), `chords_post` = **37.63% / 9.58%**, `song av_sync` = **41.06% / 18.66%** (rot 26.41%, `visual_off` 0.01%).

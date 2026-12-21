# Holistic Codebase Logic, Edge-Case & Bug Audit (`codebase-audit-001`)

**Scope:** Read-only deep logic, causality, state-reset, numerical, concurrency, web-app, and test-suite isolation audit of all 17 active production modules in `synapses/` (plus `synapses/level5_v2_cuda_sram.py` and directly coupled connectome/brain classes) and all 118 test modules in `tests/test_*.py`.

**Zero files outside this report were modified during this audit.** Every finding below was independently verified against exact source lines (and read-only CPU repros where applicable).

---

## Executive Summary & Headline Benchmark Integrity Verdict

| Severity | Count | Summary |
|---|---:|---|
| **`P0` (Critical / Crash / OOB / Data Corruption / Suite Breakage)** | **11** | GPU OOB read & mode-switch crash in `level5_v2_fast_trainer.py`, `shares_memory` view corruption, Numba heap overflow, `Level5V2CudaSRAM` missing `g_l2_off_ext_ns`, `BoxEye("cpu")` CUDA-host crash, Fly-vs-Human uncached integer-speed crash (`s280` vs `s28`), `MancEmbodiedBody.finalize_events()` late-tap crash, `manc_embodied_fly --verify` guaranteed failure, Boss Gauntlet `--max-frames` cache poisoning, vacuous `verify_global_da_invariance` & import-time `CUDA_VISIBLE_DEVICES="-1"` suite breakage + vacuous Gate 3 |
| **`P1` (Real Edge-Case / Reset / Parity / Timing / Web-App / Security Bug)** | **19** | `buf_tm9_mid` initialized to `0.0 mV` (`E_exc`), `coba_optic_lobe.py` unit/leak/div0/`NaN` bugs, `float32` cache mismatch, CPU-vs-GPU muted plasticity & final-frame release parity, non-contiguous/ephemeral `CUDAGraph` pointer aliasing, `manc_3d_replay_renderer.py` 5 ms A/V off-by-one & >2,680 ms LN culling, `MancEmbodiedBody` intra-frame tilt leak & +1 ms sensory delay & 0 ms descending tonic delay, `fly_vs_human_match.py` path traversal & thread races, `fly_vs_human_ui.html` silent audio after Pause->Restart, >5 s LN vanishing, live scorer LN-tail mismatch & Auto-Demo jack/offset desync, `global_da_pinnacle.py` Stage 4 rest-gate override, truncated `max_frames` full-chart mis-scoring, `Pinnacle139kBrain.reset(reset_membrane=False)` & simultaneous expire+press drop |
| **`P2` (Minor Robustness / Reporting / Test Coverage Gap)** | **10** | `Pinnacle139kBrain` `m == 0` voltage sampling, `185` vs `189` COBA cell count accounting, `manc_v12_vnc.py` +1 ms Gate 2 latency offset, `osu_pinnacle.py` hardcoded user scratch path & unguarded `None` formatting, `parse_osu_4k_text` malformed LN flag, `frontier3_embodied_hyperacuity.py` contradictory README `6.0 nS` text, `0%` test coverage on `complete_cns_boss_gauntlet.py` & CPU/GPU test guards |

### Impact on Previously Reported Headline Benchmark Scores

| Benchmark Study | Headline Gameplay Accuracy / Scores Affected? | Specific Caveats Discovered |
|---|---|---|
| `osu-pinnacle-001` (Phase 8 Level 5 / MANC 3D) | **NO** | All 19/19 + v7 gates passed in Stage D; Stage C fallback & MB-ablation `init_state=None` bugs did not alter the winner (`ab_acc = 0.519078` matched Stage D). |
| `frontier3-embodied-hyperacuity-001` (Frontier 3A/3B) | **NO** | Archived numeric scores unaffected (ran with `CUDA_VISIBLE_DEVICES="-1"` and `lead_in_ms >= 500 ms`). Only `README.md:12` text contradicts itself (`7.5 nS (matching Phase 8's 6.0 nS calibration!)`). |
| `complete-cns-pinnacle-001` (Level 3 `140,642` CNS) | **NO** on final full-map evals; **YES** on intermediate truncated training logs & compliant `Trained - Naive` column | `max_frames=24000` training-stage logs scored against unclipped charts (artificially showing `39.1%` on `05_fd_another` Stage 3); compliant `Trained - Naive` README delta compares against tethered naive; `04_cc_omega` and `unseen_human_pick` collided on eval seed `8104`. |
| `complete-cns-boss-gauntlet-001` (7-Boss Blind Gauntlet) | **NO** | Verified all 7 archived boss maps ran to full length (`max_frames=None`). Future `--max-frames` smoke tests would poison `summary.json` unless fixed. |
| `unified-complete-fly-001` (5-Level `140,827` Fly) | **NO** | Archived run executed on CUDA with active CUDA Graph; `N_COBA_OPTIC_CELLS` accounting omits 4 `v_off_snap` COBA cells (`189` simulated vs `185` reported). |
| `global-da-pinnacle-001` (Pure 1-Channel `global_da`) | **NO** on gameplay accuracies or 1-channel credit isolation; **YES** on archived Stage 4 `"100% PASS"` gate claim & Stage 5 training-stage log | Verified 1-channel `global_da` credit isolation IS genuinely enforced in Level 5 and 139k engines (zero per-lane DA leakage). However, archived `summary.json` has `unified_140k_fly.gates_140k.passed == false` (`full_5level_multisensory_rest_gate.total_downs == 1`, `downs = [0, 1, 0, 0]`) while `README.md` reports `"100% PASS"`, and Stage 5 `max_frames=20000` logs were scored against unclipped charts. |
| `manc-embodied-001` / `manc-v12-vnc-001` | **NO** on gameplay scores | `--verify` fails on rerun due to exact equality against wall-clock timings; `manc_3d_replay_renderer.py` culls LNs > 2,680 ms (hitting `05_fd_another` and `07_planet_shaper` showcase MP4s) and has a +5 ms A/V offset. |

---

## P0 — Critical Bugs (Correctness / Causality / OOB Memory / Crash / Cache Poisoning)

### P0-1. Out-of-Bounds GPU Global Memory Read & Silent Drop of `tonic4_per_arm` When Paired with `dn4_shared`
- **File & Lines:** `synapses/level5_v2_fast_trainer.py:1343-1356`, `1371-1396` (`Level5V2SharedStreamGPU.run_shared_gpu_tensors`)
- **Trace / Why It Is a Real Bug:**
  1. When a caller passes `dn4_shared=d4` together with `tonic4_per_arm=t4_list` (e.g., fixed `dn4` while sweeping L3/L2 `tonic4` across `B` arms), lines `1343-1356` set `ton_available = True`, writing `IC_has_tonic4 = 1` into `icfg_h` and setting `need_tonic4 = True` (L1361).
  2. Line `1371` sets `use_shared_dt = dn4_shared is not None` (`True`), ignoring `tonic4_per_arm`.
  3. Lines `1384-1385` then bind `d_ton4 = self._dummy_ton4` (a `(1, 4)` 16-byte tensor!) because `tonic4_shared is None`, while passing `shared_dn_tonic = 1` (L1395).
  4. Inside `v2_sram_shared_chunk_kernel`, `has_tonic4 == 1` reads `in_tonic4[(in_frame_base + cf) * 4 + k]` for `cf = 0 .. nf - 1` straight past the 16-byte dummy buffer — causing **OOB GPU global memory reads** (CUDA illegal memory access or garbage VRAM injected into `g_lc10_dn`, `vnc_drive_5x4`, and `vnc_ext_snap`) while silently discarding `tonic4_per_arm`.
- **Benchmark Impact:** None (prior sweeps passed either both `*_shared` or both `*_per_arm`).
- **Recommended Fix:** Set `use_shared_dt = (dn4_shared is not None) and (tonic4_per_arm is None)`. When `dn4_shared` is combined with `tonic4_per_arm`, broadcast `dn4_shared` into `self._pa_dn4[:, :nf]` on the per-arm branch, and compute `ton_available` strictly from the active branch (`tonic4_shared` if `use_shared_dt` else `tonic4_per_arm`).

### P0-2. Missing `_pa_has_dn4` Flag Crashes `Level5V2SharedStreamGPU` on Shared-to-Per-Arm `dn4` Switch (Without `tonic4`)
- **File & Lines:** `synapses/level5_v2_fast_trainer.py:772-794` (`_ensure_per_arm_out_and_dt`), `943-950`, `1373`, `1400-1420`
- **Trace / Why It Is a Real Bug:**
  1. After `compile_and_warmup(..., shared_dn_tonic=True)` or any `dn4_shared` run of length `nf`, `_ensure_per_arm_out_and_dt(nf, need_dn4_per_arm=False, need_ton4_per_arm=False)` allocates `self._pa_dn4 = torch.empty((B, 1, 4))` (non-`None`!) at L790 and sets `self._pa_cap_frames = nf`, `self._pa_has_ton = False`.
  2. On a subsequent call with `dn4_per_arm=...`, `tonic4_per_arm=None` (or `g_lc10_* == 0`), and `nf <= self._pa_cap_frames`, L776-780 evaluates `self._pa_cap_frames < nf` (`False`), `need_ton4_per_arm and not self._pa_has_ton` (`False`), and `need_dn4_per_arm and self._pa_dn4 is None` (**`False`**, because `_pa_dn4` is a `(B, 1, 4)` tensor).
  3. No reallocation happens; L1402/L1407/L1420 executes `self._pa_dn4[:, :nf].copy_(...)` -> deterministic `RuntimeError: The size of tensor a (1) must match the size of tensor b (nf)`.
- **Benchmark Impact:** None (prior runs had `need_ton4_per_arm=True`, masking this via `not self._pa_has_ton`).
- **Recommended Fix:** Track `self._pa_has_dn4: bool = False` in `__init__`, set `self._pa_has_dn4 = bool(need_dn4_per_arm)` at L793, and check `or (need_dn4_per_arm and not self._pa_has_dn4)` at L779.

### P0-3. `np.shares_memory()` False-Positive in `auto_share` Silently Corrupts Distinct Overlapping/Strided Visual Views
- **File & Lines:** `synapses/level5_v2_fast_trainer.py:1556-1559` (`Level5V2SharedStreamGPU.run_batch`)
- **Trace / Why It Is a Real Bug:**
  - `same_kc` checks `int(ep["kc_l"].shape[0]) == nf0 and np.shares_memory(ep["kc_l"], kl0) and np.shares_memory(ep["kc_r"], kr0)`.
  - `np.shares_memory(a, b)` returns `True` for ANY overlapping views of the same backing buffer — including time-shifted slices (`kl[0:1000]` vs `kl[10:1010]`), sliding windows, or reversed streams (`kl[::-1]`).
  - `run_batch` then broadcasts `episodes[0]`'s slice to all `B` arms via `run_shared_batch`, silently corrupting arms `1..B-1`.
- **Benchmark Impact:** None (prior batches passed identical arrays or independent charts).
- **Recommended Fix:** Replace `np.shares_memory(a, b)` with exact view identity (`a is b` or matching `shape`, `strides`, `dtype`, and `a.__array_interface__["data"][0] == b.__array_interface__["data"][0]`).

### P0-4. Unchecked Heap Buffer Overflow in Numba CPU `downs`/`ups` Arrays (`max_ev = n // 4 + 32`)
- **File & Lines:** `synapses/level5_v2_unified.py:2322-2324` (`1219-1228`); `synapses/level5_v2_fast_engine.py:3208-3209` (`2159-2162`)
- **Trace / Why It Is a Real Bug:**
  - Both CPU engines allocate `downs` and `ups` with capacity `max_ev = n // 4 + 32`.
  - With `min_release_ms = 10` (2 frames), a switch can press at frame `f`, release at `f + 1`, and press again at `f + 3` — a **3-frame cycle** allowing up to `n // 3` presses (`n // 2` if `min_rel == 0`).
  - On `07_planet_shaper.osu` (`n = 82,847`), `n // 3 = 27,615 > max_ev = 20,743`. Under high-drive/oscillatory configs (e.g., screening broken configs), unchecked `downs[k, n_down[k]] = t` inside `@njit` overwrites heap memory / segfaults.
- **Benchmark Impact:** None on healthy configs (tapping stays well below 50 Hz sustained).
- **Recommended Fix:** Change `max_ev = n // 4 + 32` to `max_ev = n // 2 + 4` in both files.

### P0-5. `Level5V2CudaSRAM` Silently Omits `g_l2_off_ext_ns` / `vnc_ext_snap` (Engine Parity Break)
- **File & Lines:** `synapses/level5_v2_cuda_sram.py:789-801`, `1829-1860`, `2730-2733` (vs `level5_v2_fast_engine.py:1998-2032`, `5340-5374` and `level5_v2_fast_trainer.py:514-583`, `1353`)
- **Trace / Why It Is a Real Bug:**
  - `run_v2_fast_cpu`, `Level5V2BatchedGPU`, and `Level5V2SharedStreamGPU` implement L2-OFF extensor snap-release (`g_l2_off_ext_ns > 0`), whereas `Level5V2CudaSRAM` omits `g_l2_off_ext_ns` from both its host `has_ton4` check (L2732) and `_V2_SRAM_CUDA_BODY` (L789-801, L1829-1860). Running any Phase 7/8 config directly on `Level5V2CudaSRAM` silently ignores L2-OFF extensor release and diverges from every other engine.
- **Benchmark Impact:** None (`osu-pinnacle-001` / `osu-5k-challenger-001` used `Level5V2SharedStreamGPU`, which string-patched this back in at `level5_v2_fast_trainer.py:514-583`).
- **Recommended Fix:** Port `vnc_ext_snap` / `g_l2_off_ext_ns` directly into `level5_v2_cuda_sram.py` and remove the string-patching hack from `level5_v2_fast_trainer.py`.

### P0-6. `get_boxeye(device="cpu")` and `get_hyperacuity_boxeye(..., device="cpu")` Crash on CUDA-Enabled Hosts
- **File & Lines:** `synapses/osu_optic_lobe_v7.py:215-224`, `259`, `312`; `synapses/frontier3_embodied_hyperacuity.py:422-439`, `490`, `707`; `synapses/coba_optic_lobe.py:1037-1046`
- **Trace / Why It Is a Real Bug:**
  1. Importing `flyvis` when CUDA is visible sets PyTorch's global default device to `cuda:0`. `BoxEye(...)` creates `eye.receptor_centers`, `eye.min_frame_size`, and `eye.conv` on `cuda:0`.
  2. `osu_optic_lobe_v7.py:219-222` moves `eye.receptor_centers` to `cpu` and checks `if hasattr(eye, "filter")` — **`BoxEye` has no `.filter` attribute**; its conv layer is `eye.conv` and its size tensor is `eye.min_frame_size`, both left on `cuda:0`. Calling `eye(x)` on a CPU tensor immediately crashes with `RuntimeError: Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor) should be the same`.
  3. `frontier3_embodied_hyperacuity.py:430-438` returns that broken `base_eye` for `ks == 13`, and for `ks < 13` clones `eye.min_frame_size` without `.to(dev)`. Additionally, `BoxEye.__call__` / `hex_render` construct bare `torch.tensor(...)` without `device=`, which land on `cuda:0` under `flyvis`'s default device and crash against CPU inputs.
- **Benchmark Impact:** None on archived Frontier 3A/3B results (ran with `CUDA_VISIBLE_DEVICES="-1"`). Breaks `verify_coba_optic_lobe_gates`, `verify_hyperacuity_zero_gates`, uncached `extract_hyperacuity_multistrip`, and `test_frontier3_embodied_hyperacuity.py` on any CUDA host without manual `CUDA_VISIBLE_DEVICES="-1"`.
- **Recommended Fix:** Instantiate `BoxEye` inside `with torch.device(dev):`, explicitly move `eye.receptor_centers`, `eye.min_frame_size`, and `eye.conv` to `dev` (removing the dead `eye.filter` check), and wrap `eye(...)` calls in `with torch.device(dev):`.

### P0-7. `fly_vs_human_match.py` Uncached GPU Encoding Crashes on EVERY Integer Scroll Speed (`s280` vs `s28` Tag Mismatch)
- **File & Lines:** `synapses/fly_vs_human_match.py:459-463` (`_find_cached_stream_files`) vs `544-545`, `592-595` (`_encode_uncached_chart_gpu`)
- **Trace / Why It Is a Real Bug:**
  1. `_encode_uncached_chart_gpu` ALWAYS writes custom stream caches with `s10 = int(round(float(scroll_speed) * 10))` and `tag = f"custom_{digest[:12]}_s{s10}"` (e.g., `custom_<digest>_s280` for default `scroll_speed=28.0`, or `_s240` for `24.0`).
  2. When running under the server's default `CUDA_VISIBLE_DEVICES="-1"`, the subprocess writes `custom_<digest>_s280.*`, exits 0, and L592 calls `_load_cached_stream(chart, slug, scroll_speed)` -> `_find_cached_stream_files(...)`.
  3. In `_find_cached_stream_files` (L459-462), `tags_to_try` only appends `custom_{digest[:12]}_s{s10}` if `abs(float(scroll_speed) - round(float(scroll_speed))) > 1e-4`!
  4. For ANY integer scroll speed (`20, 21, ..., 28, ..., 30`), `abs(spd - round(spd)) == 0.0`, so `tags_to_try` ONLY searches `_s28`, NEVER `_s280`. `_load_cached_stream` returns `None` and L594 **always crashes** with `RuntimeError: GPU encoder subprocess finished but cached stream was not found` whenever a user uploads any custom `.osu` chart or selects any uncached integer scroll speed! Even with GPU enabled in-process, every subsequent match on that uploaded chart misses the cache and re-encodes on GPU.
- **Benchmark Impact:** None (web app only). Completely breaks custom `.osu` upload playback and uncached integer speeds in the Fly-vs-Human Arena.
- **Recommended Fix:** Always include `f"custom_{digest[:12]}_s{int(round(float(scroll_speed) * 10))}"` unconditionally in `tags_to_try` at `fly_vs_human_match.py:459-462`.

### P0-8. `MancEmbodiedBody.finalize_events()` Crashes (`AssertionError: Mismatched down/up counts`) on Short Taps Releasing in the Final 30 ms
- **File & Lines:** `synapses/manc_embodied_fly.py:921-938` (`929-935`)
- **Trace / Why It Is a Real Bug:**
  - Lines `929-932` run `if d_list and d_list[-1] + 30 > self._step_ms: d_list.pop()` followed by `if len(u_list) < len(d_list): u_list.append(end_5ms)`.
  - If a key both presses AND releases within the final 30 ms (hold `<= 25 ms`, legal under `min_release_ms=10`), `len(d_list) == len(u_list)`. Popping `d_list[-1]` without popping its paired `u_list[-1]` leaves `len(u_list) == len(d_list) + 1`, immediately crashing `verify_switch_events` at L935 (`AssertionError: Mismatched down/up counts`). Using `if` instead of `while` also fails if two ultra-short taps occur in the final 30 ms.
- **Benchmark Impact:** None on completed archived runs (would have crashed if hit), but crashes any episode with a late grazing tap or fast L2 OFF release in the last 30 ms.
- **Recommended Fix:**
  ```python
  while d_list and d_list[-1] + 30 > self._step_ms:
      d_list.pop()
      if len(u_list) > len(d_list):
          u_list.pop()
  ```

### P0-9. `python -m synapses.manc_embodied_fly --verify` Always Fails Due to Exact Equality Against Wall-Clock Timings
- **File & Lines:** `synapses/manc_embodied_fly.py:1603-1606` (wall-clock fields embedded at `1157-1159`, `1361`, `1459`, `1597`)
- **Trace / Why It Is a Real Bug:**
  - `run_study(verify=True)` executes `assert archived == summary`, where `summary` embeds live wall-clock timings (`step_5ms_throughput_ms_per_sim_s`, `wall_5ms_s`, `wall_1ms_s`, `throughput_ms_per_sim_s`, `ms_per_sim_s`). Exact dict equality deterministically fails on every verification rerun.
- **Benchmark Impact:** None on reported scores; completely breaks the documented `--verify` reproducibility command.
- **Recommended Fix:** Strip wall-clock/throughput keys recursively from both `archived` and `summary` before comparing in `verify=True`.

### P0-10. Boss Gauntlet `--max-frames` Smoke Tests Score Against Unclipped Charts AND Permanently Poison the Production Resume Cache
- **File & Lines:** `synapses/complete_cns_boss_gauntlet.py:411-413`, `858-872`, `912-916`
- **Trace / Why It Is a Real Bug:**
  1. Under `--max-frames N`, `evaluate_boss_map_140k` only simulates `n_frames = min(len(kl_raw), max_frames)` frames, yet L411-413 calls `score_osu_4k(chart, ...)` and `compute_combo_and_ln_metrics(chart, ...)` on the full untruncated `chart`, scoring all unsimulated notes as misses.
  2. L870-872 writes that truncated record straight into production `results/complete-cns-boss-gauntlet-001/summary.json` and overwrites `README.md` with no `max_frames` marker.
  3. On any subsequent full run (`resume=True`, `max_frames=None`), L858 (`if resume and slug in summary["maps"] and max_frames is None: continue`) **permanently skips the poisoned map**, preserving the truncated smoke-test score as a completed full benchmark.
- **Benchmark Impact:** **None** on current archived `results/complete-cns-boss-gauntlet-001/summary.json` (verified all 7 maps ran full-length). High risk on any future `--max-frames` smoke invocation.
- **Recommended Fix:** When `max_frames is not None`, do not overwrite production `SUMMARY_JSON`/`README_MD` (or record `rec["max_frames"] = max_frames` and only allow `resume` to skip entries with `rec.get("max_frames") is None`), and clip `chart` to `n_ms` before scoring.

### P0-11. Import-Time `CUDA_VISIBLE_DEVICES="-1"` Breaks Multi-File `pytest` Suites AND Makes `unified_complete_fly` Gate 3 & `verify_global_da_invariance` Vacuous
- **File & Lines:**
  - Import-time mutation: `synapses/fly_vs_human_match.py:22`, `synapses/manc_3d_replay_renderer.py:36`, `tests/test_coba_optic_lobe.py:10`, `tests/test_fly_vs_human_match.py:6`, `tests/test_manc_3d_replay_renderer.py:9`
  - Vacuous Gate 3: `synapses/unified_complete_fly.py:697-751`
  - Vacuous `global_da` invariance gate: `synapses/global_da_pinnacle.py:283-347` and `tests/test_global_da_pinnacle.py:66-73`
- **Trace / Why It Is a Real Bug:**
  1. **Suite-wide CUDA poisoning:** Collecting `tests/test_coba_optic_lobe.py` (early alphabetically) or importing `fly_vs_human_match` / `manc_3d_replay_renderer` sets `os.environ["CUDA_VISIBLE_DEVICES"] = "-1"` globally for the entire Python process. Running `pytest tests/` therefore blinds CUDA for all subsequent GPU tests (crashing unguarded `test_phase7_vnc_extensor_and_manc_hold.py`, `test_osu_mania_fly_arena.py`, `test_osu_pinnacle.py`, `test_level5_v2_fast_trainer.py`). Conversely, if any GPU test initializes CUDA first, `test_fly_vs_human_match.py:55,66` and `test_manc_3d_replay_renderer.py:159,164,206` fail on `assert not torch.cuda.is_initialized()`.
  2. **Vacuous Gate 3 (`cuda_graph_parity`):** On CPU fallback, `Pinnacle139kBrain(..., use_cuda_graph=True, device=cpu)` silently forces `use_cuda_graph = False`, so `unified_complete_fly.py:697-751` compares two identical eager-CPU runs and reports `gate3["passed"] = True` without ever capturing a CUDA Graph.
  3. **Vacuous `verify_global_da_invariance` (`global_da_pinnacle.py:283-347`):** Passes `d4 = np.zeros((120, 4))` and weak `0.15 * rng`, which produces `dn_hz = [0, 0, 0, 0]` and zero key presses; thus `zero_h17` passes even if `gda_damped_eta_h_syn = 10.0` (verified live), zero reward US events fire, CPU pools `1..3` are never checked, and on CPU-only hosts L306 initializes `gpu_single_pool_ok = True` (`gpu_checked = False`) so `test_global_da_pinnacle.py:73` passes without ever running the GPU check.
- **Benchmark Impact:** None on archived single-process CLI benchmarks (and direct inspection confirmed 1-channel `global_da` isolation IS genuinely enforced in both Level 5 and 139k engines). Breaks multi-file `pytest` and prevents both gates from catching regressions.
- **Recommended Fix:**
  - Remove module-level `CUDA_VISIBLE_DEVICES="-1"` mutations from library/test top-levels (apply only in CLI `main()` or isolated subprocess tests; rely on fixing P0-6 for CPU `BoxEye`).
  - In `unified_complete_fly.py:751`, record `cuda_graph_active=bool(br_g._graph is not None)` and require it when `device.type == "cuda"` (or mark unverified on CPU).
  - In `verify_global_da_invariance`, use active stimuli driving real DN spikes, presses, and both PAM/PPL1 US events; check CPU `dan_pam_hz[1:] == 0` / `dan_ppl1_hz[1:] == 0`; add a negative control with `eta_h > 0`; and return `gpu_single_pool_ok = None` when CUDA is unavailable.

---

## P1 — Real Edge-Case, Reset, Numerical, Timing & Web-App Bugs

### P1-1. `buf_tm9_mid` Ring Buffer in `coba_optic_lobe.py` Initialized to `0.0 mV` (`E_exc`) Instead of Rest `e_lm = -60.0 mV`
- **File & Lines:** `synapses/coba_optic_lobe.py:390` (written `:621`, read `:736-738`, used `:773, 779`)
- **Trace:** `buf_tm9_mid` stores raw membrane voltage `v_tm9[2, k]` (rest `-60.0 mV`, reversal `0.0 mV`), but L390 initializes it with `np.zeros((buf_len, 4))` (maximum depolarization!). During the first `d_off_1` ms (`t = 0 ms` under defaults; up to `61 ms` at slower `vs_v_init_px_ms`), unwritten `0.0 mV` slots inject phantom `s_mid_norm = 1.2` excitation (reproduced `0.95` divergence in `tonic4_signed` on zero-lead-in streams).
- **Benchmark Impact:** None on archived osu! benchmarks (all had `>= 500 ms` blank lead-in overwriting all 128 ring slots). Breaks zero/short-lead-in invariance.
- **Recommended Fix:** Initialize `buf_tm9_mid = np.full((buf_len, 4), e_lm, dtype=np.float64)`.

### P1-2. `coba_optic_lobe.py` Dead `vs_dy_px`, `G_L_VS_NS` 5x Mismatch (`1.0` vs Hardcoded `0.20 nS`), and Non-Integer `dt_ms` Delay Unit Mismatch
- **File & Lines:** `synapses/coba_optic_lobe.py:78-79`, `112`, `197`, `256-259`, `287`, `349-352`, `363-374`, `641-642`, `668-675`, `695-707`, `933`
- **Trace:** (1) `vs_dy_px` is accepted and passed into `_run_coba_optic_lobe_njit` but never used (`t4_delays` is hardcoded for `26 px`, and `v_pref` at `m=0` clamps `0.28` to `0.30` while `26/93 = 0.280`). (2) For non-integer `frame_dt_ms` (`dt != 1.0 ms`), delay indices `t4_delays[m]`, `d_lc4_0`, `d_off_0` index substeps as if `dt == 1.0 ms`. (3) `G_L_VS_NS = 1.0` (`tau_VS = 1.5 s`) is declared and bound to unused `gl_vs`, while L671-673 hardcodes `0.20 nS` (`tau_VS = 7.5 s`).
- **Benchmark Impact:** None on archived `dt = 1.0`, `vs_dy_px = 26.0` runs; note that changing `0.20 nS` back to `1.0 nS` would alter `S = 20` speed tracking, so align `G_L_VS_NS = 0.20` and wire `gl_vs` into L671-673.
- **Recommended Fix:** Derive `t4_delays` from `vs_dy_px / (v_pref * dt)`, convert `mi1_delay_ms / dt` and `off_delay_ms / dt` before ring indexing, and align `G_L_VS_NS = 0.20` using `gl_vs`.

### P1-3. `coba_optic_lobe.py` Division-by-Zero & Sign Inversion When `bar_thresh >= 0.50` or `mid_off_thresh >= 0.50`
- **File & Lines:** `synapses/coba_optic_lobe.py:328-334`, `746-748`, `779`
- **Trace:** `v_tm9_full` is evaluated at hardcoded `s = 0.50`, and L746-748 / L779 divide by `(v_tm9_full - v_tm9_bar_th)` and `(v_tm9_full - v_tm9_mid_th)`. At `0.50` Numba raises `ZeroDivisionError`; above `0.50` the denominator goes negative and flips the sign of LC10 bar detection.
- **Benchmark Impact:** None (defaults `0.28`, `0.18`).
- **Recommended Fix:** Evaluate `v_tm9_full` at `max(0.50, bar_thresh + 0.10, mid_off_thresh + 0.10)` and guard denominators with `max(..., 1e-6)`.

### P1-4. `NaN` Cell Voltages Silently Pass `voltage_bounds_passed` in `coba_optic_lobe.py`
- **File & Lines:** `synapses/coba_optic_lobe.py:458-461` (through `835`), `1090-1091`, `1105-1106`, `1123-1124`, `1144-1145`, `1205-1207`
- **Trace:** `if v < g_vmin:` and `if v > g_vmax:` both evaluate `False` for `NaN`; Python `min(-60.0, nan)` also returns `-60.0`, and L1207 omits `math.isfinite`. Thus `NaN` voltages pass the gate as finite `[-80, +10] mV`. Also L1155 silently skips brain gates (returning `passed=True`) if `cfg` lacks `"g_mbon_base_ns"`.
- **Benchmark Impact:** None on existing runs, weakens gate protection against regressions.
- **Recommended Fix:** Track `has_nonfinite` in `_run_coba_optic_lobe_njit` (propagating `math.nan` into `g_vmin`/`g_vmax`), check `math.isfinite` at L1207, and raise `ValueError` if `check_brain_gates=True` without brain config keys.

### P1-5. `float32` vs `1e-6` Cache Validation Mismatch Breaks Fractional `scroll_speed` Caching
- **File & Lines:** `synapses/osu_optic_lobe_v7.py:369`, `422`, `456`; `synapses/frontier3_embodied_hyperacuity.py:634`, `744`
- **Trace:** Both save `scroll_speed=np.float32(scroll_speed)` and validate `abs(saved_spd - float(scroll_speed)) < 1e-6`. For speeds in `[16, 35]`, `float32` rounding error reaches `1.91e-6 > 1e-6` (e.g., `33.3` -> `1.53e-6`), causing `load_cached_optic_v7_stream` to reject its own freshly saved cache with `ValueError`.
- **Benchmark Impact:** None (benchmark speeds `20, 22, 25, 27, 28, 30` are exact in `float32`).
- **Recommended Fix:** Store `np.float64(scroll_speed)` and widen the validation tolerance to `1e-5` for backward compatibility with existing `.npz` caches.

### P1-6. CPU vs GPU Divergence in Audio-Synapse Plasticity When Muted / `audio_off=True` / `visual_off=True`
- **File & Lines:** CPU: `synapses/level5_v2_unified.py:2022-2024`, `1565`; `synapses/level5_v2_fast_engine.py:2927-2929`, `3294`, `2453`, `2526` | GPU: `synapses/level5_v2_fast_engine.py:5950-5952`, `5775`; `synapses/level5_v2_cuda_sram.py:2114`
- **Trace:** When `audio_off=True`, `visual_off=True`, or `audio_mode in ("muted", "vision_only", "av_trained_muted")`, GPU engines zero `audio_scale = 0.0` (freezing all 408 audio->MBON synapses during `training=True`), whereas CPU engines zero `aud_band` but keep `audio_scale = 1.0`, still running NO-cGMP opponent plasticity (`0.25 * no_dt_g` baseline), Dop1R2 homeostasis, LTM anchoring, and DPM 5-HT consolidation on all 408 audio weights.
- **Benchmark Impact:** None on `training=False` muted evals; causes CPU/GPU weight divergence during muted/vision-only training.
- **Recommended Fix:** Zero `audio_scale = 0.0` on CPU under the exact same condition as `_pack_episode_fcfg_icfg` L5951.

### P1-7. GPU Final-Frame Forced Key Release Runs Before LN Plasticity (CPU-GPU Parity Mismatch)
- **File & Lines:** GPU: `synapses/level5_v2_fast_engine.py:5445-5449`, `5526-5546`; `synapses/level5_v2_cuda_sram.py:1930-1934`, `2004-2024` | CPU: `synapses/level5_v2_unified.py:3021-3024`; `synapses/level5_v2_fast_engine.py:2159-2162`, `3397-3400`
- **Trace:** CPU closes held keys *after* the frame loop; GPU sets `pr = 0; nu = 1;` *before* LN plasticity on frame `n_frames_b - 1`, triggering a spurious LN early-release penalty (`0.35 * g_us_e`) or tail reward and clearing `active_ln_end[k] = -1` on truncated episodes ending mid-LN.
- **Benchmark Impact:** Negligible on archived full-song scores (charts have 800 ms trailing pad and DANs already stepped on the final frame).
- **Recommended Fix:** Emit the forced-up bit only when writing `out_ev` (`new_up_k[k] || (f_glob == n_frames_b - 1 && s_pressed[k] == 1)`) without mutating `s_pressed`/`new_up_k` before LN plasticity.

### P1-8. Non-Contiguous Tensor Corruption, Ephemeral-Pointer `CUDAGraph` Leak, Unkeyed Worker Cache & Relay Voltage-Bound Parity in Level 5 Fast Stack
- **File & Lines:**
  - Non-contiguous / ephemeral graph cache: `synapses/level5_v2_fast_trainer.py:877-892`, `1374-1388`, `1495-1498`
  - Unkeyed `_WORKER_OM_CH`: `synapses/level5_v2_fast_trainer.py:1964-1971`
  - `m20`/`lal` voltage-bound omission on CPU & BatchedGPU: `synapses/level5_v2_unified.py:831-853`; `synapses/level5_v2_fast_engine.py:1670-1686`, `5016-5032` (vs included in `level5_v2_cuda_sram.py:1445-1446`)
- **Trace:**
  1. `.to(self.device, dtype=torch.float32)` without `.contiguous()` corrupts non-contiguous CUDA slices and caches `CUDAGraph`s keyed on ephemeral `data_ptr()`s of temporary CPU->GPU or float64->float32 tensors (leak + allocator reuse aliasing).
  2. `_get_worker_omega` caches `_WORKER_OM_CH`/`_WORKER_OM_ENC` in unkeyed globals, silently ignoring changed `pool_dir`/`streams_dir` in reused `ProcessPoolExecutor` workers.
  3. `vd_m20, vs_m20, vd_lal, vs_lal` are excluded from `v_min_all`/`v_max_all` on CPU and `Level5V2BatchedGPU` but included on `Level5V2CudaSRAM`.
- **Benchmark Impact:** None on archived runs (`OsuGpuStreamBank` allocates persistent contiguous `float32` tensors and default dirs).
- **Recommended Fix:** Copy non-resident/non-contiguous tensors into persistent internal buffers (`_sh_*`), key `_WORKER_OM_CACHE` by `(str(pool_dir), str(streams_dir))`, and fold `m20`/`lal` voltages into CPU and `BatchedGPU` bounds tracking.

### P1-9. Stage 4 (`global_da_pinnacle.py`) Silently Overrides Failed `140,827`-Neuron Rest Gate & Drops `v_bounds_mv` Check While Reporting `"100% PASS"`
- **File & Lines:** `synapses/global_da_pinnacle.py:1160-1173`, `1885`, `1903-1907`; `tests/test_global_da_pinnacle.py:184-191`
- **Trace:** `verify_unified_complete_fly_gates` requires `total_downs == 0` and `-85 <= v_min <= v_max <= COBA_V_MAX_MV`. Lines `1165-1171` ignore `gates_140k["passed"]`, relax `total_downs <= 2`, and drop `v_bounds_mv` completely.
- **Benchmark Impact:** **YES (Archived gate-pass claim in `results/global-da-pinnacle-001/README.md` is inaccurate):** Verified in `results/global-da-pinnacle-001/summary.json` that `unified_140k_fly.gates_140k.passed == false` and `full_5level_multisensory_rest_gate.passed == false` (`downs = [0, 1, 0, 0]`, 1 spontaneous DN spike during 5 s multisensory rest; `v_bounds_mv = [-74.65, -27.29]` was healthy), yet `README.md` prints `"## 2. Strict Biophysical & global_da Invariance Gates (100% PASS)"`. Gameplay accuracies are unaffected.
- **Recommended Fix:** Restore `v_bounds_mv` checks in both `global_da_pinnacle.py` and `test_global_da_pinnacle.py`, and either enforce `total_downs == 0` or explicitly report the relaxed `<= 2` threshold instead of claiming `"100% PASS"`.

### P1-10. Truncated `max_frames` Training Episodes Scored Against Full Unclipped Charts & Leave Held Keys Unclosed
- **File & Lines:** `synapses/complete_cns_pinnacle.py:864-934`, `1097-1099`; `synapses/global_da_pinnacle.py:1560-1624`; `synapses/unified_complete_fly.py:798-887`
- **Trace:** When `max_frames` truncates an episode, `targets` are sliced to `n_ms`, but `score_osu_4k(chart, ...)` grades against the entire unclipped `chart`, counting all post-cutoff notes as misses. Additionally, `run_pinnacle_139k_shaping_episode` and `_run_native_139k_global_da_episode` never flush still-held keys (`pressed[k] == True`) into `ups[k]` after the final frame, stretching any held LN to `chart.duration_ms`.
- **Benchmark Impact:** **YES on archived training-stage logs** (`complete-cns-pinnacle-001` logged `05_fd_another` Stage 3 at `39.1%`; `global-da-pinnacle-001` Stage 5 logged `05_fd_another` at `29.9%`). **NO** on final full-chart evaluations (`max_frames=None`) or online training gradients.
- **Recommended Fix:** Slice `chart` to `n.start_ms + lead_in_ms <= n_ms` whenever `max_frames is not None`, and flush `ups[k].append(n_ms)` for any lane with `pressed[k] == True` after the loop.

### P1-11. Simultaneous Note Expiration + `new_down` on Same 5 ms Frame Drops Press & Double-Penalizes `cost`
- **File & Lines:** `synapses/complete_cns_pinnacle.py:894-919`; `synapses/global_da_pinnacle.py:1590-1606`
- **Trace:** Both loops use `if t_ms - target > miss_window_ms: ... j_ptr[k] += 1` followed by `elif new_down:`. If note `i` expires on the exact 5 ms frame a press arrives for note `i+1` (fast jacks/streams), the `elif` branch is skipped, dropping the press for note `i+1` while `complete_cns_pinnacle.py:915` still subtracts `cost` from the miss US.
- **Benchmark Impact:** Minor reward-signal noise during native 139k shaping; zero impact on Level 5 or `phase8_warmstart` winner.
- **Recommended Fix:** Drain expired notes with a `while` loop first, then independently judge `if new_down and j_ptr[k] < len(tk):` against the next active note.

### P1-12. `Pinnacle139kBrain.reset()` Ignores `reset_membrane=False` & `_prev_an_5x131` Aliases Returned Dict Array
- **File & Lines:** `synapses/complete_cns_pinnacle.py:296-300`, `528`, `564`
- **Trace:** (1) `Pinnacle139kBrain.reset(*args, **kwargs)` unconditionally zeroes `self.s_mbon_slow` even when `reset_membrane=False` is passed. (2) `PinnacleCompleteFlyCNS.step_5ms` assigns `self._prev_an_5x131 = next_an_5x131` and returns the same array object in its output dict, so a subsequent `cns.reset()` mutates previously returned `next_an_5x131` in place.
- **Benchmark Impact:** None (current callers pass `reset_membrane=True` and don't retain `next_an_5x131` across resets).
- **Recommended Fix:** Guard `if kwargs.get("reset_membrane", True): self.s_mbon_slow.zero_()` (or accept `reset_membrane: bool = True`), and assign `self._prev_an_5x131[:] = next_an_5x131`.

### P1-13. `osu_pinnacle.py` Stage C Silent Gate-Failure Fallback & `MB-Ablated` Evaluated with `init_state=None`; `complete_cns_pinnacle.py` Seed Collision (`8104`) & Cross-Mode README Delta
- **File & Lines:** `synapses/osu_pinnacle.py:749-789`, `998-1045`; `synapses/complete_cns_pinnacle.py:1321-1324`, `1478-1498`; `synapses/global_da_pinnacle.py:235-259`, `743-796`
- **Trace:**
  1. `osu_pinnacle.py:998-1045` silently falls back to `ranked_eligible[0]` / `scratch_ranked[0]` if all arms fail `verify_all_v2_gates_fast` / `verify_optic_v7_brain_gates`, and never re-verifies `best_scratch_idx` in Stage D.
  2. `osu_pinnacle.py:779` passes `init_state=None` for Stage C `MB-Ablated` (`kc_syn_scale=0.0`), omitting trained audio->MBON weights (which remain active when `audio_scale=1.0`, unlike Stages A & D).
  3. `complete_cns_pinnacle.py:1479-1482` assigns eval seed `8104` to BOTH `04_cc_omega` (override) and `unseen_human_pick` (`8101 + 3`), and L1324 prints `Trained(compliant) - Naive(tethered)` in `README.md` without labeling it cross-mode.
  4. `global_da_pinnacle.py:235-259` `compute_median_abs_dt_ms` uses symmetric `[-124.5, +124.5]` without jack anti-stealing (diverging from `score_osu_4k`'s `[-144.5, +124.5]`) and unweighted mean-of-medians across charts.
- **Benchmark Impact:** None on `osu-pinnacle-001` winner; minor (<1 ms) `Med |dt|` definition diff in `global-da-pinnacle-001`; misleading cross-mode delta on compliant rows in `complete-cns-pinnacle-001/README.md`.
- **Recommended Fix:** Raise `RuntimeError` if no arm passes gates; pass trained `init_state` to Stage C `MB-Ablated`; use unique `MAP_EVAL_SEEDS`; label or compute compliant naive baseline; reuse `score_osu_4k` matching for `Med |dt|`.

### P1-14. Long Notes > 2,680 ms Vanish Mid-Hold & +5 ms A/V Sync Offset in `manc_3d_replay_renderer.py`
- **File & Lines:** `synapses/manc_3d_replay_renderer.py:738-757`, `761-778`, `856-886`, `1252`, `1265-1276`, `1571-1575`
- **Trace:**
  1. **LN mid-hold vanishing (confirmed on showcase maps!):** L1270 culls notes with `note_starts_ms < vis_lo - 2500.0` (`vis_lo = t_ms - 180.0`). Any LN longer than `2,680 ms` vanishes mid-hold. `05_fd_another.osu` and `02_fd_normal.osu` each contain two `4,320 ms` LNs (vanishing **1.64 s early**); `07_planet_shaper.osu` contains two `6,122 ms` LNs (vanishing **3.44 s early**).
  2. **+5 ms A/V & 3D sync off-by-one:** Frame `f` captures state *after* `step_5ms`, i.e., at `t_ms = (f + 1) * 5`, yet L1571 (`pos_f = t_ms / 5.0`) and L1252 (`round(t_ms / 5.0)`) treat `f` as `f * 5` (and omit clamping `alpha`), making 3D leg poses, keycap glows, and HUD oscilloscopes lead notes and audio by +5 ms.
  3. **Edge-case window/clip bugs:** L761-778 keeps the full unclipped `chart` when `max_sim_ms` precedes the first note; `select_action_packed_window` (L856-886) can return a window exceeding `cap.duration_ms` on long-intro charts, crashing L1485 with `ValueError: Invalid render window`.
- **Benchmark Impact:** None (video renderer only), visibly affects showcase MP4s.
- **Recommended Fix:** Use `vis_lo - max(2500.0, max_ln_dur_ms + 50.0)`; use `pos_f = max(0.0, min(cap.n_frames - 1, t_ms / 5.0 - 1.0))` and `f_idx = min(cap.n_frames - 1, max(0, int(round(t_ms / 5.0 - 1.0))))`; clamp `min_start <= max(0, cap.duration_ms - dur_ms)`.

### P1-15. `MancEmbodiedBody` Intra-Frame Thorax Tilt Leak, +1 ms Sensory Ring Delay (`6 ms` for `5 ms`), and `0 ms` Cervical Delay on Descending Tonic Conductances
- **File & Lines:**
  - Tilt leak: `synapses/manc_embodied_fly.py:888-919`, `1038-1043`
  - +1 ms sensory ring delay: `synapses/manc_embodied_fly.py:218-250`, `372-378`, `775-786`
  - 0 ms descending tonic delay: `synapses/manc_embodied_fly.py:264-276`, `318-334`, `792-818`
- **Trace:**
  1. `step_5ms()` only returns `thorax_tilt_deg` from substep `s_i == 4`, which `simulate_manc_embodied(..., step_mode="5ms", record_traces=True)` broadcasts across all 5 entries `tilt_1ms[s0:s0+5]`, leaking intra-frame tilt backwards by up to 4 ms (reproduced `0.459 deg` max diff and 2 ms backwards causal leak in compliant mode).
  2. `_sens_*` is populated after `mj_step` at step `t` (L776-785) and copied into `_sens_*_buf` at Step 5 of step `t + 1` (L373), *after* Step 2 (L218) has already read the buffer — producing a `sensory_delay_ms + 1 ms` actual delay (`6 ms` for `5 ms`, `2 ms` for `0 ms`).
  3. Unlike the 4 playing DNs (which traverse the `5 ms` `neck_buf`), `tonic4_row` (`_lc10_hold_4` and `_l2_off_ext_4`) is applied on the same 1 ms step (`0 ms` cervical delay).
- **Benchmark Impact:** (1) Trace-only (`max_abs_pitch_deg`/`roll_deg` tracked per 1 ms); (2) `6 ms` is still strictly causal (`>= 5 ms`), though fixing shifts FeCO->AN timing by 1 ms; (3) adding a 5 ms neck buffer to `tonic4_row` would shift LN release by +5 ms and require re-validating LN tail gates.
- **Recommended Fix:** Return `thorax_tilt_deg_5x2` from `step_5ms()`; write `_sens_*` into `_sens_*_buf` immediately at L776-785 (removing Step 5); optionally route `tonic4_row` through a `neck_delay_ms` ring buffer if uniform `>= 5 ms` cervical latency is desired across all descending pathways.

### P1-16. `fly_vs_human_match.py` Path Traversal on `weights_path` / `AudioFilename`, Thread-Safety Races, `max_sim_ms` Unclipped Fallback & HTTP Status Misclassification
- **File & Lines:** `synapses/fly_vs_human_match.py:632-662`, `1023-1044`, `1178`, `1211`, `1243`, `1248-1257`, `1307-1323`, `1650-1655`, `1749-1750`
- **Trace:**
  1. **Arbitrary file read / path traversal:** `POST /api/prepare_match` passes client-supplied `weights_path` straight into `_resolve_weights_path` (L1248-1253) with zero containment check inside `REPO_ROOT` (`results/`/`runs/`) and no `.npz` suffix check, letting any local client probe arbitrary paths (`FileNotFoundError` -> 404) or feed arbitrary files to `np.load`. Similarly, `_find_extracted_chart_audio` (L641-662) joins untrusted `AudioFilename:` from uploaded `.osu` files without rejecting `..` / absolute paths (`rglob` raises `ValueError` on `..` in Python 3.12+).
  2. **Thread-safety races under `ThreadingHTTPServer`:** `_ensure_pool_loaded()` (L1023-1044) populates `_pool_charts`, `_boss_charts`, `_unseen_chart` without `self._lock`; `_uploaded_charts` (L1178, L1211, L1243) is read/iterated/mutated without `self._lock` (risking `RuntimeError: dictionary changed size during iteration`) and grows unbounded in RAM.
  3. **Input validation & `max_sim_ms` clipping bugs:** If `max_sim_ms` precedes the first note, `clipped_notes` is empty and L1310 leaves `chart_eval` as the entire unclipped `chart`. Non-dict JSON bodies (e.g., `[]`, `"x"`) trigger `AttributeError` -> 500. In `/api/score_human` (L1749), missing `"lane"`/`"down_ms"` keys in `events` raise `KeyError`, which is caught as `404 NOT_FOUND` instead of `400 BAD_REQUEST`.
- **Benchmark Impact:** None (local web app only).
- **Recommended Fix:** Validate `weights_path.resolve().is_relative_to(REPO_ROOT.resolve())` and `.suffix == ".npz"` (restrict to `results/`/`runs/`); sanitize `AudioFilename` with `Path(audio_name).name` and containment check; guard `_ensure_pool_loaded()` and `_uploaded_charts` (bounded `OrderedDict`) with `self._lock`; reject non-dict JSON bodies with `400`; distinguish `KeyError` for unknown `match_id` vs malformed `events`.

### P1-17. `fly_vs_human_ui.html` Silent Audio After Pause -> Restart & Duplicate `requestAnimationFrame` Loops
- **File & Lines:** `synapses/fly_vs_human_ui.html:1342-1437` (`beginMatchPlayback`, `startAudioAtZero`, `pauseMatch`, `resumeMatch`, `btnQuitLobby`, `btnCloseLobby`)
- **Trace:**
  1. `pauseMatch()` suspends `state.audioCtx` (L1406). Clicking **"Restart Match"** calls `beginMatchPlayback()` (L1430), which never calls `state.audioCtx.resume()` (nor does `startAudioAtZero()` at L1389). Result: the restarted match plays **completely silent** on a suspended `AudioContext`!
  2. `pauseMatch()` never calls `cancelAnimationFrame(state.rafId)`, and `resumeMatch()` awaits `state.audioCtx.resume()` before scheduling a new `requestAnimationFrame(tickFrame)` without canceling any prior `rafId` — rapid Pause/Resume toggles can spawn duplicate concurrent RAF loops running at 2x speed.
  3. Clicking **"Quit to Lobby"** sets `state.phase = "idle"` while leaving `btnCloseLobby` visible (`!state.match` is false); clicking "Return to Arena" drops the user onto a dead frozen canvas.
- **Benchmark Impact:** None (web UI only).
- **Recommended Fix:** Call `if (state.audioCtx?.state === "suspended") state.audioCtx.resume();` inside `beginMatchPlayback()`/`startAudioAtZero()`; cancel `state.rafId` in `pauseMatch()` and before scheduling in `resumeMatch()` (guarding re-entrant transitions); hide `btnCloseLobby` when `state.phase === "idle"`.

### P1-18. `fly_vs_human_ui.html` Long Notes > 5,000 ms Vanish Mid-Hold, Live Scorer Drops LN Tail Miss on Early Head Miss, & Auto-Demo Drops Fast Jacks / Ignores `audioOffsetMs`
- **File & Lines:** `synapses/fly_vs_human_ui.html:1194-1241`, `1301-1329`, `1440-1484`, `1711-1722`, `1933`
- **Trace:**
  1. **>5 s LNs vanish on highway:** L1715 binary-searches `notes[mid].hit_ms < visLo - 5000`, culling any LN longer than `5,000 ms` (such as `07_planet_shaper.osu`'s `6,122 ms` LNs) while its tail is still falling!
  2. **Live HUD vs Server OD9 mismatch on early LN head miss:** L1219 allows presses in the early miss band `[-188, -151) ms` (`code === 5`). At L1235-1237, `sim.activeHoldNote[lane]` is set to `null` and `note.tailDone` stays `false`, so the live HUD **never records the paired LN tail miss** (unlike server `score_osu_4k` and `compute_detailed_judgment_timeline` L879-883), causing live accuracy and miss counts to diverge permanently from the post-match summary.
  3. **Auto-Demo fast-jack drops & `audioOffsetMs` desync:** `buildAutoDemoSchedule` sets tap release to `u = d + 44` without capping before the next note in the same lane (dropping rapid <50 ms jacks on 8★-10★ boss maps because `if (!state.humanDownKeys[ev.lane])` skips the press), and schedules `d = n.hit_ms + jit` without adding `state.audioOffsetMs` (so non-zero user audio offsets break Auto-Demo accuracy).
  4. **Stuck keys on window blur & summary badge bug:** Missing `window.addEventListener("blur", ...)` leaves `humanDownKeys[lane]` stuck `true` if the user alt-tabs while holding a key; `showSummaryModal` L1933 renders `"Optic v7"` instead of `"Legacy Optic"` when `m.optic_mode === "legacy"`.
- **Benchmark Impact:** None (web UI only; server-side `score_osu_4k` grading is unaffected).
- **Recommended Fix:** Precompute `maxLnDurMs` on match load and use `visLo - Math.max(5000, maxLnDurMs + 50)`; when `note.is_ln && code === 5` at L1235, mark `note.tailDone = true` and call `recordHumanJudgment(sim, 5, rawTMs, null)`; clamp Auto-Demo tap `u` to `< nextSameLaneDown - 5` and add `state.audioOffsetMs`; release all held keys on `window` `blur`; handle `"legacy"` in `showSummaryModal`.

### P1-19. `prepare_unified_coba_inputs(..., max_frames=0)` and `_causal_onset_filter` Crash with `IndexError` on Empty Streams
- **File & Lines:** `synapses/unified_complete_fly.py:358-365`, `409`; `synapses/complete_cns_pinnacle.py:600-608`, `644`; `synapses/complete_cns_boss_gauntlet.py:231`
- **Trace:** `_causal_onset_filter` indexes `x[0]` and all three input builders index `d4_c[0]` without guarding `len(x) == 0` / `n_frames == 0`, raising `IndexError` (and `np.median([]) -> NaN` in `unified_complete_fly.py:409`).
- **Benchmark Impact:** None (real charts have `n_frames > 0`).
- **Recommended Fix:** Early-return empty `float32` arrays when `n_frames == 0` and guard `np.median(...) if len(v_vs) else 0.0`.

---

## P2 — Minor Robustness, Telemetry Accounting & Test Suite Gaps

### P2-1. `Pinnacle139kBrain` Voltage-Bound Monitor Only Samples `m == 0` (1 of 5 Substeps)
- **File & Lines:** `synapses/complete_cns_pinnacle.py:367-369` (reported by `synapses/unified_complete_fly.py:546-547`, `584-585`, `897-898`)
- **Trace:** `v_min_t`/`v_max_t` are only updated inside `if m == 0:`, missing 80% of 1 ms integration substeps (`m = 1..4`) where transient voltage excursions can spike and reset before the next `m == 0`.
- **Benchmark Impact:** None on accuracy; weakens voltage-bound gate guarantee.
- **Recommended Fix:** Remove the `if m == 0:` guard so all 5 substeps are monitored.

### P2-2. `N_COBA_OPTIC_CELLS` Accounting Omits the 4 `v_off_snap` COBA Interneurons (`185` Reported vs `189` Simulated)
- **File & Lines:** `synapses/unified_complete_fly.py:93-96` (vs `synapses/coba_optic_lobe.py:86`, `384`, `815-835`)
- **Trace:** `185` sums `16 + 48 + 48 + 64 + 1 + 4 + 4`, omitting the 4 `v_off_snap` COBA GABAergic interneurons stepped via `_exp_euler_coba` and tracked in `g_vmin`/`g_vmax` (189 COBA optic cells total).
- **Benchmark Impact:** None (accounting metadata only).
- **Recommended Fix:** Update `N_COBA_OPTIC_CELLS` to `189` (or explicitly document the 4 `v_off_snap` interneurons alongside the `185` core optic cells).

### P2-3. `parse_osu_4k_text` Leaves `is_ln=True` with 0-Length Tail on Truncated LN Lines
- **File & Lines:** `synapses/osu_mania_fly_arena.py:349-357`
- **Trace:** If a malformed `.osu` line has `obj_type & 128` (`is_ln = True`) and `len(parts) < 6` (or empty `parts[5]`), the inner `else: is_ln = False` never runs, leaving `is_ln=True` with `t_end == t_start`.
- **Benchmark Impact:** None on valid v14 `.osu` files.
- **Recommended Fix:** Add `else: is_ln = False` to the outer `if is_ln and len(parts) >= 6 and parts[5]:`.

### P2-4. `verify_all_v2_gates_fast` Fast-Fail Schema Missing `"all_19_gates_passed"` & Hardcoded `kc_substeps_per_ms=1`
- **File & Lines:** `synapses/level5_v2_fast_trainer.py:2118-2154`, `2275-2282` (vs `2342-2350`, `2418-2426`)
- **Trace:** Early fast-fail return at L2275-2282 omits `"all_19_gates_passed"` (causing `KeyError` in callers expecting the normal schema), and `check_dn4_eff_blank_gate` hardcodes `kc_substeps_per_ms=1` instead of inheriting `cfg["kc_substeps_per_ms"]`.
- **Benchmark Impact:** None (`SUB10_MISS_GOAL_CFG` uses `kc_substeps_per_ms=1` and passes).
- **Recommended Fix:** Include `all_19_gates_passed=False` at L2276 and pass `kc_substeps_per_ms=None` in `check_dn4_eff_blank_gate`.

### P2-5. `manc_v12_vnc.py` +1 ms Gate 2 Latency Reporting Offset & Hardcoded `8.0` `Ti_ext` MN Count
- **File & Lines:** `synapses/manc_v12_vnc.py:883`, `1227`, `1243`, `1249`; `synapses/manc_embodied_fly.py:990`
- **Trace:** `_simulate_manc_vnc_compiled` defines `t_ms = step + 1`, so `dn[20, k] = 1` fires at `t_ms = 21 ms`, yet L1249 subtracts `20` (overstating latency by +1 ms vs `manc_embodied_fly.py:1195` which uses `dn1[19, k] = 1`). Also both files divide `mn_ext_hz` by hardcoded `8.0` instead of `max(1, int(np.sum(mn_role == 2)))`.
- **Benchmark Impact:** Diagnostic telemetry only (+1 ms on Gate 2).
- **Recommended Fix:** Use `dn[19, k] = 1` (or subtract `21`) and compute `n_ext = max(1, int(np.sum(mn_role == 2)))`.

### P2-6. Unguarded `None` Formatting/Casting on 0-Hit or 0-LN Charts Across Reporting Helpers
- **File & Lines:** `synapses/frontier3_embodied_hyperacuity.py:1029`, `1051-1052`, `1075`, `1095`; `synapses/osu_pinnacle.py:1365`, `1374-1375`, `1384-1386`, `1393-1395`, `1435`, `1447`; `synapses/global_da_pinnacle.py:1926`, `1935`, `1978`, `1996`, `2018`; `synapses/complete_cns_boss_gauntlet.py:178-180`
- **Trace:** Nullable metrics (`ln_hold_coverage`, `ln_tail_median_ms`, `median_abs_dt_ms`, `mean_dt_ms`, `concurrent_ln_retention`) are formatted with `{v:.2f}` or cast via `float(...)` without `None` guards -> `TypeError` on tap-only or 0-hit charts. Also `frontier3_embodied_hyperacuity.py:1029` unconditionally prints `(matching Phase 8's 6.0 nS calibration!)` even when `opt_g == 7.5` (producing the contradictory line in `results/frontier3-embodied-hyperacuity-001/README.md:12`).
- **Benchmark Impact:** None on JSON scores; cosmetic text contradiction in archived Frontier 3 README.
- **Recommended Fix:** Use a shared `None`-safe formatter (`"—"`) and condition the `6.0 nS` parenthetical on `abs(opt_g - 6.0) < 1e-6`.

### P2-7. Hardcoded User Scratch Path, Hardcoded `.to("cuda")`, and Boss Gauntlet Resume Metadata Drift
- **File & Lines:** `synapses/osu_pinnacle.py:147-149`; `synapses/global_da_pinnacle.py:828-830`; `synapses/complete_cns_boss_gauntlet.py:673`, `871`, `879`
- **Trace:** `osu_pinnacle.py` hardcodes `C:\Users\spaceseal\.gemini\antigravity\brain\...\scratch`; `global_da_pinnacle.py:828-830` hardcodes `.to("cuda")`; `complete_cns_boss_gauntlet.py` overwrites `total_wall_s` with only the resumed process's runtime and hardcodes `"7-Boss Mean / Pooled Total"` even on `--maps` subset runs.
- **Benchmark Impact:** None.
- **Recommended Fix:** Use repo-relative `.cache/osu-pinnacle-scratch`, pass `device`, sum per-map wall times on resume, and interpolate `agg['n_maps']`.

### P2-8. `0%` Test Coverage on `complete_cns_boss_gauntlet.py` & Missing Unit Tests for `GlobalDa139kBrain` / `Pinnacle139kBrain` Plasticity / Uncached Hyperacuity
- **File & Lines:**
  - Missing: `tests/test_complete_cns_boss_gauntlet.py` (does not exist)
  - `tests/test_global_da_pinnacle.py`: never instantiates or tests `GlobalDa139kBrain`
  - `tests/test_complete_cns_pinnacle.py`: never tests `learn=True` or `reset_membrane=False`
  - `tests/test_unified_complete_fly.py:42-60`: computes both `sp_s` and `sp_l` without asserting `np.array_equal(sp_s, sp_l[:1000])`
  - `tests/test_frontier3_embodied_hyperacuity.py:141-145, 177-186`: only tests pre-cached hyperacuity path (`cached is True`) and `g6.0` (never uncached `cache_dir=None` or `optimal_compliant_gain_ns`)
  - `tests/test_osu_optic_lobe_v7.py:40`: never tests `get_boxeye("cpu")`
- **Benchmark Impact:** None directly; allowed P0-1, P0-2, P0-5, P0-6, P0-7, P0-8, P0-10, P1-1, and P1-6 to slip past CI.
- **Recommended Fix:** Add targeted CPU-safe regression tests for each missing path and every P0/P1 bug fixed in the upcoming fix pass.

### P2-9. Unguarded GPU Tests, Flaky Wall-Clock Assertions & Brittle Directory Equality in Test Suite
- **File & Lines:**
  - Unguarded GPU tests (crash when `CUDA_VISIBLE_DEVICES="-1"`): `tests/test_osu_mania_fly_arena.py:182-267`, `tests/test_osu_pinnacle.py:98-100`, `tests/test_level5_v2_fast_trainer.py:141`, `237`, `tests/test_phase7_vnc_extensor_and_manc_hold.py:114-115`, `165-166`, `246`
  - Mid-test skips / silent GPU bypasses: `tests/test_level5_v2_fast_engine.py:93-94`, `205`, `234`
  - Hardware-dependent wall-clock assertions: `tests/test_level5_v2_fast_trainer.py:103-105` (`< 5.0 ms`), `212` (`< 10.0 s`)
  - Brittle directory equality: `tests/test_osu_pinnacle.py:131` (`actual_files == expected_files`)
  - Unchecked git-ignored local stream files: `tests/test_level5_v2_fast_trainer.py:49-57`, `61-62`, `241-257`
- **Benchmark Impact:** None on benchmarks; causes environment-dependent test failures.
- **Recommended Fix:** Mark GPU-only tests with `@pytest.mark.skipif(not torch.cuda.is_available(), ...)`, split CPU/GPU test functions cleanly, gate strict latency assertions behind an opt-in env flag, check `expected_files.issubset(actual_files)`, and skip cleanly when optional local `.osu`/stream caches are absent.

### P2-10. Hardcoded `* 8` Sample-Rate Multiplier in `synthesize_chart_audio_1ms`
- **File & Lines:** `synapses/osu_mania_fly_arena.py:610`, `626`, `641`
- **Trace:** L610 computes `SAMPLE_RATE // 1000` (`8` for 8 kHz), while L626 and L641 hardcode `t_i * 8`. Currently consistent (`SAMPLE_RATE == 8000`), but would silently misalign or overflow if `SAMPLE_RATE` ever changes.
- **Benchmark Impact:** None.
- **Recommended Fix:** Bind `spms = SAMPLE_RATE // 1000` and use `t_i * spms` on L626 and L641.

---

## Verified Clean Invariants (No Bugs Found)

- **Pure 1-Channel `global_da` Credit Isolation (`level5_v2_cuda_sram.py`, `level5_v2_fast_engine.py`, `global_da_pinnacle.py:1321-1500`):** Verified zero per-lane DA leakage — strictly 1 global PAM/PPL1 pool in Level 5 (`n_active_pools = 1`) and uniform mean pooling + scalar broadcast across all 4 channels in `GlobalDa139kBrain`.
- **`GlobalDa139kBrain` CUDA Graph vs Eager Parity:** Verified bit-exact DN spikes and `0.0` max weight diff across all 8 plastic weight tensors with `learn=True` and active VPN/audio/US inputs.
- **`MancEmbodiedBody.reset()` (`manc_embodied_fly.py:583-672`):** Verified bit-exact reset across MuJoCo `mj_data`, membrane/synaptic states, all 7 delay ring buffers, STP `u/x`, Ca/force, FeCO sensors, descending tonic states, switch arrays, and telemetry accumulators.
- **`osu_optic_lobe_v7.py` & `coba_optic_lobe.py` Temporal Causality (`dt_ms = 5.0`):** Strictly causal with zero future-frame peeking and no cross-episode state aliasing.
- **Core `score_osu_4k` & `LANE_TO_KEY = (2, 0, 3, 1)` Alignment (`osu_mania_fly_arena.py`, `fly_vs_human_match.py`):** Verified bit-exact server-side parity between `score_osu_4k` and `compute_detailed_judgment_timeline`, and exact `LANE_TO_KEY` mapping across visual rendering, brain keys, MANC legs, and human scoring.
- **Boss Gauntlet Seeds & MANC MN Accounting (`complete_cns_boss_gauntlet.py`):** All 7 boss slugs hash to distinct deterministic seeds (`8508, 8506, 8504, 8545, 8520, 8577, 8526`), and `sum(mn_spikes_by_leg) + mn_ext_spikes` does not double-count `mn_role == 2`.

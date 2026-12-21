"""Fast Trainer v3 (`level5-v2-fast-trainer-001`): Hardware & Infrastructure Acceleration over `Level5V2CudaSRAM`.

Pure infrastructure acceleration layer with ZERO changes to any biological equations:
  1. **`Level5V2SharedStreamGPU` & `OsuGpuStreamBank` (Shared-Stream VRAM Broadcast Engine):**
     Derives a clean NVRTC CUDA kernel from `level5_v2_cuda_sram._V2_SRAM_CUDA_BODY` with
     explicit `shared_kc_aud` and `shared_dn_tonic` flags so all `B = 1..64` blocks read
     a single L2-cached copy of `(kc_l, kc_r, aud)` (and optionally `(dn4, tonic4)`) at
     stride `0` across batch `b`. Eliminates up to 98.7%–100% of duplicate stream VRAM
     and H2D PCIe uploads, keeps all 7 maps x 4 anchor speeds (`~1.62 GB` total) resident
     in RTX 3080 VRAM, and executes TDR-safe `CUDAGraph` chunks (`chunk_frames = 1000`,
     `max_chunk_replay_s < 0.5 s` even at `B = 64`).
  2. **Numba `@njit`-Accelerated Causal Lamina Filters & Batched Rest Consolidation:**
     Single-pass `float32` `@njit(cache=True)` implementations (`fast_causal_ema`,
     `fast_mi1_on`, `fast_asym_l3_sustain`, `fast_compute_dn4_eff`, `fast_compute_tonic4_eff`)
     plus `batch_rest_consolidation` matching CPU references bit-for-bit / `< 1e-6`.
  3. **Fast-Fail + Multi-Core Parallel `verify_all_v2_gates_fast`:**
     Screens `v2_coupled_zero_spontaneous` first for rapid `< 3 s` rejection of broken
     configs (`fast_fail=True`), then runs remaining gates concurrently via
     `ProcessPoolExecutor(max_workers=6)` (with optional `dn4_eff` blank/steady/ramp and
     `tonic4` gates in parallel), plus `verify_candidates_parallel` for batch screening.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any, Sequence

from numba import njit, prange
import numpy as np
import torch

from .bio_fly_bilateral import RIGHT_MBON_TAU_CONS_S
from .coba_spiking_vpn import CC_E_L
from .deep_mb_biochem import MOLECULAR_PARAMS
from .level5_embodied_closed_loop import _init_weights_and_homeo
from .level5_unified_bio import AB_TAU_CONS_S, COBA_VNC_PARAMS, init_coba_vnc_state
from .level5_v2_cuda_sram import _V2_SRAM_CUDA_BODY
from .level5_v2_fast_engine import (
    OD9_UTILITY_6,
    OD9_WINDOWS_5,
    _AB_MBON_POL_F32,
    _AB_MBON_TO_DN_I32,
    _COFF_F32,
    _COFF_F32_NAMES,
    _COFF_I32,
    _COFF_I32_NAMES,
    _DACC_OFF,
    _FCFG_OFF,
    _FCFG_STRIDE,
    _FSTATE_OFF,
    _FSTATE_STRIDE,
    _ICFG_OFF,
    _ICFG_STRIDE,
    _ISTATE_OFF,
    _ISTATE_STRIDE,
    _LEFT_MBON_POL_F32,
    _LEFT_MBON_TO_DN_I32,
    _MAX_AUD_GPU,
    _MAX_COL_GPU,
    _MAX_DAN_POOL_GPU,
    _MAX_FB_GPU,
    _MAX_IN_GPU,
    _NECK_LEN_GPU,
    _NMJ_LEN_GPU,
    _N_EA_GPU,
    _N_EL_GPU,
    _N_ER_GPU,
    _RIGHT_MBON_POL_F32,
    _SPCNT_OFF,
    _SPCNT_STRIDE,
    _build_cuda_defines,
    _get_aud_band_1ms,
    _match_targets_ln_ends,
    _pack_episode_fcfg_icfg,
    _pack_sparse_kc_weights,
    _unpack_sparse_kc_weights,
    prepare_fast_connectomes,
    run_v2_fast_cpu,
)
from .level5_v2_unified import (
    DEFAULT_V2_UNIFIED_CFG,
    load_v2_connectomes,
    verify_cx_pfl3_gates,
    verify_dan_no_gates,
    verify_gate1_coba_vnc_motor,
    verify_gate3_real_3d_keycap_actuation,
    verify_gate3_rutabaga_and_order,
    verify_gate4_dunce_pde,
    verify_gate5_dpm_5ht_and_ab_ltm,
    verify_gate6_fbn_smp_dan_feedback,
    verify_gate7_lal_ps_competition,
    verify_gate_423kc_ion_gap_stability,
    verify_gate_cacophony_ca,
    verify_gate_gap_junctions,
    verify_gate_shaker_ia,
    verify_v2_chunk5ms_vs_1ms_equivalence,
    verify_v2_coupled_zero_spontaneous,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S
from .osu_lamina_miss_goal import load_pool_streams_cached
from .osu_mania_fly_arena import OsuChart, parse_osu_4k, synthesize_chart_audio_1ms
from .osu_user_pool_champion import verify_champion_tonic_gates
from .osu_user_pool_multispeed import ANCHOR_SPEEDS, load_cached_speed_stream
from .osu_user_pool_trainer import POOL_DIR, STREAMS_S28_DIR
from .vnc_motor import verify_switch_events


# ---------------------------------------------------------------------------
# 1. Numba @njit-Accelerated Causal Lamina Filters & Batched Rest
# ---------------------------------------------------------------------------

@njit(cache=True)
def _fast_causal_ema_2d(x: np.ndarray, tau_ms: float, dt_ms: float) -> np.ndarray:
    n_frames, n_lanes = x.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    if tau_ms <= 0.0:
        for f in range(n_frames):
            for k in range(n_lanes):
                out[f, k] = np.float32(x[f, k])
        return out
    q = float(np.exp(-dt_ms / tau_ms))
    one_m_q = 1.0 - q
    state = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            s = q * state[k] + one_m_q * float(np.float32(x[f, k]))
            state[k] = s
            out[f, k] = np.float32(s)
    return out


def fast_causal_ema(x: np.ndarray, tau_ms: float, dt_ms: float = 5.0) -> np.ndarray:
    """Strictly causal exponential moving average over `(T, 4)` visual stream (`5 ms` frames)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return _fast_causal_ema_2d(arr, float(tau_ms), float(dt_ms))


@njit(cache=True)
def _fast_mi1_on_2d(tonic4: np.ndarray, tau_mi1_ms: float, dt_ms: float) -> np.ndarray:
    n_frames, n_lanes = tonic4.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    if tau_mi1_ms <= 0.0:
        for f in range(n_frames):
            for k in range(n_lanes):
                out[f, k] = np.float32(0.0)
        return out
    q = float(np.exp(-dt_ms / tau_mi1_ms))
    one_m_q = 1.0 - q
    state = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            t32 = np.float32(tonic4[f, k])
            s = q * state[k] + one_m_q * float(t32)
            state[k] = s
            diff = t32 - np.float32(s)
            out[f, k] = diff if diff > np.float32(0.0) else np.float32(0.0)
    return out


def fast_mi1_on(tonic4: np.ndarray, tau_mi1_ms: float = 25.0, dt_ms: float = 5.0) -> np.ndarray:
    """Single-pass `@njit` `L1 -> Mi1/Tm3` band-pass ON-transient (`ReLU(tonic4 - causal_ema)`)."""
    arr = np.ascontiguousarray(tonic4, dtype=np.float32)
    return _fast_mi1_on_2d(arr, float(tau_mi1_ms), float(dt_ms))


@njit(cache=True)
def _fast_asym_l3_sustain_2d(
    tonic4: np.ndarray,
    tau_rise_ms: float,
    tau_fall_ms: float,
    off_gain: float,
    tau_off_ms: float,
    dt_ms: float,
) -> np.ndarray:
    n_frames, n_lanes = tonic4.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    q_rise = float(np.exp(-dt_ms / tau_rise_ms)) if tau_rise_ms > 0.0 else 0.0
    q_fall = float(np.exp(-dt_ms / tau_fall_ms)) if tau_fall_ms > 0.0 else 0.0
    q_off = float(np.exp(-dt_ms / tau_off_ms)) if tau_off_ms > 0.0 else 0.0
    one_m_qr = 1.0 - q_rise
    one_m_qf = 1.0 - q_fall
    one_m_qo = 1.0 - q_off

    st = np.zeros(n_lanes, dtype=np.float64)
    eo = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            xk = float(np.float32(tonic4[f, k]))
            if xk >= st[k]:
                st[k] = q_rise * st[k] + one_m_qr * xk
            else:
                st[k] = q_fall * st[k] + one_m_qf * xk
            eo[k] = q_off * eo[k] + one_m_qo * xk
            off_l2 = eo[k] - xk
            if off_l2 < 0.0:
                off_l2 = 0.0
            val = st[k] - off_gain * off_l2
            if val < 0.0:
                val = 0.0
            out[f, k] = np.float32(val)
    return out


def fast_asym_l3_sustain(
    tonic4: np.ndarray,
    tau_rise_ms: float = 38.0,
    tau_fall_ms: float = 8.0,
    off_gain: float = 1.5,
    tau_off_ms: float = 12.0,
    dt_ms: float = 5.0,
) -> np.ndarray:
    """Strictly causal `@njit` `L3 -> Tm9` slow-rise/fast-fall sustain + `L2 -> Tm1/Tm2` OFF-release."""
    arr = np.ascontiguousarray(tonic4, dtype=np.float32)
    return _fast_asym_l3_sustain_2d(
        arr,
        float(tau_rise_ms),
        float(tau_fall_ms),
        float(off_gain),
        float(tau_off_ms),
        float(dt_ms),
    )


@njit(cache=True)
def _fast_compute_dn4_eff_2d(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    dn4_w: float,
    l1_w: float,
    tau_mi1_ms: float,
    dt_ms: float,
) -> np.ndarray:
    n_frames, n_lanes = dn4.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    dw32 = np.float32(dn4_w)
    lw32 = np.float32(l1_w)
    if tau_mi1_ms <= 0.0:
        for f in range(n_frames):
            for k in range(n_lanes):
                out[f, k] = dw32 * np.float32(dn4[f, k])
        return out
    q = float(np.exp(-dt_ms / tau_mi1_ms))
    one_m_q = 1.0 - q
    state = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            t32 = np.float32(tonic4[f, k])
            s = q * state[k] + one_m_q * float(t32)
            state[k] = s
            diff = t32 - np.float32(s)
            mi1 = diff if diff > np.float32(0.0) else np.float32(0.0)
            out[f, k] = dw32 * np.float32(dn4[f, k]) - lw32 * mi1
    return out


def fast_compute_dn4_eff(
    dn4: np.ndarray,
    tonic4: np.ndarray,
    dn4_w: float,
    l1_w: float,
    tau_mi1_ms: float = 25.0,
    dt_ms: float = 5.0,
) -> np.ndarray:
    """Single-pass `@njit` two-channel lamina drive (`dn4_w * dn4 - l1_w * mi1_on`)."""
    d_arr = np.ascontiguousarray(dn4, dtype=np.float32)
    t_arr = np.ascontiguousarray(tonic4, dtype=np.float32)
    return _fast_compute_dn4_eff_2d(
        d_arr, t_arr, float(dn4_w), float(l1_w), float(tau_mi1_ms), float(dt_ms)
    )


@njit(cache=True)
def _fast_tonic4_off_2d(
    tonic4: np.ndarray, off_gain: float, tau_off_ms: float, dt_ms: float
) -> np.ndarray:
    n_frames, n_lanes = tonic4.shape
    out = np.empty((n_frames, n_lanes), dtype=np.float32)
    og32 = np.float32(off_gain)
    if off_gain <= 0.0:
        for f in range(n_frames):
            for k in range(n_lanes):
                out[f, k] = np.float32(tonic4[f, k])
        return out
    q = float(np.exp(-dt_ms / tau_off_ms)) if tau_off_ms > 0.0 else 0.0
    one_m_q = 1.0 - q
    state = np.zeros(n_lanes, dtype=np.float64)
    for f in range(n_frames):
        for k in range(n_lanes):
            t32 = np.float32(tonic4[f, k])
            s = q * state[k] + one_m_q * float(t32)
            state[k] = s
            off_l2 = np.float32(s) - t32
            if off_l2 < np.float32(0.0):
                off_l2 = np.float32(0.0)
            val = t32 - og32 * off_l2
            out[f, k] = val if val > np.float32(0.0) else np.float32(0.0)
    return out


def fast_compute_tonic4_eff(
    tonic4: np.ndarray,
    *,
    tau_rise_ms: float = 38.0,
    tau_fall_ms: float = 8.0,
    off_gain: float = 1.5,
    tau_off_ms: float = 12.0,
    dt_ms: float = 5.0,
    asym: bool = True,
) -> np.ndarray:
    """Single-pass `@njit` `tonic4_eff` (`asym=True`: Phase 5 `asym_l3_sustain`; `asym=False`: OFF-release)."""
    arr = np.ascontiguousarray(tonic4, dtype=np.float32)
    if asym:
        return _fast_asym_l3_sustain_2d(
            arr,
            float(tau_rise_ms),
            float(tau_fall_ms),
            float(off_gain),
            float(tau_off_ms),
            float(dt_ms),
        )
    return _fast_tonic4_off_2d(arr, float(off_gain), float(tau_off_ms), float(dt_ms))


@njit(parallel=True, cache=True)
def _evolve_rest_batch_flat(
    wf: np.ndarray,
    ws: np.ndarray,
    qc_mat: np.ndarray,
    hom_vec: np.ndarray,
    anc_vec: np.ndarray,
    w_mid: float,
    w_max: float,
    dt: float,
    n_steps: int,
    mask: np.ndarray,
    has_mask: bool,
) -> None:
    """Evolve `(B, M, U)` `(w_fast, w_slow)` tensors in parallel over `B x M`."""
    B, M, U = wf.shape
    total_bm = B * M
    for bm in prange(total_bm):
        b = bm // M
        m = bm % M
        qc = qc_mat[b, m]
        one_m_qc = 1.0 - qc
        hom = hom_vec[b]
        anc = anc_vec[b]
        for u in range(U):
            wfi = wf[b, m, u]
            wsi = ws[b, m, u]
            for _ in range(n_steps):
                wfi = wfi + dt * (hom * (w_mid - wfi) + anc * (wsi - wfi))
                if wfi < 0.0:
                    wfi = 0.0
                elif wfi > w_max:
                    wfi = w_max
                wsi = qc * wsi + one_m_qc * wfi
            if has_mask:
                mk = mask[m, u]
                wf[b, m, u] = wfi * mk
                ws[b, m, u] = wsi * mk
            else:
                wf[b, m, u] = wfi
                ws[b, m, u] = wsi


def batch_rest_consolidation(
    states: Sequence[tuple[np.ndarray, ...]],
    bconn: dict,
    uconn: dict,
    cfgs: dict | Sequence[dict],
    *,
    rest_s: float = 120.0,
    dpm_5ht_rest: float = 0.55,
    rest_anchor_scale: float = 0.80,
    rest_homeo_scale: float = 1.0,
    is_global: bool = False,
) -> list[tuple[np.ndarray, ...]]:
    """Numba-parallelized batched equivalent of `rest_consolidation_step` across `B` arms."""
    B = len(states)
    if B == 0:
        return []
    cfg_list = [cfgs] * B if isinstance(cfgs, dict) else list(cfgs)
    if len(cfg_list) != B:
        raise ValueError(f"Expected {B} configs, got {len(cfg_list)}")

    cfg0 = cfg_list[0]
    w_max = float(cfg0["w_max"])
    w_mid = 0.5 * w_max
    n_steps = max(1, int(round(float(rest_s) / 0.05)))
    dt = float(rest_s) / float(n_steps)

    hom_vec = np.empty(B, dtype=np.float64)
    anc_g_vec = np.empty(B, dtype=np.float64)
    anc_ab_vec = np.empty(B, dtype=np.float64)
    g5_vec = np.empty(B, dtype=np.float64)

    for b, c in enumerate(cfg_list):
        if float(c["w_max"]) != w_max:
            raise ValueError("batch_rest_consolidation requires uniform w_max across batch")
        k_5ht = float(c["k_5ht"])
        leak = float(c["dpm_cons_leak"])
        g5_vec[b] = leak + (1.0 - leak) * (
            dpm_5ht_rest / (dpm_5ht_rest + k_5ht) if dpm_5ht_rest > 0.0 else 0.0
        )
        anc_g_vec[b] = (
            float(c["gda_ltm_anchor_rate"]) if is_global else float(c["ltm_anchor_rate"])
        ) * float(rest_anchor_scale)
        anc_ab_vec[b] = float(c["ltm_anchor_rate_ab"]) * float(rest_anchor_scale)
        hom_vec[b] = (
            float(c["gda_homeo_rate"]) if is_global else float(c["homeo_rate"])
        ) * float(rest_homeo_scale)

    tau_l = np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64)
    tau_r = np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64)
    tau_a = np.asarray(AB_TAU_CONS_S, dtype=np.float64)
    qc_l = np.exp(-dt * g5_vec[:, None] / tau_l[None, :])
    qc_r = np.exp(-dt * g5_vec[:, None] / tau_r[None, :])
    qc_a = np.exp(-dt * g5_vec[:, None] / tau_a[None, :])

    bin_l = np.asarray(bconn["bin_l"], dtype=np.float64)
    bin_r = np.asarray(bconn["bin_r"], dtype=np.float64)
    bin_ab = np.asarray(uconn["bin_ab"], dtype=np.float64)
    dummy_mask = np.empty((1, 1), dtype=np.float64)

    n_fields = len(states[0])
    stacked = [
        np.stack([np.asarray(st[i], dtype=np.float64) for st in states], axis=0).copy()
        for i in range(n_fields)
    ]

    pairs = [
        (0, 2, qc_l, anc_g_vec, bin_l, True),
        (1, 3, qc_l, anc_g_vec, bin_l, True),
        (4, 6, qc_r, anc_g_vec, bin_r, True),
        (5, 7, qc_r, anc_g_vec, bin_r, True),
        (8, 10, qc_a, anc_ab_vec, bin_ab, True),
        (9, 11, qc_a, anc_ab_vec, bin_ab, True),
        (12, 14, qc_l, anc_g_vec, dummy_mask, False),
        (13, 15, qc_l, anc_g_vec, dummy_mask, False),
        (16, 18, qc_r, anc_g_vec, dummy_mask, False),
        (17, 19, qc_r, anc_g_vec, dummy_mask, False),
        (20, 22, qc_a, anc_ab_vec, dummy_mask, False),
        (21, 23, qc_a, anc_ab_vec, dummy_mask, False),
    ]
    for idx_f, idx_s, qc_m, anc_v, mask, has_m in pairs:
        _evolve_rest_batch_flat(
            stacked[idx_f],
            stacked[idx_s],
            qc_m,
            hom_vec,
            anc_v,
            w_mid,
            w_max,
            dt,
            n_steps,
            mask,
            has_m,
        )

    return [tuple(stacked[i][b].copy() for i in range(n_fields)) for b in range(B)]


# ---------------------------------------------------------------------------
# 2. Shared-Stream NVRTC CUDA Kernel & `Level5V2SharedStreamGPU`
# ---------------------------------------------------------------------------

def _build_shared_stream_cuda_body() -> str:
    """Derive shared-stream kernel source from `_V2_SRAM_CUDA_BODY` without editing `level5_v2_cuda_sram.py`."""
    src = _V2_SRAM_CUDA_BODY
    replacements = [
        (
            "__global__ __launch_bounds__(512, 1) void v2_sram_chunk_kernel(",
            "__global__ __launch_bounds__(512, 1) void v2_sram_shared_chunk_kernel(",
        ),
        (
            "    const int* __restrict__ chunk_meta,\n    int max_t_flat\n) {",
            "    const int* __restrict__ chunk_meta,\n    int max_t_flat,\n"
            "    int shared_kc_aud,\n    int shared_dn_tonic\n) {",
        ),
        (
            "        const size_t in_idx = (size_t)b * in_stride + (size_t)(in_frame_base + cf);",
            "        const size_t in_idx = (size_t)b * in_stride + (size_t)(in_frame_base + cf);\n"
            "        const size_t in_idx_ka = shared_kc_aud ? (size_t)(in_frame_base + cf) : in_idx;\n"
            "        const size_t in_idx_dt = shared_dn_tonic ? (size_t)(in_frame_base + cf) : in_idx;",
        ),
        (
            "                xi = tid < 147\n"
            "                    ? in_kc_l[in_idx * 147 + tid]\n"
            "                    : in_kc_r[in_idx * 148 + (tid - 147)];",
            "                xi = tid < 147\n"
            "                    ? in_kc_l[in_idx_ka * 147 + tid]\n"
            "                    : in_kc_r[in_idx_ka * 148 + (tid - 147)];",
        ),
        (
            "                float tk = in_tonic4[in_idx * 4 + k];",
            "                float tk = in_tonic4[in_idx_dt * 4 + k];",
        ),
        (
            "            float rk = visual_off ? 0.0f : in_dn4[in_idx * 4 + k];",
            "            float rk = visual_off ? 0.0f : in_dn4[in_idx_dt * 4 + k];",
        ),
        (
            "                    int ms_idx = (in_frame_base + cf) * 5 + s_i;\n"
            "                    float xa = in_aud[((size_t)b * in_stride * 5 + ms_idx) * 6 + (ua % 6)];",
            "                    int ms_idx = (in_frame_base + cf) * 5 + s_i;\n"
            "                    size_t aud_base = shared_kc_aud ? (size_t)ms_idx : ((size_t)b * in_stride * 5 + (size_t)ms_idx);\n"
            "                    float xa = in_aud[aud_base * 6 + (ua % 6)];",
        ),
    ]
    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f"Expected CUDA source snippet not found for shared-stream transform: {old!r}")
        src = src.replace(old, new, 1)
    return src


@lru_cache(maxsize=2)
def _compile_v2_shared_sram_cuda_kernel():
    body = _build_shared_stream_cuda_body()
    helpers, kernel_src = body.split('extern "C"', 1)
    n_coff = len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES)
    return torch.cuda._compile_kernel(
        'extern "C"' + kernel_src,
        "v2_sram_shared_chunk_kernel",
        header_code=_build_cuda_defines() + f"#define N_COFF {n_coff}\n" + helpers,
        nvcc_options=["--use_fast_math"],
    )


class Level5V2SharedStreamGPU:
    """Shared-Stream VRAM Broadcast RTX 3080 CUDA engine (`B = 1..64`) with zero equation changes.

    When `shared_kc_aud == 1`, all `B` blocks read the exact same L2-cached copy of
    `(kc_l, kc_r, aud)` in VRAM with stride `0` across batch `b`.
    When `shared_dn_tonic == 1`, all `B` blocks also read a single shared copy of
    `(dn4, tonic4)` with stride `0` across `b`.
    """

    def __init__(
        self,
        batch_size: int,
        connectomes=None,
        fast_conn: dict[str, Any] | None = None,
        *,
        chunk_frames: int = 1000,
        steps_per_launch: int | None = None,
        vram_budget_mb: int = 6144,
        device: str = "cuda",
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for Level5V2SharedStreamGPU")
        self.B = int(batch_size)
        self.chunk_frames = int(chunk_frames)
        self.steps_per_launch = int(chunk_frames) if steps_per_launch is None else int(steps_per_launch)
        self.vram_budget_bytes = int(vram_budget_mb) * 1024 * 1024
        self.device = torch.device(device)
        self.fast_conn = fast_conn if fast_conn is not None else prepare_fast_connectomes(connectomes)
        fc = self.fast_conn
        assert fc["n_fb"] <= _MAX_FB_GPU and fc["n_col"] <= _MAX_COL_GPU and fc["n_in"] <= _MAX_IN_GPU

        self._edge_kd_l = _LEFT_MBON_TO_DN_I32[fc["edge_m_l"]].astype(np.int32)
        self._edge_kd_a = _AB_MBON_TO_DN_I32[fc["edge_m_a"]].astype(np.int32)
        m17_pol = np.concatenate([_LEFT_MBON_POL_F32, _RIGHT_MBON_POL_F32, _AB_MBON_POL_F32]).astype(np.float32)

        i32_map = {
            "mptr_l": fc["mptr_l"], "edge_u_l": fc["edge_u_l"], "edge_m_l": fc["edge_m_l"], "edge_kd_l": self._edge_kd_l,
            "mptr_r": fc["mptr_r"], "edge_u_r": fc["edge_u_r"], "edge_m_r": fc["edge_m_r"],
            "mptr_a": fc["mptr_a"], "edge_u_a": fc["edge_u_a"], "edge_m_a": fc["edge_m_a"], "edge_kd_a": self._edge_kd_a,
            "kcgd_in_p": fc["kcgd_in_p"], "kcgd_in_i": fc["kcgd_in_i"],
            "kcabp_in_p": fc["kcabp_in_p"], "kcabp_in_i": fc["kcabp_in_i"],
            "gap_g_p": fc["gap_g_p"], "gap_g_i": fc["gap_g_i"],
            "gap_a_p": fc["gap_a_p"], "gap_a_i": fc["gap_a_i"],
            "m17_m17_in_p": fc["m17_m17_in_p"], "m17_m17_in_i": fc["m17_m17_in_i"],
            "m17_fbn6_in_p": fc["m17_fbn6_in_p"], "m17_fbn6_in_i": fc["m17_fbn6_in_i"],
            "fbn8_fbn6_in_p": fc["fbn8_fbn6_in_p"], "fbn8_fbn6_in_i": fc["fbn8_fbn6_in_i"],
            "m17_fb_in_p": fc["m17_fb_in_p"], "m17_fb_in_i": fc["m17_fb_in_i"],
            "fb_col_in_p": fc["fb_col_in_p"], "fb_col_in_i": fc["fb_col_in_i"],
            "col_col_in_p": fc["col_col_in_p"], "col_col_in_i": fc["col_col_in_i"],
            "col_p3_in_p": fc["col_p3_in_p"], "col_p3_in_i": fc["col_p3_in_i"],
            "fb_p3_in_p": fc["fb_p3_in_p"], "fb_p3_in_i": fc["fb_p3_in_i"],
            "p3_p3_in_p": fc["p3_p3_in_p"], "p3_p3_in_i": fc["p3_p3_in_i"],
            "p3_dn6_in_p": fc["p3_dn6_in_p"], "p3_dn6_in_i": fc["p3_dn6_in_i"],
            "p3_lal18_in_p": fc["p3_lal18_in_p"], "p3_lal18_in_i": fc["p3_lal18_in_i"],
            "lal_dn_in_p": fc["lal_dn_in_p"], "lal_dn_in_i": fc["lal_dn_in_i"],
            "lal_mb_in_p": fc["lal_mb_in_p"], "lal_mb_in_i": fc["lal_mb_in_i"],
            "lal_in_in_p": fc["lal_in_in_p"], "lal_in_in_i": fc["lal_in_in_i"],
            "lal_in_dn_p": fc["lal_in_dn_p"], "lal_in_dn_i": fc["lal_in_dn_i"],
        }
        f32_map = {
            "edge_dend_l": fc["edge_dend_l"], "edge_dend_r": fc["edge_dend_r"], "edge_dend_a": fc["edge_dend_a"],
            "w_shared_kcabp": fc["w_shared_kcabp"], "kcgd_in_w": fc["kcgd_in_w"], "kcabp_in_w": fc["kcabp_in_w"],
            "gap_g_w": fc["gap_g_w"], "gap_a_w": fc["gap_a_w"],
            "kcgd_to_dpm_w0": fc["kcgd_to_dpm_w0"], "kcgd_to_dpm_w1": fc["kcgd_to_dpm_w1"],
            "dpm_to_kcgd_w0": fc["dpm_to_kcgd_w0"], "dpm_to_kcgd_w1": fc["dpm_to_kcgd_w1"],
            "kcabp_to_dpm_w0": fc["kcabp_to_dpm_w0"], "kcabp_to_dpm_w1": fc["kcabp_to_dpm_w1"],
            "dpm_to_kcabp_w0": fc["dpm_to_kcabp_w0"], "dpm_to_kcabp_w1": fc["dpm_to_kcabp_w1"],
            "kcgd_dan_ppl1": fc["kcgd_dan_ppl1"], "kcgd_dan_pam": fc["kcgd_dan_pam"],
            "kcabp_dan_ppl1": fc["kcabp_dan_ppl1"], "kcabp_dan_pam": fc["kcabp_dan_pam"],
            "m17_m17_in_w": fc["m17_m17_in_w"], "m17_fbn6_in_w": fc["m17_fbn6_in_w"], "fbn8_fbn6_in_w": fc["fbn8_fbn6_in_w"],
            "fbn8_dan_pam": fc["fbn8_dan_pam"], "fbn8_dan_ppl1": fc["fbn8_dan_ppl1"],
            "m17_pam_w": fc["m17_pam_w"], "m17_ppl1_w": fc["m17_ppl1_w"],
            "m17_fb_in_w": fc["m17_fb_in_w"], "fb_col_in_w": fc["fb_col_in_w"], "col_col_in_w": fc["col_col_in_w"],
            "col_p3_in_w": fc["col_p3_in_w"], "fb_p3_in_w": fc["fb_p3_in_w"], "p3_p3_in_w": fc["p3_p3_in_w"],
            "p3_dn6_in_w": fc["p3_dn6_in_w"], "p3_lal18_in_w": fc["p3_lal18_in_w"],
            "lal_dn_in_w": fc["lal_dn_in_w"], "lal_mb_in_w": fc["lal_mb_in_w"],
            "lal_in_in_w": fc["lal_in_in_w"], "lal_in_dn_w": fc["lal_in_dn_w"],
            "lal_rl_in": fc["lal_rl_in"].reshape(-1), "lal_dn_dn": fc["lal_dn_dn"].reshape(-1),
            "m17_pol": m17_pol,
        }

        i32_parts, f32_parts = [], []
        coff = np.zeros(len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES), dtype=np.int32)
        cur = 0
        for name in _COFF_I32_NAMES:
            arr = np.ascontiguousarray(i32_map[name], dtype=np.int32).reshape(-1)
            coff[_COFF_I32[name]] = cur
            i32_parts.append(arr)
            cur += len(arr)
        cur = 0
        for name in _COFF_F32_NAMES:
            arr = np.ascontiguousarray(f32_map[name], dtype=np.float32).reshape(-1)
            coff[_COFF_F32[name]] = cur
            f32_parts.append(arr)
            cur += len(arr)

        self.d_ci32 = torch.from_numpy(np.concatenate(i32_parts)).to(self.device)
        self.d_cf32 = torch.from_numpy(np.concatenate(f32_parts)).to(self.device)
        self.d_coff = torch.from_numpy(coff).to(self.device)

        B, C = self.B, self.chunk_frames
        self.d_fstate = torch.zeros((B, _FSTATE_STRIDE), dtype=torch.float32, device=self.device)
        self.d_istate = torch.zeros((B, _ISTATE_STRIDE), dtype=torch.int32, device=self.device)
        self.d_dacc = torch.zeros((B, 7), dtype=torch.float64, device=self.device)
        self.d_spcnt = torch.zeros((B, _SPCNT_STRIDE), dtype=torch.int64, device=self.device)
        self.d_fcfg = torch.zeros((B, _FCFG_STRIDE), dtype=torch.float32, device=self.device)
        self.d_icfg = torch.zeros((B, _ICFG_STRIDE), dtype=torch.int32, device=self.device)

        self._n_launches = (C + self.steps_per_launch - 1) // self.steps_per_launch
        self.d_launch_metas = [
            torch.tensor([0, C, i * self.steps_per_launch, self.steps_per_launch, 0, C, C], dtype=torch.int32, device=self.device)
            for i in range(self._n_launches)
        ]

        # Shared single-stream scratch buffers (for run_batch with shared numpy arrays)
        self._sh_cap_frames: int = 0
        self._sh_has_aud: bool = False
        self._sh_kc_l: torch.Tensor | None = None
        self._sh_kc_r: torch.Tensor | None = None
        self._sh_aud: torch.Tensor | None = None
        self._sh_dn4: torch.Tensor | None = None
        self._sh_ton4: torch.Tensor | None = None
        self._sh_dn_cap_frames: int = 0
        self._sh_dn_has_ton: bool = False

        # Per-arm dn4/tonic4/out_ev buffers (tiny: ~175 MB total at B=64, 82,847 frames)
        self._pa_cap_frames: int = 0
        self._pa_has_dn4: bool = False
        self._pa_has_ton: bool = False
        self._pa_dn4: torch.Tensor | None = None
        self._pa_ton4: torch.Tensor | None = None
        self._pa_out_ev: torch.Tensor | None = None

        # Full per-arm buffers (legacy non-shared fallback)
        self._vram_cap_frames: int = 0
        self._d_in_kc_l: torch.Tensor | None = None
        self._d_in_kc_r: torch.Tensor | None = None
        self._d_in_dn4: torch.Tensor | None = None
        self._d_in_tonic4: torch.Tensor | None = None
        self._d_in_aud: torch.Tensor | None = None
        self._d_out_ev: torch.Tensor | None = None
        self._has_tonic4_alloc: bool = False
        self._has_aud_alloc: bool = False

        self._stream_init: bool = False
        self._s_kc_l = self._s_kc_r = self._s_dn4 = self._s_ton4 = self._s_aud = self._s_out = None
        self._h_kc_l = self._h_kc_r = self._h_dn4 = self._h_ton4 = self._h_aud = None

        self._dummy_ton4 = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        self._dummy_aud = torch.zeros((5, 6), dtype=torch.float32, device=self.device)

        self._kernel = _compile_v2_shared_sram_cuda_kernel()
        self._graphs: dict[tuple[int, ...], torch.cuda.CUDAGraph] = {}
        self._graph_max_t_flat: int = -1
        self.d_targets = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.last_mode: str = "uninitialized"
        self.last_replay_times_s: list[float] = []

    def _ensure_targets(self, max_t_flat: int) -> None:
        max_t = max(int(max_t_flat), 1)
        if max_t <= self._graph_max_t_flat:
            return
        self.d_targets = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self._graph_max_t_flat = max_t
        self._graphs.clear()

    def _ensure_per_arm_out_and_dt(
        self, max_frames: int, *, need_dn4_per_arm: bool, need_ton4_per_arm: bool
    ) -> None:
        nf = max(int(max_frames), 1)
        if (
            self._pa_cap_frames < nf
            or (need_dn4_per_arm and not self._pa_has_dn4)
            or (need_ton4_per_arm and not self._pa_has_ton)
            or self._pa_out_ev is None
        ):
            self._pa_dn4 = self._pa_ton4 = self._pa_out_ev = None
            self._graphs.clear()
            self._pa_out_ev = torch.empty((self.B, nf), dtype=torch.uint8, device=self.device)
            if need_dn4_per_arm:
                self._pa_dn4 = torch.empty((self.B, nf, 4), dtype=torch.float32, device=self.device)
                self._pa_ton4 = torch.empty(
                    (self.B, nf if need_ton4_per_arm else 1, 4), dtype=torch.float32, device=self.device
                )
            else:
                self._pa_dn4 = torch.empty((self.B, 1, 4), dtype=torch.float32, device=self.device)
                self._pa_ton4 = torch.empty((self.B, 1, 4), dtype=torch.float32, device=self.device)
            self._pa_cap_frames = nf
            self._pa_has_dn4 = bool(need_dn4_per_arm)
            self._pa_has_ton = bool(need_dn4_per_arm and need_ton4_per_arm)

    def _ensure_shared_kc_aud_buffers(self, max_frames: int, *, need_aud: bool) -> None:
        nf = max(int(max_frames), 1)
        if self._sh_cap_frames < nf or (need_aud and not self._sh_has_aud):
            self._sh_kc_l = self._sh_kc_r = self._sh_aud = None
            self._graphs.clear()
            self._sh_kc_l = torch.empty((nf, 147), dtype=torch.float32, device=self.device)
            self._sh_kc_r = torch.empty((nf, 148), dtype=torch.float32, device=self.device)
            self._sh_aud = torch.empty(((nf if need_aud else 1) * 5, 6), dtype=torch.float32, device=self.device)
            self._sh_cap_frames = nf
            self._sh_has_aud = bool(need_aud)

    def _ensure_shared_dn_ton_buffers(self, max_frames: int, *, need_ton4: bool) -> None:
        nf = max(int(max_frames), 1)
        if self._sh_dn_cap_frames < nf or (need_ton4 and not self._sh_dn_has_ton):
            self._sh_dn4 = self._sh_ton4 = None
            self._graphs.clear()
            self._sh_dn4 = torch.empty((nf, 4), dtype=torch.float32, device=self.device)
            self._sh_ton4 = torch.empty((nf if need_ton4 else 1, 4), dtype=torch.float32, device=self.device)
            self._sh_dn_cap_frames = nf
            self._sh_dn_has_ton = bool(need_ton4)

    def _ensure_full_preload_buffers(self, max_frames: int, *, need_tonic4: bool, need_aud: bool) -> bool:
        nf = max(int(max_frames), 1)
        per_frame = (147 + 148 + 4) * 4 + 1 + (16 if need_tonic4 else 0) + (120 if need_aud else 0)
        req_bytes = int(self.B) * nf * per_frame
        free_vram, _tot = torch.cuda.mem_get_info(self.device)
        held_bytes = 0
        if self._vram_cap_frames > 0:
            held_pf = (147 + 148 + 4) * 4 + 1 + (16 if self._has_tonic4_alloc else 0) + (120 if self._has_aud_alloc else 0)
            held_bytes = int(self.B) * self._vram_cap_frames * held_pf
        avail = min(self.vram_budget_bytes, int((free_vram + held_bytes) * 0.80))
        if req_bytes > avail:
            return False
        if (
            self._vram_cap_frames < nf
            or (need_tonic4 and not self._has_tonic4_alloc)
            or (need_aud and not self._has_aud_alloc)
        ):
            self._d_in_kc_l = self._d_in_kc_r = self._d_in_dn4 = None
            self._d_in_tonic4 = self._d_in_aud = self._d_out_ev = None
            self._graphs.clear()
            B = self.B
            self._d_in_kc_l = torch.empty((B, nf, 147), dtype=torch.float32, device=self.device)
            self._d_in_kc_r = torch.empty((B, nf, 148), dtype=torch.float32, device=self.device)
            self._d_in_dn4 = torch.empty((B, nf, 4), dtype=torch.float32, device=self.device)
            self._d_in_tonic4 = torch.empty((B, nf if need_tonic4 else 1, 4), dtype=torch.float32, device=self.device)
            self._d_in_aud = torch.empty((B, (nf if need_aud else 1) * 5, 6), dtype=torch.float32, device=self.device)
            self._d_out_ev = torch.empty((B, nf), dtype=torch.uint8, device=self.device)
            self._vram_cap_frames = nf
            self._has_tonic4_alloc = bool(need_tonic4)
            self._has_aud_alloc = bool(need_aud)
        return True

    def _ensure_streaming_buffers(self) -> None:
        if self._stream_init:
            return
        B, C = self.B, self.chunk_frames
        self._s_kc_l = torch.zeros((B, C, 147), dtype=torch.float32, device=self.device)
        self._s_kc_r = torch.zeros((B, C, 148), dtype=torch.float32, device=self.device)
        self._s_dn4 = torch.zeros((B, C, 4), dtype=torch.float32, device=self.device)
        self._s_ton4 = torch.zeros((B, C, 4), dtype=torch.float32, device=self.device)
        self._s_aud = torch.zeros((B, C * 5, 6), dtype=torch.float32, device=self.device)
        self._s_out = torch.zeros((B, C), dtype=torch.uint8, device=self.device)
        self._h_kc_l = torch.empty((B, C, 147), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_kc_r = torch.empty((B, C, 148), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_dn4 = torch.empty((B, C, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_ton4 = torch.empty((B, C, 4), dtype=torch.float32, device="cpu", pin_memory=True)
        self._h_aud = torch.empty((B, C * 5, 6), dtype=torch.float32, device="cpu", pin_memory=True)
        self._stream_init = True

    def _get_or_capture_graph(
        self,
        d_kc_l: torch.Tensor,
        d_kc_r: torch.Tensor,
        d_dn4: torch.Tensor,
        d_ton4: torch.Tensor,
        d_aud: torch.Tensor,
        d_out: torch.Tensor,
        *,
        shared_kc_aud: int,
        shared_dn_tonic: int,
    ) -> torch.cuda.CUDAGraph:
        key = (
            d_kc_l.data_ptr(),
            d_kc_r.data_ptr(),
            d_dn4.data_ptr(),
            d_ton4.data_ptr(),
            d_aud.data_ptr(),
            d_out.data_ptr(),
            self.d_targets.data_ptr(),
            self.d_target_ln_end.data_ptr(),
            self._graph_max_t_flat,
            int(shared_kc_aud),
            int(shared_dn_tonic),
        )
        g = self._graphs.get(key)
        if g is not None:
            return g

        torch.cuda.synchronize(self.device)
        for meta in self.d_launch_metas:
            meta[0] = 0
            meta[1] = 0
            self._kernel(
                grid=(self.B, 1, 1),
                block=(512, 1, 1),
                args=[
                    self.d_ci32, self.d_cf32, self.d_coff,
                    self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                    self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                    d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                    meta, self._graph_max_t_flat,
                    int(shared_kc_aud), int(shared_dn_tonic),
                ],
            )
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for meta in self.d_launch_metas:
                self._kernel(
                    grid=(self.B, 1, 1),
                    block=(512, 1, 1),
                    args=[
                        self.d_ci32, self.d_cf32, self.d_coff,
                        self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                        self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                        d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                        meta, self._graph_max_t_flat,
                        int(shared_kc_aud), int(shared_dn_tonic),
                    ],
                )
        torch.cuda.synchronize(self.device)
        self._graphs[key] = g
        return g

    def compile_and_warmup(
        self,
        max_frames: int = 16384,
        max_targets: int = 16384,
        *,
        shared_kc_aud: bool = True,
        shared_dn_tonic: bool = False,
    ) -> None:
        """Pre-compile NVRTC shared-stream kernel, allocate VRAM buffers, and capture CUDAGraph."""
        self._ensure_targets(max_targets)
        if shared_kc_aud:
            self._ensure_shared_kc_aud_buffers(max_frames, need_aud=True)
            if shared_dn_tonic:
                self._ensure_shared_dn_ton_buffers(max_frames, need_ton4=True)
                self._ensure_per_arm_out_and_dt(max_frames, need_dn4_per_arm=False, need_ton4_per_arm=False)
                self._get_or_capture_graph(
                    self._sh_kc_l, self._sh_kc_r, self._sh_dn4,
                    self._sh_ton4, self._sh_aud, self._pa_out_ev,
                    shared_kc_aud=1, shared_dn_tonic=1,
                )
            else:
                self._ensure_per_arm_out_and_dt(max_frames, need_dn4_per_arm=True, need_ton4_per_arm=True)
                self._get_or_capture_graph(
                    self._sh_kc_l, self._sh_kc_r, self._pa_dn4,
                    self._pa_ton4, self._sh_aud, self._pa_out_ev,
                    shared_kc_aud=1, shared_dn_tonic=0,
                )
        elif self._ensure_full_preload_buffers(max_frames, need_tonic4=True, need_aud=True):
            self._get_or_capture_graph(
                self._d_in_kc_l, self._d_in_kc_r, self._d_in_dn4,
                self._d_in_tonic4, self._d_in_aud, self._d_out_ev,
                shared_kc_aud=0, shared_dn_tonic=0,
            )

    def _pack_episode_states(
        self,
        episodes: Sequence[dict[str, Any]],
        n_frames_list: list[int],
        has_ton4_list: list[bool],
        aud_active_list: list[bool],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        fc = self.fast_conn
        bconn, uconn, _dconn, _cconn = fc["connectomes"]

        fstate_h = np.zeros((self.B, _FSTATE_STRIDE), dtype=np.float32)
        istate_h = np.zeros((self.B, _ISTATE_STRIDE), dtype=np.int32)
        dacc_h = np.zeros((self.B, 7), dtype=np.float64)
        dacc_h[:, _DACC_OFF["v_min_all"]] = 0.0
        dacc_h[:, _DACC_OFF["v_max_all"]] = -100.0
        fcfg_h = np.zeros((self.B, _FCFG_STRIDE), dtype=np.float32)
        icfg_h = np.zeros((self.B, _ICFG_STRIDE), dtype=np.int32)

        t_match_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        t_flats, t_ln_ends = [], []

        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            regime = ep.get("regime", "compartment_da")
            if regime not in ("compartment_da", "global_da"):
                raise ValueError(f"Unknown regime {regime!r}")
            training = bool(ep.get("training", True))
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            ablate_feco = bool(ep.get("ablate_feco", False))
            seed = int(ep["seed"])
            rng_seed = int(ep["rng_seed"])
            shaping_w5 = ep.get("shaping_windows_5", OD9_WINDOWS_5)
            shaping_u6 = ep.get("shaping_utility_6", OD9_UTILITY_6)
            ln_tail_w5 = ep.get("ln_tail_windows_5", None)
            sub_kc = int(cfg["kc_substeps_per_ms"]) if ep.get("kc_substeps_per_ms") is None else int(ep["kc_substeps_per_ms"])
            if sub_kc not in (1, 2):
                raise ValueError(f"kc_substeps_per_ms must be 1 or 2, got {sub_kc}")

            nf = n_frames_list[b]
            tpk = ep["targets_per_key"]
            ln_iv = ep.get("ln_intervals_per_key")
            tkey = (id(tpk), id(ln_iv))
            cached_t = t_match_cache.get(tkey)
            if cached_t is None:
                cached_t = _match_targets_ln_ends(tpk, ln_iv)
                t_match_cache[tkey] = cached_t
            tf, tln, t_st = cached_t
            t_flats.append(tf)
            t_ln_ends.append(tln)

            fcfg_b, icfg_b, ge_epg_b, ge_col_b = _pack_episode_fcfg_icfg(
                n_frames=nf, seed=seed, rng_seed=rng_seed, regime=regime, training=training,
                cfg=cfg, fast_conn=fc, visual_off=visual_off, audio_mode=audio_mode,
                audio_off=(audio_off or not aud_active_list[b]),
                shaping_windows_5=shaping_w5, shaping_utility_6=shaping_u6,
                ln_tail_windows_5=ln_tail_w5, has_tonic4=has_ton4_list[b],
                kc_substeps_per_ms=sub_kc, ablate_feco=ablate_feco, t_starts=t_st,
            )
            fcfg_h[b] = fcfg_b
            icfg_h[b] = icfg_b

            w_max = float(cfg["w_max"])
            n_aud = int(cfg["n_aud_relays"])
            n_dan_pool = int(cfg["n_dan_per_pool"])
            weights = _init_weights_and_homeo(ep.get("init_state"), bconn, uconn, w_max, n_aud)
            pw = _pack_sparse_kc_weights(weights, fc)

            fs_b = fstate_h[b]
            is_b = istate_h[b]
            e_l = float(fcfg_b[_FCFG_OFF["mbon_coba_coeffs"] + CC_E_L])
            m0a = float(fcfg_b[_FCFG_OFF["m0_a_el"]])
            h0a = float(fcfg_b[_FCFG_OFF["h0_a_el"]])
            m0c = float(fcfg_b[_FCFG_OFF["m0_ca_el"]])
            for k in ("v_vpn", "v_g", "v_gp"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 295] = e_l
            fs_b[_FSTATE_OFF["m_ag"]:_FSTATE_OFF["m_ag"] + 295] = m0a
            fs_b[_FSTATE_OFF["h_ag"]:_FSTATE_OFF["h_ag"] + 295] = h0a
            fs_b[_FSTATE_OFF["m_cg"]:_FSTATE_OFF["m_cg"] + 295] = m0c
            for k in ("v_a", "v_ap"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 128] = e_l
            fs_b[_FSTATE_OFF["m_aa"]:_FSTATE_OFF["m_aa"] + 128] = m0a
            fs_b[_FSTATE_OFF["h_aa"]:_FSTATE_OFF["h_aa"] + 128] = h0a
            fs_b[_FSTATE_OFF["m_ca"]:_FSTATE_OFF["m_ca"] + 128] = m0c
            fs_b[_FSTATE_OFF["v_apl_mv"]:_FSTATE_OFF["v_apl_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_dpm_mv"]:_FSTATE_OFF["v_dpm_mv"] + 2] = e_l
            fs_b[_FSTATE_OFF["v_aud"]:_FSTATE_OFF["v_aud"] + _MAX_AUD_GPU] = e_l
            fs_b[_FSTATE_OFF["v_vdn"]:_FSTATE_OFF["v_vdn"] + 16] = e_l
            for k in ("vd_m17", "vs_m17"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 17] = e_l
            for k in ("vd_fbn6", "vs_fbn6"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 6] = e_l
            for k in ("vd_fb", "vs_fb"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_fb"]] = e_l
            for k in ("vd_col", "vs_col"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_col"]] = e_l
            for k in ("vd_p3", "vs_p3"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 24] = e_l
            for k in ("vd_in", "vs_in"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + fc["n_in"]] = e_l
            for k in ("vd_dn", "vs_dn"):
                fs_b[_FSTATE_OFF[k]:_FSTATE_OFF[k] + 4] = e_l
            fs_b[_FSTATE_OFF["m_a_dn"]:_FSTATE_OFF["m_a_dn"] + 4] = m0a
            fs_b[_FSTATE_OFF["h_a_dn"]:_FSTATE_OFF["h_a_dn"] + 4] = h0a
            fs_b[_FSTATE_OFF["ge_epg_p3_const"]:_FSTATE_OFF["ge_epg_p3_const"] + 24] = ge_epg_b
            fs_b[_FSTATE_OFF["ge_col_rest"]:_FSTATE_OFF["ge_col_rest"] + fc["n_col"]] = ge_col_b
            fs_b[_FSTATE_OFF["relay_st"] + 1] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 2] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 5] = e_l
            fs_b[_FSTATE_OFF["relay_st"] + 6] = e_l

            da_u0 = float(cfg["da_u0"])
            gamma_da_max = float(cfg["gamma_da_max_uM"])
            ddat_scale = float(cfg["ddat_scale"])
            ddat_vmax = float(cfg["ddat_vmax_uM_s"])
            ddat_km = float(cfg["ddat_km_uM"])
            ddat_kd = float(cfg["ddat_k_diff_s"])
            q_in_rest = float(n_dan_pool) * 2.0 * (gamma_da_max * da_u0)
            lam_lin = (ddat_scale * ddat_vmax / ddat_km) + ddat_kd
            c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
            ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"])
            n1 = float(MOLECULAR_PARAMS["n_d1"])
            ec50_d2 = float(MOLECULAR_PARAMS["ec50_d2_uM"])
            g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
            g2_0 = c0_da / (c0_da + ec50_d2)
            fs_b[_FSTATE_OFF["vd_dan"]:_FSTATE_OFF["vd_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["vs_dan"]:_FSTATE_OFF["vs_dan"] + 8 * _MAX_DAN_POOL_GPU] = e_l
            fs_b[_FSTATE_OFF["u_ves_dan"]:_FSTATE_OFF["u_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = da_u0
            fs_b[_FSTATE_OFF["x_ves_dan"]:_FSTATE_OFF["x_ves_dan"] + 8 * _MAX_DAN_POOL_GPU] = 1.0
            fs_b[_FSTATE_OFF["c_dan"]:_FSTATE_OFF["c_dan"] + 8] = c0_da
            fs_b[_FSTATE_OFF["d1_des_dan"]:_FSTATE_OFF["d1_des_dan"] + 8] = g1_0
            fs_b[_FSTATE_OFF["gq_dan"]:_FSTATE_OFF["gq_dan"] + 8] = g2_0
            fs_b[_FSTATE_OFF["nos_dan"]:_FSTATE_OFF["nos_dan"] + 8] = 2.0
            fs_b[_FSTATE_OFF["p_dn"]:_FSTATE_OFF["p_dn"] + 4] = 0.02

            vnc_st64, vnc_nk64, _ns, _nf, _ne = init_coba_vnc_state(4)
            fs_b[_FSTATE_OFF["vnc_st"]:_FSTATE_OFF["vnc_st"] + 4 * 28] = vnc_st64.astype(np.float32).reshape(-1)
            fs_b[_FSTATE_OFF["vnc_neck"]:_FSTATE_OFF["vnc_neck"] + 4 * _NECK_LEN_GPU] = vnc_nk64.astype(np.float32).reshape(-1)
            is_b[_ISTATE_OFF["last_up"]:_ISTATE_OFF["last_up"] + 4] = -1000
            is_b[_ISTATE_OFF["active_ln_end"]:_ISTATE_OFF["active_ln_end"] + 4] = -1

            for wk in (
                "wpf_l", "wnf_l", "wps_l", "wns_l",
                "wpf_r", "wnf_r", "wps_r", "wns_r",
                "wpf_a", "wnf_a", "wps_a", "wns_a",
            ):
                arr = pw[wk]
                fs_b[_FSTATE_OFF[wk]:_FSTATE_OFF[wk] + len(arr)] = arr
            awpf_17 = np.concatenate([pw["awpf_l"], pw["awpf_r"], pw["awpf_a"]], axis=0).reshape(-1)
            awnf_17 = np.concatenate([pw["awnf_l"], pw["awnf_r"], pw["awnf_a"]], axis=0).reshape(-1)
            awps_17 = np.concatenate([pw["awps_l"], pw["awps_r"], pw["awps_a"]], axis=0).reshape(-1)
            awns_17 = np.concatenate([pw["awns_l"], pw["awns_r"], pw["awns_a"]], axis=0).reshape(-1)
            n_aw = len(awpf_17)
            fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + n_aw] = awpf_17
            fs_b[_FSTATE_OFF["awnf_17"]:_FSTATE_OFF["awnf_17"] + n_aw] = awnf_17
            fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + n_aw] = awps_17
            fs_b[_FSTATE_OFF["awns_17"]:_FSTATE_OFF["awns_17"] + n_aw] = awns_17
            fs_b[_FSTATE_OFF["h17"]:_FSTATE_OFF["h17"] + 17] = np.concatenate([pw["h_l"], pw["h_r"], pw["h_ab"]])

        max_t_flat = max(max(len(x) for x in t_flats), 1)
        self._ensure_targets(max_t_flat)
        t_mat = np.zeros((self.B, self._graph_max_t_flat), dtype=np.int32)
        tln_mat = np.full((self.B, self._graph_max_t_flat), -1, dtype=np.int32)
        if len(t_match_cache) == 1:
            L = len(t_flats[0])
            if L > 0:
                t_mat[:, :L] = t_flats[0]
                tln_mat[:, :L] = t_ln_ends[0]
        else:
            for b in range(self.B):
                L = len(t_flats[b])
                if L > 0:
                    t_mat[b, :L] = t_flats[b]
                    tln_mat[b, :L] = t_ln_ends[b]

        self.d_fstate.copy_(torch.from_numpy(fstate_h), non_blocking=False)
        self.d_istate.copy_(torch.from_numpy(istate_h), non_blocking=False)
        self.d_dacc.copy_(torch.from_numpy(dacc_h), non_blocking=False)
        self.d_spcnt.zero_()
        self.d_fcfg.copy_(torch.from_numpy(fcfg_h), non_blocking=False)
        self.d_icfg.copy_(torch.from_numpy(icfg_h), non_blocking=False)
        self.d_targets.copy_(torch.from_numpy(t_mat), non_blocking=False)
        self.d_target_ln_end.copy_(torch.from_numpy(tln_mat), non_blocking=False)
        return fcfg_h, icfg_h, max_t_flat

    def _unpack_results(
        self,
        episodes: Sequence[dict[str, Any]],
        n_frames_list: list[int],
        icfg_h: np.ndarray,
        ev_all: np.ndarray | None,
        replay_times: list[float],
        t_wall0: float,
        *,
        skip_scoring: bool,
    ) -> list[dict[str, Any]]:
        fc = self.fast_conn
        torch.cuda.synchronize(self.device)
        fstate_out = self.d_fstate.cpu().numpy()
        if not skip_scoring:
            dacc_out = self.d_dacc.cpu().numpy()
            spcnt_out = self.d_spcnt.cpu().numpy()
        else:
            dacc_out = None
            spcnt_out = None
        wall_tot = time.perf_counter() - t_wall0

        results: list[dict[str, Any]] = []
        n_fb = int(fc["n_fb"])
        n_col = int(fc["n_col"])
        n_in = int(fc["n_in"])
        max_replay = round(max(replay_times), 4) if replay_times else 0.0

        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            nf = n_frames_list[b]
            dur = max(nf * 0.005, 1e-6)
            n_aud = int(cfg["n_aud_relays"])
            n_dan_pool = int(cfg["n_dan_per_pool"])
            sub_kc = int(icfg_h[b, _ICFG_OFF["sub_kc"]])
            min_rel = int(icfg_h[b, _ICFG_OFF["min_rel"]])

            if not skip_scoring and ev_all is not None:
                ev_b = ev_all[b, :nf]
                downs_list = []
                ups_list = []
                for k in range(4):
                    dk = (np.flatnonzero(ev_b & (1 << k)) + 1) * 5
                    uk = (np.flatnonzero(ev_b & (1 << (4 + k))) + 1) * 5
                    verify_switch_events(dk, uk, min_rel)
                    downs_list.append(dk.astype(np.int64))
                    ups_list.append(uk.astype(np.int64))
                holds = [
                    float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0
                    for k in range(4)
                ]
            else:
                downs_list = None
                ups_list = None
                holds = [0.0, 0.0, 0.0, 0.0]

            fs_b = fstate_out[b]
            n_aw = 17 * n_aud
            awpf_17 = fs_b[_FSTATE_OFF["awpf_17"]:_FSTATE_OFF["awpf_17"] + n_aw].reshape(17, n_aud)
            awnf_17 = fs_b[_FSTATE_OFF["awnf_17"]:_FSTATE_OFF["awnf_17"] + n_aw].reshape(17, n_aud)
            awps_17 = fs_b[_FSTATE_OFF["awps_17"]:_FSTATE_OFF["awps_17"] + n_aw].reshape(17, n_aud)
            awns_17 = fs_b[_FSTATE_OFF["awns_17"]:_FSTATE_OFF["awns_17"] + n_aw].reshape(17, n_aud)
            h17 = fs_b[_FSTATE_OFF["h17"]:_FSTATE_OFF["h17"] + 17]
            pw_out = dict(
                wpf_l=fs_b[_FSTATE_OFF["wpf_l"]:_FSTATE_OFF["wpf_l"] + _N_EL_GPU],
                wnf_l=fs_b[_FSTATE_OFF["wnf_l"]:_FSTATE_OFF["wnf_l"] + _N_EL_GPU],
                wps_l=fs_b[_FSTATE_OFF["wps_l"]:_FSTATE_OFF["wps_l"] + _N_EL_GPU],
                wns_l=fs_b[_FSTATE_OFF["wns_l"]:_FSTATE_OFF["wns_l"] + _N_EL_GPU],
                wpf_r=fs_b[_FSTATE_OFF["wpf_r"]:_FSTATE_OFF["wpf_r"] + _N_ER_GPU],
                wnf_r=fs_b[_FSTATE_OFF["wnf_r"]:_FSTATE_OFF["wnf_r"] + _N_ER_GPU],
                wps_r=fs_b[_FSTATE_OFF["wps_r"]:_FSTATE_OFF["wps_r"] + _N_ER_GPU],
                wns_r=fs_b[_FSTATE_OFF["wns_r"]:_FSTATE_OFF["wns_r"] + _N_ER_GPU],
                wpf_a=fs_b[_FSTATE_OFF["wpf_a"]:_FSTATE_OFF["wpf_a"] + _N_EA_GPU],
                wnf_a=fs_b[_FSTATE_OFF["wnf_a"]:_FSTATE_OFF["wnf_a"] + _N_EA_GPU],
                wps_a=fs_b[_FSTATE_OFF["wps_a"]:_FSTATE_OFF["wps_a"] + _N_EA_GPU],
                wns_a=fs_b[_FSTATE_OFF["wns_a"]:_FSTATE_OFF["wns_a"] + _N_EA_GPU],
                awpf_l=awpf_17[:7], awnf_l=awnf_17[:7], awps_l=awps_17[:7], awns_l=awns_17[:7],
                awpf_r=awpf_17[7:11], awnf_r=awnf_17[7:11], awps_r=awps_17[7:11], awns_r=awns_17[7:11],
                awpf_a=awpf_17[11:17], awnf_a=awnf_17[11:17], awps_a=awps_17[11:17], awns_a=awns_17[11:17],
                h_l=h17[:7], h_r=h17[7:11], h_ab=h17[11:17],
            )
            state_out = _unpack_sparse_kc_weights(pw_out, fc)

            if not skip_scoring and spcnt_out is not None and dacc_out is not None:
                sp = spcnt_out[b]
                da = dacc_out[b]
                dn_sp = sp[_SPCNT_OFF["dn"]:_SPCNT_OFF["dn"] + 4]
                fbn_sp = sp[_SPCNT_OFF["fbn"]:_SPCNT_OFF["fbn"] + 8]
                pam_sp = sp[_SPCNT_OFF["pam"]:_SPCNT_OFF["pam"] + 4]
                ppl1_sp = sp[_SPCNT_OFF["ppl1"]:_SPCNT_OFF["ppl1"] + 4]
                fb_sp = sp[_SPCNT_OFF["fb"]:_SPCNT_OFF["fb"] + n_fb]
                col_sp = sp[_SPCNT_OFF["col"]:_SPCNT_OFF["col"] + n_col]
                p3_sp = sp[_SPCNT_OFF["p3"]:_SPCNT_OFF["p3"] + 24]
                in_sp = sp[_SPCNT_OFF["in_sp"]:_SPCNT_OFF["in_sp"] + n_in]
                vnc_sp = sp[_SPCNT_OFF["vnc"]:_SPCNT_OFF["vnc"] + 20].reshape(4, 5)
                row = dict(
                    engine="cuda_shared_sram",
                    batch_size=self.B,
                    vram_mode=self.last_mode,
                    max_chunk_replay_s=max_replay,
                    embodied=False,
                    mode="1d_vnc",
                    step_mode="5ms",
                    kc_substeps_per_ms=sub_kc,
                    downs=downs_list,
                    ups=ups_list,
                    state=state_out,
                    kcgd_hz=float(sp[_SPCNT_OFF["kc_g"]] / (dur * 295.0)),
                    kcabp_hz=float(sp[_SPCNT_OFF["kc_a"]] / (dur * 128.0)),
                    aud_hz=float(sp[_SPCNT_OFF["aud"]] / (dur * n_aud)),
                    dn_hz=[float(x) for x in (dn_sp / dur)],
                    lal_in_hz_mean=float(np.mean(in_sp / dur)),
                    fbn_hz=[float(x) for x in (fbn_sp / dur)],
                    dan_pam_hz=[float(x) for x in (pam_sp / (dur * float(n_dan_pool)))],
                    dan_ppl1_hz=[float(x) for x in (ppl1_sp / (dur * float(n_dan_pool)))],
                    da_pam_mean_uM=float(da[_DACC_OFF["da_pam_acc"]] / max(nf, 1)),
                    da_ppl1_mean_uM=float(da[_DACC_OFF["da_ppl1_acc"]] / max(nf, 1)),
                    cgmp_mean=float(da[_DACC_OFF["cgmp_acc"]] / max(nf, 1)),
                    pfl3_lr_hz=[
                        float(p3_sp[:12].sum()) / (12.0 * dur),
                        float(p3_sp[12:].sum()) / (12.0 * dur),
                    ],
                    fb_hz=float(fb_sp.sum()) / (max(n_fb, 1) * dur),
                    col_hz=float(col_sp.sum()) / (max(n_col, 1) * dur),
                    dpm_5ht_mean_lr=[
                        float(da[_DACC_OFF["dpm_5ht_l"]] / max(nf, 1)),
                        float(da[_DACC_OFF["dpm_5ht_r"]] / max(nf, 1)),
                    ],
                    mean_hold_ms=holds,
                    v_min_mv=float(da[_DACC_OFF["v_min_all"]]),
                    v_max_mv=float(da[_DACC_OFF["v_max_all"]]),
                    wall_s=round(wall_tot, 4),
                    vnc_spikes=dict(
                        in_exc=[int(vnc_sp[k, 0]) for k in range(4)],
                        in_inh=[int(vnc_sp[k, 1]) for k in range(4)],
                        mn_slow=[int(vnc_sp[k, 2]) for k in range(4)],
                        mn_fast=[int(vnc_sp[k, 3]) for k in range(4)],
                        mn_ext=[int(vnc_sp[k, 4]) for k in range(4)],
                    ),
                )
            else:
                row = dict(
                    engine="cuda_shared_sram",
                    batch_size=self.B,
                    vram_mode=self.last_mode,
                    max_chunk_replay_s=max_replay,
                    embodied=False,
                    mode="1d_vnc",
                    step_mode="5ms",
                    kc_substeps_per_ms=sub_kc,
                    downs=None,
                    ups=None,
                    state=state_out,
                    wall_s=round(wall_tot, 4),
                )
            results.append(row)
        return results

    def run_shared_gpu_tensors(
        self,
        episodes: Sequence[dict[str, Any]],
        *,
        d_kc_l: torch.Tensor,
        d_kc_r: torch.Tensor,
        d_aud: torch.Tensor | None,
        n_frames: int,
        dn4_per_arm: Sequence[np.ndarray] | np.ndarray | torch.Tensor | None = None,
        tonic4_per_arm: Sequence[np.ndarray | None] | np.ndarray | torch.Tensor | None = None,
        dn4_shared: np.ndarray | torch.Tensor | None = None,
        tonic4_shared: np.ndarray | torch.Tensor | None = None,
        skip_scoring: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute `B` episodes against ALREADY-RESIDENT GPU `(kc_l, kc_r, aud)` tensors (ZERO H2D on kc/aud)."""
        t_wall0 = time.perf_counter()
        if len(episodes) != self.B:
            raise ValueError(f"Expected {self.B} episodes, got {len(episodes)}")

        nf = int(n_frames)
        n_frames_list = [nf] * self.B
        # Shared DT mode requires shared dn4 AND no per-arm tonic4 (pairing dn4_shared with tonic4_per_arm
        # uses the per-arm DT branch so tonic4_per_arm is properly uploaded rather than reading dummy VRAM).
        use_shared_dt = (dn4_shared is not None) and (tonic4_per_arm is None)

        has_ton4_list: list[bool] = []
        aud_active_list: list[bool] = []
        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            audio_scale = float(cfg["audio_scale"])
            aud_active_list.append(
                not (visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"))
                and d_aud is not None
            )
            if use_shared_dt:
                ton_available = tonic4_shared is not None
            else:
                ton_available = (
                    tonic4_per_arm is not None
                    and (isinstance(tonic4_per_arm, (np.ndarray, torch.Tensor)) or tonic4_per_arm[b] is not None)
                ) or (tonic4_shared is not None)
            has_ton4_list.append(
                bool(
                    ton_available
                    and not visual_off
                    and (
                        float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
                        or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
                        or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
                    )
                )
            )

        _fcfg_h, icfg_h, _max_t = self._pack_episode_states(
            episodes, n_frames_list, has_ton4_list, aud_active_list
        )
        need_tonic4 = any(has_ton4_list)

        if nf <= 0:
            self.last_mode = "empty"
            self.last_replay_times_s = []
            return self._unpack_results(
                episodes, n_frames_list, icfg_h, np.zeros((self.B, 0), dtype=np.uint8), [], t_wall0, skip_scoring=skip_scoring
            )

        # Ensure external resident tensors are contiguous float32 on self.device with stable pointers
        # (copy non-resident / wrong-dtype / non-contiguous inputs into persistent _sh_* scratch buffers).
        def _is_resident_f32_contig(t: torch.Tensor) -> bool:
            return t.device == self.device and t.dtype == torch.float32 and t.is_contiguous()

        need_copy_kl = not _is_resident_f32_contig(d_kc_l)
        need_copy_kr = not _is_resident_f32_contig(d_kc_r)
        need_copy_aud = (d_aud is not None) and (not _is_resident_f32_contig(d_aud))
        if need_copy_kl or need_copy_kr or need_copy_aud:
            self._ensure_shared_kc_aud_buffers(nf, need_aud=need_copy_aud)
            if need_copy_kl:
                self._sh_kc_l[:nf].copy_(d_kc_l[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                d_kc_l = self._sh_kc_l
            if need_copy_kr:
                self._sh_kc_r[:nf].copy_(d_kc_r[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                d_kc_r = self._sh_kc_r
            if need_copy_aud:
                self._sh_aud[: nf * 5].copy_(d_aud[: nf * 5].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                d_aud = self._sh_aud
        d_aud_arg = d_aud if d_aud is not None else self._dummy_aud

        if use_shared_dt:
            self._ensure_per_arm_out_and_dt(nf, need_dn4_per_arm=False, need_ton4_per_arm=False)
            if isinstance(dn4_shared, torch.Tensor) and _is_resident_f32_contig(dn4_shared):
                d_dn4 = dn4_shared
            elif isinstance(dn4_shared, torch.Tensor):
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=need_tonic4)
                self._sh_dn4[:nf].copy_(dn4_shared[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                d_dn4 = self._sh_dn4
            else:
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=need_tonic4)
                arr_d = np.ascontiguousarray(dn4_shared, dtype=np.float32)
                if not arr_d.flags.writeable:
                    arr_d = arr_d.copy()
                self._sh_dn4[:nf].copy_(torch.from_numpy(arr_d), non_blocking=True)
                d_dn4 = self._sh_dn4

            if not need_tonic4 or tonic4_shared is None:
                d_ton4 = self._dummy_ton4
            elif isinstance(tonic4_shared, torch.Tensor) and _is_resident_f32_contig(tonic4_shared):
                d_ton4 = tonic4_shared
            elif isinstance(tonic4_shared, torch.Tensor):
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=True)
                self._sh_ton4[:nf].copy_(tonic4_shared[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                d_ton4 = self._sh_ton4
            else:
                self._ensure_shared_dn_ton_buffers(nf, need_ton4=True)
                arr_t = np.ascontiguousarray(tonic4_shared, dtype=np.float32)
                if not arr_t.flags.writeable:
                    arr_t = arr_t.copy()
                self._sh_ton4[:nf].copy_(torch.from_numpy(arr_t), non_blocking=True)
                d_ton4 = self._sh_ton4
            shared_dn_tonic = 1
            self.last_mode = "shared_all_vram"
        else:
            if dn4_per_arm is None and dn4_shared is None:
                raise ValueError("Provide either dn4_shared or dn4_per_arm")
            self._ensure_per_arm_out_and_dt(nf, need_dn4_per_arm=True, need_ton4_per_arm=need_tonic4)
            if dn4_per_arm is None:
                # dn4_shared paired with tonic4_per_arm: broadcast dn4_shared across arms
                if isinstance(dn4_shared, torch.Tensor):
                    td_s = dn4_shared[:nf].to(self.device, dtype=torch.float32).contiguous()
                else:
                    arr_d = np.ascontiguousarray(dn4_shared, dtype=np.float32)
                    if not arr_d.flags.writeable:
                        arr_d = arr_d.copy()
                    td_s = torch.from_numpy(arr_d).to(self.device, non_blocking=True)
                self._pa_dn4[:, :nf].copy_(td_s.unsqueeze(0).expand(self.B, nf, 4), non_blocking=True)
            elif isinstance(dn4_per_arm, torch.Tensor):
                self._pa_dn4[:, :nf].copy_(dn4_per_arm[:, :nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
            elif isinstance(dn4_per_arm, np.ndarray) and dn4_per_arm.ndim == 3:
                arr_d = np.ascontiguousarray(dn4_per_arm, dtype=np.float32)
                if not arr_d.flags.writeable:
                    arr_d = arr_d.copy()
                self._pa_dn4[:, :nf].copy_(torch.from_numpy(arr_d), non_blocking=True)
            else:
                t_cache: dict[int, torch.Tensor] = {}
                for b in range(self.B):
                    arr = dn4_per_arm[b]
                    key = id(arr)
                    td = t_cache.get(key)
                    if td is None:
                        if isinstance(arr, torch.Tensor):
                            td = arr[:nf].to(self.device, dtype=torch.float32).contiguous()
                        else:
                            arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                            if not arr_c.flags.writeable:
                                arr_c = arr_c.copy()
                            td = torch.from_numpy(arr_c).to(self.device, non_blocking=True)
                        t_cache[key] = td
                    self._pa_dn4[b, :nf].copy_(td, non_blocking=True)

            if need_tonic4:
                if tonic4_per_arm is not None:
                    if isinstance(tonic4_per_arm, torch.Tensor):
                        self._pa_ton4[:, :nf].copy_(tonic4_per_arm[:, :nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
                    elif isinstance(tonic4_per_arm, np.ndarray) and tonic4_per_arm.ndim == 3:
                        arr_t = np.ascontiguousarray(tonic4_per_arm, dtype=np.float32)
                        if not arr_t.flags.writeable:
                            arr_t = arr_t.copy()
                        self._pa_ton4[:, :nf].copy_(torch.from_numpy(arr_t), non_blocking=True)
                    else:
                        t_cache_t: dict[int, torch.Tensor] = {}
                        for b in range(self.B):
                            arr = tonic4_per_arm[b]
                            if arr is None:
                                continue
                            key = id(arr)
                            td = t_cache_t.get(key)
                            if td is None:
                                if isinstance(arr, torch.Tensor):
                                    td = arr[:nf].to(self.device, dtype=torch.float32).contiguous()
                                else:
                                    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                                    if not arr_c.flags.writeable:
                                        arr_c = arr_c.copy()
                                    td = torch.from_numpy(arr_c).to(self.device, non_blocking=True)
                                t_cache_t[key] = td
                            self._pa_ton4[b, :nf].copy_(td, non_blocking=True)
                elif tonic4_shared is not None:
                    if isinstance(tonic4_shared, torch.Tensor):
                        tt_s = tonic4_shared[:nf].to(self.device, dtype=torch.float32).contiguous()
                    else:
                        arr_t = np.ascontiguousarray(tonic4_shared, dtype=np.float32)
                        if not arr_t.flags.writeable:
                            arr_t = arr_t.copy()
                        tt_s = torch.from_numpy(arr_t).to(self.device, non_blocking=True)
                    self._pa_ton4[:, :nf].copy_(tt_s.unsqueeze(0).expand(self.B, nf, 4), non_blocking=True)

            d_dn4 = self._pa_dn4
            d_ton4 = self._pa_ton4
            shared_dn_tonic = 0
            self.last_mode = "shared_kc_aud_vram"

        cap_frames = self._pa_cap_frames
        graph = self._get_or_capture_graph(
            d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud_arg, self._pa_out_ev,
            shared_kc_aud=1, shared_dn_tonic=shared_dn_tonic,
        )

        C = self.chunk_frames
        replay_times: list[float] = []
        for f0 in range(0, nf, C):
            cur_len = min(C, nf - f0)
            for i, meta in enumerate(self.d_launch_metas):
                meta[0] = f0
                meta[1] = cur_len
                meta[2] = i * self.steps_per_launch
                meta[3] = self.steps_per_launch
                meta[4] = f0
                meta[5] = cap_frames
                meta[6] = cap_frames
            t_r0 = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize(self.device)
            replay_times.append(time.perf_counter() - t_r0)

        self.last_replay_times_s = replay_times
        ev_all = None if skip_scoring else self._pa_out_ev[:, :nf].cpu().numpy()
        return self._unpack_results(
            episodes, n_frames_list, icfg_h, ev_all, replay_times, t_wall0, skip_scoring=skip_scoring
        )

    def run_shared_batch(
        self,
        episodes: Sequence[dict[str, Any]],
        *,
        kc_l: np.ndarray | torch.Tensor,
        kc_r: np.ndarray | torch.Tensor,
        aud_band: np.ndarray | torch.Tensor | None = None,
        dn4_per_arm: Sequence[np.ndarray] | np.ndarray | torch.Tensor | None = None,
        tonic4_per_arm: Sequence[np.ndarray | None] | np.ndarray | torch.Tensor | None = None,
        dn4_shared: np.ndarray | torch.Tensor | None = None,
        tonic4_shared: np.ndarray | torch.Tensor | None = None,
        skip_scoring: bool = False,
    ) -> list[dict[str, Any]]:
        """Run `B` episodes sharing `(kc_l, kc_r, aud_band)` (numpy or resident GPU tensors)."""
        nf = int(kc_l.shape[0])
        need_aud = aud_band is not None
        kl_res = (
            isinstance(kc_l, torch.Tensor)
            and kc_l.device == self.device
            and kc_l.dtype == torch.float32
            and kc_l.is_contiguous()
        )
        kr_res = (
            isinstance(kc_r, torch.Tensor)
            and kc_r.device == self.device
            and kc_r.dtype == torch.float32
            and kc_r.is_contiguous()
        )
        aud_res = (
            isinstance(aud_band, torch.Tensor)
            and aud_band.device == self.device
            and aud_band.dtype == torch.float32
            and aud_band.is_contiguous()
        )
        if not (kl_res and kr_res) or (need_aud and not aud_res):
            self._ensure_shared_kc_aud_buffers(nf, need_aud=need_aud and not aud_res)
        if kl_res:
            d_kl = kc_l
        elif isinstance(kc_l, torch.Tensor):
            self._sh_kc_l[:nf].copy_(kc_l[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
            d_kl = self._sh_kc_l
        else:
            arr_l = np.ascontiguousarray(kc_l, dtype=np.float32)
            if not arr_l.flags.writeable:
                arr_l = arr_l.copy()
            self._sh_kc_l[:nf].copy_(torch.from_numpy(arr_l), non_blocking=True)
            d_kl = self._sh_kc_l

        if kr_res:
            d_kr = kc_r
        elif isinstance(kc_r, torch.Tensor):
            self._sh_kc_r[:nf].copy_(kc_r[:nf].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
            d_kr = self._sh_kc_r
        else:
            arr_r = np.ascontiguousarray(kc_r, dtype=np.float32)
            if not arr_r.flags.writeable:
                arr_r = arr_r.copy()
            self._sh_kc_r[:nf].copy_(torch.from_numpy(arr_r), non_blocking=True)
            d_kr = self._sh_kc_r

        if not need_aud:
            d_aud = None
        elif aud_res:
            d_aud = aud_band
        elif isinstance(aud_band, torch.Tensor):
            self._sh_aud[: nf * 5].copy_(aud_band[: nf * 5].to(self.device, dtype=torch.float32).contiguous(), non_blocking=True)
            d_aud = self._sh_aud
        else:
            arr_a = np.ascontiguousarray(aud_band, dtype=np.float32)
            if not arr_a.flags.writeable:
                arr_a = arr_a.copy()
            self._sh_aud[: nf * 5].copy_(torch.from_numpy(arr_a), non_blocking=True)
            d_aud = self._sh_aud

        return self.run_shared_gpu_tensors(
            episodes,
            d_kc_l=d_kl,
            d_kc_r=d_kr,
            d_aud=d_aud,
            n_frames=nf,
            dn4_per_arm=dn4_per_arm,
            tonic4_per_arm=tonic4_per_arm,
            dn4_shared=dn4_shared,
            tonic4_shared=tonic4_shared,
            skip_scoring=skip_scoring,
        )

    def run_batch(
        self,
        episodes: list[dict[str, Any]],
        *,
        skip_scoring: bool = False,
        auto_share: bool = True,
    ) -> list[dict[str, Any]]:
        """Drop-in replacement for `Level5V2CudaSRAM.run_batch` with automatic shared-stream broadcast."""
        if len(episodes) != self.B:
            raise ValueError(f"Expected {self.B} episodes, got {len(episodes)}")

        if auto_share and self.B >= 1:
            def _same_exact_view(a: Any, b: Any) -> bool:
                if a is b:
                    return True
                if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                    return (
                        a.dtype == b.dtype
                        and a.shape == b.shape
                        and a.strides == b.strides
                        and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
                    )
                if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                    return (
                        a.device == b.device
                        and a.dtype == b.dtype
                        and a.shape == b.shape
                        and a.stride() == b.stride()
                        and a.data_ptr() == b.data_ptr()
                    )
                return False

            kl0 = episodes[0]["kc_l"]
            kr0 = episodes[0]["kc_r"]
            nf0 = int(kl0.shape[0])
            same_kc = all(
                _same_exact_view(ep["kc_l"], kl0) and _same_exact_view(ep["kc_r"], kr0)
                for ep in episodes
            )
            aud0 = episodes[0].get("aud_band")
            if aud0 is None:
                # Check if all episodes produce identical default audio or disable audio
                cfg0 = episodes[0].get("cfg", DEFAULT_V2_UNIFIED_CFG)
                all_no_aud = all(
                    bool(ep.get("visual_off", False))
                    or bool(ep.get("audio_off", False))
                    or float(ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)["audio_scale"]) <= 0.0
                    or str(ep.get("audio_mode", "sync")) in ("muted", "vision_only", "av_trained_muted")
                    for ep in episodes
                )
                same_aud = all_no_aud or all(
                    ep.get("aud_band") is None
                    and int(ep["seed"]) == int(episodes[0]["seed"])
                    and str(ep.get("audio_mode", "sync")) == str(episodes[0].get("audio_mode", "sync"))
                    and float(ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)["audio_scale"]) == float(cfg0["audio_scale"])
                    for ep in episodes
                )
                if same_aud and not all_no_aud:
                    aud0 = _get_aud_band_1ms(nf0 * 5, int(episodes[0]["seed"]), str(episodes[0].get("audio_mode", "sync")))
            else:
                same_aud = all(_same_exact_view(ep.get("aud_band"), aud0) for ep in episodes)

            if same_kc and same_aud:
                d4_0 = episodes[0]["dn4"]
                t4_0 = episodes[0].get("tonic4")
                same_d4 = all(_same_exact_view(ep["dn4"], d4_0) for ep in episodes)
                same_t4 = all(_same_exact_view(ep.get("tonic4"), t4_0) for ep in episodes)
                if same_d4 and same_t4:
                    return self.run_shared_batch(
                        episodes,
                        kc_l=kl0,
                        kc_r=kr0,
                        aud_band=aud0,
                        dn4_shared=d4_0,
                        tonic4_shared=t4_0,
                        skip_scoring=skip_scoring,
                    )
                return self.run_shared_batch(
                    episodes,
                    kc_l=kl0,
                    kc_r=kr0,
                    aud_band=aud0,
                    dn4_per_arm=[ep["dn4"] for ep in episodes],
                    tonic4_per_arm=[ep.get("tonic4") for ep in episodes],
                    skip_scoring=skip_scoring,
                )

        # General heterogeneous fallback (exact Level5V2CudaSRAM semantics)
        t_wall0 = time.perf_counter()
        kc_l_list, kc_r_list, dn4_list, ton4_list, aud_bands = [], [], [], [], []
        n_frames_list, has_ton4_list, aud_active_list = [], [], []
        for ep in episodes:
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            visual_off = bool(ep.get("visual_off", False))
            audio_mode = str(ep.get("audio_mode", "sync"))
            audio_off = bool(ep.get("audio_off", False))
            kl = np.asarray(ep["kc_l"], dtype=np.float32)
            kr = np.asarray(ep["kc_r"], dtype=np.float32)
            d4 = np.asarray(ep["dn4"], dtype=np.float32)
            nf = int(kl.shape[0])
            n_frames_list.append(nf)
            kc_l_list.append(kl)
            kc_r_list.append(kr)
            dn4_list.append(d4)

            ton4 = ep.get("tonic4", None)
            has_t = bool(
                ton4 is not None
                and not visual_off
                and (
                    float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
                    or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
                    or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
                )
            )
            has_ton4_list.append(has_t)
            ton4_list.append(np.asarray(ton4, dtype=np.float32) if has_t else None)

            audio_scale = float(cfg["audio_scale"])
            if visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
                ab = None
                aud_active_list.append(False)
            elif ep.get("aud_band") is not None:
                ab = np.asarray(ep["aud_band"], dtype=np.float32)
                aud_active_list.append(True)
            else:
                ab = _get_aud_band_1ms(nf * 5, int(ep["seed"]), audio_mode)
                aud_active_list.append(True)
            aud_bands.append(ab)

        _fcfg_h, icfg_h, _max_t = self._pack_episode_states(
            episodes, n_frames_list, has_ton4_list, aud_active_list
        )
        max_frames = max(n_frames_list) if n_frames_list else 0
        need_tonic4 = any(has_ton4_list)
        need_aud = any(aud_active_list)
        C = self.chunk_frames
        replay_times: list[float] = []

        if max_frames > 0 and self._ensure_full_preload_buffers(max_frames, need_tonic4=need_tonic4, need_aud=need_aud):
            self.last_mode = "vram_preload"
            cap_frames = self._vram_cap_frames
            graph = self._get_or_capture_graph(
                self._d_in_kc_l, self._d_in_kc_r, self._d_in_dn4,
                self._d_in_tonic4, self._d_in_aud, self._d_out_ev,
                shared_kc_aud=0, shared_dn_tonic=0,
            )
            t_cache: dict[int, torch.Tensor] = {}

            def _to_gpu_cached(arr: np.ndarray) -> torch.Tensor:
                key = id(arr)
                t_dev = t_cache.get(key)
                if t_dev is None:
                    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                    if not arr_c.flags.writeable:
                        arr_c = arr_c.copy()
                    t_dev = torch.from_numpy(arr_c).to(self.device, non_blocking=True)
                    t_cache[key] = t_dev
                return t_dev

            for b in range(self.B):
                nf = n_frames_list[b]
                if nf <= 0:
                    continue
                self._d_in_kc_l[b, :nf].copy_(_to_gpu_cached(kc_l_list[b]), non_blocking=True)
                self._d_in_kc_r[b, :nf].copy_(_to_gpu_cached(kc_r_list[b]), non_blocking=True)
                self._d_in_dn4[b, :nf].copy_(_to_gpu_cached(dn4_list[b]), non_blocking=True)
                if ton4_list[b] is not None:
                    self._d_in_tonic4[b, :nf].copy_(_to_gpu_cached(ton4_list[b]), non_blocking=True)
                if aud_bands[b] is not None:
                    self._d_in_aud[b, :nf * 5].copy_(_to_gpu_cached(aud_bands[b]), non_blocking=True)

            for f0 in range(0, max_frames, C):
                cur_len = min(C, max_frames - f0)
                for i, meta in enumerate(self.d_launch_metas):
                    meta[0] = f0
                    meta[1] = cur_len
                    meta[2] = i * self.steps_per_launch
                    meta[3] = self.steps_per_launch
                    meta[4] = f0
                    meta[5] = cap_frames
                    meta[6] = cap_frames
                t_r0 = time.perf_counter()
                graph.replay()
                torch.cuda.synchronize(self.device)
                replay_times.append(time.perf_counter() - t_r0)
            ev_all = None if skip_scoring else self._d_out_ev[:, :max_frames].cpu().numpy()
        elif max_frames > 0:
            self.last_mode = "streaming_fallback"
            self._ensure_streaming_buffers()
            graph = self._get_or_capture_graph(
                self._s_kc_l, self._s_kc_r, self._s_dn4,
                self._s_ton4, self._s_aud, self._s_out,
                shared_kc_aud=0, shared_dn_tonic=0,
            )
            ev_chunks: list[np.ndarray] = []
            h_kc_l_np = self._h_kc_l.numpy()
            h_kc_r_np = self._h_kc_r.numpy()
            h_dn4_np = self._h_dn4.numpy()
            h_ton4_np = self._h_ton4.numpy()
            h_aud_np = self._h_aud.numpy()

            for f0 in range(0, max_frames, C):
                cur_len = min(C, max_frames - f0)
                for b in range(self.B):
                    nf = n_frames_list[b]
                    if f0 < nf:
                        take = min(cur_len, nf - f0)
                        h_kc_l_np[b, :take] = kc_l_list[b][f0:f0 + take]
                        h_kc_r_np[b, :take] = kc_r_list[b][f0:f0 + take]
                        h_dn4_np[b, :take] = dn4_list[b][f0:f0 + take]
                        if ton4_list[b] is not None:
                            h_ton4_np[b, :take] = ton4_list[b][f0:f0 + take]
                        if aud_bands[b] is not None:
                            h_aud_np[b, :take * 5] = aud_bands[b][f0 * 5:(f0 + take) * 5]

                self._s_kc_l[:, :cur_len].copy_(self._h_kc_l[:, :cur_len], non_blocking=True)
                self._s_kc_r[:, :cur_len].copy_(self._h_kc_r[:, :cur_len], non_blocking=True)
                self._s_dn4[:, :cur_len].copy_(self._h_dn4[:, :cur_len], non_blocking=True)
                if need_tonic4:
                    self._s_ton4[:, :cur_len].copy_(self._h_ton4[:, :cur_len], non_blocking=True)
                if need_aud:
                    self._s_aud[:, :cur_len * 5].copy_(self._h_aud[:, :cur_len * 5], non_blocking=True)
                for i, meta in enumerate(self.d_launch_metas):
                    meta[0] = f0
                    meta[1] = cur_len
                    meta[2] = i * self.steps_per_launch
                    meta[3] = self.steps_per_launch
                    meta[4] = 0
                    meta[5] = C
                    meta[6] = C
                t_r0 = time.perf_counter()
                graph.replay()
                torch.cuda.synchronize(self.device)
                replay_times.append(time.perf_counter() - t_r0)
                if not skip_scoring:
                    ev_chunks.append(self._s_out[:, :cur_len].cpu().numpy())
            ev_all = None if skip_scoring else (
                np.concatenate(ev_chunks, axis=1) if ev_chunks else np.zeros((self.B, 0), dtype=np.uint8)
            )
        else:
            self.last_mode = "empty"
            ev_all = np.zeros((self.B, 0), dtype=np.uint8)

        self.last_replay_times_s = replay_times
        return self._unpack_results(
            episodes, n_frames_list, icfg_h, ev_all, replay_times, t_wall0, skip_scoring=skip_scoring
        )


def _as_writable_f32(arr: np.ndarray) -> np.ndarray:
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    if not arr_c.flags.writeable:
        arr_c = arr_c.copy()
    return arr_c


def _to_device_f32(arr: np.ndarray, device: torch.device, *, non_blocking: bool = False) -> torch.Tensor:
    return torch.from_numpy(_as_writable_f32(arr)).to(device, non_blocking=non_blocking)


class OsuGpuStreamBank:
    """Persistent GPU Stream Bank holding all `.osu` `(kc_l, kc_r, aud)` streams in VRAM.

    Loads all requested `(slug, speed)` streams ONCE from disk, synthesizes `aud_band_1ms`
    ONCE per map, uploads `(kc_l, kc_r, aud)` to RTX 3080 VRAM (`~1.62 GB` for 7x4 maps),
    and executes `run_shared_batch` with ZERO H2D uploads of `(kc_l, kc_r, aud)`.
    """

    def __init__(
        self,
        *,
        pool_dir: Path = POOL_DIR,
        speeds: tuple[float, ...] = ANCHOR_SPEEDS,
        verify_sha: bool = False,
        audio_seed_base: int = 7201,
        preload_gpu: bool = True,
        device: str = "cuda",
        connectomes=None,
        fast_conn: dict[str, Any] | None = None,
        chunk_frames: int = 1000,
    ) -> None:
        if preload_gpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for OsuGpuStreamBank(preload_gpu=True)")
        self.device = torch.device(device)
        self.audio_seed_base = int(audio_seed_base)
        self.chunk_frames = int(chunk_frames)

        t0 = time.perf_counter()
        self.pool_charts, self.pool_streams = load_pool_streams_cached(
            pool_dir=pool_dir, speeds=speeds, verify_sha=verify_sha
        )
        self.chart_by_slug: dict[str, tuple[int, float, OsuChart]] = {
            slug: (mi, float(star), ch) for mi, (slug, star, ch) in enumerate(self.pool_charts)
        }
        self.connectomes = connectomes
        self.fast_conn = fast_conn

        # Synthesize audio ONCE per map (7 maps total)
        self.aud_cpu: dict[tuple[str, int], np.ndarray] = {}
        self.aud_gpu: dict[tuple[str, int], torch.Tensor] = {}
        self.kc_gpu: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
        self.vram_bytes: int = 0

        for mi, (slug, _star, chart) in enumerate(self.pool_charts):
            spd0 = float(speeds[0])
            enc0 = self.pool_streams[(slug, spd0)]
            dur_ms = int(enc0["frames"]) * 5
            lead = int(enc0["lead_in_ms"])
            aud_seed = self.audio_seed_base + mi
            aud_arr = synthesize_chart_audio_1ms(
                chart, dur_ms, lead_in_ms=lead, seed=aud_seed
            ).astype(np.float32)
            self.aud_cpu[(slug, aud_seed)] = aud_arr
            if preload_gpu:
                t_aud = _to_device_f32(aud_arr, self.device)
                self.aud_gpu[(slug, aud_seed)] = t_aud
                self.vram_bytes += int(t_aud.numel() * t_aud.element_size())

            for spd in speeds:
                enc = self.pool_streams[(slug, float(spd))]
                if preload_gpu:
                    kl_t = _to_device_f32(enc["kc_l"], self.device)
                    kr_t = _to_device_f32(enc["kc_r"], self.device)
                    self.kc_gpu[(slug, float(spd))] = (kl_t, kr_t)
                    self.vram_bytes += int((kl_t.numel() + kr_t.numel()) * 4)

        self._gpu_engines: dict[int, Level5V2SharedStreamGPU] = {}
        self.init_wall_s = round(time.perf_counter() - t0, 3)

    def get_audio(self, slug: str, aud_seed: int | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """Get cached CPU & GPU `aud_band_1ms` for `slug`, synthesizing at most once per `(slug, aud_seed)`."""
        mi, _star, chart = self.chart_by_slug[slug]
        seed = (self.audio_seed_base + mi) if aud_seed is None else int(aud_seed)
        key = (slug, seed)
        if key not in self.aud_cpu:
            enc_any = next(v for (s, _sp), v in self.pool_streams.items() if s == slug)
            dur_ms = int(enc_any["frames"]) * 5
            lead = int(enc_any["lead_in_ms"])
            arr = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed).astype(np.float32)
            self.aud_cpu[key] = arr
            self.aud_gpu[key] = _to_device_f32(arr, self.device)
            self.vram_bytes += int(self.aud_gpu[key].numel() * 4)
        elif key not in self.aud_gpu:
            self.aud_gpu[key] = _to_device_f32(self.aud_cpu[key], self.device)
            self.vram_bytes += int(self.aud_gpu[key].numel() * 4)
        return self.aud_cpu[key], self.aud_gpu[key]

    def get_engine(self, batch_size: int) -> Level5V2SharedStreamGPU:
        B = int(batch_size)
        eng = self._gpu_engines.get(B)
        if eng is None:
            if self.connectomes is None and self.fast_conn is None:
                self.connectomes = load_v2_connectomes()
            if self.fast_conn is None:
                self.fast_conn = prepare_fast_connectomes(self.connectomes)
            eng = Level5V2SharedStreamGPU(
                B,
                connectomes=self.connectomes,
                fast_conn=self.fast_conn,
                chunk_frames=self.chunk_frames,
                device=str(self.device),
            )
            self._gpu_engines[B] = eng
        return eng

    def run_shared_batch(
        self,
        map_key: tuple[str, float],
        episodes: Sequence[dict[str, Any]],
        *,
        dn4_per_arm: Sequence[np.ndarray] | np.ndarray | torch.Tensor | None = None,
        tonic4_per_arm: Sequence[np.ndarray | None] | np.ndarray | torch.Tensor | None = None,
        dn4_shared: np.ndarray | torch.Tensor | None = None,
        tonic4_shared: np.ndarray | torch.Tensor | None = None,
        aud_seed: int | None = None,
        audio_off: bool = False,
        skip_scoring: bool = False,
        gpu: Level5V2SharedStreamGPU | None = None,
    ) -> list[dict[str, Any]]:
        """Run `B` episodes on resident `(slug, speed)` GPU tensors with ZERO `(kc_l, kc_r, aud)` upload."""
        slug, spd = map_key[0], float(map_key[1])
        enc = self.pool_streams[(slug, spd)]
        nf = int(enc["frames"])
        if (slug, spd) not in self.kc_gpu:
            kl_t = _to_device_f32(enc["kc_l"], self.device)
            kr_t = _to_device_f32(enc["kc_r"], self.device)
            self.kc_gpu[(slug, spd)] = (kl_t, kr_t)
            self.vram_bytes += int((kl_t.numel() + kr_t.numel()) * 4)
        d_kl, d_kr = self.kc_gpu[(slug, spd)]

        d_aud = None
        if not audio_off:
            _aud_np, d_aud = self.get_audio(slug, aud_seed=aud_seed)

        # Populate targets_per_key / ln_intervals_per_key if caller omitted them
        tpk = enc["targets_per_key"]
        ln_iv = enc["ln_intervals_per_key"]
        mi, _star, _ch = self.chart_by_slug[slug]
        norm_eps: list[dict[str, Any]] = []
        for ep in episodes:
            if "targets_per_key" in ep and "seed" in ep:
                norm_eps.append(ep)
            else:
                nep = dict(ep)
                nep.setdefault("targets_per_key", tpk)
                nep.setdefault("ln_intervals_per_key", ln_iv)
                nep.setdefault("seed", self.audio_seed_base + mi)
                norm_eps.append(nep)

        eng = gpu if gpu is not None else self.get_engine(len(norm_eps))
        return eng.run_shared_gpu_tensors(
            norm_eps,
            d_kc_l=d_kl,
            d_kc_r=d_kr,
            d_aud=d_aud,
            n_frames=nf,
            dn4_per_arm=dn4_per_arm,
            tonic4_per_arm=tonic4_per_arm,
            dn4_shared=dn4_shared,
            tonic4_shared=tonic4_shared,
            skip_scoring=skip_scoring,
        )


# ---------------------------------------------------------------------------
# 3. Fast-Fail + Multi-Core Parallel `verify_all_v2_gates_fast`
# ---------------------------------------------------------------------------

_WORKER_CONNS = None
_WORKER_FCONN = None
_WORKER_OM_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _get_worker_conns():
    global _WORKER_CONNS, _WORKER_FCONN
    if _WORKER_CONNS is None:
        _WORKER_CONNS = load_v2_connectomes()
        _WORKER_FCONN = prepare_fast_connectomes(_WORKER_CONNS)
    return _WORKER_CONNS, _WORKER_FCONN


def _get_worker_omega(pool_dir: str, streams_dir: str):
    key = (str(pool_dir), str(streams_dir))
    cached = _WORKER_OM_CACHE.get(key)
    if cached is None:
        ch = parse_osu_4k(Path(pool_dir) / "04_cc_omega.osu")
        enc = load_cached_speed_stream(
            ch, "04_cc_omega", 28.0, streams_dir=Path(streams_dir), verify_sha=False
        )
        cached = (ch, enc)
        _WORKER_OM_CACHE[key] = cached
    return cached


def _run_gate_group_worker(args: tuple[str, dict]) -> dict[str, Any]:
    """Top-level picklable worker executing a named biophysical gate group."""
    group, payload = args
    cfg = payload["cfg"]
    conns, fconn = _get_worker_conns()
    _bconn, uconn, dconn, cconn = conns

    if group == "kc423":
        r = verify_gate_423kc_ion_gap_stability(uconn, cfg)
        return dict(
            gates=dict(kc423_ion_gap_stability=bool(r["passed"])),
            details=dict(kc423_ion_gap_stability=r),
        )
    if group == "zero":
        r = verify_v2_coupled_zero_spontaneous(conns, cfg)
        return dict(
            gates=dict(v2_coupled_zero_spontaneous=bool(r["passed"])),
            details=dict(v2_coupled_zero_spontaneous=r),
        )
    if group == "5ms1ms":
        r = verify_v2_chunk5ms_vs_1ms_equivalence(conns, cfg)
        return dict(
            gates=dict(chunk5ms_vs_1ms_equivalence=bool(r["passed"])),
            details=dict(chunk5ms_vs_1ms_equivalence=r),
        )
    if group == "dan_cx":
        dan_res = verify_dan_no_gates(dconn, cfg)
        cx_res = verify_cx_pfl3_gates(cconn, cfg)
        return dict(
            gates=dict(
                spiking_coba2c_dan=bool(dan_res["gates"]["gate1_spiking_coba2c_dan"]),
                ddat_michaelis_menten=bool(dan_res["gates"]["gate2_ddat_michaelis_menten"]),
                nitric_oxide_cotrans=bool(dan_res["gates"]["gate3_nitric_oxide_cotrans"]),
                cx_epg_resting_tone=bool(cx_res["gates"]["gate_c1_epg_resting_tone"]),
                cx_pfl3_opponent_steering=bool(cx_res["gates"]["gate_c2_pfl3_opponent_steering"]),
                cx_mbon_fb_hdelta_recruitment=bool(cx_res["gates"]["gate_c3_mbon_fb_hdelta_recruitment"]),
            ),
            details=dict(
                spiking_coba2c_dan=dan_res["details"]["gate1_spiking_coba2c_dan"],
                ddat_michaelis_menten=dan_res["details"]["gate2_ddat_michaelis_menten"],
                nitric_oxide_cotrans=dan_res["details"]["gate3_nitric_oxide_cotrans"],
                cx_epg_resting_tone=cx_res["details"]["gate_c1_epg_resting_tone"],
                cx_pfl3_opponent_steering=cx_res["details"]["gate_c2_pfl3_opponent_steering"],
                cx_mbon_fb_hdelta_recruitment=cx_res["details"]["gate_c3_mbon_fb_hdelta_recruitment"],
            ),
        )
    if group == "ion_fbn":
        g_gap = verify_gate_gap_junctions(uconn, cfg)
        g_shaker = verify_gate_shaker_ia(cfg)
        g_cac = verify_gate_cacophony_ca(cfg)
        g_fbn = verify_gate6_fbn_smp_dan_feedback(uconn, cfg)
        return dict(
            gates=dict(
                gap_junctions=bool(g_gap["passed"]),
                shaker_ia=bool(g_shaker["passed"]),
                cacophony_ca=bool(g_cac["passed"]),
                fbn_smp_dan_feedback=bool(g_fbn["passed"]),
            ),
            details=dict(
                gap_junctions=g_gap,
                shaker_ia=g_shaker,
                cacophony_ca=g_cac,
                fbn_smp_dan_feedback=g_fbn,
            ),
        )
    if group == "base_3d":
        g_vnc = verify_gate1_coba_vnc_motor(COBA_VNC_PARAMS)
        g_rut = verify_gate3_rutabaga_and_order()
        g_dnc = verify_gate4_dunce_pde()
        g_dpm = verify_gate5_dpm_5ht_and_ab_ltm()
        g_lal = verify_gate7_lal_ps_competition()
        g_3d = verify_gate3_real_3d_keycap_actuation()
        return dict(
            gates=dict(
                coba_vnc_motor=bool(g_vnc["passed"]),
                rutabaga_pairing_order=bool(g_rut["passed"]),
                dunce_pde_specificity=bool(g_dnc["passed"]),
                dpm_5ht_ab_ltm=bool(g_dpm["passed"]),
                lal_ps_competition=bool(g_lal["passed"]),
                real_3d_keycap_actuation=bool(g_3d["passed"]),
            ),
            details=dict(
                coba_vnc_motor=g_vnc,
                rutabaga_pairing_order=g_rut,
                dunce_pde_specificity=g_dnc,
                dpm_5ht_ab_ltm=g_dpm,
                lal_ps_competition=g_lal,
                real_3d_keycap_actuation=g_3d,
            ),
        )
    if group == "dn4_eff_blank":
        init_state = payload.get("init_state")
        res = check_dn4_eff_blank_gate(cfg, init_state=init_state, connectomes=conns, fast_conn=fconn)
        return dict(extra_name="dn4_eff_gate", extra=res)
    if group == "tonic_gate":
        init_state = payload.get("init_state")
        ch_om, enc_om = _get_worker_omega(payload["pool_dir"], payload["streams_dir"])
        res = check_tonic_gate(
            cfg,
            init_state=init_state,
            connectomes=conns,
            fast_conn=fconn,
            omega_chart=ch_om,
            omega_enc=enc_om,
        )
        return dict(extra_name="tonic_gate", extra=res)
    raise ValueError(f"Unknown gate group {group!r}")


def check_dn4_eff_blank_gate(
    cfg: dict,
    init_state=None,
    *,
    connectomes=None,
    fast_conn: dict | None = None,
) -> dict:
    """Verify blank / steady / ramp `0`-press gate using Numba-accelerated `dn4_eff` & `asym_l3_sustain`."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)

    dw = float(cfg.get("dn4_w", 0.04))
    lw = float(cfg.get("l1_w", 0.104))
    tau_mi1 = float(cfg.get("tau_mi1_ms", 16.0))
    tau_rise = float(cfg.get("tau_rise_ms", 28.0))
    tau_fall = float(cfg.get("tau_fall_ms", 6.5))
    off_gain = float(cfg.get("off_gain", 1.7))
    tau_off = float(cfg.get("tau_off_ms", 10.0))

    n5 = 1000
    t_empty = [np.empty(0, dtype=np.int64) for _ in range(4)]
    kl_b = np.zeros((n5, 147), dtype=np.float32)
    kr_b = np.zeros((n5, 148), dtype=np.float32)
    d4_b = np.zeros((n5, 4), dtype=np.float32)
    t4_b = np.zeros((n5, 4), dtype=np.float32)
    dn4_eff_blank = fast_compute_dn4_eff(d4_b, t4_b, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_blank = fast_asym_l3_sustain(
        t4_b, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_gain, tau_off_ms=tau_off
    )
    blank_exact_zero = bool(
        np.array_equal(dn4_eff_blank, np.zeros((n5, 4), dtype=np.float32))
        and np.array_equal(t4_eff_blank, np.zeros((n5, 4), dtype=np.float32))
    )
    r_blank = run_v2_fast_cpu(
        kl_b, kr_b, dn4_eff_blank, t_empty,
        seed=9301, rng_seed=9301, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=t4_eff_blank, kc_substeps_per_ms=None,
    )
    blank_presses = int(sum(len(x) for x in r_blank["downs"]))

    kl_s = np.full((n5, 147), 0.03, dtype=np.float32)
    kr_s = np.full((n5, 148), 0.03, dtype=np.float32)
    d4_s = np.full((n5, 4), 0.01, dtype=np.float32)
    t4_s = np.full((n5, 4), 0.35, dtype=np.float32)
    dn4_eff_steady = fast_compute_dn4_eff(d4_s, t4_s, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_steady = fast_asym_l3_sustain(
        t4_s, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_gain, tau_off_ms=tau_off
    )
    r_steady = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_steady, t_empty,
        seed=9302, rng_seed=9302, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=t4_eff_steady, kc_substeps_per_ms=None,
    )
    steady_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_steady["downs"]))

    t4_ramp = np.full((n5, 4), 0.35, dtype=np.float32)
    t4_ramp[:20, :] = np.linspace(0.0, 0.35, 20, dtype=np.float32)[:, None]
    dn4_eff_ramp = fast_compute_dn4_eff(d4_s, t4_ramp, dw, lw, tau_mi1_ms=tau_mi1)
    t4_eff_ramp = fast_asym_l3_sustain(
        t4_ramp, tau_rise_ms=tau_rise, tau_fall_ms=tau_fall, off_gain=off_gain, tau_off_ms=tau_off
    )
    r_ramp = run_v2_fast_cpu(
        kl_s, kr_s, dn4_eff_ramp, t_empty,
        seed=9303, rng_seed=9303, training=False, init_state=init_state,
        cfg=cfg, connectomes=connectomes, fast_conn=fast_conn,
        visual_off=False, audio_off=True, tonic4=t4_eff_ramp, kc_substeps_per_ms=None,
    )
    ramp_ge05s_presses = int(sum(int(np.sum(x >= 500)) for x in r_ramp["downs"]))

    return dict(
        passed=bool(blank_exact_zero and blank_presses == 0 and steady_ge05s_presses == 0 and ramp_ge05s_presses == 0),
        blank_exact_zero=blank_exact_zero,
        blank_presses=blank_presses,
        steady_ge05s_presses=steady_ge05s_presses,
        ramp_ge05s_presses=ramp_ge05s_presses,
        v_min_mv=round(min(r_blank["v_min_mv"], r_steady["v_min_mv"], r_ramp["v_min_mv"]), 3),
        v_max_mv=round(max(r_blank["v_max_mv"], r_steady["v_max_mv"], r_ramp["v_max_mv"]), 3),
    )


def check_tonic_gate(
    cfg: dict,
    init_state=None,
    *,
    connectomes=None,
    fast_conn: dict | None = None,
    omega_chart: OsuChart | None = None,
    omega_enc: dict | None = None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
) -> dict:
    """Run `verify_champion_tonic_gates` with fast Numba `dn4_eff` & `asym_l3_sustain`."""
    if connectomes is None:
        connectomes = load_v2_connectomes()
    if fast_conn is None:
        fast_conn = prepare_fast_connectomes(connectomes)
    if omega_chart is None:
        omega_chart = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    if omega_enc is None:
        omega_enc = load_cached_speed_stream(
            omega_chart, "04_cc_omega", 28.0, streams_dir=streams_dir, verify_sha=False
        )
    dw = float(cfg.get("dn4_w", 0.04))
    lw = float(cfg.get("l1_w", 0.104))
    tau_mi1 = float(cfg.get("tau_mi1_ms", 16.0))
    tau_rise = float(cfg.get("tau_rise_ms", 28.0))
    tau_fall = float(cfg.get("tau_fall_ms", 6.5))
    off_gain = float(cfg.get("off_gain", 1.7))
    tau_off = float(cfg.get("tau_off_ms", 10.0))

    enc_eff = dict(
        omega_enc,
        dn4=fast_compute_dn4_eff(omega_enc["dn4"], omega_enc["tonic4"], dw, lw, tau_mi1_ms=tau_mi1),
        tonic4=fast_asym_l3_sustain(
            omega_enc["tonic4"],
            tau_rise_ms=tau_rise,
            tau_fall_ms=tau_fall,
            off_gain=off_gain,
            tau_off_ms=tau_off,
        ),
    )
    return verify_champion_tonic_gates(
        connectomes=connectomes,
        fast_conn=fast_conn,
        init_state=init_state,
        cfg=cfg,
        omega_chart=omega_chart,
        omega_enc=enc_eff,
    )


_GATE_ORDER = (
    "spiking_coba2c_dan",
    "ddat_michaelis_menten",
    "nitric_oxide_cotrans",
    "gap_junctions",
    "shaker_ia",
    "cacophony_ca",
    "kc423_ion_gap_stability",
    "cx_epg_resting_tone",
    "cx_pfl3_opponent_steering",
    "cx_mbon_fb_hdelta_recruitment",
    "coba_vnc_motor",
    "rutabaga_pairing_order",
    "dunce_pde_specificity",
    "dpm_5ht_ab_ltm",
    "fbn_smp_dan_feedback",
    "lal_ps_competition",
    "real_3d_keycap_actuation",
    "chunk5ms_vs_1ms_equivalence",
    "v2_coupled_zero_spontaneous",
)


def verify_all_v2_gates_fast(
    cfg: dict = DEFAULT_V2_UNIFIED_CFG,
    connectomes=None,
    *,
    max_workers: int = 6,
    fast_fail: bool = True,
    check_dn4_eff_blank: bool = False,
    check_tonic: bool = False,
    init_state=None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    executor: ProcessPoolExecutor | None = None,
) -> dict:
    """Fast-fail + multi-core parallel `19/19` biophysical gate verifier.

    1. When `fast_fail=True`, checks `v2_coupled_zero_spontaneous` first (`~1.5 s`); if it fails,
       returns immediately without spending time on the remaining 18 gates.
    2. Runs the remaining gates (including the `~32 s` `kc423_ion_gap_stability` plus all 17
       remaining gates and optional `dn4_eff_blank` / `tonic_gate`) in parallel across
       `ProcessPoolExecutor(max_workers=max_workers)`.
    """
    t0 = time.perf_counter()
    if connectomes is None:
        connectomes = load_v2_connectomes()

    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}
    extras: dict[str, Any] = {}

    if fast_fail:
        g_zero = verify_v2_coupled_zero_spontaneous(connectomes, cfg)
        gates["v2_coupled_zero_spontaneous"] = bool(g_zero["passed"])
        details["v2_coupled_zero_spontaneous"] = g_zero
        if not gates["v2_coupled_zero_spontaneous"]:
            return dict(
                all_gates_passed=False,
                all_19_gates_passed=False,
                fast_failed=True,
                failed_gates=["v2_coupled_zero_spontaneous"],
                wall_s=round(time.perf_counter() - t0, 3),
                gates=gates,
                details=details,
            )

    payload = dict(
        cfg=cfg,
        init_state=init_state,
        pool_dir=str(pool_dir),
        streams_dir=str(streams_dir),
    )
    groups = ["kc423", "5ms1ms", "dan_cx", "ion_fbn", "base_3d"]
    if not fast_fail:
        groups.append("zero")
    if check_dn4_eff_blank:
        groups.append("dn4_eff_blank")
    if check_tonic:
        groups.append("tonic_gate")

    if int(max_workers) <= 1:
        for grp in groups:
            out = _run_gate_group_worker((grp, payload))
            if "gates" in out:
                gates.update(out["gates"])
                details.update(out["details"])
            if "extra_name" in out:
                extras[out["extra_name"]] = out["extra"]
            if fast_fail and (
                not all(gates.values())
                or any(not bool(v.get("passed", True)) for v in extras.values())
            ):
                break
    else:
        own_pool = executor is None
        pool = executor if executor is not None else ProcessPoolExecutor(max_workers=int(max_workers))
        try:
            # Run the ~32s kc423 gate in-process (zero Windows spawn/connectome-reload penalty)
            # concurrently while worker processes execute all remaining gates in parallel.
            run_kc423_in_main = ("kc423" in groups) and own_pool
            worker_groups = [g for g in groups if not (run_kc423_in_main and g == "kc423")]
            futs = {pool.submit(_run_gate_group_worker, (grp, payload)): grp for grp in worker_groups}
            if run_kc423_in_main:
                r423 = verify_gate_423kc_ion_gap_stability(connectomes[1], cfg)
                gates["kc423_ion_gap_stability"] = bool(r423["passed"])
                details["kc423_ion_gap_stability"] = r423
            for fut in as_completed(futs):
                out = fut.result()
                if "gates" in out:
                    gates.update(out["gates"])
                    details.update(out["details"])
                if "extra_name" in out:
                    extras[out["extra_name"]] = out["extra"]
        finally:
            if own_pool:
                pool.shutdown(wait=True)

    ordered_gates = {k: gates[k] for k in _GATE_ORDER if k in gates}
    ordered_details = {k: details[k] for k in _GATE_ORDER if k in details}
    all_19 = (len(ordered_gates) == 19) and all(ordered_gates.values())
    extra_ok = all(bool(v.get("passed", True)) for v in extras.values())
    failed = [k for k, v in ordered_gates.items() if not v] + [
        k for k, v in extras.items() if not bool(v.get("passed", True))
    ]
    res = dict(
        all_gates_passed=bool(all_19 and extra_ok),
        all_19_gates_passed=bool(all_19),
        fast_failed=bool(fast_fail and not (all_19 and extra_ok)),
        failed_gates=failed,
        wall_s=round(time.perf_counter() - t0, 3),
        gates=ordered_gates,
        details=ordered_details,
    )
    res.update(extras)
    return res


def _candidate_screen_worker(args: tuple[int, dict, dict]) -> tuple[int, dict]:
    idx, cfg, opts = args
    conns, _fconn = _get_worker_conns()
    return idx, verify_all_v2_gates_fast(
        cfg,
        connectomes=conns,
        max_workers=1,
        fast_fail=bool(opts.get("fast_fail", True)),
        check_dn4_eff_blank=bool(opts.get("check_dn4_eff_blank", False)),
        check_tonic=bool(opts.get("check_tonic", False)),
        init_state=opts.get("init_state"),
        pool_dir=Path(opts["pool_dir"]),
        streams_dir=Path(opts["streams_dir"]),
    )


def verify_candidates_parallel(
    cfgs: Sequence[dict],
    *,
    max_workers: int = 6,
    fast_fail: bool = True,
    check_dn4_eff_blank: bool = False,
    check_tonic: bool = False,
    init_state=None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
) -> list[dict]:
    """Screen a batch of candidate configs in parallel across `ProcessPoolExecutor(max_workers)`."""
    t0 = time.perf_counter()
    n = len(cfgs)
    if n == 0:
        return []
    if n == 1:
        return [
            verify_all_v2_gates_fast(
                cfgs[0],
                max_workers=max_workers,
                fast_fail=fast_fail,
                check_dn4_eff_blank=check_dn4_eff_blank,
                check_tonic=check_tonic,
                init_state=init_state,
                pool_dir=pool_dir,
                streams_dir=streams_dir,
            )
        ]

    conns = load_v2_connectomes()
    results: list[dict | None] = [None] * n
    with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
        # Phase 1: fast-fail zero-spontaneous check across all N candidates in parallel (~1.5s / worker)
        surviving = list(range(n))
        if fast_fail:
            zero_futs = {
                pool.submit(_run_gate_group_worker, ("zero", dict(cfg=cfgs[i]))): i
                for i in range(n)
            }
            surviving = []
            for fut in as_completed(zero_futs):
                i = zero_futs[fut]
                zout = fut.result()
                if zout["gates"]["v2_coupled_zero_spontaneous"]:
                    surviving.append(i)
                else:
                    results[i] = dict(
                        all_gates_passed=False,
                        all_19_gates_passed=False,
                        fast_failed=True,
                        failed_gates=["v2_coupled_zero_spontaneous"],
                        wall_s=round(time.perf_counter() - t0, 3),
                        gates=zout["gates"],
                        details=zout["details"],
                    )
            surviving.sort()

        # Phase 2: full parallel verification for surviving candidates
        if len(surviving) == 1:
            idx = surviving[0]
            results[idx] = verify_all_v2_gates_fast(
                cfgs[idx],
                connectomes=conns,
                max_workers=max_workers,
                fast_fail=fast_fail,
                check_dn4_eff_blank=check_dn4_eff_blank,
                check_tonic=check_tonic,
                init_state=init_state,
                pool_dir=pool_dir,
                streams_dir=streams_dir,
                executor=pool,
            )
        elif len(surviving) > 1:
            opts = dict(
                fast_fail=fast_fail,
                check_dn4_eff_blank=check_dn4_eff_blank,
                check_tonic=check_tonic,
                init_state=init_state,
                pool_dir=str(pool_dir),
                streams_dir=str(streams_dir),
            )
            futs = [
                pool.submit(_candidate_screen_worker, (i, cfgs[i], opts))
                for i in surviving
            ]
            for fut in as_completed(futs):
                idx, rep = fut.result()
                results[idx] = rep

    return [r for r in results if r is not None]

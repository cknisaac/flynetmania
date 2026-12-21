"""Upgraded RTX 3080 CUDA Engine (`level5-v2-cuda-sram-001`) for Level 5 v2 Biological Brain.

Upgrades over `Level5V2BatchedGPU` (`synapses/level5_v2_fast_engine.py`):
  1. **On-Chip `__shared__` SRAM Residency (<= 48 KB/block, 2 blocks/SM):**
     Loads each fly's hot per-ms neural state (VPN, KC_gd, KC_abp, APL/DPM, Aud, VDN,
     MBON17, FBN6/8, DANs, CX PFL3, LAL, DNs, VNC, configs, offsets, and spike counters)
     into `__shared__` SRAM at chunk entry, steps all 1 ms substeps strictly inside SRAM,
     and writes back to global VRAM only at chunk exit.
  2. **`block = (512, 1, 1)` (16 warps/block) & Compact L1 I-Cache Footprint:**
     Updates all 423 KCs (`295 KC_gd + 128 KC_abp`) in a single unified warp pass,
     merges `coba_2c_dev` call sites across CX/FBN/Relays/DANs, unifies sparse active-edge
     plasticity across L/R/AB/Aud, uses uniform broadcast active-VPN -> `KC_abp` 4-way
     accumulation, and cuts `__syncthreads()` barriers by >3x.
  3. **Full-Episode VRAM Pre-Load (Zero Inter-Chunk H2D Stalls):**
     Uploads episode `(kc_l, kc_r, dn4, tonic4, aud)` directly into GPU VRAM once per
     episode (with automatic chunked streaming fallback when exceeding `vram_budget_mb`),
     and replays TDR-safe `CUDAGraph` sub-chunks (`steps_per_launch = chunk_frames`,
     each `< 0.5 s` even at `B = 64`).
  4. **Mixed-Precision `fp16` / `bf16` Tensor Core `FlyVis` Benchmark:**
     `benchmark_flyvis_amp_gpu` compares `fp32` vs `bfloat16` vs `float16` `OsuFlyVisEncoder`
     throughput, numerical fidelity (`max_abs_diff`, `pearson_r`), and closed-loop
     `lazer_acc` parity on `runs/osu-user-maps/pool/04_cc_omega.osu`.
"""
from __future__ import annotations

from functools import lru_cache
import time
from typing import Any

import numpy as np
import torch

from .coba_spiking_vpn import CC_E_L
from .deep_mb_biochem import MOLECULAR_PARAMS
from .level5_embodied_closed_loop import _init_weights_and_homeo
from .level5_unified_bio import COBA_VNC_PARAMS, init_coba_vnc_state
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
)
from .level5_v2_unified import DEFAULT_V2_UNIFIED_CFG
from .vnc_motor import verify_switch_events

# ---------------------------------------------------------------------------
# 1. Compact SRAM + block=512 + VRAM-Preload NVRTC Kernel
# ---------------------------------------------------------------------------

_V2_SRAM_CUDA_BODY = r"""
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float poisson_knuth(unsigned long long seed, int frame, int chan, float lam) {
    if (lam <= 0.0f) return 0.0f;
    unsigned long long st = seed * 0x9e3779b97f4a7c15ULL
        ^ ((unsigned long long)(frame + 1) * 0xbf58476d1ce4e5b9ULL)
        ^ ((unsigned long long)(chan + 17) * 0x94d049bb133111ebULL);
    if (lam <= 15.0f) {
        float L = expf(-lam);
        int k = 0;
        float p = 1.0f;
        do {
            k++;
            st = splitmix64(st);
            float u = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
            p *= u;
        } while (p > L && k < 64);
        return (float)(k - 1);
    }
    st = splitmix64(st);
    float u1 = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
    st = splitmix64(st);
    float u2 = ((float)((st >> 40) & 0xFFFFFFULL) + 1.0f) * (1.0f / 16777216.0f);
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    float v = floorf(lam + sqrtf(lam) * z + 0.5f);
    return v > 0.0f ? v : 0.0f;
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i(int v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ unsigned int warp_reduce_sum_u(unsigned int v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_min_f(float v) {
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void coba_2c_dev(
    float v_d, float v_s, float g_ahp, int ref, float g_d_exc, float g_d_inh,
    const float* cc,
    float* ov_d, float* ov_s, float* og_ahp, int* oref, int* osp
) {
    float inv_cd = cc[CC_INV_CD], inv_cs = cc[CC_INV_CS];
    float gld = cc[CC_GLD], gls = cc[CC_GLS], gc = cc[CC_GC];
    float e_exc = cc[CC_E_EXC], e_inh = cc[CC_E_INH], e_l = cc[CC_E_L], e_k = cc[CC_E_K];
    float v_th = cc[CC_V_TH], v_reset = cc[CC_V_RESET];
    int ref_steps = (int)cc[CC_REF_STEPS];
    float q_ahp = cc[CC_Q_AHP], dg_ahp = cc[CC_DG_AHP];

    float ge_d = g_d_exc > 0.0f ? g_d_exc : 0.0f;
    float gi_d = g_d_inh > 0.0f ? g_d_inh : 0.0f;
    float g_ahp_n = q_ahp * g_ahp;
    if (ref > 0) {
        float gd = gld + ge_d + gi_d + gc;
        float id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh + gc * v_reset;
        float vd_inf = id_tot / gd;
        *ov_d = vd_inf + (v_d - vd_inf) * expf(-inv_cd * gd);
        *ov_s = v_reset;
        *og_ahp = g_ahp_n;
        *oref = ref - 1;
        *osp = 0;
    } else {
        float gd = gld + ge_d + gi_d + gc;
        float id_tot = gld * e_l + ge_d * e_exc + gi_d * e_inh;
        float gs = gls + g_ahp_n + gc;
        float is_tot = gls * e_l + g_ahp_n * e_k;
        float a11 = 1.0f + inv_cd * gd;
        float a12 = -inv_cd * gc;
        float a21 = -inv_cs * gc;
        float a22 = 1.0f + inv_cs * gs;
        float rhs_d = v_d + inv_cd * id_tot;
        float rhs_s = v_s + inv_cs * is_tot;
        float det = a11 * a22 - a12 * a21;
        float v_d_n = (a22 * rhs_d - a12 * rhs_s) / det;
        float v_s_n = (-a21 * rhs_d + a11 * rhs_s) / det;
        *ov_d = v_d_n;
        if (v_s_n >= v_th) {
            *ov_s = v_reset;
            *oref = ref_steps;
            *og_ahp = g_ahp_n + dg_ahp;
            *osp = 1;
        } else {
            *ov_s = v_s_n;
            *oref = 0;
            *og_ahp = g_ahp_n;
            *osp = 0;
        }
    }
}

__device__ __forceinline__ void coba_lif_dev(
    float v, int ref, float inv_c, float gl, float ge, float gi,
    float e_exc, float e_inh, float e_l, float v_th, float v_reset, int ref_steps,
    float* ov, int* oref, int* osp
) {
    if (ref > 0) {
        *ov = v_reset; *oref = ref - 1; *osp = 0;
        return;
    }
    float ge_p = ge > 0.0f ? ge : 0.0f;
    float gi_p = gi > 0.0f ? gi : 0.0f;
    float gtot = gl + ge_p + gi_p;
    float vinf = (gl * e_l + ge_p * e_exc + gi_p * e_inh) / gtot;
    float vn = vinf + (v - vinf) * expf(-inv_c * gtot);
    if (vn >= v_th) {
        *ov = v_reset; *oref = ref_steps; *osp = 1;
    } else {
        *ov = vn; *oref = 0; *osp = 0;
    }
}

__device__ __forceinline__ int judge_shaping_dev(float delta, const float* win5) {
    float ad = delta >= 0.0f ? delta : -delta;
    for (int i = 0; i < 5; ++i) {
        if (ad <= win5[i]) return i;
    }
    if (ad <= win5[4] + 37.0f) return 5;
    return -1;
}

extern "C"
__global__ __launch_bounds__(512, 1) void v2_sram_chunk_kernel(
    const int* __restrict__ ci32,
    const float* __restrict__ cf32,
    const int* __restrict__ coff,
    float* __restrict__ all_fstate,
    int* __restrict__ all_istate,
    double* __restrict__ all_dacc,
    long long* __restrict__ all_spcnt,
    const float* __restrict__ all_fcfg,
    const int* __restrict__ all_icfg,
    const int* __restrict__ all_targets,
    const int* __restrict__ all_target_ln_end,
    const float* __restrict__ in_kc_l,
    const float* __restrict__ in_kc_r,
    const float* __restrict__ in_dn4,
    const float* __restrict__ in_tonic4,
    const float* __restrict__ in_aud,
    unsigned char* __restrict__ out_ev,
    const int* __restrict__ chunk_meta,
    int max_t_flat
) {
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    const int f_start = chunk_meta[0];
    const int cur_len = chunk_meta[1];
    if (cur_len <= 0) return;
    const int cf_off = chunk_meta[2];
    const int cf_count = chunk_meta[3];
    const int in_frame_base = chunk_meta[4];
    const int in_stride = chunk_meta[5];
    const int out_stride = chunk_meta[6];

    const int* ic_glob = all_icfg + (size_t)b * ICFG_STRIDE;
    const int n_frames_b = ic_glob[IC_n_frames];
    if (f_start + cf_off >= n_frames_b) return;

    float* fs = all_fstate + (size_t)b * FSTATE_STRIDE;
    int* is = all_istate + (size_t)b * ISTATE_STRIDE;
    double* dacc = all_dacc + (size_t)b * 7;
    long long* spcnt = all_spcnt + (size_t)b * SPCNT_STRIDE;
    const float* fc_glob = all_fcfg + (size_t)b * FCFG_STRIDE;
    const int* tgt_b = all_targets + (size_t)b * max_t_flat;
    const int* tln_b = all_target_ln_end + (size_t)b * max_t_flat;

    // -----------------------------------------------------------------------
    // On-chip __shared__ SRAM (< 48 KB -> allows 2 blocks/SM on RTX 3080)
    // -----------------------------------------------------------------------
    __shared__ float s_fc[FCFG_STRIDE];
    __shared__ int s_ic[ICFG_STRIDE];
    __shared__ int s_coff[N_COFF];
    __shared__ float s_pre[5]; // inv_km_a, inv_kh_a, inv_kca, neg_dt_invc, inv_n_dan

    // VPN (295)
    __shared__ float s_ad[295], s_gin[295], s_v_vpn[295], s_sf_vpn[295], s_vpn[295];
    __shared__ short s_r_vpn[295];

    // Unified KC[423]: 0..294 = KC_gd, 295..422 = KC_abp
    __shared__ float s_v_kc[423], s_vp_kc[423], s_r_kc[423], s_gsfa_kc[423], s_s_kc[423];
    __shared__ float s_ma_kc[423], s_ha_kc[423], s_mc_kc[423], s_ca_kc[423], s_drv_kc[423], s_rcam_kc[423];

    // APL & DPM (2)
    __shared__ float s_apl[2], v_apl_mv[2], v_dpm_mv[2], v_dpm[2], s_dpm_gaba[2], dpm_5ht[2];

    // Auditory (24) & VDN (16)
    __shared__ float s_ad_aud[MAX_AUD], s_v_aud[MAX_AUD], s_sf_aud[MAX_AUD], s_aud[MAX_AUD];
    __shared__ short s_r_aud[MAX_AUD];
    __shared__ float s_dn_ad[4], s_dn_on[4], s_v_vdn[16], s_sf_vdn[16], s_vdn_each[16], s_g_in_vdn[16], s_r_vis_dn_ema[4];
    __shared__ short s_r_vdn[16];

    // MBON17 (17) & FBN6/8
    __shared__ float s_vd_m17[17], s_vs_m17[17], s_ahp_m17[17], s17[17], s17_next[17], ge_m17[17], gi_m17[17], s_h17[17];
    __shared__ short s_ref_m17[17];
    __shared__ float s_vd_fbn6[6], s_vs_fbn6[6], s_ahp_fbn6[6], s_fbn8[8], s_fbn_prev[8];
    __shared__ short s_ref_fbn6[6];

    // DANs (64 + 8 pools) & Relays (2)
    __shared__ float s_vd_dan[64], s_vs_dan[64], s_ahp_dan[64], s_u_ves_dan[64], s_x_ves_dan[64], s_ge_bg_dan[64], s_gi_bg_dan[64];
    __shared__ short s_ref_dan[64];
    __shared__ float s_pam_pool[4], s_ppl1_pool[4], c_pam[4], c_ppl1[4], g_us_pam[4], g_us_ppl1[4];
    __shared__ float s_nos_dan[8], s_cgmp_dan[8], s_d1_des_dan[8], s_gq_dan[8];
    __shared__ float s_r_dn_hz[4], s_p_dn[4], s_gsp[4], s_gsn[4], s_gd1p[4], s_gd1n[4], s_d2_boost[4];
    __shared__ float s_relay_st[8];
    __shared__ short s_relay_ref[2];

    // CX PFL3 (FB 64, Col 192, P3 24)
    __shared__ float s_vd_fb[MAX_FB], s_vs_fb[MAX_FB], s_ahp_fb[MAX_FB], s_fb[MAX_FB], s_fb_prev[MAX_FB];
    __shared__ short s_ref_fb[MAX_FB];
    __shared__ float s_vd_col[MAX_COL], s_vs_col[MAX_COL], s_ahp_col[MAX_COL], s_col[MAX_COL], s_col_prev[MAX_COL], s_ge_col_rest[MAX_COL];
    __shared__ short s_ref_col[MAX_COL];
    __shared__ float s_vd_p3[24], s_vs_p3[24], s_ahp_p3[24], s_p3[24], s_p3_prev[24], s_ge_epg_p3_const[24];
    __shared__ short s_ref_p3[24];

    // LAL/PS (32) + DNs (4) + VNC (4x28)
    __shared__ float s_vd_in[MAX_IN], s_vs_in[MAX_IN], s_ahp_in[MAX_IN], s_in[MAX_IN], s_in_prev[MAX_IN];
    __shared__ short s_ref_in[MAX_IN];
    __shared__ float s_dn_in[4], s_dn_dir[4], g_dn6_cx[6];
    __shared__ float s_vd_dn[4], s_vs_dn[4], s_ahp_dn[4], s_m_a_dn[4], s_h_a_dn[4], s_s_bge[4], s_s_bgi[4];
    __shared__ short s_ref_dn[4], dn_prev_sp[4];
    __shared__ float s_vnc_st[4 * 28], s_vnc_neck[4 * NECK_LEN];
    __shared__ short s_vnc_nmj_s[4 * NMJ_LEN], s_vnc_nmj_f[4 * NMJ_LEN], s_vnc_nmj_e[4 * NMJ_LEN];
    __shared__ int s_pressed[4], s_last_up[4], s_j_ptr[4], s_active_ln_end[4];

    // Scratch, spike counters & reductions
    __shared__ unsigned int s_spcnt[SPCNT_STRIDE];
    __shared__ float red0[512], red1[32];
    __shared__ float bg_exc_f[4], bg_inh_f[4], dan_bg_exc_f[64], dan_bg_inh_f[64];
    __shared__ float g_lc10_dn[4], vnc_drive_5x4[20], vnc_ext_snap[4], switch_val[4], emitted_k[4];
    __shared__ int dn_fired_f[4], sp_pam_f[4], sp_ppl1_f[4], new_down_k[4], new_up_k[4];
    __shared__ float sh_kc_dan_ppl1, sh_kc_dan_pam, sh_s_m20, sh_s_lal, sh_kc_vis_act;
    __shared__ float sh_dpm_in0, sh_dpm_in1, sh_sa_sum;
    __shared__ int sh_any_dn_cd, sh_step_ms_vnc;
    __shared__ double sh_dacc[5];
    __shared__ float sh_qc[17], sh_kr_gp[4], sh_kr_gn[4], sh_bp[4], sh_bn[4];

    // -----------------------------------------------------------------------
    // Load config + state from global VRAM -> __shared__ SRAM ONCE at entry
    // -----------------------------------------------------------------------
    if (tid < FCFG_STRIDE) s_fc[tid] = fc_glob[tid];
    if (tid < ICFG_STRIDE) s_ic[tid] = ic_glob[tid];
    if (tid < N_COFF) s_coff[tid] = coff[tid];
    if (tid < SPCNT_STRIDE) s_spcnt[tid] = 0u;
    if (tid < 5) sh_dacc[tid] = 0.0;
    __syncthreads();
    if (tid == 0) {
        s_pre[0] = 1.0f / s_fc[FC_shaker_k_m_mv];
        s_pre[1] = 1.0f / s_fc[FC_shaker_k_h_mv];
        s_pre[2] = 1.0f / s_fc[FC_cac_k_mv];
        s_pre[3] = -(s_fc[FC_dt_kc] * s_fc[FC_kc_coeffs + KC_INV_C]);
        s_pre[4] = 1.0f / (float)s_ic[IC_n_dan_pool];
    }

    const int sub_kc = s_ic[IC_sub_kc];
    const int n_aud = s_ic[IC_n_aud];
    const int n_dan_pool = s_ic[IC_n_dan_pool];
    const int is_global = s_ic[IC_is_global];
    const int enable_lal = s_ic[IC_enable_lal];
    const int enable_cx_pfl3 = s_ic[IC_enable_cx_pfl3];
    const int gda_cd_frames = s_ic[IC_gda_cd_frames];
    const int min_rel = s_ic[IC_min_rel];
    const int has_tonic4 = s_ic[IC_has_tonic4];
    const int visual_off = s_ic[IC_visual_off];
    const int n_el = s_ic[IC_n_el];
    const int n_er = s_ic[IC_n_er];
    const int n_ea = s_ic[IC_n_ea];
    const int n_fb = s_ic[IC_n_fb];
    const int n_col = s_ic[IC_n_col];
    const int n_in = s_ic[IC_n_in];
    const unsigned long long rng_seed = ((unsigned long long)(unsigned int)s_ic[IC_rng_seed_hi] << 32)
                                      | (unsigned long long)(unsigned int)s_ic[IC_rng_seed_lo];

    if (tid < 295) {
        s_ad[tid] = fs[FS_ad + tid];
        s_gin[tid] = fs[FS_gin + tid];
        s_v_vpn[tid] = fs[FS_v_vpn + tid];
        s_sf_vpn[tid] = fs[FS_sf_vpn + tid];
        s_vpn[tid] = fs[FS_s_vpn + tid];
        s_r_vpn[tid] = (short)is[IS_r_vpn + tid];

        s_v_kc[tid] = fs[FS_v_g + tid];
        s_r_kc[tid] = fs[FS_r_g + tid];
        s_gsfa_kc[tid] = fs[FS_g_sfa_g + tid];
        s_s_kc[tid] = fs[FS_s_g + tid];
        s_ma_kc[tid] = fs[FS_m_ag + tid];
        s_ha_kc[tid] = fs[FS_h_ag + tid];
        s_mc_kc[tid] = fs[FS_m_cg + tid];
        s_ca_kc[tid] = fs[FS_ca_g + tid];
        s_drv_kc[tid] = fs[FS_g_exc_g + tid];
        s_rcam_kc[tid] = fs[FS_rcam_g + tid];
    } else if (tid < 423) {
        int a = tid - 295;
        s_v_kc[tid] = fs[FS_v_a + a];
        s_r_kc[tid] = fs[FS_r_a + a];
        s_gsfa_kc[tid] = fs[FS_g_sfa_a + a];
        s_s_kc[tid] = fs[FS_s_a + a];
        s_ma_kc[tid] = fs[FS_m_aa + a];
        s_ha_kc[tid] = fs[FS_h_aa + a];
        s_mc_kc[tid] = fs[FS_m_ca + a];
        s_ca_kc[tid] = fs[FS_ca_a + a];
        s_drv_kc[tid] = fs[FS_g_drv_a + a];
        s_rcam_kc[tid] = fs[FS_rcam_a + a];
    }
    if (tid < n_col) {
        s_vd_col[tid] = fs[FS_vd_col + tid];
        s_vs_col[tid] = fs[FS_vs_col + tid];
        s_ahp_col[tid] = fs[FS_ahp_col + tid];
        s_col[tid] = fs[FS_s_col + tid];
        s_ge_col_rest[tid] = fs[FS_ge_col_rest + tid];
        s_ref_col[tid] = (short)is[IS_ref_col + tid];
    }
    if (tid < n_fb) {
        s_vd_fb[tid] = fs[FS_vd_fb + tid];
        s_vs_fb[tid] = fs[FS_vs_fb + tid];
        s_ahp_fb[tid] = fs[FS_ahp_fb + tid];
        s_fb[tid] = fs[FS_s_fb + tid];
        s_ref_fb[tid] = (short)is[IS_ref_fb + tid];
    }
    if (tid < 64) {
        s_vd_dan[tid] = fs[FS_vd_dan + tid];
        s_vs_dan[tid] = fs[FS_vs_dan + tid];
        s_ahp_dan[tid] = fs[FS_ahp_dan + tid];
        s_u_ves_dan[tid] = fs[FS_u_ves_dan + tid];
        s_x_ves_dan[tid] = fs[FS_x_ves_dan + tid];
        s_ge_bg_dan[tid] = fs[FS_ge_bg_dan + tid];
        s_gi_bg_dan[tid] = fs[FS_gi_bg_dan + tid];
        s_ref_dan[tid] = (short)is[IS_ref_dan + tid];
    }
    if (tid < 112) s_vnc_st[tid] = fs[FS_vnc_st + tid];
    if (tid < 4 * NECK_LEN) s_vnc_neck[tid] = fs[FS_vnc_neck + tid];
    if (tid < 4 * NMJ_LEN) {
        s_vnc_nmj_s[tid] = (short)is[IS_vnc_nmj_s + tid];
        s_vnc_nmj_f[tid] = (short)is[IS_vnc_nmj_f + tid];
        s_vnc_nmj_e[tid] = (short)is[IS_vnc_nmj_e + tid];
    }
    if (tid < 24) {
        s_vd_p3[tid] = fs[FS_vd_p3 + tid];
        s_vs_p3[tid] = fs[FS_vs_p3 + tid];
        s_ahp_p3[tid] = fs[FS_ahp_p3 + tid];
        s_p3[tid] = fs[FS_s_p3 + tid];
        s_ge_epg_p3_const[tid] = fs[FS_ge_epg_p3_const + tid];
        s_ref_p3[tid] = (short)is[IS_ref_p3 + tid];
    }
    if (tid < n_aud) {
        s_ad_aud[tid] = fs[FS_ad_aud + tid];
        s_v_aud[tid] = fs[FS_v_aud + tid];
        s_sf_aud[tid] = fs[FS_sf_aud + tid];
        s_aud[tid] = fs[FS_s_aud + tid];
        s_r_aud[tid] = (short)is[IS_r_aud + tid];
    }
    if (tid < n_in) {
        s_vd_in[tid] = fs[FS_vd_in + tid];
        s_vs_in[tid] = fs[FS_vs_in + tid];
        s_ahp_in[tid] = fs[FS_ahp_in + tid];
        s_in[tid] = fs[FS_s_in + tid];
        s_ref_in[tid] = (short)is[IS_ref_in + tid];
    }
    if (tid < 17) {
        s_vd_m17[tid] = fs[FS_vd_m17 + tid];
        s_vs_m17[tid] = fs[FS_vs_m17 + tid];
        s_ahp_m17[tid] = fs[FS_ahp_m17 + tid];
        s17[tid] = fs[FS_s_m17 + tid];
        ge_m17[tid] = fs[FS_ge_m17 + tid];
        gi_m17[tid] = fs[FS_gi_m17 + tid];
        s_h17[tid] = fs[FS_h17 + tid];
        s_ref_m17[tid] = (short)is[IS_ref_m17 + tid];
    }
    if (tid < 16) {
        s_v_vdn[tid] = fs[FS_v_vdn + tid];
        s_sf_vdn[tid] = fs[FS_sf_vdn + tid];
        s_vdn_each[tid] = fs[FS_s_vdn_each + tid];
        s_g_in_vdn[tid] = fs[FS_g_in_vdn + tid];
        s_r_vdn[tid] = (short)is[IS_r_vdn + tid];
    }
    if (tid < 8) {
        s_fbn8[tid] = fs[FS_s_fbn8 + tid];
        s_nos_dan[tid] = fs[FS_nos_dan + tid];
        s_cgmp_dan[tid] = fs[FS_cgmp_dan + tid];
        s_d1_des_dan[tid] = fs[FS_d1_des_dan + tid];
        s_gq_dan[tid] = fs[FS_gq_dan + tid];
        s_relay_st[tid] = fs[FS_relay_st + tid];
    }
    if (tid < 6) {
        s_vd_fbn6[tid] = fs[FS_vd_fbn6 + tid];
        s_vs_fbn6[tid] = fs[FS_vs_fbn6 + tid];
        s_ahp_fbn6[tid] = fs[FS_ahp_fbn6 + tid];
        s_ref_fbn6[tid] = (short)is[IS_ref_fbn6 + tid];
    }
    if (tid < 4) {
        s_dn_ad[tid] = fs[FS_dn_ad + tid];
        s_dn_on[tid] = fs[FS_dn_on + tid];
        s_r_vis_dn_ema[tid] = fs[FS_r_vis_dn_ema + tid];
        s_pam_pool[tid] = fs[FS_s_dan_pool + tid];
        s_ppl1_pool[tid] = fs[FS_s_dan_pool + 4 + tid];
        c_pam[tid] = fs[FS_c_dan + tid];
        c_ppl1[tid] = fs[FS_c_dan + 4 + tid];
        g_us_pam[tid] = fs[FS_g_us_dan + tid];
        g_us_ppl1[tid] = fs[FS_g_us_dan + 4 + tid];
        s_r_dn_hz[tid] = fs[FS_r_dn_hz + tid];
        s_p_dn[tid] = fs[FS_p_dn + tid];
        s_gsp[tid] = fs[FS_gsp + tid];
        s_gsn[tid] = fs[FS_gsn + tid];
        s_gd1p[tid] = fs[FS_gd1p + tid];
        s_gd1n[tid] = fs[FS_gd1n + tid];
        s_d2_boost[tid] = fs[FS_d2_boost + tid];
        s_dn_in[tid] = fs[FS_s_dn_in + tid];
        s_dn_dir[tid] = fs[FS_s_dn_dir + tid];
        s_vd_dn[tid] = fs[FS_vd_dn + tid];
        s_vs_dn[tid] = fs[FS_vs_dn + tid];
        s_ahp_dn[tid] = fs[FS_ahp_dn + tid];
        s_m_a_dn[tid] = fs[FS_m_a_dn + tid];
        s_h_a_dn[tid] = fs[FS_h_a_dn + tid];
        s_s_bge[tid] = fs[FS_s_bge + tid];
        s_s_bgi[tid] = fs[FS_s_bgi + tid];
        s_ref_dn[tid] = (short)is[IS_ref_dn + tid];
        dn_prev_sp[tid] = (short)is[IS_dn_prev_sp + tid];
        s_pressed[tid] = is[IS_pressed + tid];
        s_last_up[tid] = is[IS_last_up + tid];
        s_j_ptr[tid] = is[IS_j_ptr + tid];
        s_active_ln_end[tid] = is[IS_active_ln_end + tid];
    }
    if (tid < 2) {
        s_apl[tid] = fs[FS_s_apl + tid];
        v_apl_mv[tid] = fs[FS_v_apl_mv + tid];
        v_dpm_mv[tid] = fs[FS_v_dpm_mv + tid];
        v_dpm[tid] = fs[FS_v_dpm + tid];
        s_dpm_gaba[tid] = fs[FS_s_dpm_gaba + tid];
        dpm_5ht[tid] = fs[FS_dpm_5ht + tid];
        s_relay_ref[tid] = (short)is[IS_relay_ref + tid];
    }
    __syncwarp();
    if (tid == 0) {
        sh_s_m20 = s_relay_st[0];
        sh_s_lal = s_relay_st[4];
        sh_any_dn_cd = is[IS_any_dn_cd];
        sh_step_ms_vnc = is[IS_step_ms_vnc];
    }
    __syncthreads();

    // Pointer & config macros via s_coff / s_fc (zero persistent registers)
    #define mptr_l (ci32 + s_coff[OI_mptr_l])
    #define edge_u_l (ci32 + s_coff[OI_edge_u_l])
    #define edge_m_l (ci32 + s_coff[OI_edge_m_l])
    #define edge_kd_l (ci32 + s_coff[OI_edge_kd_l])
    #define mptr_r (ci32 + s_coff[OI_mptr_r])
    #define edge_u_r (ci32 + s_coff[OI_edge_u_r])
    #define edge_m_r (ci32 + s_coff[OI_edge_m_r])
    #define mptr_a (ci32 + s_coff[OI_mptr_a])
    #define edge_u_a (ci32 + s_coff[OI_edge_u_a])
    #define edge_m_a (ci32 + s_coff[OI_edge_m_a])
    #define edge_kd_a (ci32 + s_coff[OI_edge_kd_a])
    #define kcgd_in_p (ci32 + s_coff[OI_kcgd_in_p])
    #define kcgd_in_i (ci32 + s_coff[OI_kcgd_in_i])
    #define kcabp_in_p (ci32 + s_coff[OI_kcabp_in_p])
    #define kcabp_in_i (ci32 + s_coff[OI_kcabp_in_i])
    #define gap_g_p (ci32 + s_coff[OI_gap_g_p])
    #define gap_g_i (ci32 + s_coff[OI_gap_g_i])
    #define gap_a_p (ci32 + s_coff[OI_gap_a_p])
    #define gap_a_i (ci32 + s_coff[OI_gap_a_i])
    #define m17_m17_in_p (ci32 + s_coff[OI_m17_m17_in_p])
    #define m17_m17_in_i (ci32 + s_coff[OI_m17_m17_in_i])
    #define m17_fbn6_in_p (ci32 + s_coff[OI_m17_fbn6_in_p])
    #define m17_fbn6_in_i (ci32 + s_coff[OI_m17_fbn6_in_i])
    #define fbn8_fbn6_in_p (ci32 + s_coff[OI_fbn8_fbn6_in_p])
    #define fbn8_fbn6_in_i (ci32 + s_coff[OI_fbn8_fbn6_in_i])
    #define m17_fb_in_p (ci32 + s_coff[OI_m17_fb_in_p])
    #define m17_fb_in_i (ci32 + s_coff[OI_m17_fb_in_i])
    #define fb_col_in_p (ci32 + s_coff[OI_fb_col_in_p])
    #define fb_col_in_i (ci32 + s_coff[OI_fb_col_in_i])
    #define col_col_in_p (ci32 + s_coff[OI_col_col_in_p])
    #define col_col_in_i (ci32 + s_coff[OI_col_col_in_i])
    #define col_p3_in_p (ci32 + s_coff[OI_col_p3_in_p])
    #define col_p3_in_i (ci32 + s_coff[OI_col_p3_in_i])
    #define fb_p3_in_p (ci32 + s_coff[OI_fb_p3_in_p])
    #define fb_p3_in_i (ci32 + s_coff[OI_fb_p3_in_i])
    #define p3_p3_in_p (ci32 + s_coff[OI_p3_p3_in_p])
    #define p3_p3_in_i (ci32 + s_coff[OI_p3_p3_in_i])
    #define p3_dn6_in_p (ci32 + s_coff[OI_p3_dn6_in_p])
    #define p3_dn6_in_i (ci32 + s_coff[OI_p3_dn6_in_i])
    #define p3_lal18_in_p (ci32 + s_coff[OI_p3_lal18_in_p])
    #define p3_lal18_in_i (ci32 + s_coff[OI_p3_lal18_in_i])
    #define lal_dn_in_p (ci32 + s_coff[OI_lal_dn_in_p])
    #define lal_dn_in_i (ci32 + s_coff[OI_lal_dn_in_i])
    #define lal_mb_in_p (ci32 + s_coff[OI_lal_mb_in_p])
    #define lal_mb_in_i (ci32 + s_coff[OI_lal_mb_in_i])
    #define lal_in_in_p (ci32 + s_coff[OI_lal_in_in_p])
    #define lal_in_in_i (ci32 + s_coff[OI_lal_in_in_i])
    #define lal_in_dn_p (ci32 + s_coff[OI_lal_in_dn_p])
    #define lal_in_dn_i (ci32 + s_coff[OI_lal_in_dn_i])

    #define edge_dend_l (cf32 + s_coff[OF_edge_dend_l])
    #define edge_dend_r (cf32 + s_coff[OF_edge_dend_r])
    #define edge_dend_a (cf32 + s_coff[OF_edge_dend_a])
    #define w_shared_kcabp (cf32 + s_coff[OF_w_shared_kcabp])
    #define kcgd_in_w (cf32 + s_coff[OF_kcgd_in_w])
    #define kcabp_in_w (cf32 + s_coff[OF_kcabp_in_w])
    #define gap_g_w (cf32 + s_coff[OF_gap_g_w])
    #define gap_a_w (cf32 + s_coff[OF_gap_a_w])
    #define kcgd_to_dpm_w0 (cf32 + s_coff[OF_kcgd_to_dpm_w0])
    #define kcgd_to_dpm_w1 (cf32 + s_coff[OF_kcgd_to_dpm_w1])
    #define dpm_to_kcgd_w0 (cf32 + s_coff[OF_dpm_to_kcgd_w0])
    #define dpm_to_kcgd_w1 (cf32 + s_coff[OF_dpm_to_kcgd_w1])
    #define kcabp_to_dpm_w0 (cf32 + s_coff[OF_kcabp_to_dpm_w0])
    #define kcabp_to_dpm_w1 (cf32 + s_coff[OF_kcabp_to_dpm_w1])
    #define dpm_to_kcabp_w0 (cf32 + s_coff[OF_dpm_to_kcabp_w0])
    #define dpm_to_kcabp_w1 (cf32 + s_coff[OF_dpm_to_kcabp_w1])
    #define kcgd_dan_ppl1 (cf32 + s_coff[OF_kcgd_dan_ppl1])
    #define kcgd_dan_pam (cf32 + s_coff[OF_kcgd_dan_pam])
    #define kcabp_dan_ppl1 (cf32 + s_coff[OF_kcabp_dan_ppl1])
    #define kcabp_dan_pam (cf32 + s_coff[OF_kcabp_dan_pam])
    #define m17_m17_in_w (cf32 + s_coff[OF_m17_m17_in_w])
    #define m17_fbn6_in_w (cf32 + s_coff[OF_m17_fbn6_in_w])
    #define fbn8_fbn6_in_w (cf32 + s_coff[OF_fbn8_fbn6_in_w])
    #define fbn8_dan_pam (cf32 + s_coff[OF_fbn8_dan_pam])
    #define fbn8_dan_ppl1 (cf32 + s_coff[OF_fbn8_dan_ppl1])
    #define m17_pam_w (cf32 + s_coff[OF_m17_pam_w])
    #define m17_ppl1_w (cf32 + s_coff[OF_m17_ppl1_w])
    #define m17_fb_in_w (cf32 + s_coff[OF_m17_fb_in_w])
    #define fb_col_in_w (cf32 + s_coff[OF_fb_col_in_w])
    #define col_col_in_w (cf32 + s_coff[OF_col_col_in_w])
    #define col_p3_in_w (cf32 + s_coff[OF_col_p3_in_w])
    #define fb_p3_in_w (cf32 + s_coff[OF_fb_p3_in_w])
    #define p3_p3_in_w (cf32 + s_coff[OF_p3_p3_in_w])
    #define p3_dn6_in_w (cf32 + s_coff[OF_p3_dn6_in_w])
    #define p3_lal18_in_w (cf32 + s_coff[OF_p3_lal18_in_w])
    #define lal_dn_in_w (cf32 + s_coff[OF_lal_dn_in_w])
    #define lal_mb_in_w (cf32 + s_coff[OF_lal_mb_in_w])
    #define lal_in_in_w (cf32 + s_coff[OF_lal_in_in_w])
    #define lal_in_dn_w (cf32 + s_coff[OF_lal_in_dn_w])
    #define lal_rl_in (cf32 + s_coff[OF_lal_rl_in])
    #define lal_dn_dn (cf32 + s_coff[OF_lal_dn_dn])
    #define m17_pol (cf32 + s_coff[OF_m17_pol])

    float v_min_th = (float)dacc[DA_v_min_all];
    float v_max_th = (float)dacc[DA_v_max_all];

    #define f_g_vpn_drive (s_fc[FC_g_vpn_drive_ns])
    #define f_q_vad (s_fc[FC_q_vad])
    #define f_g_vpn_ad (s_fc[FC_g_vpn_ad])
    #define f_kc_syn_scale (s_fc[FC_kc_syn_scale])
    #define f_g_kcabp_drive (s_fc[FC_g_kcabp_drive_ns])
    #define f_g_kc_kc (s_fc[FC_g_kc_kc_ns])
    #define f_g_kcabp_rec (s_fc[FC_g_kcabp_rec_ns])
    #define f_kcabp_scale (s_fc[FC_kcabp_scale])
    #define f_g_dpm_kc (s_fc[FC_g_dpm_to_kc_ns])
    #define f_g_dpm_kcabp (s_fc[FC_g_dpm_to_kcabp_ns])
    #define f_g_dpm_apl (s_fc[FC_g_dpm_to_apl])
    #define f_g_dpm_m11 (s_fc[FC_g_dpm_to_mbon11_ns])
    #define f_dpm_scale (s_fc[FC_dpm_scale])
    #define f_g_gap_g (s_fc[FC_g_gap_g_ns])
    #define f_g_gap_a (s_fc[FC_g_gap_a_ns])
    #define f_g_gap_ad (s_fc[FC_g_gap_ad_ns])
    #define f_g_kc_apl (s_fc[FC_g_kc_to_apl_ns])
    #define f_inv_c_apl (s_fc[FC_inv_c_apl])
    #define f_g_l_apl (s_fc[FC_g_l_apl])
    #define f_g_kc_dpm (s_fc[FC_g_kc_to_dpm_coba_ns])
    #define f_inv_c_dpm (s_fc[FC_inv_c_dpm])
    #define f_g_l_dpm (s_fc[FC_g_l_dpm])
    #define f_g_bar_a_kc (s_fc[FC_g_bar_a_kc_ns])
    #define f_g_bar_a_dn (s_fc[FC_g_bar_a_dn_ns])
    #define f_qm_a (s_fc[FC_qm_a])
    #define f_qm_a_1ms (s_fc[FC_qm_a_1ms])
    #define f_qh_a (s_fc[FC_qh_a])
    #define f_qh_a_1ms (s_fc[FC_qh_a_1ms])
    #define f_cac_scale (s_fc[FC_cac_scale])
    #define f_qm_ca (s_fc[FC_qm_ca])
    #define f_e_ca (s_fc[FC_e_ca])
    #define f_v_ap_peak (s_fc[FC_v_ap_peak])
    #define f_cac_ca_dt (s_fc[FC_cac_ca_dt_scale])
    #define f_dt_kc (s_fc[FC_dt_kc])
    #define f_q_sfa_kc (s_fc[FC_q_sfa_kc])
    #define f_q_ca_kc (s_fc[FC_q_ca_kc])
    #define f_vhm_a (s_fc[FC_shaker_v_half_m_mv])
    #define f_inv_km_a (s_pre[0])
    #define f_vhh_a (s_fc[FC_shaker_v_half_h_mv])
    #define f_inv_kh_a (s_pre[1])
    #define f_vhca (s_fc[FC_cac_v_half_mv])
    #define f_inv_kca (s_pre[2])
    #define f_m0_a_el (s_fc[FC_m0_a_el])
    #define f_h0_a_el (s_fc[FC_h0_a_el])
    #define f_m0_a_rst (s_fc[FC_m0_a_rst])
    #define f_h0_a_rst (s_fc[FC_h0_a_rst])
    #define f_m0_ca_el (s_fc[FC_m0_ca_el])
    #define f_m0_ca_rst (s_fc[FC_m0_ca_rst])
    #define f_m0_ca_ap (s_fc[FC_m0_ca_ap])
    #define f_audio_scale (s_fc[FC_audio_scale])
    #define f_g_aud_drive (s_fc[FC_g_aud_drive_ns])
    #define f_q_aad (s_fc[FC_q_aad])
    #define f_g_aud_ad (s_fc[FC_g_aud_ad])
    #define f_aud_syn_scale (s_fc[FC_aud_syn_scale])
    #define f_g_aud_m_e (s_fc[FC_g_aud_mbon_exc_ns])
    #define f_g_aud_m_i (s_fc[FC_g_aud_mbon_inh_ns])
    #define f_dn4_mix (s_fc[FC_dn4_own_mix])
    #define f_q_dn_ad (s_fc[FC_q_dn_ad])
    #define f_g_vdn_drv (s_fc[FC_g_vpn_dn_drive_ns])
    #define f_g_vis_dn (s_fc[FC_g_vis_dn_ns])
    #define f_rate (s_fc[FC_rate])
    #define f_q_syn (s_fc[FC_q_syn])
    #define f_q_cx_syn (s_fc[FC_q_cx_syn])

    #define vpn_inv_c (s_fc[FC_vpn_coeffs + VC_INV_C])
    #define vpn_gl (s_fc[FC_vpn_coeffs + VC_GL])
    #define vpn_ee (s_fc[FC_vpn_coeffs + VC_E_EXC])
    #define vpn_el (s_fc[FC_vpn_coeffs + VC_E_L])
    #define vpn_ek (s_fc[FC_vpn_coeffs + VC_E_K])
    #define vpn_vth (s_fc[FC_vpn_coeffs + VC_V_TH])
    #define vpn_vrst (s_fc[FC_vpn_coeffs + VC_V_RESET])
    #define vpn_ref ((int)s_fc[FC_vpn_coeffs + VC_REF_STEPS])
    #define vpn_qsfa (s_fc[FC_vpn_coeffs + VC_Q_SFA])
    #define vpn_dgsfa (s_fc[FC_vpn_coeffs + VC_DG_SFA])
    #define vpn_qsyn (s_fc[FC_vpn_coeffs + VC_Q_SYN])

    #define kc_inv_c (s_fc[FC_kc_coeffs + KC_INV_C])
    #define kc_gl (s_fc[FC_kc_coeffs + KC_GL])
    #define kc_ee (s_fc[FC_kc_coeffs + KC_E_EXC])
    #define kc_ei (s_fc[FC_kc_coeffs + KC_E_INH])
    #define kc_el (s_fc[FC_kc_coeffs + KC_E_L])
    #define kc_ek (s_fc[FC_kc_coeffs + KC_E_K])
    #define kc_vth (s_fc[FC_kc_coeffs + KC_V_TH])
    #define kc_vrst (s_fc[FC_kc_coeffs + KC_V_RESET])
    #define kc_ref_ms ((float)((int)s_fc[FC_kc_coeffs + KC_REF_STEPS]))
    #define kc_dgsfa (s_fc[FC_kc_coeffs + KC_DG_SFA])
    #define kc_qsyn (s_fc[FC_kc_coeffs + KC_Q_SYN])
    #define kc_qapl (s_fc[FC_kc_coeffs + KC_Q_APL])
    #define kc_gv2k (s_fc[FC_kc_coeffs + KC_G_VPN_TO_KC])
    #define kc_gaplmax (s_fc[FC_kc_coeffs + KC_G_APL_MAX])
    #define kc_k2apl (s_fc[FC_kc_coeffs + KC_K2_APL])
    #define neg_dt_invc (s_pre[3])
    #define inv_n_dan (s_pre[4])

    const int n_active_pools = is_global ? 1 : 4;
    const int dan_tot_active = n_active_pools * n_dan_pool;

    const int cf_end = min(cur_len, cf_off + cf_count);
    for (int cf = cf_off; cf < cf_end; ++cf) {
        const int f_glob = f_start + cf;
        if (f_glob >= n_frames_b) break;
        const size_t in_idx = (size_t)b * in_stride + (size_t)(in_frame_base + cf);

        // -------------------------------------------------------------------
        // 0 + 1. Combined RNG, tonic4, Visual VPN & DN4 visual prep
        // -------------------------------------------------------------------
        if (tid < 295) {
            float xi = 0.0f;
            if (!visual_off) {
                xi = tid < 147
                    ? in_kc_l[in_idx * 147 + tid]
                    : in_kc_r[in_idx * 148 + (tid - 147)];
            }
            if (xi < 0.0f) xi = 0.0f;
            float adu = s_ad[tid];
            float tr = xi - f_g_vpn_ad * adu;
            s_gin[tid] = tr > 0.0f ? f_g_vpn_drive * tr : 0.0f;
            s_ad[tid] = f_q_vad * adu + (1.0f - f_q_vad) * xi;
        } else if (tid >= 320 && tid < 320 + 8 * n_dan_pool) {
            int d = tid - 320;
            dan_bg_exc_f[d] = poisson_knuth(rng_seed, f_glob, 8 + d, s_fc[FC_dan_bg_exc_lam]);
            dan_bg_inh_f[d] = poisson_knuth(rng_seed, f_glob, 72 + d, s_fc[FC_dan_bg_inh_lam]);
        } else if (tid >= 416 && tid < 420) {
            int k = tid - 416;
            bg_exc_f[k] = poisson_knuth(rng_seed, f_glob, k, s_fc[FC_bg_exc_lam]);
            bg_inh_f[k] = poisson_knuth(rng_seed, f_glob, 4 + k, s_fc[FC_bg_inh_lam]);
            float sust = 0.0f, glc = 0.0f, esnap = 0.0f;
            if (has_tonic4) {
                float tk = in_tonic4[in_idx * 4 + k];
                float tref = s_fc[FC_tonic_ref] > 1e-6f ? s_fc[FC_tonic_ref] : 1e-6f;
                float inv_tref = 1.0f / tref;
                if (s_pressed[k] == 1 && tk > s_fc[FC_tonic_hold_thresh]) {
                    float ratio = tk * inv_tref;
                    if (ratio > 1.25f) ratio = 1.25f;
                    glc = s_fc[FC_g_lc10_dn_ns] > 0.0f ? s_fc[FC_g_lc10_dn_ns] * ratio : 0.0f;
                    sust = s_fc[FC_g_lc10_vnc_sustain] > 0.0f ? s_fc[FC_g_lc10_vnc_sustain] * ratio : 0.0f;
                } else if (s_pressed[k] == 1 && tk < 0.0f && s_fc[FC_g_l2_off_ext_ns] > 0.0f) {
                    float off_ratio = (-tk) * inv_tref;
                    if (off_ratio > 1.5f) off_ratio = 1.5f;
                    esnap = s_fc[FC_g_l2_off_ext_ns] * off_ratio;
                }
            }
            g_lc10_dn[k] = glc;
            vnc_ext_snap[k] = esnap;
            for (int si = 0; si < 5; ++si) vnc_drive_5x4[si * 4 + k] = sust;
            dn_fired_f[k] = 0; sp_pam_f[k] = 0; sp_ppl1_f[k] = 0;

            float rk = visual_off ? 0.0f : in_dn4[in_idx * 4 + k];
            if (f_glob == 0) s_dn_ad[k] = rk;
            float dad = s_dn_ad[k];
            float ok = dad - rk; if (ok < 0.0f) ok = 0.0f;
            s_dn_ad[k] = f_q_dn_ad * dad + (1.0f - f_q_dn_ad) * rk;
            float nk = ok / s_fc[FC_dn4_scales + k];
            if (nk > 2.5f) nk = 2.5f;
            s_dn_on[k] = nk;
        }
        __syncthreads();

        if (tid < 4) {
            float csum = s_dn_on[0] + s_dn_on[1] + s_dn_on[2] + s_dn_on[3];
            float cmean = 0.25f * csum;
            float bk = f_dn4_mix * s_dn_on[tid] + (1.0f - f_dn4_mix) * cmean;
            if (is_global) {
                s_r_vis_dn_ema[tid] = s_fc[FC_q_rate] * s_r_vis_dn_ema[tid] + (1.0f - s_fc[FC_q_rate]) * bk;
            }
            int bidx = tid * 4;
            s_g_in_vdn[bidx + 0] = f_g_vdn_drv * 0.85f * bk;
            s_g_in_vdn[bidx + 1] = f_g_vdn_drv * 1.00f * bk;
            s_g_in_vdn[bidx + 2] = f_g_vdn_drv * 1.15f * bk;
            s_g_in_vdn[bidx + 3] = f_g_vdn_drv * 1.30f * bk;
        }

        // -------------------------------------------------------------------
        // 2. Five 1ms Visual VPN + Unified 423 KC + Auditory VPN steps
        // -------------------------------------------------------------------
        for (int s_i = 0; s_i < 5; ++s_i) {
            // Pass A: VPN (295) + KC decay & v_p snapshot (423) + Audio (24)
            if (tid < 295) {
                float su = s_vpn[tid] * vpn_qsyn;
                float gsf = s_sf_vpn[tid] * vpn_qsfa;
                int rf = (int)s_r_vpn[tid];
                float vu = s_v_vpn[tid];
                if (rf > 0) {
                    rf -= 1; vu = vpn_vrst;
                } else {
                    float ge = s_gin[tid]; if (ge < 0.0f) ge = 0.0f;
                    float gtot = vpn_gl + ge + gsf;
                    float vinf = (vpn_gl * vpn_el + ge * vpn_ee + gsf * vpn_ek) / gtot;
                    float vn = vinf + (vu - vinf) * expf(-vpn_inv_c * gtot);
                    if (vn >= vpn_vth) {
                        vu = vpn_vrst; rf = vpn_ref; su += 1.0f; gsf += vpn_dgsfa;
                    } else {
                        vu = vn;
                    }
                }
                s_vpn[tid] = su; s_sf_vpn[tid] = gsf; s_r_vpn[tid] = (short)rf; s_v_vpn[tid] = vu;
                s_drv_kc[tid] = kc_gv2k * su;
                s_s_kc[tid] *= kc_qsyn;
                s_vp_kc[tid] = s_v_kc[tid];
                if (vu < v_min_th) v_min_th = vu;
                if (vu > v_max_th) v_max_th = vu;
            } else if (tid < 423) {
                if (f_kcabp_scale > 0.0f) {
                    s_s_kc[tid] *= kc_qsyn;
                    s_vp_kc[tid] = s_v_kc[tid];
                } else {
                    s_s_kc[tid] = 0.0f;
                    s_ca_kc[tid] = 0.0f;
                }
            } else if (f_audio_scale > 0.0f && tid >= 448 && tid < 480) {
                int ua = tid - 448;
                int sp_aud_loc = 0;
                if (ua < n_aud) {
                    int ms_idx = (in_frame_base + cf) * 5 + s_i;
                    float xa = in_aud[((size_t)b * in_stride * 5 + ms_idx) * 6 + (ua % 6)];
                    float aad = s_ad_aud[ua];
                    float ona = xa - f_g_aud_ad * aad;
                    s_ad_aud[ua] = f_q_aad * aad + (1.0f - f_q_aad) * xa;
                    float ga = ona > 0.0f ? f_audio_scale * f_g_aud_drive * s_fc[FC_aud_gains + ua] * ona : 0.0f;
                    float su = s_aud[ua] * s_fc[FC_aud_vpn_coeffs + VC_Q_SYN];
                    float gsf = s_sf_aud[ua] * s_fc[FC_aud_vpn_coeffs + VC_Q_SFA];
                    int rf = (int)s_r_aud[ua];
                    float vu = s_v_aud[ua];
                    if (rf > 0) {
                        rf -= 1; vu = s_fc[FC_aud_vpn_coeffs + VC_V_RESET];
                    } else {
                        float gl = s_fc[FC_aud_vpn_coeffs + VC_GL];
                        float gtot = gl + ga + gsf;
                        float vinf = (gl * s_fc[FC_aud_vpn_coeffs + VC_E_L] + ga * s_fc[FC_aud_vpn_coeffs + VC_E_EXC] + gsf * s_fc[FC_aud_vpn_coeffs + VC_E_K]) / gtot;
                        float vn = vinf + (vu - vinf) * expf(-s_fc[FC_aud_vpn_coeffs + VC_INV_C] * gtot);
                        if (vn >= s_fc[FC_aud_vpn_coeffs + VC_V_TH]) {
                            vu = s_fc[FC_aud_vpn_coeffs + VC_V_RESET]; rf = (int)s_fc[FC_aud_vpn_coeffs + VC_REF_STEPS];
                            su += 1.0f; gsf += s_fc[FC_aud_vpn_coeffs + VC_DG_SFA]; sp_aud_loc = 1;
                        } else {
                            vu = vn;
                        }
                    }
                    s_aud[ua] = su; s_sf_aud[ua] = gsf; s_r_aud[ua] = (short)rf; s_v_aud[ua] = vu;
                    if (vu < v_min_th) v_min_th = vu;
                    if (vu > v_max_th) v_max_th = vu;
                }
                int sp_aud_sum = warp_reduce_sum_i(sp_aud_loc);
                if (ua == 0) s_spcnt[SP_aud] += (unsigned int)sp_aud_sum;
            }
            __syncthreads();

            // Uniform-broadcast 4-way VPN -> KC_abp (1 barrier total, zero ballot/scatter!)
            if (f_kcabp_scale > 0.0f) {
                const int u = tid & 127;
                const int q = tid >> 7; // 0..3
                const int j_st = q * 74;
                const int j_en = min(295, j_st + 74);
                float drv_q = 0.0f;
                for (int j = j_st; j < j_en; ++j) {
                    float sv = s_vpn[j];
                    if (sv > 1e-6f) {
                        drv_q += (f_g_kcabp_drive * sv) * __ldcs(&w_shared_kcabp[j * 128 + u]);
                    }
                }
                red0[tid] = drv_q;
                __syncthreads();
                if (tid >= 295 && tid < 423) {
                    int a = tid - 295;
                    s_drv_kc[tid] = red0[a] + red0[a + 128] + red0[a + 256] + red0[a + 384];
                }
            }

            // Recurrent CSR buf_kc for ALL 423 KCs (single unified path)
            float buf_kc_loc = 0.0f;
            if (tid < 295) {
                if (f_g_kc_kc > 0.0f) {
                    float acc = 0.0f;
                    int st = kcgd_in_p[tid], en = kcgd_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sp = s_s_kc[kcgd_in_i[e]];
                        if (sp > 1e-6f) acc += sp * kcgd_in_w[e];
                    }
                    buf_kc_loc = f_g_kc_kc * acc;
                }
            } else if (tid < 423 && f_kcabp_scale > 0.0f && f_g_kcabp_rec > 0.0f) {
                int a = tid - 295;
                float acc = 0.0f;
                int st = kcabp_in_p[a], en = kcabp_in_p[a + 1];
                for (int e = st; e < en; ++e) {
                    float sp = s_s_kc[295 + kcabp_in_i[e]];
                    if (sp > 1e-6f) acc += sp * kcabp_in_w[e];
                }
                buf_kc_loc = f_g_kcabp_rec * acc;
            }

            float dv_a0 = v_apl_mv[0] - kc_el, dv_a1 = v_apl_mv[1] - kc_el;
            float act0 = dv_a0 > 0.0f ? dv_a0 * 0.008f : 0.0f;
            float act1 = dv_a1 > 0.0f ? dv_a1 * 0.008f : 0.0f;
            float s0_apl = 0.5f * (s_apl[0] + act0) + f_g_dpm_apl * s_dpm_gaba[0];
            float s1_apl = 0.5f * (s_apl[1] + act1) + f_g_dpm_apl * s_dpm_gaba[1];
            float g_apl_l = kc_gaplmax * ((s0_apl * s0_apl) / (kc_k2apl + s0_apl * s0_apl));
            float g_apl_r = kc_gaplmax * ((s1_apl * s1_apl) / (kc_k2apl + s1_apl * s1_apl));

            int sp_gl_loc = 0, sp_gr_loc = 0, sp_al_loc = 0, sp_ar_loc = 0;

            for (int sk = 0; sk < sub_kc; ++sk) {
                if (sk > 0) {
                    if (tid < 295 || (tid < 423 && f_kcabp_scale > 0.0f)) s_vp_kc[tid] = s_v_kc[tid];
                    __syncthreads();
                }

                // Single unified 423-KC update pass (1 copy of Shaker/Cac/Membrane!)
                bool active_kc = (tid < 295) || (tid < 423 && f_kcabp_scale > 0.0f);
                if (active_kc) {
                    bool is_ab = tid >= 295;
                    int u = is_ab ? (tid - 295) : tid;
                    float gsfa = s_gsfa_kc[tid] * f_q_sfa_kc;
                    float vu = s_vp_kc[tid];
                    float ga = 0.0f;
                    if (f_g_bar_a_kc > 0.0f) {
                        float mn, hn;
                        if (fabsf(vu - kc_el) < 1e-6f) {
                            mn = f_m0_a_el + (s_ma_kc[tid] - f_m0_a_el) * f_qm_a;
                            hn = f_h0_a_el + (s_ha_kc[tid] - f_h0_a_el) * f_qh_a;
                        } else if (fabsf(vu - kc_vrst) < 1e-6f) {
                            mn = f_m0_a_rst + (s_ma_kc[tid] - f_m0_a_rst) * f_qm_a;
                            hn = f_h0_a_rst + (s_ha_kc[tid] - f_h0_a_rst) * f_qh_a;
                        } else {
                            float mi = 1.0f / (1.0f + expf(-(vu - f_vhm_a) * f_inv_km_a));
                            float hi = 1.0f / (1.0f + expf((vu - f_vhh_a) * f_inv_kh_a));
                            mn = mi + (s_ma_kc[tid] - mi) * f_qm_a;
                            hn = hi + (s_ha_kc[tid] - hi) * f_qh_a;
                        }
                        s_ma_kc[tid] = mn; s_ha_kc[tid] = hn;
                        ga = f_g_bar_a_kc * (mn * mn * mn) * hn;
                    }
                    float rg = s_r_kc[tid];
                    float v_bouton, v_new;
                    if (rg > 1e-9f) {
                        v_bouton = rg > (kc_ref_ms - 1.0f - 1e-9f) ? f_v_ap_peak : kc_vrst;
                        rg -= f_dt_kc;
                        if (rg < 1e-9f) rg = 0.0f;
                        s_r_kc[tid] = rg;
                        v_new = kc_vrst;
                    } else {
                        float ge, g_inh;
                        if (!is_ab) {
                            ge = s_drv_kc[tid] + buf_kc_loc;
                            if (ge < 0.0f) ge = 0.0f;
                            g_inh = (u < 147 ? g_apl_l : g_apl_r)
                                + f_g_dpm_kc * (dpm_to_kcgd_w0[u] * s_dpm_gaba[0] + dpm_to_kcgd_w1[u] * s_dpm_gaba[1]);
                        } else {
                            float gd = s_drv_kc[tid];
                            ge = (gd > 0.0f ? gd : 0.0f) + buf_kc_loc;
                            float gi_drv = gd < 0.0f ? (-gd) : 0.0f;
                            g_inh = (u < 67 ? g_apl_l : g_apl_r) + gi_drv
                                + f_g_dpm_kcabp * (dpm_to_kcabp_w0[u] * s_dpm_gaba[0] + dpm_to_kcabp_w1[u] * s_dpm_gaba[1]);
                        }
                        float gs = gsfa + ga;
                        float ggap = 0.0f, igap = 0.0f;
                        if (!is_ab && f_g_gap_g > 0.0f) {
                            int sg = gap_g_p[u], eg = gap_g_p[u + 1];
                            for (int e = sg; e < eg; ++e) {
                                float gg = f_g_gap_g * gap_g_w[e];
                                ggap += gg;
                                igap += gg * s_vp_kc[gap_g_i[e]];
                            }
                        } else if (is_ab && f_g_gap_a > 0.0f) {
                            int sa = gap_a_p[u], ea = gap_a_p[u + 1];
                            for (int e = sa; e < ea; ++e) {
                                float gg = f_g_gap_a * gap_a_w[e];
                                ggap += gg;
                                igap += gg * s_vp_kc[295 + gap_a_i[e]];
                            }
                        }
                        float gtot = kc_gl + ge + g_inh + gs + ggap;
                        float vinf = (kc_gl * kc_el + ge * kc_ee + g_inh * kc_ei + gs * kc_ek + igap) / gtot;
                        float vn = vinf + (vu - vinf) * expf(neg_dt_invc * gtot);
                        if (vn >= kc_vth) {
                            v_new = kc_vrst; s_r_kc[tid] = kc_ref_ms; v_bouton = f_v_ap_peak;
                            gsfa += kc_dgsfa;
                            if (!is_ab) { if (u < 147) sp_gl_loc += 1; else sp_gr_loc += 1; }
                            else { if (u < 67) sp_al_loc += 1; else sp_ar_loc += 1; }
                        } else {
                            v_new = vn; v_bouton = vn;
                        }
                    }
                    s_v_kc[tid] = v_new; s_gsfa_kc[tid] = gsfa;
                    if (f_cac_scale > 0.0f) {
                        float mc;
                        if (fabsf(v_bouton - kc_el) < 1e-6f) mc = f_m0_ca_el + (s_mc_kc[tid] - f_m0_ca_el) * f_qm_ca;
                        else if (fabsf(v_bouton - f_v_ap_peak) < 1e-6f) mc = f_m0_ca_ap + (s_mc_kc[tid] - f_m0_ca_ap) * f_qm_ca;
                        else if (fabsf(v_bouton - kc_vrst) < 1e-6f) mc = f_m0_ca_rst + (s_mc_kc[tid] - f_m0_ca_rst) * f_qm_ca;
                        else {
                            float mci = 1.0f / (1.0f + expf(-(v_bouton - f_vhca) * f_inv_kca));
                            mc = mci + (s_mc_kc[tid] - mci) * f_qm_ca;
                        }
                        s_mc_kc[tid] = mc;
                        float drv = f_cac_scale * (mc * mc) * (f_e_ca - v_bouton);
                        s_ca_kc[tid] = f_q_ca_kc * s_ca_kc[tid] + f_cac_ca_dt * (drv > 0.0f ? drv : 0.0f);
                    } else {
                        s_ca_kc[tid] = 0.0f;
                    }
                    if (v_new < v_min_th) v_min_th = v_new;
                    if (v_new > v_max_th) v_max_th = v_new;
                }
                __syncthreads();
            } // end sk

            // Reduce ALL 4 KC spike counts + 2 DPM inputs across 16 warps in ONE barrier
            // Commit KC spikes to s_s_kc[tid] AFTER line 1060 __syncthreads() so buf_kc_loc never races!
            float di0_loc = 0.0f, di1_loc = 0.0f;
            if (tid < 295) {
                int sp_tot = sp_gl_loc + sp_gr_loc;
                float sgu = s_s_kc[tid] + (float)sp_tot;
                if (sp_tot > 0) s_s_kc[tid] = sgu;
                if (sgu > 1e-6f) { di0_loc = kcgd_to_dpm_w0[tid] * sgu; di1_loc = kcgd_to_dpm_w1[tid] * sgu; }
            } else if (tid < 423 && f_kcabp_scale > 0.0f) {
                int a = tid - 295;
                int sp_tot = sp_al_loc + sp_ar_loc;
                float sau = s_s_kc[tid] + (float)sp_tot;
                if (sp_tot > 0) s_s_kc[tid] = sau;
                if (sau > 1e-6f) { di0_loc = kcabp_to_dpm_w0[a] * sau; di1_loc = kcabp_to_dpm_w1[a] * sau; }
            }
            unsigned int sp_ga = warp_reduce_sum_u((unsigned int)((sp_gl_loc & 0xFFFF) | ((sp_gr_loc & 0xFFFF) << 16)));
            unsigned int sp_aa = warp_reduce_sum_u((unsigned int)((sp_al_loc & 0xFFFF) | ((sp_ar_loc & 0xFFFF) << 16)));
            di0_loc = warp_reduce_sum_f(di0_loc);
            di1_loc = warp_reduce_sum_f(di1_loc);
            if ((tid & 31) == 0) {
                int w = tid >> 5;
                ((unsigned int*)red0)[32 + w] = sp_ga;
                ((unsigned int*)red0)[48 + w] = sp_aa;
                red0[w] = di0_loc;
                red1[w] = di1_loc;
            }
            __syncthreads();
            if (tid < 32) {
                unsigned int g_v = (tid < 16) ? ((unsigned int*)red0)[32 + tid] : 0u;
                unsigned int a_v = (tid < 16) ? ((unsigned int*)red0)[48 + tid] : 0u;
                float d0 = (tid < 16) ? red0[tid] : 0.0f;
                float d1 = (tid < 16) ? red1[tid] : 0.0f;
                g_v += __shfl_down_sync(0xffffffffu, g_v, 8); g_v += __shfl_down_sync(0xffffffffu, g_v, 4);
                g_v += __shfl_down_sync(0xffffffffu, g_v, 2); g_v += __shfl_down_sync(0xffffffffu, g_v, 1);
                a_v += __shfl_down_sync(0xffffffffu, a_v, 8); a_v += __shfl_down_sync(0xffffffffu, a_v, 4);
                a_v += __shfl_down_sync(0xffffffffu, a_v, 2); a_v += __shfl_down_sync(0xffffffffu, a_v, 1);
                d0 += __shfl_down_sync(0xffffffffu, d0, 8); d0 += __shfl_down_sync(0xffffffffu, d0, 4);
                d0 += __shfl_down_sync(0xffffffffu, d0, 2); d0 += __shfl_down_sync(0xffffffffu, d0, 1);
                d1 += __shfl_down_sync(0xffffffffu, d1, 8); d1 += __shfl_down_sync(0xffffffffu, d1, 4);
                d1 += __shfl_down_sync(0xffffffffu, d1, 2); d1 += __shfl_down_sync(0xffffffffu, d1, 1);
                if (tid == 0) {
                    int sp_gl = (int)(g_v & 0xFFFFu), sp_gr = (int)(g_v >> 16);
                    int sp_al = (int)(a_v & 0xFFFFu), sp_ar = (int)(a_v >> 16);
                    s_spcnt[SP_kc_g] += (unsigned int)(sp_gl + sp_gr);
                    s_spcnt[SP_kc_a] += (unsigned int)(sp_al + sp_ar);
                    s_apl[0] = kc_qapl * s_apl[0] + ((float)sp_gl / 147.0f) + 0.15f * ((float)sp_al / 67.0f);
                    s_apl[1] = kc_qapl * s_apl[1] + ((float)sp_gr / 148.0f) + 0.15f * ((float)sp_ar / 61.0f);
                    sh_dpm_in0 = d0;
                    sh_dpm_in1 = d1;
                }
                __syncwarp();
                if (tid < 2) {
                    float va_prev = v_apl_mv[tid], vd_prev = v_dpm_mv[tid];
                    float ge_apl = f_g_kc_apl * s_apl[tid];
                    float gt_apl = f_g_l_apl + ge_apl + f_g_gap_ad;
                    float vinf_a = (f_g_l_apl * kc_el + ge_apl * kc_ee + f_g_gap_ad * vd_prev) / gt_apl;
                    float va_n = vinf_a + (va_prev - vinf_a) * expf(-f_inv_c_apl * gt_apl);
                    v_apl_mv[tid] = va_n;
                    if (va_n < v_min_th) v_min_th = va_n;
                    if (va_n > v_max_th) v_max_th = va_n;
                    if (f_dpm_scale > 0.0f) {
                        float kcd = tid == 0 ? sh_dpm_in0 : sh_dpm_in1;
                        float drv = 1.8f * kcd + 0.35f * s_apl[tid];
                        float ge_dpm = f_g_kc_dpm * drv;
                        float gt_dpm = f_g_l_dpm + ge_dpm + f_g_gap_ad;
                        float vinf_d = (f_g_l_dpm * kc_el + ge_dpm * kc_ee + f_g_gap_ad * va_prev) / gt_dpm;
                        float vd_n = vinf_d + (vd_prev - vinf_d) * expf(-f_inv_c_dpm * gt_dpm);
                        v_dpm_mv[tid] = vd_n;
                        float vd_lp = s_fc[FC_q_dpm_m_1ms] * v_dpm[tid] + (1.0f - s_fc[FC_q_dpm_m_1ms]) * drv;
                        v_dpm[tid] = vd_lp;
                        float dv_gap = (vd_n - kc_el) * 0.025f;
                        float v_eff = vd_lp + (dv_gap > 0.0f ? dv_gap : 0.0f);
                        float act = v_eff > 0.0f ? (v_eff / (0.25f + v_eff)) : 0.0f;
                        s_dpm_gaba[tid] = s_fc[FC_q_dpm_gaba_1ms] * s_dpm_gaba[tid] + (1.0f - s_fc[FC_q_dpm_gaba_1ms]) * (f_dpm_scale * act);
                        dpm_5ht[tid] = s_fc[FC_q_dpm_5ht_1ms] * dpm_5ht[tid] + (1.0f - s_fc[FC_q_dpm_5ht_1ms]) * (f_dpm_scale * act);
                        if (vd_n < v_min_th) v_min_th = vd_n;
                        if (vd_n > v_max_th) v_max_th = vd_n;
                    } else {
                        v_dpm_mv[tid] = kc_el; v_dpm[tid] = 0.0f; s_dpm_gaba[tid] = 0.0f; dpm_5ht[tid] = 0.0f;
                    }
                }
            }
            __syncthreads();
        } // end 5ms KC+Aud

        if (tid == 0) {
            sh_dacc[0] += (double)dpm_5ht[0];
            sh_dacc[1] += (double)dpm_5ht[1];
        }

        // -------------------------------------------------------------------
        // 3. Ca2+ -> rCaM + active KC + DAN input + trace decay + MBON17
        // -------------------------------------------------------------------
        int act_kc_loc = 0;
        float kcd_ppl1_loc = 0.0f, kcd_pam_loc = 0.0f, sa_loc = 0.0f;
        const float f_kca2 = s_fc[FC_k_ca2], f_qcam = s_fc[FC_q_cam], f_acamon = s_fc[FC_a_cam_on];
        const bool kcdan_on = (s_fc[FC_fbn_dan_scale] > 0.0f && s_fc[FC_g_kc_to_dan_ns] > 0.0f);
        if (tid < 295 || (tid < 423 && f_kcabp_scale > 0.0f)) {
            if (f_rate > 0.0f) {
                if (tid < 295 && s_s_kc[tid] > 0.05f) act_kc_loc = 1;
                float cau = s_ca_kc[tid];
                float c2 = cau * cau;
                float cacam = cau > 0.0f ? c2 / (c2 + f_kca2) : 0.0f;
                float rcur = s_rcam_kc[tid];
                s_rcam_kc[tid] = cacam > rcur ? (rcur + f_acamon * (cacam - rcur)) : (f_qcam * rcur + (1.0f - f_qcam) * cacam);
            }
            float skc = s_s_kc[tid];
            if (tid >= 295) sa_loc = skc;
            if (kcdan_on && skc > 1e-6f) {
                if (tid < 295) { kcd_ppl1_loc = kcgd_dan_ppl1[tid] * skc; kcd_pam_loc = kcgd_dan_pam[tid] * skc; }
                else { int a = tid - 295; kcd_ppl1_loc = kcabp_dan_ppl1[a] * skc; kcd_pam_loc = kcabp_dan_pam[a] * skc; }
            }
        }

        act_kc_loc = warp_reduce_sum_i(act_kc_loc);
        kcd_ppl1_loc = warp_reduce_sum_f(kcd_ppl1_loc);
        kcd_pam_loc = warp_reduce_sum_f(kcd_pam_loc);
        sa_loc = warp_reduce_sum_f(sa_loc);
        if ((tid & 31) == 0) {
            int w = tid >> 5;
            ((int*)red0)[64 + w] = act_kc_loc;
            red0[w] = kcd_ppl1_loc;
            red1[w] = kcd_pam_loc;
            red0[16 + w] = sa_loc;
        }
        if (f_rate > 0.0f) {
            const float f_qtap = s_fc[FC_q_tap], f_qwait = s_fc[FC_q_wait], f_qtag = s_fc[FC_q_tag];
            for (int e = tid; e < n_el; e += 512) { fs[FS_et_l + e] *= f_qtap; fs[FS_ew_l + e] *= f_qwait; }
            if (tid < n_er) { fs[FS_et_r + tid] *= f_qtap; fs[FS_ew_r + tid] *= f_qwait; }
            if (f_kcabp_scale > 0.0f && tid < n_ea) { fs[FS_et_a + tid] *= f_qtap; fs[FS_ew_a + tid] *= f_qwait; }
            if (f_audio_scale > 0.0f && tid < 17 * n_aud) {
                int ua = tid % n_aud;
                float xa = s_aud[ua] * f_aud_syn_scale;
                fs[FS_aef_17 + tid] = f_qtag * fs[FS_aef_17 + tid] + (1.0f - f_qtag) * xa;
                fs[FS_aet_17 + tid] *= f_qtap;
                fs[FS_aew_17 + tid] *= f_qwait;
            }
        }
        __syncthreads();

        if (tid < 32) {
            int ak = (tid < 16) ? ((int*)red0)[64 + tid] : 0;
            float kp = (tid < 16) ? red0[tid] : 0.0f;
            float km = (tid < 16) ? red1[tid] : 0.0f;
            float sa = (tid < 16) ? red0[16 + tid] : 0.0f;
            ak += __shfl_down_sync(0xffffffffu, ak, 8); ak += __shfl_down_sync(0xffffffffu, ak, 4);
            ak += __shfl_down_sync(0xffffffffu, ak, 2); ak += __shfl_down_sync(0xffffffffu, ak, 1);
            kp += __shfl_down_sync(0xffffffffu, kp, 8); kp += __shfl_down_sync(0xffffffffu, kp, 4);
            kp += __shfl_down_sync(0xffffffffu, kp, 2); kp += __shfl_down_sync(0xffffffffu, kp, 1);
            km += __shfl_down_sync(0xffffffffu, km, 8); km += __shfl_down_sync(0xffffffffu, km, 4);
            km += __shfl_down_sync(0xffffffffu, km, 2); km += __shfl_down_sync(0xffffffffu, km, 1);
            sa += __shfl_down_sync(0xffffffffu, sa, 8); sa += __shfl_down_sync(0xffffffffu, sa, 4);
            sa += __shfl_down_sync(0xffffffffu, sa, 2); sa += __shfl_down_sync(0xffffffffu, sa, 1);
            if (tid == 0) {
                sh_kc_vis_act = ak >= 4 ? 1.0f : 0.0f;
                sh_sa_sum = sa;
                if (kcdan_on) {
                    sh_kc_dan_ppl1 = s_fc[FC_g_kc_to_dan_ns] * (kp / (1.0f + kp));
                    sh_kc_dan_pam = s_fc[FC_g_kc_to_dan_ns] * (km / (1.0f + km));
                } else {
                    sh_kc_dan_ppl1 = 0.0f; sh_kc_dan_pam = 0.0f;
                }
            }
        }
        __syncthreads();

        // Compute MBON17 ge_m17, gi_m17 (16 threads per MBON, warps 0..8 -> 288 threads)
        if (tid < 288) {
            int m = tid >> 4;
            int lane16 = tid & 15;
            float mp = 0.0f, mn = 0.0f, du_sum = 0.0f, amp = 0.0f, amn = 0.0f;
            float ws = (m < 17) ? s_fc[FC_w_slow_17 + m] : 0.0f;
            float one_m_ws = 1.0f - ws;
            if (m < 7) {
                int st = mptr_l[m], en = mptr_l[m + 1];
                for (int e = st + lane16; e < en; e += 16) {
                    float xk = s_s_kc[edge_u_l[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_l + e] + ws * fs[FS_wps_l + e];
                        float wne = one_m_ws * fs[FS_wnf_l + e] + ws * fs[FS_wns_l + e];
                        float du = edge_dend_l[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            } else if (m < 11) {
                int r = m - 7;
                int st = mptr_r[r], en = mptr_r[r + 1];
                for (int e = st + lane16; e < en; e += 16) {
                    float xk = s_s_kc[edge_u_r[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_r + e] + ws * fs[FS_wps_r + e];
                        float wne = one_m_ws * fs[FS_wnf_r + e] + ws * fs[FS_wns_r + e];
                        float du = edge_dend_r[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            } else if (m < 17 && f_kcabp_scale > 0.0f) {
                int a = m - 11;
                int st = mptr_a[a], en = mptr_a[a + 1];
                for (int e = st + lane16; e < en; e += 16) {
                    float xk = s_s_kc[295 + edge_u_a[e]] * f_kc_syn_scale;
                    if (xk > 1e-8f || is_global) {
                        float wpe = one_m_ws * fs[FS_wpf_a + e] + ws * fs[FS_wps_a + e];
                        float wne = one_m_ws * fs[FS_wnf_a + e] + ws * fs[FS_wns_a + e];
                        float du = edge_dend_a[e] * xk;
                        mp += wpe * du; mn += wne * du; du_sum += du;
                    }
                }
            }
            if (m < 17 && f_audio_scale > 0.0f) {
                int row_off = m * n_aud;
                for (int ua = lane16; ua < n_aud; ua += 16) {
                    float xa = s_aud[ua] * f_aud_syn_scale;
                    if (xa > 1e-8f) {
                        int idx = row_off + ua;
                        float awpe = one_m_ws * fs[FS_awpf_17 + idx] + ws * fs[FS_awps_17 + idx];
                        float awne = one_m_ws * fs[FS_awnf_17 + idx] + ws * fs[FS_awns_17 + idx];
                        amp += awpe * xa; amn += awne * xa;
                    }
                }
            }
            mp += __shfl_down_sync(0xffffffffu, mp, 8); mp += __shfl_down_sync(0xffffffffu, mp, 4);
            mp += __shfl_down_sync(0xffffffffu, mp, 2); mp += __shfl_down_sync(0xffffffffu, mp, 1);
            mn += __shfl_down_sync(0xffffffffu, mn, 8); mn += __shfl_down_sync(0xffffffffu, mn, 4);
            mn += __shfl_down_sync(0xffffffffu, mn, 2); mn += __shfl_down_sync(0xffffffffu, mn, 1);
            du_sum += __shfl_down_sync(0xffffffffu, du_sum, 8); du_sum += __shfl_down_sync(0xffffffffu, du_sum, 4);
            du_sum += __shfl_down_sync(0xffffffffu, du_sum, 2); du_sum += __shfl_down_sync(0xffffffffu, du_sum, 1);
            amp += __shfl_down_sync(0xffffffffu, amp, 8); amp += __shfl_down_sync(0xffffffffu, amp, 4);
            amp += __shfl_down_sync(0xffffffffu, amp, 2); amp += __shfl_down_sync(0xffffffffu, amp, 1);
            amn += __shfl_down_sync(0xffffffffu, amn, 8); amn += __shfl_down_sync(0xffffffffu, amn, 4);
            amn += __shfl_down_sync(0xffffffffu, amn, 2); amn += __shfl_down_sync(0xffffffffu, amn, 1);

            if (m < 17 && lane16 == 0) {
                float pol = m17_pol[m];
                float h_eff = is_global ? (pol * s_h17[m] * du_sum) : 0.0f;
                float g_base = (m < 11) ? s_fc[FC_g_mbon_base_ns] : s_fc[FC_g_ab_base_ns];
                float g_ke = (m < 11) ? s_fc[FC_g_kc_mbon_exc_ns] : s_fc[FC_g_kcabp_ab_exc_ns];
                float g_ki = (m < 11) ? s_fc[FC_g_kc_mbon_inh_ns] : s_fc[FC_g_kcabp_ab_inh_ns];
                float g_e, g_i;
                if (pol > 0.0f) {
                    g_e = g_base + g_ke * mp + f_g_aud_m_e * amp + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);
                    g_i = g_ki * mn + f_g_aud_m_i * amn + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);
                } else {
                    g_e = g_base + g_ke * mn + f_g_aud_m_e * amn + (h_eff > 0.0f ? g_ke * h_eff : 0.0f);
                    g_i = g_ki * mp + f_g_aud_m_i * amp + (h_eff < 0.0f ? g_ki * (-h_eff) : 0.0f);
                }
                if (m == 0) {
                    float kcm11 = f_kcabp_scale > 0.0f ? s_fc[FC_g_kcabp_mbon11_ns] * (sh_sa_sum / 128.0f) : 0.0f;
                    float gdpm11 = f_g_dpm_m11 * (0.926f * s_dpm_gaba[0] + 0.074f * s_dpm_gaba[1]);
                    g_e += kcm11; g_i += gdpm11;
                }
                ge_m17[m] = g_e; gi_m17[m] = g_i;
            }
        }
        __syncthreads();

        // -------------------------------------------------------------------
        // 4. Five 1ms MBON->FBN->DAN->CX->LAL->DN substeps (merged coba_2c!)
        // -------------------------------------------------------------------
        for (int s_i = 0; s_i < 5; ++s_i) {
            // --- Pass 0: MBON17 (17) + snapshots ---
            if (tid < 17) {
                float ce = 0.0f, ci = 0.0f;
                int st = m17_m17_in_p[tid], en = m17_m17_in_p[tid + 1];
                float gx_ab = s_fc[FC_g_ab_m2m_ns], gx_g = s_fc[FC_g_m2m_ns];
                for (int e = st; e < en; ++e) {
                    int j = m17_m17_in_i[e]; float sj = s17[j];
                    if (sj > 1e-6f) {
                        float gx = (tid >= 11 || j >= 11) ? gx_ab : gx_g;
                        float w = m17_m17_in_w[e];
                        if (w > 0.0f) ce += gx * w * sj; else ci += gx * (-w) * sj;
                    }
                }
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(s_vd_m17[tid], s_vs_m17[tid], s_ahp_m17[tid], (int)s_ref_m17[tid],
                            ge_m17[tid] + ce, gi_m17[tid] + ci, s_fc + FC_mbon_coba_coeffs,
                            &ovd, &ovs, &oahp, &orf, &osp);
                s_vd_m17[tid] = ovd; s_vs_m17[tid] = ovs; s_ahp_m17[tid] = oahp; s_ref_m17[tid] = (short)orf;
                float sn = s17[tid] * f_q_syn;
                if (osp) {
                    sn += 1.0f;
                    s_spcnt[(tid < 7) ? (SP_mbl + tid) : (tid < 11 ? SP_mbr + (tid - 7) : SP_mbab + (tid - 11))] += 1u;
                }
                s17_next[tid] = sn;
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
            } else if (enable_cx_pfl3 && tid >= 32 && tid < 32 + n_col) {
                s_col_prev[tid - 32] = s_col[tid - 32];
            } else if (enable_cx_pfl3 && tid >= 224 && tid < 224 + n_fb) {
                s_fb_prev[tid - 224] = s_fb[tid - 224];
            } else if (enable_cx_pfl3 && tid >= 288 && tid < 312) {
                s_p3_prev[tid - 288] = s_p3[tid - 288];
            } else if (enable_lal && tid >= 320 && tid < 320 + n_in) {
                s_in_prev[tid - 320] = s_in[tid - 320];
            } else if (tid >= 352 && tid < 360) {
                s_fbn_prev[tid - 352] = s_fbn8[tid - 352];
            }
            __syncthreads();

            // --- Pass 1: s17 + merged coba_2c_dev for FB (49) + Col (156) + FBN6 (6) + Relays (2) + VDN (16) ---
            if (tid < 17) s17[tid] = s17_next[tid];
            if (tid == 0) {
                s_fbn8[2] = s17_next[11];
                s_fbn8[3] = s17_next[12];
            }
            {
                int p1_kind = 0; // 1=FB, 2=Col, 3=FBN6, 4=Relay
                int idx = 0;
                float ge = 0.0f, gi = 0.0f, vd_i = 0.0f, vs_i = 0.0f, ahp_i = 0.0f;
                int ref_i = 0;
                const float* cc_ptr = s_fc + FC_cx_coba_coeffs;

                if (enable_cx_pfl3 && tid >= 32 && tid < 32 + n_fb) {
                    p1_kind = 1; idx = tid - 32;
                    ge = s_fc[FC_g_fb_base_ns];
                    int st = m17_fb_in_p[idx], en = m17_fb_in_p[idx + 1];
                    for (int e = st; e < en; ++e) {
                        float sm = s17_next[m17_fb_in_i[e]];
                        if (sm > 1e-6f) {
                            float w = m17_fb_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_m17_fb_ns] * w * sm; else gi += s_fc[FC_g_m17_fb_ns] * (-w) * sm;
                        }
                    }
                    vd_i = s_vd_fb[idx]; vs_i = s_vs_fb[idx]; ahp_i = s_ahp_fb[idx]; ref_i = (int)s_ref_fb[idx];
                } else if (enable_cx_pfl3 && tid >= 96 && tid < 96 + n_col) {
                    p1_kind = 2; idx = tid - 96;
                    ge = s_fc[FC_g_col_base_ns] + s_ge_col_rest[idx];
                    int st = fb_col_in_p[idx], en = fb_col_in_p[idx + 1];
                    for (int e = st; e < en; ++e) {
                        float sf = s_fb_prev[fb_col_in_i[e]];
                        if (sf > 1e-6f) {
                            float w = fb_col_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_fb_col_ns] * w * sf; else gi += s_fc[FC_g_fb_col_ns] * (-w) * sf;
                        }
                    }
                    if (s_fc[FC_g_col_col_ns] > 0.0f) {
                        st = col_col_in_p[idx]; en = col_col_in_p[idx + 1];
                        for (int e = st; e < en; ++e) {
                            float sc = s_col_prev[col_col_in_i[e]];
                            if (sc > 1e-6f) {
                                float w = col_col_in_w[e];
                                if (w > 0.0f) ge += s_fc[FC_g_col_col_ns] * w * sc; else gi += s_fc[FC_g_col_col_ns] * (-w) * sc;
                            }
                        }
                    }
                    vd_i = s_vd_col[idx]; vs_i = s_vs_col[idx]; ahp_i = s_ahp_col[idx]; ref_i = (int)s_ref_col[idx];
                } else if (tid >= 288 && tid < 294) {
                    p1_kind = 3; idx = tid - 288;
                    ge = s_fc[FC_g_fbn_base_ns];
                    int st = m17_fbn6_in_p[idx], en = m17_fbn6_in_p[idx + 1];
                    for (int e = st; e < en; ++e) {
                        float sm = s17_next[m17_fbn6_in_i[e]];
                        if (sm > 1e-6f) {
                            float w = m17_fbn6_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_m17_fbn_ns] * w * sm; else gi += s_fc[FC_g_m17_fbn_ns] * (-w) * sm;
                        }
                    }
                    st = fbn8_fbn6_in_p[idx]; en = fbn8_fbn6_in_p[idx + 1];
                    for (int e = st; e < en; ++e) {
                        int fj = fbn8_fbn6_in_i[e];
                        float sfj = (fj == 2) ? s17_next[11] : ((fj == 3) ? s17_next[12] : s_fbn_prev[fj]);
                        if (sfj > 1e-6f) {
                            float w = fbn8_fbn6_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_fbn_fbn_ns] * w * sfj; else gi += s_fc[FC_g_fbn_fbn_ns] * (-w) * sfj;
                        }
                    }
                    cc_ptr = s_fc + FC_fbn_coba_coeffs;
                    vd_i = s_vd_fbn6[idx]; vs_i = s_vs_fbn6[idx]; ahp_i = s_ahp_fbn6[idx]; ref_i = (int)s_ref_fbn6[idx];
                } else if (tid >= 320 && tid < 322) {
                    p1_kind = 4; idx = tid - 320;
                    ge = (idx == 0)
                        ? (s_fc[FC_g_m20_base_ns] + s_fc[FC_g_05L_m20_ns] * s17_next[4] + s_fc[FC_g_05R_m20_ns] * s17_next[7])
                        : (s_fc[FC_g_lal_base_ns] + s_fc[FC_g_27L_lal_ns] * s17_next[5]);
                    gi = (idx == 0)
                        ? (s_fc[FC_g_09L_m20_ns] * s17_next[3])
                        : (s_fc[FC_g_32L_lal_ns] * s17_next[1] + s_fc[FC_g_32R_lal_ns] * s17_next[10]);
                    cc_ptr = s_fc + FC_mbon_coba_coeffs;
                    int ro = idx * 4;
                    vd_i = s_relay_st[ro + 1]; vs_i = s_relay_st[ro + 2]; ahp_i = s_relay_st[ro + 3]; ref_i = (int)s_relay_ref[idx];
                }

                if (p1_kind > 0) {
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(vd_i, vs_i, ahp_i, ref_i, ge, gi, cc_ptr, &ovd, &ovs, &oahp, &orf, &osp);
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                    if (p1_kind == 1) {
                        s_vd_fb[idx] = ovd; s_vs_fb[idx] = ovs; s_ahp_fb[idx] = oahp; s_ref_fb[idx] = (short)orf;
                        float sn = s_fb[idx] * f_q_cx_syn;
                        if (osp) { sn += 1.0f; s_spcnt[SP_fb + idx] += 1u; }
                        s_fb[idx] = sn;
                    } else if (p1_kind == 2) {
                        s_vd_col[idx] = ovd; s_vs_col[idx] = ovs; s_ahp_col[idx] = oahp; s_ref_col[idx] = (short)orf;
                        float sn = s_col[idx] * f_q_cx_syn;
                        if (osp) { sn += 1.0f; s_spcnt[SP_col + idx] += 1u; }
                        s_col[idx] = sn;
                    } else if (p1_kind == 3) {
                        int f8 = idx < 2 ? idx : idx + 2;
                        s_vd_fbn6[idx] = ovd; s_vs_fbn6[idx] = ovs; s_ahp_fbn6[idx] = oahp; s_ref_fbn6[idx] = (short)orf;
                        float sn = s_fbn8[f8] * f_q_syn;
                        if (osp) { sn += 1.0f; s_spcnt[SP_fbn + f8] += 1u; }
                        s_fbn8[f8] = sn;
                    } else {
                        int ro = idx * 4;
                        float sr = s_relay_st[ro + 0] * f_q_syn + (osp ? 1.0f : 0.0f);
                        s_relay_st[ro + 0] = sr; s_relay_st[ro + 1] = ovd; s_relay_st[ro + 2] = ovs; s_relay_st[ro + 3] = oahp;
                        s_relay_ref[idx] = (short)orf;
                        if (idx == 0) sh_s_m20 = sr; else sh_s_lal = sr;
                    }
                } else if (tid >= 352 && tid < 368) {
                    int v = tid - 352;
                    float su = s_vdn_each[v] * s_fc[FC_vpn_dn_coeffs + VC_Q_SYN];
                    float gsf = s_sf_vdn[v] * s_fc[FC_vpn_dn_coeffs + VC_Q_SFA];
                    int rf = (int)s_r_vdn[v];
                    float vu = s_v_vdn[v];
                    if (rf > 0) {
                        rf -= 1; vu = s_fc[FC_vpn_dn_coeffs + VC_V_RESET];
                    } else {
                        float gl = s_fc[FC_vpn_dn_coeffs + VC_GL];
                        float ge_v = s_g_in_vdn[v] > 0.0f ? s_g_in_vdn[v] : 0.0f;
                        float gtot = gl + ge_v + gsf;
                        float vinf = (gl * s_fc[FC_vpn_dn_coeffs + VC_E_L] + ge_v * s_fc[FC_vpn_dn_coeffs + VC_E_EXC] + gsf * s_fc[FC_vpn_dn_coeffs + VC_E_K]) / gtot;
                        float vn = vinf + (vu - vinf) * expf(-s_fc[FC_vpn_dn_coeffs + VC_INV_C] * gtot);
                        if (vn >= s_fc[FC_vpn_dn_coeffs + VC_V_TH]) {
                            vu = s_fc[FC_vpn_dn_coeffs + VC_V_RESET]; rf = (int)s_fc[FC_vpn_dn_coeffs + VC_REF_STEPS];
                            su += 1.0f; gsf += s_fc[FC_vpn_dn_coeffs + VC_DG_SFA];
                        } else vu = vn;
                    }
                    s_vdn_each[v] = su; s_sf_vdn[v] = gsf; s_r_vdn[v] = (short)rf; s_v_vdn[v] = vu;
                    if (vu < v_min_th) v_min_th = vu;
                    if (vu > v_max_th) v_max_th = vu;
                } else if (tid >= 384 && tid < 384 + n_active_pools) {
                    int p = tid - 384;
                    g_us_pam[p] *= s_fc[FC_q_us_1ms];
                    g_us_ppl1[p] *= s_fc[FC_q_us_1ms];
                } else if (enable_lal && tid >= 416 && tid < 420) {
                    int k = tid - 416;
                    float spk = (float)dn_prev_sp[k];
                    s_dn_in[k] = s_fc[FC_lal_coeffs + LC_Q_DN_IN] * s_dn_in[k] + spk;
                    s_dn_dir[k] = s_fc[FC_lal_coeffs + LC_Q_DN_DIR] * s_dn_dir[k] + spk;
                }
            }
            __syncthreads();

            // --- Pass 2: merged coba_2c_dev for P3 (24) + 64 DANs ---
            {
                int p2_kind = 0; // 1=P3, 2=DAN
                int dtid = 0, dslot = 0;
                float ge = 0.0f, gi = 0.0f, vd_i = 0.0f, vs_i = 0.0f, ahp_i = 0.0f;
                int ref_i = 0;
                float uv = 0.0f, xv = 0.0f;
                const float* cc_ptr = s_fc + FC_cx_coba_coeffs;

                if (enable_cx_pfl3 && tid < 24) {
                    p2_kind = 1;
                    ge = s_fc[FC_g_p3_base_ns] + s_ge_epg_p3_const[tid];
                    int st = col_p3_in_p[tid], en = col_p3_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sc = s_col[col_p3_in_i[e]];
                        if (sc > 1e-6f) {
                            float w = col_p3_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_col_p3_ns] * w * sc; else gi += s_fc[FC_g_col_p3_ns] * (-w) * sc;
                        }
                    }
                    st = fb_p3_in_p[tid]; en = fb_p3_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sf = s_fb[fb_p3_in_i[e]];
                        if (sf > 1e-6f) {
                            float w = fb_p3_in_w[e];
                            if (w > 0.0f) ge += s_fc[FC_g_fb_p3_ns] * w * sf; else gi += s_fc[FC_g_fb_p3_ns] * (-w) * sf;
                        }
                    }
                    if (s_fc[FC_g_p3_p3_ns] > 0.0f) {
                        st = p3_p3_in_p[tid]; en = p3_p3_in_p[tid + 1];
                        for (int e = st; e < en; ++e) {
                            float sp = s_p3_prev[p3_p3_in_i[e]];
                            if (sp > 1e-6f) ge += s_fc[FC_g_p3_p3_ns] * p3_p3_in_w[e] * sp;
                        }
                    }
                    vd_i = s_vd_p3[tid]; vs_i = s_vs_p3[tid]; ahp_i = s_ahp_p3[tid]; ref_i = (int)s_ref_p3[tid];
                } else if (tid >= 32 && tid < 32 + 2 * dan_tot_active) {
                    p2_kind = 2;
                    dtid = tid - 32;
                    float gep = 0.0f, gip = 0.0f, gen = 0.0f, gin_ = 0.0f, m11i = 0.0f;
                    if (s_fc[FC_fbn_dan_scale] > 0.0f) {
                        m11i = s_fc[FC_g_m11_to_ppl1_ns] * s17[0];
                        float fp = 0.0f, fn = 0.0f;
                        for (int fi = 0; fi < 8; ++fi) {
                            float sfi = s_fbn8[fi];
                            if (sfi > 1e-6f) { fp += fbn8_dan_pam[fi] * sfi; fn += fbn8_dan_ppl1[fi] * sfi; }
                        }
                        float mp_ = 0.0f, mn_ = 0.0f;
                        for (int mi = 1; mi < 17; ++mi) {
                            float smi = s17[mi];
                            if (smi > 1e-6f) { mp_ += m17_pam_w[mi] * smi; mn_ += m17_ppl1_w[mi] * smi; }
                        }
                        float vp = s_fc[FC_fbn_dan_scale] * (s_fc[FC_g_fbn_to_dan_ns] * fp + s_fc[FC_g_m17_to_dan_ns] * mp_);
                        if (vp > 0.0f) gep = vp; else gip = -vp;
                        float vn = s_fc[FC_fbn_dan_scale] * (s_fc[FC_g_fbn_to_dan_ns] * fn + s_fc[FC_g_m17_to_dan_ns] * mn_);
                        if (vn > 0.0f) gen = vn; else gin_ = -vn;
                    }
                    bool is_ppl1 = dtid >= dan_tot_active;
                    int local_id = is_ppl1 ? (dtid - dan_tot_active) : dtid;
                    int k = local_id / n_dan_pool;
                    int i = local_id - k * n_dan_pool;
                    dslot = is_ppl1 ? ((4 + k) * MAX_DAN_POOL + i) : (k * MAX_DAN_POOL + i);
                    int bg_idx = is_ppl1 ? ((4 + k) * n_dan_pool + i) : (k * n_dan_pool + i);

                    float gb_e = s_fc[FC_q_dan_syn] * s_ge_bg_dan[dslot] + (s_fc[FC_g_dan_bg_ns] * dan_bg_exc_f[bg_idx]) * 0.2f;
                    float gb_i = s_fc[FC_q_dan_syn] * s_gi_bg_dan[dslot] + (s_fc[FC_g_dan_bg_ns] * dan_bg_inh_f[bg_idx]) * 0.2f;
                    s_ge_bg_dan[dslot] = gb_e; s_gi_bg_dan[dslot] = gb_i;

                    float ge_base = is_ppl1
                        ? (s_fc[FC_g_pace_dan_ns] + g_us_ppl1[k] + sh_kc_dan_ppl1 + gen)
                        : (s_fc[FC_g_pace_dan_ns] + g_us_pam[k] + sh_kc_dan_pam + gep);
                    float gi_base = is_ppl1
                        ? (m11i + gin_ + s_fc[FC_g_dan_to_dan_ns] * s_ppl1_pool[k])
                        : (gip + s_fc[FC_g_dan_to_dan_ns] * (0.5f * s_pam_pool[k] + 0.5f * s_ppl1_pool[k]));
                    ge = ge_base + gb_e; gi = gi_base + gb_i;

                    float da_u0 = s_fc[FC_da_u0];
                    uv = da_u0 + s_fc[FC_q_fac_1ms] * (s_u_ves_dan[dslot] - da_u0);
                    xv = 1.0f - s_fc[FC_q_rec_1ms] * (1.0f - s_x_ves_dan[dslot]);
                    cc_ptr = s_fc + FC_dan_coba_coeffs;
                    vd_i = s_vd_dan[dslot]; vs_i = s_vs_dan[dslot]; ahp_i = s_ahp_dan[dslot]; ref_i = (int)s_ref_dan[dslot];
                }

                if (p2_kind > 0) {
                    float ovd, ovs, oahp; int orf, osp;
                    coba_2c_dev(vd_i, vs_i, ahp_i, ref_i, ge, gi, cc_ptr, &ovd, &ovs, &oahp, &orf, &osp);
                    if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                    if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
                    if (p2_kind == 1) {
                        s_vd_p3[tid] = ovd; s_vs_p3[tid] = ovs; s_ahp_p3[tid] = oahp; s_ref_p3[tid] = (short)orf;
                        float sn = s_p3[tid] * f_q_cx_syn;
                        if (osp) { sn += 1.0f; s_spcnt[SP_p3 + tid] += 1u; }
                        s_p3[tid] = sn;
                    } else {
                        s_vd_dan[dslot] = ovd; s_vs_dan[dslot] = ovs; s_ahp_dan[dslot] = oahp; s_ref_dan[dslot] = (short)orf;
                        int sp_dan_loc = 0; float da_rel_loc = 0.0f;
                        if (osp) {
                            float da_u0 = s_fc[FC_da_u0];
                            sp_dan_loc = 1;
                            uv = uv + da_u0 * (1.0f - uv);
                            da_rel_loc = s_fc[FC_gamma_da_max_uM] * (uv * xv);
                            xv *= (1.0f - uv);
                        }
                        s_u_ves_dan[dslot] = uv; s_x_ves_dan[dslot] = xv;
                        red0[dtid] = (float)sp_dan_loc;
                        red1[dtid] = da_rel_loc;
                    }
                }
            }
            __syncthreads();

            // --- Pass 3: LAL_IN (18) + g_dn6_cx (6) + DAN pool reduce (8) ---
            if (enable_lal && tid < n_in) {
                float ge = 0.0f, gi = 0.0f;
                if (enable_cx_pfl3) {
                    float acc = 0.0f;
                    int st = p3_lal18_in_p[tid], en = p3_lal18_in_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        float sp = s_p3[p3_lal18_in_i[e]];
                        if (sp > 1e-6f) acc += sp * p3_lal18_in_w[e];
                    }
                    ge = s_fc[FC_g_p3_lal_ns] * acc;
                }
                int st = lal_dn_in_p[tid], en = lal_dn_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float sk = s_dn_in[lal_dn_in_i[e]];
                    if (sk > 1e-6f) ge += s_fc[FC_lal_coeffs + LC_G_DN_IN] * lal_dn_in_w[e] * sk;
                }
                st = lal_mb_in_p[tid]; en = lal_mb_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float sm = s17[lal_mb_in_i[e]];
                    if (sm > 1e-6f) {
                        float w = lal_mb_in_w[e];
                        if (w > 0.0f) ge += s_fc[FC_lal_coeffs + LC_G_MB_IN] * w * sm;
                        else gi += s_fc[FC_lal_coeffs + LC_G_MB_IN] * (-w) * sm;
                    }
                }
                if (sh_s_m20 > 1e-6f) {
                    float w0 = lal_rl_in[tid];
                    if (w0 > 0.0f) ge += s_fc[FC_lal_coeffs + LC_G_RL_IN] * w0 * sh_s_m20;
                    else if (w0 < 0.0f) gi += s_fc[FC_lal_coeffs + LC_G_RL_IN] * (-w0) * sh_s_m20;
                }
                if (sh_s_lal > 1e-6f) {
                    float w1 = lal_rl_in[n_in + tid];
                    if (w1 > 0.0f) ge += s_fc[FC_lal_coeffs + LC_G_RL_IN] * w1 * sh_s_lal;
                    else if (w1 < 0.0f) gi += s_fc[FC_lal_coeffs + LC_G_RL_IN] * (-w1) * sh_s_lal;
                }
                st = lal_in_in_p[tid]; en = lal_in_in_p[tid + 1];
                for (int e = st; e < en; ++e) {
                    float si_v = s_in_prev[lal_in_in_i[e]];
                    if (si_v > 1e-6f) gi += s_fc[FC_lal_coeffs + LC_G_IN_IN] * lal_in_in_w[e] * si_v;
                }
                float ovd, ovs, oahp; int orf, osp;
                coba_2c_dev(s_vd_in[tid], s_vs_in[tid], s_ahp_in[tid], (int)s_ref_in[tid], ge, gi,
                            s_fc + FC_in_coba_coeffs, &ovd, &ovs, &oahp, &orf, &osp);
                s_vd_in[tid] = ovd; s_vs_in[tid] = ovs; s_ahp_in[tid] = oahp; s_ref_in[tid] = (short)orf;
                float sn = s_in[tid] * s_fc[FC_lal_coeffs + LC_Q_IN_DN];
                if (osp) { sn += 1.0f; s_spcnt[SP_in_sp + tid] += 1u; }
                s_in[tid] = sn;
                if (ovd < v_min_th) v_min_th = ovd; if (ovs < v_min_th) v_min_th = ovs;
                if (ovd > v_max_th) v_max_th = ovd; if (ovs > v_max_th) v_max_th = ovs;
            } else if (tid >= 32 && tid < 38) {
                int d6 = tid - 32;
                if (enable_cx_pfl3) {
                    float acc = 0.0f;
                    int st = p3_dn6_in_p[d6], en = p3_dn6_in_p[d6 + 1];
                    for (int e = st; e < en; ++e) {
                        float sp = s_p3[p3_dn6_in_i[e]];
                        if (sp > 1e-6f) acc += sp * p3_dn6_in_w[e];
                    }
                    g_dn6_cx[d6] = s_fc[FC_g_p3_dn_ns] * acc;
                } else {
                    g_dn6_cx[d6] = 0.0f;
                }
            } else if (tid >= 64 && tid < 64 + 2 * n_active_pools) {
                int ptid = tid - 64;
                bool is_ppl1 = ptid >= n_active_pools;
                int k = is_ppl1 ? (ptid - n_active_pools) : ptid;
                int base_off = (is_ppl1 ? dan_tot_active : 0) + k * n_dan_pool;
                int sp_sum = 0; float da_sum = 0.0f;
                for (int i = 0; i < n_dan_pool; ++i) {
                    sp_sum += (int)red0[base_off + i];
                    da_sum += red1[base_off + i];
                }
                float ddt_s = s_fc[FC_ddat_scale], ddt_v = s_fc[FC_ddat_vmax_uM_s], ddt_km = s_fc[FC_ddat_km_uM], ddt_kd = s_fc[FC_ddat_k_diff_s];
                if (!is_ppl1) {
                    s_pam_pool[k] = s_fc[FC_q_dan_syn] * s_pam_pool[k] + (float)sp_sum * inv_n_dan;
                    s_spcnt[SP_pam + k] += (unsigned int)sp_sum; sp_pam_f[k] += sp_sum;
                    float cp_tot = c_pam[k] + da_sum;
                    c_pam[k] = cp_tot / (1.0f + 0.001f * (ddt_s * ddt_v / (ddt_km + cp_tot) + ddt_kd));
                } else {
                    s_ppl1_pool[k] = s_fc[FC_q_dan_syn] * s_ppl1_pool[k] + (float)sp_sum * inv_n_dan;
                    s_spcnt[SP_ppl1 + k] += (unsigned int)sp_sum; sp_ppl1_f[k] += sp_sum;
                    float cn_tot = c_ppl1[k] + da_sum;
                    c_ppl1[k] = cn_tot / (1.0f + 0.001f * (ddt_s * ddt_v / (ddt_km + cn_tot) + ddt_kd));
                }
            }
            __syncthreads();

            // --- Pass 4: 4 DNs + global_da broadcast ---
            if (is_global && tid >= 32 && tid < 35) {
                int k = tid - 31;
                c_pam[k] = c_pam[0]; c_ppl1[k] = c_ppl1[0];
            }
            if (tid < 4) {
                float ge_dir = 0.0f, gi_lal = 0.0f;
                if (enable_lal) {
                    for (int i = 0; i < 4; ++i) {
                        float w = lal_dn_dn[i * 4 + tid];
                        if (w > 0.0f) ge_dir += s_fc[FC_lal_coeffs + LC_G_DN_DIR] * w * s_dn_dir[i];
                    }
                    int st = lal_in_dn_p[tid], en = lal_in_dn_p[tid + 1];
                    for (int e = st; e < en; ++e) {
                        gi_lal += s_fc[FC_lal_coeffs + LC_G_IN_DN] * lal_in_dn_w[e] * s_in[lal_in_dn_i[e]];
                    }
                }
                float sbge = f_q_syn * s_s_bge[tid] + (s_fc[FC_g_bg_exc_ns] * bg_exc_f[tid]) * 0.2f;
                float sbgi = f_q_syn * s_s_bgi[tid] + (s_fc[FC_g_bg_inh_ns] * bg_inh_f[tid]) * 0.2f;
                s_s_bge[tid] = sbge; s_s_bgi[tid] = sbgi;
                int bidx = tid * 4;
                float svdn = 0.25f * (s_vdn_each[bidx] + s_vdn_each[bidx + 1] + s_vdn_each[bidx + 2] + s_vdn_each[bidx + 3]);
                float g_vis = f_g_vis_dn * svdn + g_lc10_dn[tid];
                float ge_d = 0.0f, gi_d = 0.0f;
                if (tid == 0) {
                    ge_d = s_fc[FC_g_dn0_base_ns] + g_vis + sbge + ge_dir + g_dn6_cx[0];
                    gi_d = s_fc[FC_g_m20_dn0_ns] * sh_s_m20 + sbgi + gi_lal;
                } else if (tid == 1) {
                    ge_d = s_fc[FC_g_dn1_base_ns] + g_vis + sbge + s_fc[FC_g_35L_dn1_ns] * s17[2] + s_fc[FC_g_09R_dn1_ns] * s17[8] + ge_dir + g_dn6_cx[1];
                    gi_d = sbgi + gi_lal;
                } else if (tid == 2) {
                    ge_d = s_fc[FC_g_dn2_base_ns] + g_vis + sbge + s_fc[FC_g_27L_dn2_ns] * s17[5] + s_fc[FC_g_27R_dn2_ns] * s17[9] + ge_dir + g_dn6_cx[2];
                    gi_d = s_fc[FC_g_32L_dn2_ns] * s17[1] + sbgi + gi_lal;
                } else {
                    ge_d = s_fc[FC_g_dn3_base_ns] + g_vis + sbge + s_fc[FC_g_lal_dn3_ns] * sh_s_lal + ge_dir + g_dn6_cx[3];
                    gi_d = s_fc[FC_g_32L_dn3_ns] * s17[1] + sbgi + gi_lal;
                }
                float ge_dp = ge_d > 0.0f ? ge_d : 0.0f;
                float gi_dp = gi_d > 0.0f ? gi_d : 0.0f;
                float vs_cur = s_vs_dn[tid], vd_cur = s_vd_dn[tid];
                float m_inf = 1.0f / (1.0f + expf(-(vs_cur - f_vhm_a) * f_inv_km_a));
                float h_inf = 1.0f / (1.0f + expf((vs_cur - f_vhh_a) * f_inv_kh_a));
                float m_dn = m_inf + (s_m_a_dn[tid] - m_inf) * f_qm_a_1ms;
                float h_dn = h_inf + (s_h_a_dn[tid] - h_inf) * f_qh_a_1ms;
                s_m_a_dn[tid] = m_dn; s_h_a_dn[tid] = h_dn;
                float ga_dn = f_g_bar_a_dn * (m_dn * m_dn * m_dn) * h_dn;

                const float* dc = s_fc + FC_dn_coba_coeffs;
                float dn_icd = dc[CC_INV_CD], dn_ics = dc[CC_INV_CS];
                float dn_gld = dc[CC_GLD], dn_gls = dc[CC_GLS], dn_gc = dc[CC_GC];
                float dn_ee = dc[CC_E_EXC], dn_ei = dc[CC_E_INH], dn_el = dc[CC_E_L], dn_ek = dc[CC_E_K];
                float dn_vth = dc[CC_V_TH], dn_vrst = dc[CC_V_RESET];
                int dn_ref = (int)dc[CC_REF_STEPS];
                float g_ahp_n = dc[CC_Q_AHP] * s_ahp_dn[tid];
                int rf = (int)s_ref_dn[tid], sp = 0;
                float vd_n, vs_n;
                if (rf > 0) {
                    vs_n = dn_vrst; rf -= 1;
                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;
                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei + dn_gc * dn_vrst;
                    float vd_inf = idt / gd;
                    vd_n = vd_inf + (vd_cur - vd_inf) * expf(-dn_icd * gd);
                } else {
                    float gd = dn_gld + ge_dp + gi_dp + dn_gc;
                    float idt = dn_gld * dn_el + ge_dp * dn_ee + gi_dp * dn_ei;
                    float gs = dn_gls + g_ahp_n + ga_dn + dn_gc;
                    float ist = dn_gls * dn_el + (g_ahp_n + ga_dn) * dn_ek;
                    float a11 = 1.0f + dn_icd * gd, a12 = -dn_icd * dn_gc;
                    float a21 = -dn_ics * dn_gc, a22 = 1.0f + dn_ics * gs;
                    float rhs_d = vd_cur + dn_icd * idt, rhs_s = vs_cur + dn_ics * ist;
                    float det = a11 * a22 - a12 * a21;
                    vd_n = (a22 * rhs_d - a12 * rhs_s) / det;
                    vs_n = (-a21 * rhs_d + a11 * rhs_s) / det;
                    if (vs_n >= dn_vth) {
                        vs_n = dn_vrst; rf = dn_ref; g_ahp_n += dc[CC_DG_AHP]; sp = 1;
                    } else rf = 0;
                }
                s_vd_dn[tid] = vd_n; s_vs_dn[tid] = vs_n; s_ahp_dn[tid] = g_ahp_n; s_ref_dn[tid] = (short)rf;
                dn_prev_sp[tid] = (short)sp;
                if (vd_n < v_min_th) v_min_th = vd_n; if (vs_n < v_min_th) v_min_th = vs_n;
                if (vd_n > v_max_th) v_max_th = vd_n; if (vs_n > v_max_th) v_max_th = vs_n;
                if (sp) {
                    dn_fired_f[tid] = 1; s_spcnt[SP_dn + tid] += 1u;
                    vnc_drive_5x4[s_i * 4 + tid] += 1.0f;
                }
            }
            __syncthreads();
        } // end 5ms substeps

        if (tid == 0) {
            sh_dacc[2] += 0.25 * (double)(c_pam[0] + c_pam[1] + c_pam[2] + c_pam[3]);
            sh_dacc[3] += 0.25 * (double)(c_ppl1[0] + c_ppl1[1] + c_ppl1[2] + c_ppl1[3]);
            if (is_global) {
                if (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3] > 0) sh_any_dn_cd = gda_cd_frames;
                else if (sh_any_dn_cd > 0) sh_any_dn_cd -= 1;
            }
        }

        // -------------------------------------------------------------------
        // 5. COBA VNC (4 channels in parallel inside SRAM, compact loop!)
        // -------------------------------------------------------------------
        if (tid < 4) {
            const float* vc = s_fc + FC_vnc_coeffs;
            float* vst = s_vnc_st + tid * 28;
            float* vnk = s_vnc_neck + tid * NECK_LEN;
            short* vns = s_vnc_nmj_s + tid * NMJ_LEN;
            short* vnf = s_vnc_nmj_f + tid * NMJ_LEN;
            short* vne = s_vnc_nmj_e + tid * NMJ_LEN;
            int step_ms = sh_step_ms_vnc;
            const int nk_del = (int)vc[VCF_NECK_DELAY], nm_del = (int)vc[VCF_NMJ_DELAY];
            const bool ext_on = vc[VCF_EXT_ENABLED] > 0.5f, feco_on = vc[VCF_FECO_ENABLED] > 0.5f;
            const float ee = vc[VCF_E_EXC], ei = vc[VCF_E_INH], el = vc[VCF_E_L], vr = vc[VCF_V_RESET];

            for (int s_i = 0; s_i < 5; ++s_i) {
                int n_slot = step_ms % NECK_LEN;
                int n_src = (step_ms - nk_del + 64 * NECK_LEN) % NECK_LEN;
                int nm_slot = step_ms % NMJ_LEN;
                int nm_src = (step_ms - nm_del + 64 * NMJ_LEN) % NMJ_LEN;
                vnk[n_slot] = vnc_drive_5x4[s_i * 4 + tid];
                float dn_arr = (step_ms >= nk_del) ? vnk[n_src] : 0.0f;
                float s_dn = vc[VCF_Q_DN] * vst[CV_S_DN] + dn_arr;
                vst[CV_S_DN] = s_dn;
                float fpos = feco_on ? vst[CV_FECO_POS] : 0.0f;
                float fvel = feco_on ? vst[CV_FECO_VEL] : 0.0f;

                float ext_snap_k = vnc_ext_snap[tid];
                float gi_ie_snap = ext_snap_k > 0.0f ? 0.5f * ext_snap_k : 0.0f;
                float gi_ii_snap = ext_snap_k > 0.0f ? ext_snap_k : 0.0f;

                float s_ie = vc[VCF_Q_PE] * vst[CV_S_IE], v_ie; int r_ie, sp_ie;
                coba_lif_dev(vst[CV_V_IE], (int)vst[CV_REF_IE], vc[VCF_INV_C_IN], vc[VCF_GL_IN],
                             vc[VCF_G_DN_IE] * s_dn, gi_ie_snap, ee, ei, el, vc[VCF_VTH_IE], vr, (int)vc[VCF_IN_REF],
                             &v_ie, &r_ie, &sp_ie);
                if (sp_ie) s_ie += 1.0f;
                vst[CV_V_IE] = v_ie; vst[CV_REF_IE] = (float)r_ie; vst[CV_S_IE] = s_ie;

                float s_ii = vc[VCF_Q_PI] * vst[CV_S_II], v_ii; int r_ii, sp_ii;
                coba_lif_dev(vst[CV_V_II], (int)vst[CV_REF_II], vc[VCF_INV_C_IN], vc[VCF_GL_IN],
                             vc[VCF_G_DN_II] * s_dn, vc[VCF_G_FP_II] * fpos + gi_ii_snap, ee, ei, el, vc[VCF_VTH_II], vr, (int)vc[VCF_IN_REF],
                             &v_ii, &r_ii, &sp_ii);
                if (sp_ii) s_ii += 1.0f;
                vst[CV_V_II] = v_ii; vst[CV_REF_II] = (float)r_ii; vst[CV_S_II] = s_ii;

                float v_ms; int r_ms, sp_ms;
                coba_lif_dev(vst[CV_V_MS], (int)vst[CV_REF_MS], vc[VCF_INV_C_S], vc[VCF_GL_S],
                             vc[VCF_G_IE_S] * s_ie, 0.0f, ee, ei, el, vc[VCF_VTH_S], vr, (int)vc[VCF_REF_S],
                             &v_ms, &r_ms, &sp_ms);
                vst[CV_V_MS] = v_ms; vst[CV_REF_MS] = (float)r_ms;

                float v_mf; int r_mf, sp_mf;
                coba_lif_dev(vst[CV_V_MF], (int)vst[CV_REF_MF], vc[VCF_INV_C_F], vc[VCF_GL_F],
                             vc[VCF_G_IE_F] * s_ie, 0.0f, ee, ei, el, vc[VCF_VTH_F], vr, (int)vc[VCF_REF_F],
                             &v_mf, &r_mf, &sp_mf);
                vst[CV_V_MF] = v_mf; vst[CV_REF_MF] = (float)r_mf;

                float v_me = vst[CV_V_ME]; int r_me, sp_me = 0;
                if (ext_on) {
                    coba_lif_dev(v_me, (int)vst[CV_REF_ME], vc[VCF_INV_C_E], vc[VCF_GL_E],
                                 vc[VCF_G_EXT_TONIC] + vc[VCF_G_FP_EXT] * fpos + vc[VCF_G_FV_EXT] * fvel + gi_ii_snap,
                                 vc[VCF_G_II_EXT] * s_ii, ee, ei, el, vc[VCF_VTH_E], vr, (int)vc[VCF_REF_E],
                                 &v_me, &r_me, &sp_me);
                    vst[CV_V_ME] = v_me; vst[CV_REF_ME] = (float)r_me;
                }
                v_min_th = fminf(v_min_th, fminf(fminf(v_ie, v_ii), fminf(fminf(v_ms, v_mf), v_me)));
                v_max_th = fmaxf(v_max_th, fmaxf(fmaxf(v_ie, v_ii), fmaxf(fmaxf(v_ms, v_mf), v_me)));

                s_spcnt[SP_vnc + tid * 5 + 0] += (unsigned int)sp_ie;
                s_spcnt[SP_vnc + tid * 5 + 1] += (unsigned int)sp_ii;
                s_spcnt[SP_vnc + tid * 5 + 2] += (unsigned int)sp_ms;
                s_spcnt[SP_vnc + tid * 5 + 3] += (unsigned int)sp_mf;
                s_spcnt[SP_vnc + tid * 5 + 4] += (unsigned int)sp_me;

                vns[nm_slot] = (short)sp_ms; vnf[nm_slot] = (short)sp_mf; vne[nm_slot] = (short)sp_me;
                int arr_arr[3] = {
                    step_ms >= nm_del ? (int)vns[nm_src] : 0,
                    step_ms >= nm_del ? (int)vnf[nm_src] : 0,
                    step_ms >= nm_del ? (int)vne[nm_src] : 0
                };
                const int cv_ca[3] = {CV_CA_S, CV_CA_F, CV_CA_E};
                const int cv_f[3] = {CV_F_S, CV_F_F, CV_F_E};
                const int cv_u[3] = {CV_U_S, CV_U_F, CV_U_E};
                const int cv_x[3] = {CV_X_S, CV_X_F, CV_X_E};
                const int vc_u0[3] = {VCF_U0_S, VCF_U0_F, VCF_U0_E};
                const int vc_qf[3] = {VCF_Q_FAC_S, VCF_Q_FAC_F, VCF_Q_FAC_E};
                const int vc_qr[3] = {VCF_Q_REC_S, VCF_Q_REC_F, VCF_Q_REC_E};
                const int vc_qc[3] = {VCF_Q_CA_S, VCF_Q_CA_F, VCF_Q_CA_E};
                const int vc_af[3] = {VCF_A_F_S, VCF_A_F_F, VCF_A_F_E};
                const int vc_kf[3] = {VCF_K_F_S, VCF_K_F_F, VCF_K_F_E};
                float fv_out[3];
                for (int mc = 0; mc < 3; ++mc) {
                    float u0 = vc[vc_u0[mc]];
                    float u = u0 + (vst[cv_u[mc]] - u0) * vc[vc_qf[mc]];
                    float x = 1.0f - (1.0f - vst[cv_x[mc]]) * vc[vc_qr[mc]], rel = 0.0f;
                    if (arr_arr[mc]) { u = u + u0 * (1.0f - u); rel = (u * x) / u0; x *= (1.0f - u); }
                    vst[cv_u[mc]] = u; vst[cv_x[mc]] = x;
                    float ca = vc[vc_qc[mc]] * vst[cv_ca[mc]] + rel;
                    float fv = vst[cv_f[mc]] + vc[vc_af[mc]] * (vc[vc_kf[mc]] * ca - vst[cv_f[mc]]);
                    vst[cv_ca[mc]] = ca; vst[cv_f[mc]] = fv;
                    fv_out[mc] = fv;
                }

                float x_prev = vst[CV_X_JOINT];
                float xj = (fv_out[0] + fv_out[1]) - fv_out[2];
                vst[CV_X_JOINT] = xj;
                float pr = xj > 0.0f ? xj : 0.0f;
                float vr_ = xj > 0.0f ? (xj - x_prev) * 1000.0f : 0.0f;
                float vp_ = vr_ > 0.0f ? vr_ : 0.0f;
                vst[CV_FECO_POS] += vc[VCF_A_FECO] * (pr - vst[CV_FECO_POS]);
                vst[CV_FECO_VEL] += vc[VCF_A_FECO] * (vp_ - vst[CV_FECO_VEL]);
                step_ms += 1;
            }
            if (tid == 0) sh_step_ms_vnc = step_ms;
            switch_val[tid] = vst[CV_X_JOINT];
        }
        __syncthreads();

        // -------------------------------------------------------------------
        // 6. Key actuation & Unified Sparse Active-Edge Plasticity
        // -------------------------------------------------------------------
        const int t_ms = (f_glob + 1) * 5;
        if (tid < 32) {
            if (tid < 4) {
                float xj = switch_val[tid];
                int pr = s_pressed[tid], lup = s_last_up[tid];
                int nd = 0, nu = 0;
                if (pr == 0 && xj >= s_fc[FC_x_on] && (t_ms - lup >= min_rel) && (t_ms + 30 <= n_frames_b * 5)) {
                    pr = 1; nd = 1;
                } else if (pr == 1 && xj <= s_fc[FC_x_off]) {
                    pr = 0; lup = t_ms; nu = 1;
                }
                s_pressed[tid] = pr; s_last_up[tid] = lup;
                new_down_k[tid] = nd; new_up_k[tid] = nu;
                if (is_global) {
                    float ak = dn_fired_f[tid] == 1 ? 1.0f : 0.0f;
                    if (sh_kc_vis_act > 0.0f) s_p_dn[tid] += s_fc[FC_alpha_p] * (ak - s_p_dn[tid]);
                    s_r_dn_hz[tid] = s_fc[FC_q_rate] * s_r_dn_hz[tid] + (1.0f - s_fc[FC_q_rate]) * (ak / 0.005f);
                }
            }
            __syncwarp();
            if (tid == 0) {
                unsigned int mask = 0;
                for (int k = 0; k < 4; ++k) {
                    if (new_down_k[k]) mask |= (1u << k);
                    if (new_up_k[k] || (f_glob == n_frames_b - 1 && s_pressed[k] == 1)) mask |= (1u << (4 + k));
                }
                out_ev[(size_t)b * out_stride + (size_t)(in_frame_base + cf)] = (unsigned char)mask;
            }
            if (f_rate > 0.0f) {
                if (tid < 4) {
                    float em = 0.0f;
                    int st_idx = s_ic[IC_t_st0 + tid], en_idx = s_ic[IC_t_st0 + tid + 1];
                    int jp = s_j_ptr[tid];
                    bool ev = new_down_k[tid] == 1;
                    const float* win5 = s_fc + FC_shaping_windows_5;
                    const float* util6 = s_fc + FC_shaping_utility_6;
                    if (st_idx + jp < en_idx) {
                        int target = tgt_b[st_idx + jp];
                        int outc = -1;
                        if ((float)(t_ms - target) > win5[4]) outc = 5;
                        else if (ev) outc = judge_shaping_dev((float)(t_ms - target), win5);
                        if (outc >= 0) {
                            em = util6[outc];
                            int ln_e = tln_b[st_idx + jp];
                            if (ln_e >= 0 && outc < 5) s_active_ln_end[tid] = ln_e;
                            s_j_ptr[tid] = jp + 1;
                        }
                    }
                    emitted_k[tid] = em;
                }
                __syncwarp();
                if (tid == 0) {
                    float g_us_e = s_fc[FC_g_us_exc_ns];
                    if (is_global) {
                        float any_pos = 0.0f, any_neg = 0.0f, any_om = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            float ps = emitted_k[k];
                            if (ps > 0.0f) any_pos += ps;
                            else if (ps < 0.0f) any_neg += (-ps) * s_fc[FC_miss_drive];
                            else if (new_down_k[k] == 1) any_om += s_fc[FC_omission_drive];
                        }
                        if (any_pos > 0.0f) {
                            float np_ = any_pos - s_fc[FC_cost];
                            if (np_ > 0.0f) g_us_pam[0] += g_us_e * np_;
                        }
                        float neg_s = any_neg + any_om;
                        if (neg_s > 0.0f) g_us_ppl1[0] += g_us_e * neg_s;
                    } else {
                        const float* lnw5 = s_fc + FC_ln_tail_windows_5;
                        const float* util6 = s_fc + FC_shaping_utility_6;
                        for (int k = 0; k < 4; ++k) {
                            bool ev = new_down_k[k] == 1;
                            float ps = emitted_k[k];
                            int aln = s_active_ln_end[k];
                            if (ps != 0.0f) {
                                float scp = ps > 0.0f ? ps : ps * s_fc[FC_miss_drive];
                                float ns = scp - (ev ? s_fc[FC_cost] : 0.0f);
                                if (ns > 0.0f) g_us_pam[k] += g_us_e * ns;
                                else if (ns < 0.0f) g_us_ppl1[k] += g_us_e * (-ns);
                            } else if (ev && aln < 0) {
                                g_us_ppl1[k] += g_us_e * s_fc[FC_omission_drive];
                            }
                            if (aln > 0) {
                                float tail_tol = lnw5[4];
                                if (t_ms < aln - 25) {
                                    if (new_up_k[k] == 1) { g_us_ppl1[k] += g_us_e * 0.35f; s_active_ln_end[k] = -1; }
                                    else if (s_pressed[k] == 1) g_us_pam[k] += g_us_e * 0.025f;
                                } else {
                                    if (new_up_k[k] == 1) {
                                        int outc_t = judge_shaping_dev((float)(t_ms - aln), lnw5);
                                        if (outc_t >= 0 && outc_t < 5) {
                                            float ut_t = util6[outc_t];
                                            if (ut_t > 0.0f) g_us_pam[k] += g_us_e * ut_t;
                                        } else {
                                            g_us_ppl1[k] += g_us_e * 0.35f;
                                        }
                                        s_active_ln_end[k] = -1;
                                    } else if ((float)(t_ms - aln) > tail_tol) {
                                        g_us_ppl1[k] += g_us_e * 0.03f;
                                        if ((float)(t_ms - aln) > tail_tol + 80.0f) s_active_ln_end[k] = -1;
                                    }
                                }
                            }
                        }
                    }
                    float inv_n_dan_dt = 1.0f / ((float)n_dan_pool * 0.005f);
                    float q_nos = s_fc[FC_q_nos], q_cgmp = s_fc[FC_q_cgmp], khalf = s_fc[FC_k_no_half_hz];
                    for (int k = 0; k < n_active_pools; ++k) {
                        float rpk = (float)sp_pam_f[k] * inv_n_dan_dt;
                        float rnk = (float)sp_ppl1_f[k] * inv_n_dan_dt;
                        float np_ = q_nos * s_nos_dan[k] + (1.0f - q_nos) * rpk;
                        float nn_ = q_nos * s_nos_dan[4 + k] + (1.0f - q_nos) * rnk;
                        s_nos_dan[k] = np_; s_nos_dan[4 + k] = nn_;
                        float ep = np_ - 2.0f; if (ep < 0.0f) ep = 0.0f;
                        float en_ = nn_ - 2.0f; if (en_ < 0.0f) en_ = 0.0f;
                        s_cgmp_dan[k] = q_cgmp * s_cgmp_dan[k] + (1.0f - q_cgmp) * (ep / (khalf + ep));
                        s_cgmp_dan[4 + k] = q_cgmp * s_cgmp_dan[4 + k] + (1.0f - q_cgmp) * (en_ / (khalf + en_));
                    }
                    if (is_global) {
                        float cgp0 = s_cgmp_dan[0], cgn0 = s_cgmp_dan[4];
                        for (int k = 1; k < 4; ++k) { s_cgmp_dan[k] = cgp0; s_cgmp_dan[4 + k] = cgn0; }
                    }
                    double cacc = 0.0;
                    for (int k = 0; k < 8; ++k) cacc += (double)s_cgmp_dan[k];
                    sh_dacc[4] += 0.125 * cacc;
                }
                __syncwarp();
                if (tid < 4) {
                    float cp = c_pam[tid], cn = c_ppl1[tid];
                    float n1 = s_fc[FC_n1], e50n = s_fc[FC_ec50_d1_n1];
                    float cp_n = cp > 0.0f ? powf(cp, n1) : 0.0f;
                    float cn_n = cn > 0.0f ? powf(cn, n1) : 0.0f;
                    float gp1 = cp > 0.0f ? (cp_n / (cp_n + e50n)) : 0.0f;
                    float gn1 = cn > 0.0f ? (cn_n / (cn_n + e50n)) : 0.0f;
                    s_gd1p[tid] = gp1; s_gd1n[tid] = gn1;
                    float php = gp1 - s_fc[FC_d1_des_frac] * s_d1_des_dan[tid];
                    float phn = gn1 - s_fc[FC_d1_des_frac] * s_d1_des_dan[4 + tid];
                    s_gsp[tid] = php > 0.0f ? php : 0.0f;
                    s_gsn[tid] = phn > 0.0f ? phn : 0.0f;
                    s_d1_des_dan[tid] = s_fc[FC_q_des] * s_d1_des_dan[tid] + (1.0f - s_fc[FC_q_des]) * gp1;
                    s_d1_des_dan[4 + tid] = s_fc[FC_q_des] * s_d1_des_dan[4 + tid] + (1.0f - s_fc[FC_q_des]) * gn1;

                    float e50_2 = s_fc[FC_ec50_d2];
                    float gp2 = cp > 0.0f ? cp / (cp + e50_2) : 0.0f;
                    float gn2 = cn > 0.0f ? cn / (cn + e50_2) : 0.0f;
                    float gqp = s_gq_dan[tid], gqn = s_gq_dan[4 + tid];
                    float q2p = gp2 > gqp ? s_fc[FC_q_gq_up] : s_fc[FC_q_gq_dn];
                    float q2n = gn2 > gqn ? s_fc[FC_q_gq_up] : s_fc[FC_q_gq_dn];
                    gqp = q2p * gqp + (1.0f - q2p) * gp2;
                    gqn = q2n * gqn + (1.0f - q2n) * gn2;
                    s_gq_dan[tid] = gqp; s_gq_dan[4 + tid] = gqn;
                    float exc2 = 0.5f * ((gqp - s_fc[FC_gq_basal]) + (gqn - s_fc[FC_gq_basal]));
                    s_d2_boost[tid] = 1.0f + s_fc[FC_dop1r2_homeo_gain] * (exc2 > 0.0f ? exc2 : 0.0f);
                }
                if (is_global && tid < 17) {
                    int kd = (tid < 7) ? edge_kd_l[mptr_l[tid]] : (tid < 11 ? (tid - 7) : edge_kd_a[mptr_a[tid - 11]]);
                    float rt = s_fc[FC_gda_k_vis_target] * s_r_vis_dn_ema[kd];
                    float hs = s_h17[tid] + s_fc[FC_gda_eta_h_syn] * (rt - s_r_dn_hz[kd]) * 0.005f;
                    float hmin = s_fc[FC_gda_h_min], hmax = s_fc[FC_gda_h_max];
                    s_h17[tid] = hs > hmax ? hmax : (hs < hmin ? hmin : hs);
                }
                __syncwarp();
                if (tid < 4) {
                    float inv_dnc = 1.0f / (s_fc[FC_k_dunce] > 1e-6f ? s_fc[FC_k_dunce] : 1e-6f);
                    sh_kr_gp[tid] = s_fc[FC_k_rut] * s_gsp[tid] * inv_dnc;
                    sh_kr_gn[tid] = s_fc[FC_k_rut] * s_gsn[tid] * inv_dnc;
                    sh_bp[tid] = s_fc[FC_k_basal_ac] * s_gd1p[tid] * inv_dnc;
                    sh_bn[tid] = s_fc[FC_k_basal_ac] * s_gd1n[tid] * inv_dnc;
                }
                if (tid < 17) {
                    float f_ht = (tid < 7) ? dpm_5ht[0] : (tid < 11 ? dpm_5ht[1] : 0.5f * (dpm_5ht[0] + dpm_5ht[1]));
                    float f_k5ht = s_fc[FC_k_5ht], f_leak = s_fc[FC_dpm_cons_leak];
                    float g5_v = f_leak + (1.0f - f_leak) * (f_ht > 0.0f ? f_ht / (f_ht + f_k5ht) : 0.0f);
                    sh_qc[tid] = expf(-0.005f * g5_v / s_fc[FC_tau_cons_17 + tid]);
                }
            }
        }
        __syncthreads();

        if (f_rate <= 0.0f) continue;

        // Unified 1-copy Molecular cAMP/PKA/NO/5-HT Plasticity across ALL 512 threads!
        const float f_cw1mq = s_fc[FC_c_wait] * (1.0f - s_fc[FC_q_wait]);
        const float f_kinh = s_fc[FC_k_inh];
        const float anc_g = s_fc[FC_ltm_anchor_rate] * 0.005f, anc_ab = s_fc[FC_ltm_anchor_rate_ab] * 0.005f;
        const float no_dt_g = s_fc[FC_nos_scale] * s_fc[FC_k_no_opp] * 0.005f;
        const float no_dt_ab = no_dt_g * s_fc[FC_no_ab_scale];
        const float q_camp = s_fc[FC_q_camp], one_m_qcamp = 1.0f - q_camp, th_pka = s_fc[FC_theta_pka];
        const float w_max = s_fc[FC_w_max], w_mid = s_fc[FC_w_mid], inv_wmax = 1.0f / w_max;
        const float homeo_dt = s_fc[FC_homeo_rate] * 0.005f;
        const int any_dn_cd = sh_any_dn_cd;

        const int n_aud_edges = (f_audio_scale > 0.0f) ? (17 * n_aud) : 0;
        const int tot_edges = n_el + n_er + (f_kcabp_scale > 0.0f ? n_ea : 0) + n_aud_edges;
        const int n_ea_act = (f_kcabp_scale > 0.0f) ? n_ea : 0;

        for (int gidx = tid; gidx < tot_edges; gidx += 512) {
            int m, kd, off_et, off_ew, off_cpt, off_cpw, off_cnt, off_cnw, off_wpf, off_wnf, off_wps, off_wns;
            float rcu, anc_val, no_dt_val;
            bool skip = false;

            if (gidx < n_el) {
                int e = gidx;
                m = edge_m_l[e]; kd = edge_kd_l[e];
                rcu = s_rcam_kc[edge_u_l[e]];
                off_et = FS_et_l + e; off_ew = FS_ew_l + e;
                off_cpt = FS_cpt_l + e; off_cpw = FS_cpw_l + e; off_cnt = FS_cnt_l + e; off_cnw = FS_cnw_l + e;
                off_wpf = FS_wpf_l + e; off_wnf = FS_wnf_l + e; off_wps = FS_wps_l + e; off_wns = FS_wns_l + e;
                anc_val = anc_g; no_dt_val = no_dt_g;
            } else if (gidx < n_el + n_er) {
                int e = gidx - n_el;
                kd = edge_m_r[e]; m = 7 + kd;
                rcu = s_rcam_kc[edge_u_r[e]];
                off_et = FS_et_r + e; off_ew = FS_ew_r + e;
                off_cpt = FS_cpt_r + e; off_cpw = FS_cpw_r + e; off_cnt = FS_cnt_r + e; off_cnw = FS_cnw_r + e;
                off_wpf = FS_wpf_r + e; off_wnf = FS_wnf_r + e; off_wps = FS_wps_r + e; off_wns = FS_wns_r + e;
                anc_val = anc_g; no_dt_val = no_dt_g;
            } else if (gidx < n_el + n_er + n_ea_act) {
                int e = gidx - (n_el + n_er);
                m = 11 + edge_m_a[e]; kd = edge_kd_a[e];
                rcu = s_rcam_kc[295 + edge_u_a[e]];
                off_et = FS_et_a + e; off_ew = FS_ew_a + e;
                off_cpt = FS_cpt_a + e; off_cpw = FS_cpw_a + e; off_cnt = FS_cnt_a + e; off_cnw = FS_cnw_a + e;
                off_wpf = FS_wpf_a + e; off_wnf = FS_wnf_a + e; off_wps = FS_wps_a + e; off_wns = FS_wns_a + e;
                anc_val = anc_ab; no_dt_val = no_dt_ab;
            } else {
                int idx = gidx - (n_el + n_er + n_ea_act);
                m = idx / n_aud;
                if (m >= 11 && f_kcabp_scale <= 0.0f) skip = true;
                kd = (m < 7) ? edge_kd_l[mptr_l[m]] : (m < 11 ? (m - 7) : edge_kd_a[mptr_a[m - 11]]);
                rcu = fs[FS_aef_17 + idx];
                off_et = FS_aet_17 + idx; off_ew = FS_aew_17 + idx;
                off_cpt = FS_acpt_17 + idx; off_cpw = FS_acpw_17 + idx; off_cnt = FS_acnt_17 + idx; off_cnw = FS_acnw_17 + idx;
                off_wpf = FS_awpf_17 + idx; off_wnf = FS_awnf_17 + idx; off_wps = FS_awps_17 + idx; off_wns = FS_awns_17 + idx;
                anc_val = (m < 11) ? anc_g : anc_ab;
                no_dt_val = (m < 11) ? no_dt_g : no_dt_ab;
            }

            if (!skip) {
                float et_v = fs[off_et], ew_v = fs[off_ew];
                if (dn_fired_f[kd] == 1) { et_v = rcu; fs[off_et] = et_v; }
                else if (!is_global) {
                    float eff = rcu - f_kinh * et_v;
                    if (eff > 0.0f) { ew_v += f_cw1mq * eff; fs[off_ew] = ew_v; }
                }
                float zt, zw;
                if (is_global) {
                    float zk = et_v - s_p_dn[kd] * rcu;
                    zt = zk > 0.0f ? zk : 0.0f; zw = (zk < 0.0f && any_dn_cd > 0) ? (-zk) : 0.0f;
                } else { zt = et_v; zw = ew_v; }
                float kr_gp = sh_kr_gp[kd], kr_gn = sh_kr_gn[kd], bp = sh_bp[kd], bn = sh_bn[kd];
                float c1 = q_camp * fs[off_cpt] + one_m_qcamp * (kr_gp * zt + bp);
                float c2 = q_camp * fs[off_cpw] + one_m_qcamp * (kr_gp * zw + bp);
                float c3 = q_camp * fs[off_cnt] + one_m_qcamp * (kr_gn * zt + bn);
                float c4 = q_camp * fs[off_cnw] + one_m_qcamp * (kr_gn * zw + bn);
                fs[off_cpt] = c1; fs[off_cpw] = c2; fs[off_cnt] = c3; fs[off_cnw] = c4;
                float wpc = fs[off_wpf], wnc = fs[off_wnf], dp = 0.0f, dn = 0.0f;
                float p1 = c1 - th_pka, p2 = c2 - th_pka, p3 = c3 - th_pka, p4 = c4 - th_pka;
                if (p1 > 0.0f) { dp += f_rate * p1 * (w_max - wpc) * inv_wmax; dn -= f_rate * p1 * wnc * inv_wmax; }
                if (p2 > 0.0f) { dp -= f_rate * p2 * wpc * inv_wmax; dn += f_rate * p2 * (w_max - wnc) * inv_wmax; }
                if (p3 > 0.0f) { dp -= f_rate * p3 * wpc * inv_wmax; dn += f_rate * p3 * (w_max - wnc) * inv_wmax; }
                if (p4 > 0.0f) { dp += f_rate * p4 * (w_max - wpc) * inv_wmax; dn -= f_rate * p4 * wnc * inv_wmax; }
                if (no_dt_val > 0.0f) {
                    float nog = no_dt_val * (0.25f + 0.75f * rcu);
                    float cgp = s_cgmp_dan[kd], cgn = s_cgmp_dan[4 + kd];
                    dp += nog * (cgn * (w_max - wpc) - cgp * wpc);
                    dn += nog * (cgp * (w_max - wnc) - cgn * wnc);
                }
                float hs = homeo_dt * s_d2_boost[kd];
                float wps_v = fs[off_wps], wns_v = fs[off_wns];
                dp += hs * (w_mid - wpc) + anc_val * (wps_v - wpc);
                dn += hs * (w_mid - wnc) + anc_val * (wns_v - wnc);
                float wp = fminf(w_max, fmaxf(0.0f, wpc + dp));
                float wn = fminf(w_max, fmaxf(0.0f, wnc + dn));
                float qc = sh_qc[m];
                fs[off_wpf] = wp; fs[off_wnf] = wn;
                fs[off_wps] = qc * wps_v + (1.0f - qc) * wp;
                fs[off_wns] = qc * wns_v + (1.0f - qc) * wn;
            }
        }
        __syncthreads();
    } // end cf loop

    // -----------------------------------------------------------------------
    // Write SRAM state, accumulators, spike counts & voltage bounds back ONCE
    // -----------------------------------------------------------------------
    if (tid < 295) {
        fs[FS_ad + tid] = s_ad[tid];
        fs[FS_gin + tid] = s_gin[tid];
        fs[FS_v_vpn + tid] = s_v_vpn[tid];
        fs[FS_sf_vpn + tid] = s_sf_vpn[tid];
        fs[FS_s_vpn + tid] = s_vpn[tid];
        is[IS_r_vpn + tid] = (int)s_r_vpn[tid];

        fs[FS_v_g + tid] = s_v_kc[tid];
        fs[FS_r_g + tid] = s_r_kc[tid];
        fs[FS_g_sfa_g + tid] = s_gsfa_kc[tid];
        fs[FS_s_g + tid] = s_s_kc[tid];
        fs[FS_m_ag + tid] = s_ma_kc[tid];
        fs[FS_h_ag + tid] = s_ha_kc[tid];
        fs[FS_m_cg + tid] = s_mc_kc[tid];
        fs[FS_ca_g + tid] = s_ca_kc[tid];
        fs[FS_g_exc_g + tid] = s_drv_kc[tid];
        fs[FS_rcam_g + tid] = s_rcam_kc[tid];
    } else if (tid < 423) {
        int a = tid - 295;
        fs[FS_v_a + a] = s_v_kc[tid];
        fs[FS_r_a + a] = s_r_kc[tid];
        fs[FS_g_sfa_a + a] = s_gsfa_kc[tid];
        fs[FS_s_a + a] = s_s_kc[tid];
        fs[FS_m_aa + a] = s_ma_kc[tid];
        fs[FS_h_aa + a] = s_ha_kc[tid];
        fs[FS_m_ca + a] = s_mc_kc[tid];
        fs[FS_ca_a + a] = s_ca_kc[tid];
        fs[FS_g_drv_a + a] = s_drv_kc[tid];
        fs[FS_rcam_a + a] = s_rcam_kc[tid];
    }
    if (tid < n_col) {
        fs[FS_vd_col + tid] = s_vd_col[tid];
        fs[FS_vs_col + tid] = s_vs_col[tid];
        fs[FS_ahp_col + tid] = s_ahp_col[tid];
        fs[FS_s_col + tid] = s_col[tid];
        is[IS_ref_col + tid] = (int)s_ref_col[tid];
    }
    if (tid < n_fb) {
        fs[FS_vd_fb + tid] = s_vd_fb[tid];
        fs[FS_vs_fb + tid] = s_vs_fb[tid];
        fs[FS_ahp_fb + tid] = s_ahp_fb[tid];
        fs[FS_s_fb + tid] = s_fb[tid];
        is[IS_ref_fb + tid] = (int)s_ref_fb[tid];
    }
    if (tid < 64) {
        fs[FS_vd_dan + tid] = s_vd_dan[tid];
        fs[FS_vs_dan + tid] = s_vs_dan[tid];
        fs[FS_ahp_dan + tid] = s_ahp_dan[tid];
        fs[FS_u_ves_dan + tid] = s_u_ves_dan[tid];
        fs[FS_x_ves_dan + tid] = s_x_ves_dan[tid];
        fs[FS_ge_bg_dan + tid] = s_ge_bg_dan[tid];
        fs[FS_gi_bg_dan + tid] = s_gi_bg_dan[tid];
        is[IS_ref_dan + tid] = (int)s_ref_dan[tid];
    }
    if (tid < 112) fs[FS_vnc_st + tid] = s_vnc_st[tid];
    if (tid < 4 * NECK_LEN) fs[FS_vnc_neck + tid] = s_vnc_neck[tid];
    if (tid < 4 * NMJ_LEN) {
        is[IS_vnc_nmj_s + tid] = (int)s_vnc_nmj_s[tid];
        is[IS_vnc_nmj_f + tid] = (int)s_vnc_nmj_f[tid];
        is[IS_vnc_nmj_e + tid] = (int)s_vnc_nmj_e[tid];
    }
    if (tid < 24) {
        fs[FS_vd_p3 + tid] = s_vd_p3[tid];
        fs[FS_vs_p3 + tid] = s_vs_p3[tid];
        fs[FS_ahp_p3 + tid] = s_ahp_p3[tid];
        fs[FS_s_p3 + tid] = s_p3[tid];
        is[IS_ref_p3 + tid] = (int)s_ref_p3[tid];
    }
    if (tid < n_aud) {
        fs[FS_ad_aud + tid] = s_ad_aud[tid];
        fs[FS_v_aud + tid] = s_v_aud[tid];
        fs[FS_sf_aud + tid] = s_sf_aud[tid];
        fs[FS_s_aud + tid] = s_aud[tid];
        is[IS_r_aud + tid] = (int)s_r_aud[tid];
    }
    if (tid < n_in) {
        fs[FS_vd_in + tid] = s_vd_in[tid];
        fs[FS_vs_in + tid] = s_vs_in[tid];
        fs[FS_ahp_in + tid] = s_ahp_in[tid];
        fs[FS_s_in + tid] = s_in[tid];
        is[IS_ref_in + tid] = (int)s_ref_in[tid];
    }
    if (tid < 17) {
        fs[FS_vd_m17 + tid] = s_vd_m17[tid];
        fs[FS_vs_m17 + tid] = s_vs_m17[tid];
        fs[FS_ahp_m17 + tid] = s_ahp_m17[tid];
        fs[FS_s_m17 + tid] = s17[tid];
        fs[FS_ge_m17 + tid] = ge_m17[tid];
        fs[FS_gi_m17 + tid] = gi_m17[tid];
        fs[FS_h17 + tid] = s_h17[tid];
        is[IS_ref_m17 + tid] = (int)s_ref_m17[tid];
    }
    if (tid < 16) {
        fs[FS_v_vdn + tid] = s_v_vdn[tid];
        fs[FS_sf_vdn + tid] = s_sf_vdn[tid];
        fs[FS_s_vdn_each + tid] = s_vdn_each[tid];
        fs[FS_g_in_vdn + tid] = s_g_in_vdn[tid];
        is[IS_r_vdn + tid] = (int)s_r_vdn[tid];
    }
    if (tid < 8) {
        fs[FS_s_fbn8 + tid] = s_fbn8[tid];
        fs[FS_nos_dan + tid] = s_nos_dan[tid];
        fs[FS_cgmp_dan + tid] = s_cgmp_dan[tid];
        fs[FS_d1_des_dan + tid] = s_d1_des_dan[tid];
        fs[FS_gq_dan + tid] = s_gq_dan[tid];
        fs[FS_relay_st + tid] = s_relay_st[tid];
    }
    if (tid < 6) {
        fs[FS_vd_fbn6 + tid] = s_vd_fbn6[tid];
        fs[FS_vs_fbn6 + tid] = s_vs_fbn6[tid];
        fs[FS_ahp_fbn6 + tid] = s_ahp_fbn6[tid];
        is[IS_ref_fbn6 + tid] = (int)s_ref_fbn6[tid];
    }
    if (tid < 4) {
        fs[FS_dn_ad + tid] = s_dn_ad[tid];
        fs[FS_dn_on + tid] = s_dn_on[tid];
        fs[FS_r_vis_dn_ema + tid] = s_r_vis_dn_ema[tid];
        fs[FS_s_dan_pool + tid] = s_pam_pool[tid];
        fs[FS_s_dan_pool + 4 + tid] = s_ppl1_pool[tid];
        fs[FS_c_dan + tid] = c_pam[tid];
        fs[FS_c_dan + 4 + tid] = c_ppl1[tid];
        fs[FS_g_us_dan + tid] = g_us_pam[tid];
        fs[FS_g_us_dan + 4 + tid] = g_us_ppl1[tid];
        fs[FS_r_dn_hz + tid] = s_r_dn_hz[tid];
        fs[FS_p_dn + tid] = s_p_dn[tid];
        fs[FS_gsp + tid] = s_gsp[tid];
        fs[FS_gsn + tid] = s_gsn[tid];
        fs[FS_gd1p + tid] = s_gd1p[tid];
        fs[FS_gd1n + tid] = s_gd1n[tid];
        fs[FS_d2_boost + tid] = s_d2_boost[tid];
        fs[FS_s_dn_in + tid] = s_dn_in[tid];
        fs[FS_s_dn_dir + tid] = s_dn_dir[tid];
        fs[FS_vd_dn + tid] = s_vd_dn[tid];
        fs[FS_vs_dn + tid] = s_vs_dn[tid];
        fs[FS_ahp_dn + tid] = s_ahp_dn[tid];
        fs[FS_m_a_dn + tid] = s_m_a_dn[tid];
        fs[FS_h_a_dn + tid] = s_h_a_dn[tid];
        fs[FS_s_bge + tid] = s_s_bge[tid];
        fs[FS_s_bgi + tid] = s_s_bgi[tid];
        is[IS_ref_dn + tid] = (int)s_ref_dn[tid];
        is[IS_dn_prev_sp + tid] = (int)dn_prev_sp[tid];
        is[IS_pressed + tid] = s_pressed[tid];
        is[IS_last_up + tid] = s_last_up[tid];
        is[IS_j_ptr + tid] = s_j_ptr[tid];
        is[IS_active_ln_end + tid] = s_active_ln_end[tid];
    }
    if (tid < 2) {
        fs[FS_s_apl + tid] = s_apl[tid];
        fs[FS_v_apl_mv + tid] = v_apl_mv[tid];
        fs[FS_v_dpm_mv + tid] = v_dpm_mv[tid];
        fs[FS_v_dpm + tid] = v_dpm[tid];
        fs[FS_s_dpm_gaba + tid] = s_dpm_gaba[tid];
        fs[FS_dpm_5ht + tid] = dpm_5ht[tid];
        is[IS_relay_ref + tid] = (int)s_relay_ref[tid];
    }
    if (tid < SPCNT_STRIDE) {
        unsigned int c = s_spcnt[tid];
        if (c > 0u) spcnt[tid] += (long long)c;
    }
    if (tid == 0) {
        is[IS_any_dn_cd] = sh_any_dn_cd;
        is[IS_step_ms_vnc] = sh_step_ms_vnc;
        dacc[DA_dpm_5ht_l] += sh_dacc[0];
        dacc[DA_dpm_5ht_r] += sh_dacc[1];
        dacc[DA_da_pam_acc] += sh_dacc[2];
        dacc[DA_da_ppl1_acc] += sh_dacc[3];
        dacc[DA_cgmp_acc] += sh_dacc[4];
    }

    float vmin_w = warp_reduce_min_f(v_min_th);
    float vmax_w = warp_reduce_max_f(v_max_th);
    if ((tid & 31) == 0) {
        red0[tid >> 5] = vmin_w;
        red1[tid >> 5] = vmax_w;
    }
    __syncthreads();
    if (tid < 32) {
        float mn = (tid < 16) ? red0[tid] : 1000.0f;
        float mx = (tid < 16) ? red1[tid] : -1000.0f;
        mn = fminf(mn, __shfl_down_sync(0xffffffffu, mn, 8));
        mn = fminf(mn, __shfl_down_sync(0xffffffffu, mn, 4));
        mn = fminf(mn, __shfl_down_sync(0xffffffffu, mn, 2));
        mn = fminf(mn, __shfl_down_sync(0xffffffffu, mn, 1));
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, 1));
        if (tid == 0) {
            dacc[DA_v_min_all] = (double)mn;
            dacc[DA_v_max_all] = (double)mx;
        }
    }
}
"""


@lru_cache(maxsize=2)
def _compile_v2_sram_cuda_kernel():
    helpers, kernel_src = _V2_SRAM_CUDA_BODY.split('extern "C"', 1)
    n_coff = len(_COFF_I32_NAMES) + len(_COFF_F32_NAMES)
    return torch.cuda._compile_kernel(
        'extern "C"' + kernel_src,
        "v2_sram_chunk_kernel",
        header_code=_build_cuda_defines() + f"#define N_COFF {n_coff}\n" + helpers,
        nvcc_options=["--use_fast_math"],
    )


class Level5V2CudaSRAM:
    """Upgraded `__shared__` SRAM + `block=512` + VRAM-Preload RTX 3080 CUDA engine (`level5-v2-cuda-sram-001`)."""

    def __init__(
        self,
        batch_size: int,
        connectomes=None,
        fast_conn: dict[str, Any] | None = None,
        *,
        chunk_frames: int = 2000,
        steps_per_launch: int | None = None,
        vram_budget_mb: int = 6144,
        device: str = "cuda",
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for Level5V2CudaSRAM")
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

        self._kernel = _compile_v2_sram_cuda_kernel()
        self._graphs: dict[tuple[int, ...], torch.cuda.CUDAGraph] = {}
        self._graph_max_t_flat: int = -1
        self.d_targets = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
        self.last_mode: str = "uninitialized"
        self.last_replay_times_s: list[float] = []

    @staticmethod
    def estimate_episode_vram_bytes(batch_size: int, max_frames: int, *, has_tonic4: bool = True, has_aud: bool = True) -> int:
        per_frame = (147 + 148 + 4) * 4 + 1
        if has_tonic4:
            per_frame += 4 * 4
        if has_aud:
            per_frame += 5 * 6 * 4
        return int(batch_size) * int(max_frames) * int(per_frame)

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

    def _ensure_preload_buffers(self, max_frames: int, *, need_tonic4: bool, need_aud: bool) -> bool:
        nf = max(int(max_frames), 1)
        req_bytes = self.estimate_episode_vram_bytes(self.B, nf, has_tonic4=need_tonic4, has_aud=need_aud)
        free_vram, _tot_vram = torch.cuda.mem_get_info(self.device)
        held_bytes = 0
        if self._vram_cap_frames > 0:
            held_bytes = self.estimate_episode_vram_bytes(
                self.B, self._vram_cap_frames, has_tonic4=self._has_tonic4_alloc, has_aud=self._has_aud_alloc
            )
        avail_budget = min(self.vram_budget_bytes, int((free_vram + held_bytes) * 0.80))
        if req_bytes > avail_budget:
            return False

        need_realloc = (
            self._vram_cap_frames < nf
            or (need_tonic4 and not self._has_tonic4_alloc)
            or (need_aud and not self._has_aud_alloc)
        )
        if need_realloc:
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

    def _ensure_targets(self, max_t_flat: int) -> None:
        max_t = max(int(max_t_flat), 1)
        if max_t <= self._graph_max_t_flat:
            return
        self.d_targets = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self.d_target_ln_end = torch.zeros((self.B, max_t), dtype=torch.int32, device=self.device)
        self._graph_max_t_flat = max_t
        self._graphs.clear()

    def _get_or_capture_graph(
        self,
        d_kc_l: torch.Tensor,
        d_kc_r: torch.Tensor,
        d_dn4: torch.Tensor,
        d_ton4: torch.Tensor,
        d_aud: torch.Tensor,
        d_out: torch.Tensor,
    ) -> torch.cuda.CUDAGraph:
        key = (
            d_kc_l.data_ptr(), d_kc_r.data_ptr(), d_dn4.data_ptr(),
            d_ton4.data_ptr(), d_aud.data_ptr(), d_out.data_ptr(),
            self.d_targets.data_ptr(), self.d_target_ln_end.data_ptr(),
            self._graph_max_t_flat,
        )
        g = self._graphs.get(key)
        if g is not None:
            return g

        torch.cuda.synchronize(self.device)
        for meta in self.d_launch_metas:
            meta[0] = 0
            meta[1] = 0
            self._kernel(
                grid=(self.B, 1, 1), block=(512, 1, 1),
                args=[
                    self.d_ci32, self.d_cf32, self.d_coff,
                    self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                    self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                    d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                    meta, self._graph_max_t_flat,
                ],
            )
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for meta in self.d_launch_metas:
                self._kernel(
                    grid=(self.B, 1, 1), block=(512, 1, 1),
                    args=[
                        self.d_ci32, self.d_cf32, self.d_coff,
                        self.d_fstate, self.d_istate, self.d_dacc, self.d_spcnt,
                        self.d_fcfg, self.d_icfg, self.d_targets, self.d_target_ln_end,
                        d_kc_l, d_kc_r, d_dn4, d_ton4, d_aud, d_out,
                        meta, self._graph_max_t_flat,
                    ],
                )
        torch.cuda.synchronize(self.device)
        self._graphs[key] = g
        return g

    def compile_and_warmup(self, max_frames: int = 16384, max_targets: int = 16384) -> None:
        """Pre-compile NVRTC kernel, allocate VRAM buffers, and capture CUDAGraph ahead of timed benchmarks."""
        self._ensure_targets(max_targets)
        if self._ensure_preload_buffers(max_frames, need_tonic4=True, need_aud=True):
            self._get_or_capture_graph(
                self._d_in_kc_l, self._d_in_kc_r, self._d_in_dn4,
                self._d_in_tonic4, self._d_in_aud, self._d_out_ev,
            )
        else:
            self._ensure_streaming_buffers()
            self._get_or_capture_graph(
                self._s_kc_l, self._s_kc_r, self._s_dn4,
                self._s_ton4, self._s_aud, self._s_out,
            )

    def run_batch(self, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run `B` heterogeneous/homogeneous Level 5 v2 episodes concurrently on GPU."""
        t_wall0 = time.perf_counter()
        if len(episodes) != self.B:
            raise ValueError(f"Expected {self.B} episodes, got {len(episodes)}")
        fc = self.fast_conn
        bconn, uconn, _dconn, _cconn = fc["connectomes"]

        fstate_h = np.zeros((self.B, _FSTATE_STRIDE), dtype=np.float32)
        istate_h = np.zeros((self.B, _ISTATE_STRIDE), dtype=np.int32)
        dacc_h = np.zeros((self.B, 7), dtype=np.float64)
        dacc_h[:, _DACC_OFF["v_min_all"]] = 0.0
        dacc_h[:, _DACC_OFF["v_max_all"]] = -100.0
        fcfg_h = np.zeros((self.B, _FCFG_STRIDE), dtype=np.float32)
        icfg_h = np.zeros((self.B, _ICFG_STRIDE), dtype=np.int32)

        t_flats, t_ln_ends, aud_bands, kc_l_list, kc_r_list, dn4_list, ton4_list = [], [], [], [], [], [], []
        n_frames_list = []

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

            kl = np.asarray(ep["kc_l"], dtype=np.float32)
            kr = np.asarray(ep["kc_r"], dtype=np.float32)
            d4 = np.asarray(ep["dn4"], dtype=np.float32)
            nf = int(kl.shape[0])
            n_frames_list.append(nf)
            kc_l_list.append(kl); kc_r_list.append(kr); dn4_list.append(d4)

            ton4 = ep.get("tonic4", None)
            has_ton4 = (
                ton4 is not None and not visual_off
                and (
                    float(cfg.get("g_lc10_dn_ns", 0.0)) > 0.0
                    or float(cfg.get("g_lc10_vnc_sustain", 0.0)) > 0.0
                    or float(cfg.get("g_l2_off_ext_ns", 0.0)) > 0.0
                )
            )
            ton4_list.append(np.asarray(ton4, dtype=np.float32) if has_ton4 else None)

            audio_scale = float(cfg["audio_scale"])
            if visual_off or audio_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
                ab = None
            elif ep.get("aud_band") is not None:
                ab = np.asarray(ep["aud_band"], dtype=np.float32)
            else:
                ab = _get_aud_band_1ms(nf * 5, seed, audio_mode)
            aud_bands.append(ab)

            tf, tln, t_st = _match_targets_ln_ends(ep["targets_per_key"], ep.get("ln_intervals_per_key"))
            t_flats.append(tf); t_ln_ends.append(tln)

            fcfg_b, icfg_b, ge_epg_b, ge_col_b = _pack_episode_fcfg_icfg(
                n_frames=nf, seed=seed, rng_seed=rng_seed, regime=regime, training=training,
                cfg=cfg, fast_conn=fc, visual_off=visual_off, audio_mode=audio_mode, audio_off=audio_off,
                shaping_windows_5=shaping_w5, shaping_utility_6=shaping_u6, ln_tail_windows_5=ln_tail_w5,
                has_tonic4=has_ton4, kc_substeps_per_ms=sub_kc, ablate_feco=ablate_feco, t_starts=t_st,
            )
            fcfg_h[b] = fcfg_b
            icfg_h[b] = icfg_b

            w_max = float(cfg["w_max"])
            n_aud = int(cfg["n_aud_relays"])
            n_dan_pool = int(cfg["n_dan_per_pool"])
            weights = _init_weights_and_homeo(ep.get("init_state"), bconn, uconn, w_max, n_aud)
            pw = _pack_sparse_kc_weights(weights, fc)

            fs_b = fstate_h[b]; is_b = istate_h[b]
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

            da_u0 = float(cfg["da_u0"]); gamma_da_max = float(cfg["gamma_da_max_uM"])
            ddat_scale = float(cfg["ddat_scale"]); ddat_vmax = float(cfg["ddat_vmax_uM_s"])
            ddat_km = float(cfg["ddat_km_uM"]); ddat_kd = float(cfg["ddat_k_diff_s"])
            q_in_rest = float(n_dan_pool) * 2.0 * (gamma_da_max * da_u0)
            lam_lin = (ddat_scale * ddat_vmax / ddat_km) + ddat_kd
            c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
            ec50_d1 = float(MOLECULAR_PARAMS["ec50_d1_uM"]); n1 = float(MOLECULAR_PARAMS["n_d1"])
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

            for wk in ("wpf_l", "wnf_l", "wps_l", "wns_l", "wpf_r", "wnf_r", "wps_r", "wns_r", "wpf_a", "wnf_a", "wps_a", "wns_a"):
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

        max_frames = max(n_frames_list) if n_frames_list else 0
        need_tonic4 = any(x is not None for x in ton4_list)
        need_aud = any(x is not None for x in aud_bands)
        C = self.chunk_frames
        replay_times: list[float] = []

        if max_frames > 0 and self._ensure_preload_buffers(max_frames, need_tonic4=need_tonic4, need_aud=need_aud):
            self.last_mode = "vram_preload"
            cap_frames = self._vram_cap_frames
            graph = self._get_or_capture_graph(
                self._d_in_kc_l, self._d_in_kc_r, self._d_in_dn4,
                self._d_in_tonic4, self._d_in_aud, self._d_out_ev,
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

            ev_all = self._d_out_ev[:, :max_frames].cpu().numpy()
        elif max_frames > 0:
            self.last_mode = "streaming_fallback"
            self._ensure_streaming_buffers()
            graph = self._get_or_capture_graph(
                self._s_kc_l, self._s_kc_r, self._s_dn4,
                self._s_ton4, self._s_aud, self._s_out,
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
                ev_chunks.append(self._s_out[:, :cur_len].cpu().numpy())

            ev_all = np.concatenate(ev_chunks, axis=1) if ev_chunks else np.zeros((self.B, 0), dtype=np.uint8)
        else:
            self.last_mode = "empty"
            ev_all = np.zeros((self.B, 0), dtype=np.uint8)

        self.last_replay_times_s = replay_times
        torch.cuda.synchronize(self.device)
        fstate_out = self.d_fstate.cpu().numpy()
        dacc_out = self.d_dacc.cpu().numpy()
        spcnt_out = self.d_spcnt.cpu().numpy()
        wall_tot = time.perf_counter() - t_wall0

        results: list[dict[str, Any]] = []
        n_fb = int(fc["n_fb"]); n_col = int(fc["n_col"]); n_in = int(fc["n_in"])
        for b, ep in enumerate(episodes):
            cfg = ep.get("cfg", DEFAULT_V2_UNIFIED_CFG)
            nf = n_frames_list[b]
            dur = max(nf * 0.005, 1e-6)
            n_aud = int(cfg["n_aud_relays"]); n_dan_pool = int(cfg["n_dan_per_pool"])
            sub_kc = int(icfg_h[b, _ICFG_OFF["sub_kc"]])
            min_rel = int(icfg_h[b, _ICFG_OFF["min_rel"]])

            ev_b = ev_all[b, :nf]
            downs_list = []
            ups_list = []
            for k in range(4):
                dk = (np.flatnonzero(ev_b & (1 << k)) + 1) * 5
                uk = (np.flatnonzero(ev_b & (1 << (4 + k))) + 1) * 5
                verify_switch_events(dk, uk, min_rel)
                downs_list.append(dk.astype(np.int64))
                ups_list.append(uk.astype(np.int64))
            holds = [float(np.mean(ups_list[k] - downs_list[k])) if len(downs_list[k]) else 0.0 for k in range(4)]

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

            results.append(dict(
                engine="cuda_sram",
                batch_size=self.B,
                vram_mode=self.last_mode,
                max_chunk_replay_s=round(max(replay_times), 4) if replay_times else 0.0,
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
                dpm_5ht_mean_lr=[float(da[_DACC_OFF["dpm_5ht_l"]] / max(nf, 1)), float(da[_DACC_OFF["dpm_5ht_r"]] / max(nf, 1))],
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
            ))
        return results


# ---------------------------------------------------------------------------
# 2. Mixed-Precision fp16 / bf16 Tensor Core FlyVis Benchmark
# ---------------------------------------------------------------------------

def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        return float("nan")
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.sqrt(np.sum(af * af) * np.sum(bf * bf)))
    return float(np.sum(af * bf) / denom) if denom > 1e-12 else 1.0


def _run_flyvis_encoder_precision(
    enc: Any,
    bank: Any,
    ids: np.ndarray,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run `OsuFlyVisEncoder` (`BoxEye` + sparse CSR FlyVis CUDAGraph + projections) in fp32, bf16, or fp16."""
    from vision.bilateral_connectome import BATCH as BATCH_GPU

    b = enc.bilateral
    dev = b.w.device
    dt = amp_dtype if amp_dtype is not None else torch.float32

    if dt == torch.float32:
        return enc.stream(bank, ids)

    cache_attr = f"_amp_runner_{str(dt).split('.')[-1]}"
    runner = getattr(enc, cache_attr, None)
    if runner is None:
        w_dt = b.w.to(dtype=dt)
        v0_dt = b.v0.to(dtype=dt)
        state_dt = v0_dt.clone()
        bias_dt = b.bias.to(dtype=dt)
        factor_dt = b.factor.to(dtype=dt)
        input_dt = torch.zeros_like(b.input, dtype=dt)
        external_dt = torch.zeros_like(b.external, dtype=dt)
        grey_dt = b.grey.to(dtype=dt)
        idx = b.idx
        type_index = b.type_index

        def _chunk_dt():
            external_dt[:, idx] = input_dt[:, None, :]
            a = state_dt
            out = []
            for stim in external_dt.unbind():
                currents = torch.mv(w_dt, torch.relu(a))
                a = a + factor_dt * (-a + bias_dt + currents + stim) * dt_const
                out.append(a[type_index])
            state_dt.copy_(a)
            return torch.stack(out)

        dt_const = torch.tensor(0.005, dtype=dt, device=dev)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = _chunk_dt()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            result_dt = _chunk_dt()
        state_dt.copy_(v0_dt)

        runner = dict(
            w=w_dt,
            bias=bias_dt,
            factor=factor_dt,
            external=external_dt,
            dt_const=dt_const,
            v0=v0_dt,
            state=state_dt,
            input=input_dt,
            grey=grey_dt,
            graph=graph,
            result=result_dt,
            pool_l=enc.pool_l.to(dtype=dt),
            ch_l=enc.ch_l.to(dtype=dt),
            proj_kc_l=enc.proj_kc_l.to(dtype=dt),
            pool_dn_l=b.pool_dn_l.to(dtype=dt),
            ch_dn_l=b.ch_dn_l.to(dtype=dt),
            w_dn_l=b.w_dn_l.to(dtype=dt),
            pool_r=b.pool_r.to(dtype=dt),
            ch_r=b.ch_r.to(dtype=dt),
            proj_kc_r=b.proj_kc_r.to(dtype=dt),
            pool_dn_r=b.pool_dn_r.to(dtype=dt),
            ch_dn_r=b.ch_dn_r.to(dtype=dt),
            w_dn_r=b.w_dn_r.to(dtype=dt),
        )
        setattr(enc, cache_attr, runner)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dt):
        n = len(ids)
        padded = np.pad(ids, (0, (-n) % BATCH_GPU))
        padded_t = torch.as_tensor(padded, dtype=torch.long, device=dev)

        def _encode_bank_dt(mirror: bool) -> torch.Tensor:
            chunks = []
            for i in range(0, len(bank), 64):
                arr = bank[i : i + 64]
                if mirror:
                    arr = np.ascontiguousarray(arr[..., ::-1])
                chunks.append(b.eye(arr).to(dtype=dt))
            return torch.cat(chunks)

        # Left eye
        runner["state"].copy_(runner["v0"])
        inputs_l = _encode_bank_dt(False)[padded_t]
        kc_l_chunks, dn_l_chunks = [], []
        for start in range(0, len(inputs_l), 1024):
            outputs = []
            for chunk in inputs_l[start : start + 1024].split(BATCH_GPU):
                runner["input"].copy_(chunk)
                runner["graph"].replay()
                outputs.append(runner["result"].clone())
            activity = torch.cat(outputs) - runner["grey"]
            pooled_kc = torch.matmul(activity, runner["pool_l"])
            vpn_kc = (pooled_kc * runner["ch_l"].unsqueeze(0)).sum(1).relu()
            kc_l = torch.matmul(vpn_kc, runner["proj_kc_l"]).relu()
            kc_l_chunks.append(kc_l.float().cpu().numpy())

            pooled_dn = torch.matmul(activity, runner["pool_dn_l"])
            vpn_dn = (pooled_dn * runner["ch_dn_l"].unsqueeze(0)).sum(1).relu()
            dn_l = torch.matmul(vpn_dn, runner["w_dn_l"])
            dn_l_chunks.append(dn_l.float().cpu().numpy())

        # Right eye
        runner["state"].copy_(runner["v0"])
        inputs_r = _encode_bank_dt(True)[padded_t]
        kc_r_chunks, dn_r_chunks = [], []
        for start in range(0, len(inputs_r), 1024):
            outputs = []
            for chunk in inputs_r[start : start + 1024].split(BATCH_GPU):
                runner["input"].copy_(chunk)
                runner["graph"].replay()
                outputs.append(runner["result"].clone())
            activity = torch.cat(outputs) - runner["grey"]
            pooled_kc = torch.matmul(activity, runner["pool_r"])
            vpn_kc = (pooled_kc * runner["ch_r"].unsqueeze(0)).sum(1).relu()
            kc_r = torch.matmul(vpn_kc, runner["proj_kc_r"]).relu()
            kc_r_chunks.append(kc_r.float().cpu().numpy())

            pooled_dn = torch.matmul(activity, runner["pool_dn_r"])
            vpn_dn = (pooled_dn * runner["ch_dn_r"].unsqueeze(0)).sum(1).relu()
            dn_r = torch.matmul(vpn_dn, runner["w_dn_r"])
            dn_r_chunks.append(dn_r.float().cpu().numpy())

        kc_l_arr = np.concatenate(kc_l_chunks)[:n].astype(np.float32)
        kc_r_arr = np.concatenate(kc_r_chunks)[:n].astype(np.float32)
        dn4_arr = np.concatenate(
            [np.concatenate(dn_l_chunks)[:n], np.concatenate(dn_r_chunks)[:n]],
            axis=1,
        ).astype(np.float32)
        return kc_l_arr, kc_r_arr, dn4_arr


def benchmark_flyvis_amp_gpu(
    osu_path: str = "runs/osu-user-maps/pool/04_cc_omega.osu",
    scroll_speed: float = 25.0,
    *,
    max_frames: int | None = None,
    connectomes=None,
    fast_conn: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark `OsuFlyVisEncoder` (`BoxEye` + sparse `FlyVis` + dense projections) under fp32 vs bfloat16 vs float16."""
    from behavior.lanes import Raster
    from .osu_mania_fly_arena import (
        OSU_ARENA_CFG,
        OsuFlyVisEncoder,
        parse_osu_4k,
        render_osu_4k_movie,
        score_osu_4k,
    )

    chart = parse_osu_4k(osu_path)
    bank, ids, targets_per_key, ln_intervals_per_key, lead_in_ms = render_osu_4k_movie(
        chart, scroll_speed=scroll_speed
    )
    if max_frames is not None and int(max_frames) < len(ids):
        mf = int(max_frames)
        used_idx, inv_ids = np.unique(ids[:mf], return_inverse=True)
        bank = Raster(bank.tiles, bank.index[used_idx])
        ids = inv_ids.astype(np.int32)
        t_lim_ms = mf * 5
        targets_per_key = [x[x <= t_lim_ms] for x in targets_per_key]
        ln_intervals_per_key = [
            arr[arr[:, 0] <= t_lim_ms] if len(arr) else arr
            for arr in ln_intervals_per_key
        ]
    n_frames = int(len(ids))
    sim_s = n_frames * 0.005

    enc = OsuFlyVisEncoder()
    modes = [
        ("fp32", None),
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
    ]
    # Warm up CUDAGraphs & Tensor Core kernels using a tiny 64-tile bank (avoids 3x full-chart BoxEye pass)
    warm_bank = Raster(bank.tiles[:1], np.zeros((64, 4), dtype=np.int32))
    warm_ids = np.arange(64, dtype=np.int32)
    for _label, amp_dtype in modes:
        _ = _run_flyvis_encoder_precision(enc, warm_bank, warm_ids, amp_dtype)
    torch.cuda.synchronize()

    outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    timings: dict[str, float] = {}

    for label, amp_dtype in modes:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        kl, kr, d4 = _run_flyvis_encoder_precision(enc, bank, ids, amp_dtype)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        outputs[label] = (kl, kr, d4)
        timings[label] = float(dt)

    gpu1 = Level5V2CudaSRAM(1, connectomes=connectomes, fast_conn=fast_conn)
    gpu1.compile_and_warmup(max_frames=max(n_frames, 2048), max_targets=4096)

    ref_kl, ref_kr, ref_d4 = outputs["fp32"]
    results: dict[str, Any] = {}
    for label, _ in modes:
        kl, kr, d4 = outputs[label]
        wall_s = timings[label]
        s_per_60s = wall_s * (60.0 / max(sim_s, 1e-6))
        speedup = timings["fp32"] / max(wall_s, 1e-9)

        ep = dict(
            kc_l=kl, kc_r=kr, dn4=d4,
            targets_per_key=targets_per_key,
            ln_intervals_per_key=ln_intervals_per_key,
            seed=7201, rng_seed=7201,
            training=True,
            cfg=OSU_ARENA_CFG,
        )
        r_ep = gpu1.run_batch([ep])[0]
        sc = score_osu_4k(chart, r_ep["downs"], r_ep["ups"], lead_in_ms=lead_in_ms)

        results[label] = dict(
            wall_s=round(wall_s, 4),
            s_per_60s_chart=round(s_per_60s, 4),
            speedup_vs_fp32=round(speedup, 4),
            kc_l_max_abs_diff=float(np.max(np.abs(kl - ref_kl))),
            kc_r_max_abs_diff=float(np.max(np.abs(kr - ref_kr))),
            dn4_max_abs_diff=float(np.max(np.abs(d4 - ref_d4))),
            kc_l_pearson_r=round(_pearson_r(kl, ref_kl), 8),
            kc_r_pearson_r=round(_pearson_r(kr, ref_kr), 8),
            dn4_pearson_r=round(_pearson_r(d4, ref_d4), 8),
            closed_loop_lazer_acc=round(float(sc["combined_lazer_acc"]), 6),
            closed_loop_exact_keys=round(float(sc["exact_keys"]), 6),
            closed_loop_misses=int(sc["misses"]),
        )

    fp32_acc = results["fp32"]["closed_loop_lazer_acc"]
    for label in ("bfloat16", "float16"):
        results[label]["lazer_acc_abs_diff"] = round(
            abs(results[label]["closed_loop_lazer_acc"] - fp32_acc), 6
        )

    return dict(
        chart=str(osu_path),
        scroll_speed=float(scroll_speed),
        frames=n_frames,
        sim_s=round(sim_s, 3),
        unique_tiles=int(len(bank)),
        modes=results,
    )

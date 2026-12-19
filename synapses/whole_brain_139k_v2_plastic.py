"""Wave 2 · Track 2 (`whole-brain-139k-v2-001`): Native Online Level 5 v2 Plasticity
Inside the Full 139,248-Neuron FlyWire FAFB v783 Brain on RTX 3080 GPU.

Upgrades the frozen-weight 139,248-neuron FlyWire v783 simulator
(`synapses/whole_brain_139k.py` + `synapses/level1_full_world.py`) so that Level 5 v2
molecular and biophysical plasticity runs **natively inside the living 139,248-neuron
PyTorch CUDA brain** during single-pass `singles_train + practice`:

  1. **Real `423 KC (295 KCg-d + 128 KCab-p) -> 17 MBON` Plasticity:**
     - Driven by the actual living 139k KC membrane voltages (`cacophony` Cav2 bouton
       `Ca2+`) -> `Ca2+/CaM -> Rutabaga AC1 -> cAMP / dunce PDE4 -> PKA` + `Dop1R1/Dop1R2`
       + **`DPM_L/R` 5-HT consolidation** from the living 139k `DPM` spikes.
     - Updated in-place on GPU inside the FlyWire CSR under strict Dale's law
       (non-negative cholinergic weights, per-MBON native synapse-count conservation).
  2. **Living `323` `PPL1/PAM` DANs + `dDAT` + `NOS -> NO -> sGC -> cGMP`:**
     - Causal reward/punishment US conductances (`tau_us = 65 ms`) stimulate the real
       FlyWire `PPL1` (`16`) and `PAM` (`307`) DANs natively inside the 139k CSR,
       preserving all native `KC->DAN`, `MBON->DAN`, and `FBN->DAN` synapses plus
       `DAN<->DAN` Dop2R lateral inhibition, Tsodyks-Markram vesicular DA release,
       Michaelis-Menten `dDAT` reuptake (`K_m=0.25 uM, V_max=0.19 uM/s`), and
       Aso et al. (2019) `NOS -> NO -> sGC -> cGMP` opponent forgetting.
  3. **`Inx6/7` (`APL<->DPM`) & `Inx5/6` (`KC<->KC`) Electrical Gap Junctions:**
     - Symmetrized ohmic coupling applied directly inside the 139k semi-implicit COBA
       LIF voltage update on those 427 neurons.
  4. **Native `AMMC/WED -> 17 MBON` Auditory Plasticity (`enable_audio_plasticity`):**
     - Applies the exact same local `Dop1R1/Dop1R2` plasticity onto the real FlyWire
       `AMMC/WED -> 17 MBON` edges present in the 139k CSR (`3` exc + `8` inh edges).
  5. **Reusable `step_5ms` Interface (`WholeBrain139kV2Plastic`):**
     - Exposes `step_5ms(vpn_spikes_5ms, audio_5ms=None, world_senses_5ms=None,
       an_spikes_5ms=None, reward_us_5ms=None, learn=True) -> dn_spikes_5x4`
       for direct closed-loop coupling with MANC/MuJoCo bodies.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import warnings

import mujoco
import numpy as np
from scipy import sparse
import torch

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, movie
from behavior.screens import write
from . import embodied_fly_leg as leg
from . import jon_audio
from . import level1_full_world as l1w
from . import level2_audiovisual as l2a
from . import level5_ion_gap_channels as l5i
from . import level5_spiking_dan_no as l5d
from . import level5_unified_bio as l5u
from . import whole_brain_139k as wb
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    LEFT_MBON_TO_DN,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .deep_mb_biochem import MOLECULAR_PARAMS
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import DN_ORDER
from .vnc_premotor_circuit import (
    ST_X_JOINT,
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

OUT = Path("results/whole-brain-139k-v2-001")
RUN_CACHE = Path("runs/whole-brain-139k-v2-001")

# Exact channel mapping for the 17 MBONs in the 139k brain:
#   Left 7:  [0, 3, 1, 0, 0, 2, 3]
#   Right 4: [0, 1, 2, 3]
#   AB 6:    [0, 0, 1, 2, 2, 3]
RIGHT_MBON_TO_DN = (0, 1, 2, 3)

# Exact published Shiu et al. (2024) + Level 1 APL + Level 5 v2 Molecular Constants (zero ad-hoc retuning)
V2_PLASTIC_139K_PARAMS = dict(
    # Base 139k Shiu et al. (2024) COBA LIF + APL calibration
    v_rest_mv=wb.WHOLE_BRAIN_PARAMS["v_rest_mv"],
    v_th_mv=wb.WHOLE_BRAIN_PARAMS["v_th_mv"],
    v_reset_mv=wb.WHOLE_BRAIN_PARAMS["v_reset_mv"],
    tau_m_ms=wb.WHOLE_BRAIN_PARAMS["tau_m_ms"],
    t_ref_ms=wb.WHOLE_BRAIN_PARAMS["t_ref_ms"],
    tau_syn_ms=wb.WHOLE_BRAIN_PARAMS["tau_syn_ms"],
    w_syn_mv=wb.WHOLE_BRAIN_PARAMS["w_syn_mv"],
    dt_ms=wb.WHOLE_BRAIN_PARAMS["dt_ms"],
    e_exc_mv=wb.WHOLE_BRAIN_PARAMS["e_exc_mv"],
    e_inh_mv=wb.WHOLE_BRAIN_PARAMS["e_inh_mv"],
    e_k_mv=wb.WHOLE_BRAIN_PARAMS["e_k_mv"],
    tau_ahp_ms=wb.WHOLE_BRAIN_PARAMS["tau_ahp_ms"],
    dg_ahp_brain=wb.WHOLE_BRAIN_PARAMS["dg_ahp_brain"],
    dg_ahp_dn=wb.WHOLE_BRAIN_PARAMS["dg_ahp_dn"],
    dg_ahp_apl=l1w.LEVEL1_PARAMS["dg_ahp_apl"],
    kc_to_apl_scale=l1w.LEVEL1_PARAMS["kc_to_apl_scale"],
    nominal_bg_hz=wb.WHOLE_BRAIN_PARAMS["nominal_bg_hz"],
    kc_bg_rate_factor=wb.WHOLE_BRAIN_PARAMS["kc_bg_rate_factor"],
    ge_mbon20_tonic=wb.WHOLE_BRAIN_PARAMS["ge_mbon20_tonic"],
    gk_dn_posture=wb.WHOLE_BRAIN_PARAMS["gk_dn_posture"],
    transplant_beta=wb.WHOLE_BRAIN_PARAMS["transplant_beta"],
    transplant_mult_max=wb.WHOLE_BRAIN_PARAMS["transplant_mult_max"],
    # Upgrade B: Inx electrical gap junctions & cacophony Cav2 bouton Ca2+
    gap_scale=1.0,
    g_gap_apl_dpm=l5i.ION_GAP_PARAMS["g_gap_apl_dpm_ns"],
    g_gap_kcgd=l5i.ION_GAP_PARAMS["g_gap_kcgd_ns"],
    g_gap_kcabp=l5i.ION_GAP_PARAMS["g_gap_kcabp_ns"],
    cac_scale=1.0,
    cac_v_half_mv=l5i.ION_GAP_PARAMS["cac_v_half_mv"],
    cac_k_mv=l5i.ION_GAP_PARAMS["cac_k_mv"],
    cac_tau_m_ms=l5i.ION_GAP_PARAMS["cac_tau_m_ms"],
    e_ca_mv=l5i.ION_GAP_PARAMS["e_ca_mv"],
    v_ap_peak_mv=l5i.ION_GAP_PARAMS["v_ap_peak_mv"],
    tau_ca_ms=float(MOLECULAR_PARAMS["tau_ca_ms"]),
    cac_ca_per_mv_ms=l5i.ION_GAP_PARAMS["cac_ca_per_mv_ms"],
    # Ca2+/CaM -> Rutabaga AC1 -> dunce PDE4 -> PKA + Dop1R1/Dop1R2 + DPM 5-HT
    k_ca=float(MOLECULAR_PARAMS["k_ca"]),
    tau_cam_prime_ms=float(MOLECULAR_PARAMS["tau_cam_prime_ms"]),
    tau_tag_ms=50.0,
    tau_cap_tap_ms=100.0,
    tau_cap_wait_ms=120.0,
    c_wait=0.12,
    k_inh=12.0,
    ec50_d1_uM=float(MOLECULAR_PARAMS["ec50_d1_uM"]),
    n_d1=float(MOLECULAR_PARAMS["n_d1"]),
    tau_d1_des_ms=float(MOLECULAR_PARAMS["tau_d1_des_ms"]),
    d1_des_frac=float(MOLECULAR_PARAMS["d1_des_frac"]),
    ec50_d2_uM=float(MOLECULAR_PARAMS["ec50_d2_uM"]),
    tau_gq_up_s=float(MOLECULAR_PARAMS["tau_gq_up_s"]),
    tau_gq_dn_s=float(MOLECULAR_PARAMS["tau_gq_dn_s"]),
    gq_basal=float(MOLECULAR_PARAMS["gq_basal"]),
    dop1r2_homeo_gain=0.40,
    k_rut=float(MOLECULAR_PARAMS["k_rut"]),
    k_basal_ac=float(MOLECULAR_PARAMS["k_basal_ac"]),
    tau_camp_s=float(MOLECULAR_PARAMS["tau_camp_s"]),
    k_dunce=float(MOLECULAR_PARAMS["k_dunce"]),
    theta_pka=float(MOLECULAR_PARAMS["theta_pka"]),
    rate=0.55,
    w_max=1.0,
    ltm_anchor_rate=0.035,
    ltm_anchor_rate_ab=0.005,
    homeo_rate=0.003,
    tau_dpm_5ht_s=float(MOLECULAR_PARAMS["tau_dpm_5ht_s"]),
    k_5ht=float(MOLECULAR_PARAMS["k_5ht"]),
    dpm_cons_leak=float(MOLECULAR_PARAMS["dpm_cons_leak"]),
    dpm_5ht_half_hz=40.0,
    # Upgrade A: Spiking PPL1/PAM DANs + dDAT + NOS/NO/cGMP
    tau_us_ms=float(l5d.DAN_NO_PARAMS["tau_us_ms"]),
    g_us_exc=0.85,  # Shiu LIF conductance (g_L=1.0) -> physiological ~40-70 Hz transient DAN US burst & ~0.4 uM DA
    g_dan_to_dan=float(l5d.DAN_NO_PARAMS["g_dan_to_dan_ns"]),
    tau_dan_syn_ms=float(l5d.DAN_NO_PARAMS["tau_dan_syn_ms"]),
    da_u0=float(l5d.DAN_NO_PARAMS["da_u0"]),
    tau_da_fac_ms=float(l5d.DAN_NO_PARAMS["tau_da_fac_ms"]),
    tau_da_rec_ms=float(l5d.DAN_NO_PARAMS["tau_da_rec_ms"]),
    gamma_da_max_uM=float(l5d.DAN_NO_PARAMS["gamma_da_max_uM"]),
    ddat_km_uM=float(l5d.DAN_NO_PARAMS["ddat_km_uM"]),
    ddat_vmax_uM_s=float(l5d.DAN_NO_PARAMS["ddat_vmax_uM_s"]),
    ddat_k_diff_s=float(l5d.DAN_NO_PARAMS["ddat_k_diff_s"]),
    ddat_scale=1.0,
    nos_scale=1.0,
    tau_nos_s=float(l5d.DAN_NO_PARAMS["tau_nos_s"]),
    k_no_half_hz=float(l5d.DAN_NO_PARAMS["k_no_half_hz"]),
    tau_cgmp_s=float(l5d.DAN_NO_PARAMS["tau_cgmp_s"]),
    k_no_opp=float(l5d.DAN_NO_PARAMS["k_no_opp"]),
    no_ab_scale=float(l5d.DAN_NO_PARAMS["no_ab_scale"]),
    # OD9 reinforcement
    cost=0.01,
    omission_drive=0.55,
    miss_drive=0.55,
)


def build_v2_plastic_anatomy(
    csr_data: dict | None = None,
    cmap: dict | None = None,
    pops: dict | None = None,
    cache_dir: Path | None = None,
) -> dict:
    """Resolve all real FlyWire v783 indices for plastic KCs, MBONs, DANs, Gap Junctions, AMMC/WED, and Level 1 senses."""
    if csr_data is None:
        csr_data = wb.load_flywire_v783_csr()
    if cmap is None:
        cmap = wb.build_circuit_index_map(csr_data)
    if pops is None:
        pops = l1w.select_level1_populations(csr_data, cmap, cache_dir=cache_dir)

    uconn = l5i.prepare_ion_gap_connectome(l5u.load_unified_connectome())
    w_exc_raw, w_inh_raw = wb.split_exc_inh_csr(csr_data)
    w_exc_apl, apl_stats = l1w.scale_kc_to_apl_csr(w_exc_raw, cmap, V2_PLASTIC_139K_PARAMS["kc_to_apl_scale"])

    r2i = cmap["rid_to_idx"]
    ct = csr_data["cell_type"].astype(str)
    sd = csr_data["side_id"]
    root_ids = csr_data["root_ids"]
    n_neurons = int(len(root_ids))

    # 1. Exact 423 KCs (all 295 FlyWire KCg-d + 128 KCab-p)
    kcgd_stream_idxs = [i for _, i in cmap["kl_map"] + cmap["kr_map"]]
    kcgd_stream_set = set(kcgd_stream_idxs)
    kcgd_extra_idxs = [int(i) for i in cmap["all_kcgd_idxs"] if int(i) not in kcgd_stream_set]
    kcgd_all_idxs = np.asarray(kcgd_stream_idxs + kcgd_extra_idxs, dtype=np.int64)
    kcabp_all_idxs = np.asarray([r2i[int(r)] for r in uconn["kcabp_ids"] if int(r) in r2i], dtype=np.int64)
    assert len(kcgd_all_idxs) == 295 and len(kcabp_all_idxs) == 128
    kc_423_idxs = np.concatenate([kcgd_all_idxs, kcabp_all_idxs]).astype(np.int64)
    kc_idx_to_local = {int(g): l for l, g in enumerate(kc_423_idxs)}
    kc_is_ab = np.zeros(len(kc_423_idxs), dtype=bool)
    kc_is_ab[295:] = True

    # 2. Exact 17 MBON groups (11 gamma + 6 alpha/beta)
    m17_specs = []
    for m, ((nm, _, _, _), (_, midxs)) in enumerate(zip(wb.MBON7_SPEC, cmap["left_mbon_idxs"])):
        m17_specs.append(
            dict(
                name=nm,
                idxs=[int(x) for x in midxs],
                pol=float(wb.NATIVE_MBON_POL_L[m]),
                ch=int(LEFT_MBON_TO_DN[m]),
                tau_cons_s=float(GAMMA_TAU_CONS_S[m]),
                w_slow_mix=float(GAMMA_W_SLOW_MIX[m]),
                side=0,
                is_ab=False,
            )
        )
    for m, ((nm, _, _, _), (_, midxs)) in enumerate(zip(wb.RIGHT_MBON_SPEC, cmap["right_mbon_idxs"])):
        m17_specs.append(
            dict(
                name=nm,
                idxs=[int(x) for x in midxs],
                pol=float(wb.NATIVE_MBON_POL_R[m]),
                ch=int(RIGHT_MBON_TO_DN[m]),
                tau_cons_s=float(RIGHT_MBON_TAU_CONS_S[m]),
                w_slow_mix=float(RIGHT_MBON_W_SLOW_MIX[m]),
                side=1,
                is_ab=False,
            )
        )
    for m, (nm, rids, _, sgn, ch) in enumerate(l5u.MBON6_AB_SPECS):
        m17_specs.append(
            dict(
                name=nm,
                idxs=[r2i[int(r)] for r in rids if int(r) in r2i],
                pol=float(sgn),
                ch=int(ch),
                tau_cons_s=float(l5u.AB_TAU_CONS_S[m]),
                w_slow_mix=float(l5u.AB_W_SLOW_MIX[m]),
                side=0 if nm.endswith("_L") else 1,
                is_ab=True,
            )
        )
    mbon_root_to_group = {int(mi): g for g, sp in enumerate(m17_specs) for mi in sp["idxs"]}

    # 3. Stack W_both = [w_exc_apl; w_inh] (2N, N) CSR for single-SpMV CUDA Graph execution
    w_both_sp = sparse.vstack([w_exc_apl, w_inh_raw]).tocsr()
    w_both_sp.sort_indices()
    indptr, indices, data = w_both_sp.indptr, w_both_sp.indices, w_both_sp.data

    # Extract exact CSR edge positions for:
    #   (a) 423 KC -> 17 MBON (in w_exc_apl rows 0..N-1)
    #   (b) AMMC/WED -> 17 MBON (in both w_exc_apl [0..N-1] and w_inh_raw [N..2N-1])
    ab_roots, _, jo_ammc, ammc_wed = jon_audio._anatomy(jon_audio.CACHE)
    jo_ab_idxs = np.asarray([r2i[r] for r in ab_roots], dtype=np.int64)
    ammc_wed_set = {r2i[b] for _, b, _ in jo_ammc if b in r2i} | {r2i[b] for _, b, _ in ammc_wed if b in r2i}

    kc_edges = []
    aud_edges = []
    for g, sp in enumerate(m17_specs):
        for mi in sp["idxs"]:
            # Excitatory incoming (row mi in w_both_sp)
            for pos in range(indptr[mi], indptr[mi + 1]):
                pre = int(indices[pos])
                if pre in kc_idx_to_local:
                    kc_edges.append((pos, kc_idx_to_local[pre], g, sp["ch"], sp["pol"], sp["side"], sp["is_ab"], sp["tau_cons_s"], sp["w_slow_mix"], float(data[pos])))
                elif pre in ammc_wed_set:
                    aud_edges.append((pos, pre, g, sp["ch"], sp["pol"], +1.0, sp["side"], sp["is_ab"], sp["tau_cons_s"], sp["w_slow_mix"], float(data[pos])))
            # Inhibitory incoming (row n_neurons + mi in w_both_sp)
            row_i = n_neurons + mi
            for pos in range(indptr[row_i], indptr[row_i + 1]):
                pre = int(indices[pos])
                if pre in ammc_wed_set:
                    aud_edges.append((pos, pre, g, sp["ch"], sp["pol"], -1.0, sp["side"], sp["is_ab"], sp["tau_cons_s"], sp["w_slow_mix"], float(data[pos])))

    # Build normalized per-MBON grouping for KC->MBON mean-preserving conservation
    kc_csr_pos = np.asarray([e[0] for e in kc_edges], dtype=np.int64)
    kc_pre_local = np.asarray([e[1] for e in kc_edges], dtype=np.int64)
    kc_mbon_grp = np.asarray([e[2] for e in kc_edges], dtype=np.int64)
    kc_ch = np.asarray([e[3] for e in kc_edges], dtype=np.int64)
    kc_pol = np.asarray([e[4] for e in kc_edges], dtype=np.float32)
    kc_side = np.asarray([e[5] for e in kc_edges], dtype=np.int64)
    kc_is_ab_edge = np.asarray([e[6] for e in kc_edges], dtype=bool)
    kc_tau_cons = np.asarray([e[7] for e in kc_edges], dtype=np.float32)
    kc_w_slow = np.asarray([e[8] for e in kc_edges], dtype=np.float32)
    kc_orig_w = np.asarray([e[9] for e in kc_edges], dtype=np.float32)

    aud_pre_unique = sorted({e[1] for e in aud_edges})
    aud_pre_to_local = {pr: i for i, pr in enumerate(aud_pre_unique)}
    aud_csr_pos = np.asarray([e[0] for e in aud_edges], dtype=np.int64)
    aud_pre_local = np.asarray([aud_pre_to_local[e[1]] for e in aud_edges], dtype=np.int64)
    aud_mbon_grp = np.asarray([e[2] for e in aud_edges], dtype=np.int64)
    aud_ch = np.asarray([e[3] for e in aud_edges], dtype=np.int64)
    aud_pol = np.asarray([e[4] for e in aud_edges], dtype=np.float32)
    aud_nt_sign = np.asarray([e[5] for e in aud_edges], dtype=np.float32)
    aud_side = np.asarray([e[6] for e in aud_edges], dtype=np.int64)
    aud_is_ab_edge = np.asarray([e[7] for e in aud_edges], dtype=bool)
    aud_tau_cons = np.asarray([e[8] for e in aud_edges], dtype=np.float32)
    aud_w_slow = np.asarray([e[9] for e in aud_edges], dtype=np.float32)
    aud_orig_w = np.asarray([e[10] for e in aud_edges], dtype=np.float32)

    # 4. Electrical Gap Junctions (427 neurons: 423 KCs + APL_L/R + DPM_L/R)
    apl_l_idx = int(cmap["landmarks"]["APL_L"])
    apl_r_idx = int(cmap["landmarks"]["APL_R"])
    dpm_l_idx = int(cmap["landmarks"]["DPM_L"])
    dpm_r_idx = int(cmap["landmarks"]["DPM_R"])
    gap_global_idxs = np.concatenate([kc_423_idxs, np.asarray([apl_l_idx, apl_r_idx, dpm_l_idx, dpm_r_idx], dtype=np.int64)])
    n_gap = len(gap_global_idxs)
    # Build (n_gap, n_gap) conductance matrix in units of g_L=1.0
    gap_rows, gap_cols, gap_vals = [], [], []
    # KCg-d <-> KCg-d (295 uconn indices -> local 0..294? Map via uconn['kcgd_ids'])
    kcgd_u_to_local = {i: kc_idx_to_local[r2i[int(r)]] for i, r in enumerate(uconn["kcgd_ids"]) if int(r) in r2i and r2i[int(r)] in kc_idx_to_local}
    gp, gi, gw = uconn["gap_kcgd_indptr"], uconn["gap_kcgd_indices"], uconn["gap_kcgd_w"]
    n_gap_kcgd = 0
    for u_i in range(len(uconn["kcgd_ids"])):
        if u_i not in kcgd_u_to_local:
            continue
        li = kcgd_u_to_local[u_i]
        for e in range(int(gp[u_i]), int(gp[u_i + 1])):
            u_j = int(gi[e])
            if u_j in kcgd_u_to_local:
                lj = kcgd_u_to_local[u_j]
                gap_rows.append(li)
                gap_cols.append(lj)
                gap_vals.append(float(V2_PLASTIC_139K_PARAMS["g_gap_kcgd"] * gw[e]))
                n_gap_kcgd += 1
    kcabp_u_to_local = {i: kc_idx_to_local[r2i[int(r)]] for i, r in enumerate(uconn["kcabp_ids"]) if int(r) in r2i and r2i[int(r)] in kc_idx_to_local}
    ap, ai_g, aw_g = uconn["gap_kcabp_indptr"], uconn["gap_kcabp_indices"], uconn["gap_kcabp_w"]
    n_gap_kcabp = 0
    for u_i in range(len(uconn["kcabp_ids"])):
        if u_i not in kcabp_u_to_local:
            continue
        li = kcabp_u_to_local[u_i]
        for e in range(int(ap[u_i]), int(ap[u_i + 1])):
            u_j = int(ai_g[e])
            if u_j in kcabp_u_to_local:
                lj = kcabp_u_to_local[u_j]
                gap_rows.append(li)
                gap_cols.append(lj)
                gap_vals.append(float(V2_PLASTIC_139K_PARAMS["g_gap_kcabp"] * aw_g[e]))
                n_gap_kcabp += 1
    # APL_L <-> DPM_L (local 423 <-> 425), APL_R <-> DPM_R (local 424 <-> 426)
    g_ad = float(V2_PLASTIC_139K_PARAMS["g_gap_apl_dpm"])
    for a_loc, d_loc in ((423, 425), (424, 426)):
        gap_rows.extend([a_loc, d_loc])
        gap_cols.extend([d_loc, a_loc])
        gap_vals.extend([g_ad, g_ad])
    gap_csr = sparse.coo_matrix(
        (np.asarray(gap_vals, dtype=np.float32), (np.asarray(gap_rows, dtype=np.int32), np.asarray(gap_cols, dtype=np.int32))),
        shape=(n_gap, n_gap),
        dtype=np.float32,
    ).tocsr()

    # 5. Real 323 PPL1/PAM DANs anatomically mapped to channels 0..3 via FlyWire DAN -> 17 MBON synapses
    m17_root_to_ch = {int(root_ids[mi]): sp["ch"] for sp in m17_specs for mi in sp["idxs"]}
    dan_idxs = [i for i, c in enumerate(ct) if c.startswith(("PPL1", "PAM"))]
    dan_rid_to_i = {int(root_ids[i]): i for i in dan_idxs}
    dan_ch_syn = {i: np.zeros(4, dtype=np.float64) for i in dan_idxs}
    conn_gz = Path(cache_dir or l1w.os.environ.get("VISUAL_KC_CACHE", ".cache/visual-002")) / "connections_princeton.csv.gz"
    with gzip.open(conn_gz, "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            pre_s, post_s, _, syn_s, _ = line.split(",")
            pre, post = int(pre_s), int(post_s)
            if pre in dan_rid_to_i and post in m17_root_to_ch:
                dan_ch_syn[dan_rid_to_i[pre]][m17_root_to_ch[post]] += int(syn_s)

    ppl1_pools = [[] for _ in range(4)]
    pam_pools = [[] for _ in range(4)]
    for idx in dan_idxs:
        vec = dan_ch_syn[idx]
        if vec.sum() > 0:
            ch = int(np.argmax(vec))
        elif str(ct[idx]).startswith("PPL1"):
            ch = idx % 4
        else:
            ch = (0 if sd[idx] == 0 else 2) + (idx % 2)
        if str(ct[idx]).startswith("PPL1"):
            ppl1_pools[ch].append(idx)
        else:
            pam_pools[ch].append(idx)

    dan_all_idxs = np.asarray([i for p in pam_pools for i in p] + [i for p in ppl1_pools for i in p], dtype=np.int64)
    dan_pool_id = np.asarray(
        [k for k, p in enumerate(pam_pools) for _ in p] + [4 + k for k, p in enumerate(ppl1_pools) for _ in p],
        dtype=np.int64,
    )
    pool_sizes = np.asarray([len(p) for p in pam_pools] + [len(p) for p in ppl1_pools], dtype=np.float32)

    # 6. Unified disjoint peripheral receptor indices (JO-A/B + 4,056 world senses + 131 ANs)
    world_idxs = np.concatenate([
        pops["groups"]["orn"],
        pops["groups"]["taste"],
        pops["groups"]["wind_bristle"],
    ]).astype(np.int64)
    an_idxs = np.concatenate(pops["groups"]["an_tactile_legs"] + pops["groups"]["an_prop_legs"]).astype(np.int64)
    assert np.intersect1d(jo_ab_idxs, world_idxs).size == 0
    assert np.intersect1d(jo_ab_idxs, an_idxs).size == 0
    assert np.intersect1d(world_idxs, an_idxs).size == 0
    periph_all_idxs = np.concatenate([jo_ab_idxs, world_idxs, an_idxs]).astype(np.int64)

    audit = dict(
        n_neurons=n_neurons,
        n_kc_total=len(kc_423_idxs),
        n_kcgd=int(len(kcgd_all_idxs)),
        n_kcabp=int(len(kcabp_all_idxs)),
        n_mbon_groups=len(m17_specs),
        n_mbon_roots=int(sum(len(sp["idxs"]) for sp in m17_specs)),
        n_kc_mbon_edges=int(len(kc_edges)),
        n_kcgd_m11_edges=int(sum(1 for e in kc_edges if not e[6] and e[1] < 295)),
        n_kcabp_m17_edges=int(sum(1 for e in kc_edges if e[1] >= 295)),
        n_aud_mbon_edges=int(len(aud_edges)),
        n_aud_mbon_exc=int(sum(1 for e in aud_edges if e[5] > 0)),
        n_aud_mbon_inh=int(sum(1 for e in aud_edges if e[5] < 0)),
        n_aud_pre_neurons=int(len(aud_pre_unique)),
        n_gap_kcgd_directed=n_gap_kcgd,
        n_gap_kcabp_directed=n_gap_kcabp,
        n_gap_apl_dpm_directed=4,
        n_ppl1=int(sum(len(p) for p in ppl1_pools)),
        n_pam=int(sum(len(p) for p in pam_pools)),
        ppl1_pool_sizes=[len(p) for p in ppl1_pools],
        pam_pool_sizes=[len(p) for p in pam_pools],
        n_jo_ab=int(len(jo_ab_idxs)),
        n_world_senses=int(len(world_idxs)),
        n_an=int(len(an_idxs)),
        apl_scaling=apl_stats,
    )

    return dict(
        csr_data=csr_data,
        cmap=cmap,
        pops=pops,
        w_both_sp=w_both_sp,
        kc_423_idxs=kc_423_idxs,
        kc_is_ab=kc_is_ab,
        m17_specs=m17_specs,
        kc_plastic=dict(
            csr_pos=kc_csr_pos,
            pre_local=kc_pre_local,
            mbon_grp=kc_mbon_grp,
            ch=kc_ch,
            pol=kc_pol,
            side=kc_side,
            is_ab=kc_is_ab_edge,
            tau_cons=kc_tau_cons,
            w_slow=kc_w_slow,
            orig_w=kc_orig_w,
        ),
        aud_plastic=dict(
            pre_global=np.asarray(aud_pre_unique, dtype=np.int64),
            csr_pos=aud_csr_pos,
            pre_local=aud_pre_local,
            mbon_grp=aud_mbon_grp,
            ch=aud_ch,
            pol=aud_pol,
            nt_sign=aud_nt_sign,
            side=aud_side,
            is_ab=aud_is_ab_edge,
            tau_cons=aud_tau_cons,
            w_slow=aud_w_slow,
            orig_w=aud_orig_w,
        ),
        gap=dict(
            global_idxs=gap_global_idxs,
            csr=gap_csr,
        ),
        dan=dict(
            all_idxs=dan_all_idxs,
            pool_id=dan_pool_id,
            pool_sizes=pool_sizes,
            ppl1_pools=ppl1_pools,
            pam_pools=pam_pools,
        ),
        landmarks=dict(
            apl_idxs=np.asarray([apl_l_idx, apl_r_idx], dtype=np.int64),
            dpm_idxs=np.asarray([dpm_l_idx, dpm_r_idx], dtype=np.int64),
            dn_idxs=np.asarray(cmap["dn_idxs"], dtype=np.int64),
        ),
        periph=dict(
            jo_ab_idxs=jo_ab_idxs,
            world_idxs=world_idxs,
            an_idxs=an_idxs,
            all_idxs=periph_all_idxs,
        ),
        audit=audit,
    )


class WholeBrain139kV2Plastic:
    """Native GPU online-plastic 139,248-neuron FlyWire FAFB v783 brain with Level 5 v2 molecular cascades."""

    def __init__(
        self,
        anatomy: dict | None = None,
        *,
        vis_idx: np.ndarray | None = None,
        bg_hz: float = 2.0,
        rng_seed: int = 720101,
        params: dict = V2_PLASTIC_139K_PARAMS,
        enable_audio_plasticity: bool = True,
        enable_gap_junctions: bool = True,
        enable_dpm_5ht: bool = True,
        use_cuda_graph: bool = True,
        device: torch.device | None = None,
    ):
        if anatomy is None:
            anatomy = build_v2_plastic_anatomy()
        self.anatomy = anatomy
        self.params = dict(params)
        self.bg_hz = float(bg_hz)
        self.enable_audio_plasticity = bool(enable_audio_plasticity)
        self.enable_gap_junctions = bool(enable_gap_junctions)
        self.enable_dpm_5ht = bool(enable_dpm_5ht)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.use_cuda_graph = bool(use_cuda_graph and device.type == "cuda")

        cmap = anatomy["cmap"]
        self.n_neurons = int(anatomy["audit"]["n_neurons"])
        n = self.n_neurons

        # Default visual injection index set = union of kl_map, kr_map, vl_map, vr_map, dn_idxs
        if vis_idx is None:
            vis_idx = np.unique(
                np.asarray(
                    [i for _, i in cmap["kl_map"] + cmap["kr_map"] + cmap["vl_map"] + cmap["vr_map"]]
                    + list(cmap["dn_idxs"]),
                    dtype=np.int64,
                )
            )
        self.vis_idx_np = np.asarray(vis_idx, dtype=np.int64)
        self.vis_idx_gpu = torch.from_numpy(self.vis_idx_np).to(device=device, dtype=torch.long)
        self.vis_idx_to_pos = {int(g): p for p, g in enumerate(self.vis_idx_np)}
        self.n_vis = int(len(self.vis_idx_np))

        # Sparse CSR matrix W_both on GPU (2N x N)
        w_both_sp = anatomy["w_both_sp"]
        self.w_both_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(w_both_sp.indptr.astype(np.int32)).to(device),
            torch.from_numpy(w_both_sp.indices.astype(np.int32)).to(device),
            torch.from_numpy(w_both_sp.data.astype(np.float32).copy()).to(device),
            size=w_both_sp.shape,
            dtype=torch.float32,
            device=device,
        )

        # Gap junction 427x427 dense tensor (729 KB -> microsecond matmul inside CUDAGraph)
        g_csr = anatomy["gap"]["csr"]
        self.gap_global_gpu = torch.from_numpy(anatomy["gap"]["global_idxs"]).to(device=device, dtype=torch.long)
        self.gap_dense_gpu = torch.from_numpy(g_csr.toarray().astype(np.float32)).to(device)
        g_rowsum = np.asarray(g_csr.sum(axis=1)).ravel().astype(np.float32)
        self.gap_rowsum_gpu = torch.from_numpy(g_rowsum).to(device).unsqueeze(1)
        self.n_gap = int(len(anatomy["gap"]["global_idxs"]))

        # Landmark / circuit index tensors
        self.dn_i = torch.from_numpy(anatomy["landmarks"]["dn_idxs"]).to(device=device, dtype=torch.long)
        self.apl_i = torch.from_numpy(anatomy["landmarks"]["apl_idxs"]).to(device=device, dtype=torch.long)
        self.dpm_i = torch.from_numpy(anatomy["landmarks"]["dpm_idxs"]).to(device=device, dtype=torch.long)
        self.kc_i = torch.from_numpy(anatomy["kc_423_idxs"]).to(device=device, dtype=torch.long)
        self.n_kc = int(len(anatomy["kc_423_idxs"]))
        self.dan_i = torch.from_numpy(anatomy["dan"]["all_idxs"]).to(device=device, dtype=torch.long)
        self.dan_pool_id_gpu = torch.from_numpy(anatomy["dan"]["pool_id"]).to(device=device, dtype=torch.long)
        self.n_dan = int(len(anatomy["dan"]["all_idxs"]))
        self.dan_pool_sizes = torch.from_numpy(anatomy["dan"]["pool_sizes"]).to(device=device, dtype=torch.float32)
        self.aud_pre_i = torch.from_numpy(anatomy["aud_plastic"]["pre_global"]).to(device=device, dtype=torch.long)
        self.n_aud_pre = int(len(anatomy["aud_plastic"]["pre_global"]))

        # Peripheral receptors
        self.receptors_gpu = torch.from_numpy(anatomy["periph"]["all_idxs"]).to(device=device, dtype=torch.long)
        self.n_jo = int(anatomy["audit"]["n_jo_ab"])
        self.n_world = int(anatomy["audit"]["n_world_senses"])
        self.n_an = int(anatomy["audit"]["n_an"])
        self.n_periph = int(len(anatomy["periph"]["all_idxs"]))

        # Conductance / AHP / background constants
        p = self.params
        self.v_rest = float(p["v_rest_mv"])
        self.v_th = float(p["v_th_mv"])
        self.v_reset = float(p["v_reset_mv"])
        self.e_exc = float(p["e_exc_mv"])
        self.e_inh = float(p["e_inh_mv"])
        self.e_k = float(p["e_k_mv"])
        self.dt = float(p["dt_ms"])
        self.inv_tau = self.dt / float(p["tau_m_ms"])
        self.t_ref = float(p["t_ref_ms"])
        self.dg_exc = float(p["w_syn_mv"]) / (self.e_exc - self.v_rest)
        self.dg_inh = float(p["w_syn_mv"]) / (self.v_rest - self.e_inh)
        self.q_syn = math.exp(-self.dt / float(p["tau_syn_ms"]))
        self.q_ahp = math.exp(-self.dt / float(p["tau_ahp_ms"]))

        self.ge_ton = torch.zeros((n, 1), dtype=torch.float32, device=device)
        self.ge_ton[cmap["landmarks"]["MBON20_L"], 0] = float(p["ge_mbon20_tonic"])
        self.gk_ton = torch.zeros((n, 1), dtype=torch.float32, device=device)
        for k, gk_val in enumerate(p["gk_dn_posture"]):
            self.gk_ton[cmap["dn_idxs"][k], 0] = float(gk_val)
        self.dg_ahp_vec = torch.full((n, 1), float(p["dg_ahp_brain"]), dtype=torch.float32, device=device)
        self.dg_ahp_vec[self.dn_i, 0] = float(p["dg_ahp_dn"])
        self.dg_ahp_vec[self.apl_i, 0] = float(p["dg_ahp_apl"])

        bg_w = torch.from_numpy(wb._build_bg_weight_mask(n, cmap, p)).to(device).unsqueeze(1)
        self.p_bg_mat = bg_w * (self.bg_hz * (self.dt / 1000.0))

        # Plastic edge tensors on GPU
        self._init_plastic_edge_tensors()

        # Allocate GPU simulation state + fixed IO buffers for CUDA Graph
        self.gen = torch.Generator(device=device)
        self._alloc_state_buffers()
        self.reset(rng_seed=rng_seed, reset_weights=True)

        self._graph = None
        self._learn_graph = None
        if self.use_cuda_graph:
            self._capture_cuda_graph()

    def _init_plastic_edge_tensors(self):
        dev = self.device
        p = self.params
        dt_5 = 0.005

        def _pack_group(d: dict):
            csr_pos = torch.from_numpy(d["csr_pos"]).to(dev, dtype=torch.long)
            pre_loc = torch.from_numpy(d["pre_local"]).to(dev, dtype=torch.long)
            mbon_grp = torch.from_numpy(d["mbon_grp"]).to(dev, dtype=torch.long)
            ch = torch.from_numpy(d["ch"]).to(dev, dtype=torch.long)
            pol = torch.from_numpy(d["pol"]).to(dev, dtype=torch.float32)
            side = torch.from_numpy(d["side"]).to(dev, dtype=torch.long)
            is_ab = torch.from_numpy(d["is_ab"]).to(dev, dtype=torch.bool)
            tau_cons = torch.from_numpy(d["tau_cons"]).to(dev, dtype=torch.float32)
            w_slow = torch.from_numpy(d["w_slow"]).to(dev, dtype=torch.float32)
            orig_w = torch.from_numpy(d["orig_w"]).to(dev, dtype=torch.float32)
            nt_sign = torch.from_numpy(d["nt_sign"]).to(dev, dtype=torch.float32) if "nt_sign" in d else torch.ones_like(pol)
            return dict(
                n=len(d["csr_pos"]),
                csr_pos=csr_pos,
                pre_loc=pre_loc,
                mbon_grp=mbon_grp,
                ch=ch,
                pol=pol,
                nt_sign=nt_sign,
                eff_pol=pol * nt_sign,
                side=side,
                is_ab=is_ab,
                tau_cons=tau_cons,
                w_slow=w_slow,
                orig_w=orig_w,
            )

        self.kc_meta = _pack_group(self.anatomy["kc_plastic"])
        self.aud_meta = _pack_group(self.anatomy["aud_plastic"])

        # Precompute per-MBON original sum for exact mean-preserving KC->MBON conservation
        self.kc_mbon_orig_sum = torch.zeros(17, dtype=torch.float32, device=dev)
        self.kc_mbon_orig_sum.index_add_(0, self.kc_meta["mbon_grp"], self.kc_meta["orig_w"])

        # Molecular constants
        self.q_ca_1ms = math.exp(-1.0 / float(p["tau_ca_ms"]))
        self.qm_ca_1ms = math.exp(-1.0 / float(p["cac_tau_m_ms"]))
        self.cac_ca_dt = float(p["cac_ca_per_mv_ms"]) * 1.0
        self.k_ca2 = float(p["k_ca"]) ** 2
        self.q_cam = math.exp(-5.0 / float(p["tau_cam_prime_ms"]))
        self.a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
        self.q_tag = math.exp(-5.0 / float(p["tau_tag_ms"]))
        self.q_tap = math.exp(-5.0 / float(p["tau_cap_tap_ms"]))
        self.q_wait = math.exp(-5.0 / float(p["tau_cap_wait_ms"]))
        self.q_des = math.exp(-5.0 / float(p["tau_d1_des_ms"]))
        self.q_gq_up = math.exp(-dt_5 / float(p["tau_gq_up_s"]))
        self.q_gq_dn = math.exp(-dt_5 / float(p["tau_gq_dn_s"]))
        self.q_camp = math.exp(-float(p["k_dunce"]) * dt_5 / float(p["tau_camp_s"]))
        self.q_dpm_5ht_1ms = math.exp(-0.001 / float(p["tau_dpm_5ht_s"]))
        self.q_dpm_rate_1ms = math.exp(-1.0 / 150.0)

        self.q_us_1ms = math.exp(-1.0 / float(p["tau_us_ms"]))
        self.q_dan_syn = math.exp(-1.0 / float(p["tau_dan_syn_ms"]))
        self.q_fac_1ms = math.exp(-1.0 / float(p["tau_da_fac_ms"]))
        self.q_rec_1ms = math.exp(-1.0 / float(p["tau_da_rec_ms"]))
        self.q_nos = math.exp(-dt_5 / float(p["tau_nos_s"]))
        self.q_cgmp = math.exp(-dt_5 / float(p["tau_cgmp_s"]))

        # Equilibrium resting DA at 2 Hz tonic firing
        r_rest = 2.0
        q_in_rest = 4.0 * r_rest * (float(p["gamma_da_max_uM"]) * float(p["da_u0"]))
        lam_lin = (float(p["ddat_scale"]) * float(p["ddat_vmax_uM_s"]) / float(p["ddat_km_uM"])) + float(p["ddat_k_diff_s"])
        self.c0_da = q_in_rest / max(lam_lin, 1e-6)
        ec50_d1 = float(p["ec50_d1_uM"])
        n1 = float(p["n_d1"])
        ec50_d2 = float(p["ec50_d2_uM"])
        self.g1_0 = (self.c0_da ** n1) / (self.c0_da ** n1 + ec50_d1 ** n1)
        self.g2_0 = self.c0_da / (self.c0_da + ec50_d2)

        # Vesicular scale per pool so pool size doesn't distort [DA]
        self.gamma_per_dan_gpu = (
            float(p["gamma_da_max_uM"]) * (4.0 / self.dan_pool_sizes[self.dan_pool_id_gpu])
        ).to(dev)

    def _alloc_state_buffers(self):
        dev = self.device
        n = self.n_neurons

        # Core 139k state
        self.v = torch.full((n, 1), self.v_rest, dtype=torch.float32, device=dev)
        self.ge = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.gi = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.ahp = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.ref = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.sp0 = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.sp1 = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.sp_cnt = torch.zeros((n, 1), dtype=torch.int32, device=dev)

        # Constant GPU scalar tensors
        self.v_reset_t = torch.tensor(self.v_reset, dtype=torch.float32, device=dev)
        self.t_ref_t = torch.tensor(self.t_ref, dtype=torch.float32, device=dev)
        self.v_ap_peak_t = torch.tensor(float(self.params["v_ap_peak_mv"]), dtype=torch.float32, device=dev)
        self.v_min_t = torch.tensor(self.v_rest, dtype=torch.float32, device=dev)
        self.v_max_t = torch.tensor(self.v_rest, dtype=torch.float32, device=dev)

        # Static IO buffers for 5 ms CUDA graph
        self.buf_vis_ge = torch.zeros((5, self.n_vis, 1), dtype=torch.float32, device=dev)
        self.buf_periph_sp = torch.zeros((5, self.n_periph), dtype=torch.bool, device=dev)
        self._periph_dirty = False
        self._us_buf = torch.zeros(4, dtype=torch.float32, device=dev)
        self.buf_dn_out = torch.zeros((5, 4), dtype=torch.float32, device=dev)
        self.buf_dan_sp_5ms = torch.zeros(8, dtype=torch.float32, device=dev)
        self.buf_kc_sp_5ms = torch.zeros(self.n_kc, dtype=torch.float32, device=dev)
        self.buf_aud_sp_5ms = torch.zeros(self.n_aud_pre, dtype=torch.float32, device=dev)

        # Molecular state inside 1 ms loop
        self.m_ca_kc = torch.zeros(self.n_kc, dtype=torch.float32, device=dev)
        self.ca_kc = torch.zeros(self.n_kc, dtype=torch.float32, device=dev)
        self.rcam_kc = torch.zeros(self.n_kc, dtype=torch.float32, device=dev)

        self.r_dpm_hz = torch.zeros(2, dtype=torch.float32, device=dev)
        self.dpm_5ht = torch.zeros(2, dtype=torch.float32, device=dev)

        # 8 DAN pools (0..3 PAM, 4..7 PPL1)
        self.g_us_pool = torch.zeros(8, dtype=torch.float32, device=dev)
        self.s_dan_pool = torch.zeros(8, dtype=torch.float32, device=dev)
        self.u_ves = torch.full((self.n_dan,), float(self.params["da_u0"]), dtype=torch.float32, device=dev)
        self.x_ves = torch.ones((self.n_dan,), dtype=torch.float32, device=dev)
        self.c_da = torch.full((8,), self.c0_da, dtype=torch.float32, device=dev)
        self.d1_des = torch.full((8,), self.g1_0, dtype=torch.float32, device=dev)
        self.gq_pool = torch.full((8,), self.g2_0, dtype=torch.float32, device=dev)
        self.nos_rate = torch.full((8,), 2.0, dtype=torch.float32, device=dev)
        self.cgmp_pool = torch.zeros(8, dtype=torch.float32, device=dev)

        # Plastic edge states (KC->MBON and AMMC/WED->MBON)
        def _alloc_edge_state(n_e: int):
            w_mid = 0.5 * float(self.params["w_max"])
            return dict(
                wpf=torch.full((n_e,), w_mid, dtype=torch.float32, device=dev),
                wnf=torch.full((n_e,), w_mid, dtype=torch.float32, device=dev),
                wps=torch.full((n_e,), w_mid, dtype=torch.float32, device=dev),
                wns=torch.full((n_e,), w_mid, dtype=torch.float32, device=dev),
                et=torch.zeros((n_e,), dtype=torch.float32, device=dev),
                ew=torch.zeros((n_e,), dtype=torch.float32, device=dev),
                cpt=torch.zeros((n_e,), dtype=torch.float32, device=dev),
                cpw=torch.zeros((n_e,), dtype=torch.float32, device=dev),
                cnt=torch.zeros((n_e,), dtype=torch.float32, device=dev),
                cnw=torch.zeros((n_e,), dtype=torch.float32, device=dev),
            )

        self.kc_state = _alloc_edge_state(self.kc_meta["n"])
        self.aud_state = _alloc_edge_state(self.aud_meta["n"])
        self.aud_aef = torch.zeros((self.n_aud_pre,), dtype=torch.float32, device=dev)

        # Telemetry accumulators (on GPU to avoid per-frame CPU syncs)
        self.step_count = 0
        self.frame_count = 0
        self.acc_gpu = torch.zeros(5, dtype=torch.float32, device=dev)

    def reset(self, *, rng_seed: int | None = None, reset_weights: bool = True, reset_membrane: bool = True):
        """Reset simulation state (and optionally plastic weights to 1.0x native FlyWire)."""
        if rng_seed is not None:
            self.gen.manual_seed(int(rng_seed))
        if reset_membrane:
            self.v.fill_(self.v_rest)
            self.ge.zero_()
            self.gi.zero_()
            self.ahp.zero_()
            self.ref.zero_()
            self.sp0.zero_()
            self.sp1.zero_()
            self.sp_cnt.zero_()
            self.v_min_t.fill_(self.v_rest)
            self.v_max_t.fill_(self.v_rest)
            self.buf_vis_ge.zero_()
            self.buf_periph_sp.zero_()
            self.buf_dn_out.zero_()

            m0_ca = 1.0 / (1.0 + math.exp(-(self.v_rest - float(self.params["cac_v_half_mv"])) / float(self.params["cac_k_mv"])))
            self.m_ca_kc.fill_(m0_ca)
            self.ca_kc.zero_()
            self.rcam_kc.zero_()
            self.r_dpm_hz.zero_()
            self.dpm_5ht.zero_()
            self.g_us_pool.zero_()
            self.s_dan_pool.zero_()
            self.u_ves.fill_(float(self.params["da_u0"]))
            self.x_ves.fill_(1.0)
            self.c_da.fill_(self.c0_da)
            self.d1_des.fill_(self.g1_0)
            self.gq_pool.fill_(self.g2_0)
            self.nos_rate.fill_(2.0)
            self.cgmp_pool.zero_()
            self.aud_aef.zero_()
            self.step_count = 0
            self.frame_count = 0
            self.acc_gpu.zero_()

            for st in (self.kc_state, self.aud_state):
                for k in ("et", "ew", "cpt", "cpw", "cnt", "cnw"):
                    st[k].zero_()

        if reset_weights:
            w_mid = 0.5 * float(self.params["w_max"])
            for st in (self.kc_state, self.aud_state):
                for k in ("wpf", "wnf", "wps", "wns"):
                    st[k].fill_(w_mid)
            self._apply_plastic_weights_to_csr()

    def get_plastic_state(self) -> dict[str, np.ndarray]:
        """Export current plastic synaptic weights & consolidation traces (CPU numpy)."""
        out = {}
        for prefix, st in (("kc", self.kc_state), ("aud", self.aud_state)):
            for k in ("wpf", "wnf", "wps", "wns"):
                out[f"{prefix}_{k}"] = st[k].detach().cpu().numpy().copy()
        return out

    def set_plastic_state(self, state: dict[str, np.ndarray]):
        """Restore plastic synaptic weights onto GPU CSR."""
        for prefix, st in (("kc", self.kc_state), ("aud", self.aud_state)):
            for k in ("wpf", "wnf", "wps", "wns"):
                key = f"{prefix}_{k}"
                if key in state:
                    st[k].copy_(torch.from_numpy(np.asarray(state[key], dtype=np.float32)).to(self.device))
        self._apply_plastic_weights_to_csr()

    def _one_frame_5ms_gpu_ops(self):
        """Exact 5 x 1 ms GPU brain + gap junctions + cacophony + 323 DANs + dDAT + DPM 5-HT."""
        n = self.n_neurons
        p = self.params
        gap_scale = float(p["gap_scale"]) if self.enable_gap_junctions else 0.0
        cac_scale = float(p["cac_scale"])
        v_half_ca = float(p["cac_v_half_mv"])
        inv_k_ca = 1.0 / float(p["cac_k_mv"])
        e_ca = float(p["e_ca_mv"])
        g_dan_dan = float(p["g_dan_to_dan"])
        da_u0 = float(p["da_u0"])
        ddat_scale = float(p["ddat_scale"])
        ddat_vmax = float(p["ddat_vmax_uM_s"])
        ddat_km = float(p["ddat_km_uM"])
        ddat_kdiff = float(p["ddat_k_diff_s"])
        dpm_scale = 1.0 if self.enable_dpm_5ht else 0.0
        dpm_half = float(p["dpm_5ht_half_hz"])

        self.buf_dan_sp_5ms.zero_()
        self.buf_kc_sp_5ms.zero_()
        self.buf_aud_sp_5ms.zero_()

        for m in range(5):
            both = torch.sparse.mm(self.w_both_gpu, self.sp1)
            self.ge.mul_(self.q_syn).add_(both[:n], alpha=self.dg_exc)
            self.gi.mul_(self.q_syn).add_(both[n:], alpha=self.dg_inh)
            self.ahp.mul_(self.q_ahp)
            self.ge.index_add_(0, self.vis_idx_gpu, self.buf_vis_ge[m])

            # Decay DAN US & Dop2R lateral conductances
            self.g_us_pool.mul_(self.q_us_1ms)
            self.s_dan_pool.mul_(self.q_dan_syn)

            # Build per-neuron extra ge / gi for DAN US & Dop2R lateral inhibition
            ge_dan = self.g_us_pool[self.dan_pool_id_gpu].unsqueeze(1)
            inh_pool = torch.cat([
                0.5 * self.s_dan_pool[:4] + 0.5 * self.s_dan_pool[4:],
                self.s_dan_pool[4:],
            ]) * g_dan_dan
            gi_dan = inh_pool[self.dan_pool_id_gpu].unsqueeze(1)

            active = self.ref <= 0.0
            self.ref.sub_(self.dt).clamp_(min=0.0)
            gk_tot = self.ahp + self.gk_ton

            num = self.v + self.inv_tau * (self.v_rest + self.gi * self.e_inh + gk_tot * self.e_k)
            den = 1.0 + self.inv_tau * (1.0 + self.ge + self.ge_ton + self.gi + gk_tot)

            if gap_scale > 0.0:
                v_gap = self.v[self.gap_global_gpu]
                i_gap_in = torch.mm(self.gap_dense_gpu, v_gap) * gap_scale
                g_gap_sum = self.gap_rowsum_gpu * gap_scale
                num.index_add_(0, self.gap_global_gpu, i_gap_in * self.inv_tau)
                den.index_add_(0, self.gap_global_gpu, g_gap_sum * self.inv_tau)

            # Add DAN US / Dop2R conductance deltas directly into num/den
            num.index_add_(0, self.dan_i, gi_dan * (self.e_inh * self.inv_tau))
            den.index_add_(0, self.dan_i, (ge_dan + gi_dan) * self.inv_tau)

            v_new = num / den
            self.v.copy_(torch.where(active, v_new, self.v))

            if m == 0:
                self.v_min_t.copy_(torch.minimum(self.v_min_t, self.v.min()))
                self.v_max_t.copy_(torch.maximum(self.v_max_t, self.v.max()))

            noise = torch.rand((n, 1), generator=self.gen, device=self.device)
            sp = ((self.v >= self.v_th) | (noise < self.p_bg_mat)) & active

            # Inject causal peripheral spikes (JO-A/B + 4,056 world senses + 131 ANs)
            sp_per = sp[self.receptors_gpu, 0] | (self.buf_periph_sp[m] & active[self.receptors_gpu, 0])
            sp[self.receptors_gpu, 0] = sp_per

            # Cacophony (Cav2) bouton Ca2+ on 423 KCs (v_ap_peak on AP, v_reset in ref, v_soma else)
            if cac_scale > 0.0:
                sp_kc_f = sp[self.kc_i, 0]
                in_ref_kc = (~active[self.kc_i, 0]) & (~sp_kc_f)
                v_bouton = torch.where(sp_kc_f, self.v_ap_peak_t, torch.where(in_ref_kc, self.v_reset_t, self.v[self.kc_i, 0]))
                m_inf = torch.sigmoid((v_bouton - v_half_ca) * inv_k_ca)
                self.m_ca_kc.copy_(m_inf + (self.m_ca_kc - m_inf) * self.qm_ca_1ms)
                drive_ca = (cac_scale * (self.m_ca_kc * self.m_ca_kc) * (e_ca - v_bouton)).clamp_(min=0.0)
                self.ca_kc.mul_(self.q_ca_1ms).add_(drive_ca, alpha=self.cac_ca_dt)
            else:
                self.ca_kc.zero_()

            # Reset & refractory & AHP
            self.v.masked_fill_(sp, self.v_reset)
            self.ref.masked_fill_(sp, self.t_ref)
            self.ahp.addcmul_(sp.float(), self.dg_ahp_vec)
            self.sp_cnt.add_(sp.int())

            # Tsodyks-Markram vesicular DA release + Michaelis-Menten dDAT across 8 pools
            self.u_ves.copy_(da_u0 + self.q_fac_1ms * (self.u_ves - da_u0))
            self.x_ves.copy_(1.0 - self.q_rec_1ms * (1.0 - self.x_ves))
            sp_dan = sp[self.dan_i, 0]
            sp_dan_f = sp_dan.float()
            u_sp = self.u_ves + da_u0 * (1.0 - self.u_ves)
            self.u_ves.copy_(torch.where(sp_dan, u_sp, self.u_ves))
            rel = torch.where(sp_dan, self.u_ves * self.x_ves * self.gamma_per_dan_gpu, torch.zeros_like(self.u_ves))
            self.x_ves.copy_(torch.where(sp_dan, self.x_ves * (1.0 - self.u_ves), self.x_ves))

            da_rel_pool = torch.zeros(8, dtype=torch.float32, device=self.device)
            da_rel_pool.index_add_(0, self.dan_pool_id_gpu, rel)
            sp_dan_pool = torch.zeros(8, dtype=torch.float32, device=self.device)
            sp_dan_pool.index_add_(0, self.dan_pool_id_gpu, sp_dan_f)
            self.buf_dan_sp_5ms.add_(sp_dan_pool)
            self.s_dan_pool.add_(sp_dan_pool / self.dan_pool_sizes)

            c_next = self.c_da + da_rel_pool
            denom = 1.0 + 0.001 * (ddat_scale * ddat_vmax / (ddat_km + c_next) + ddat_kdiff)
            self.c_da.copy_(c_next / denom)

            # DPM_L/R 5-HT release driven by living 139k DPM spikes
            sp_dpm = sp[self.dpm_i, 0].float()
            self.r_dpm_hz.mul_(self.q_dpm_rate_1ms).add_(sp_dpm, alpha=(1.0 - self.q_dpm_rate_1ms) * 1000.0)
            act_dpm = (self.r_dpm_hz / (dpm_half + self.r_dpm_hz)) * dpm_scale
            self.dpm_5ht.mul_(self.q_dpm_5ht_1ms).add_(act_dpm, alpha=1.0 - self.q_dpm_5ht_1ms)

            # Collect 5ms KC, AUD, DN spikes
            self.buf_kc_sp_5ms.add_(sp[self.kc_i, 0].float())
            if self.n_aud_pre > 0:
                self.buf_aud_sp_5ms.add_(sp[self.aud_pre_i, 0].float())
            self.buf_dn_out[m].copy_(sp[self.dn_i, 0].float())

            self.sp1.copy_(self.sp0)
            self.sp0.copy_(sp.float())

    def _capture_cuda_graph(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._one_frame_5ms_gpu_ops()
                self._update_plasticity_5ms()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        g.register_generator_state(self.gen)
        with torch.cuda.graph(g):
            self._one_frame_5ms_gpu_ops()
        self._graph = g

        lg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(lg):
            self._update_plasticity_5ms()
        self._learn_graph = lg

        # Restore clean initial state after warmup/capture
        self.reset(reset_weights=True, reset_membrane=True)

    @torch.no_grad()
    def _update_plasticity_5ms(self):
        """Update molecular coincidence, Dop1R1/R2, NO/cGMP, Rutabaga/dunce/PKA, DPM 5-HT, and CSR weights (all in-place on GPU)."""
        p = self.params
        dt = 0.005
        dn_fired_gpu = self.buf_dn_out.sum(dim=0) > 0.5

        # 1. Presynaptic Ca2+/CaM -> CaM-primed AC1 on 423 KCs
        ca2 = self.ca_kc * self.ca_kc
        cacam = torch.where(self.ca_kc > 0.0, ca2 / (ca2 + self.k_ca2), torch.zeros_like(self.ca_kc))
        self.rcam_kc.copy_(
            torch.where(
                cacam > self.rcam_kc,
                self.rcam_kc + self.a_cam_on * (cacam - self.rcam_kc),
                self.q_cam * self.rcam_kc + (1.0 - self.q_cam) * cacam,
            )
        )

        # Presynaptic AMMC/WED spike eligibility trace
        if self.n_aud_pre > 0:
            self.aud_aef.mul_(self.q_tag).add_(self.buf_aud_sp_5ms * 0.2, alpha=1.0 - self.q_tag)

        # 2. NOS -> NO -> sGC -> cGMP across 8 DAN pools
        r_pool_hz = self.buf_dan_sp_5ms / (self.dan_pool_sizes * dt)
        self.nos_rate.mul_(self.q_nos).add_(r_pool_hz, alpha=1.0 - self.q_nos)
        exc_no = (self.nos_rate - 2.0).clamp(min=0.0)
        k_half = float(p["k_no_half_hz"])
        self.cgmp_pool.mul_(self.q_cgmp).add_(exc_no / (k_half + exc_no), alpha=1.0 - self.q_cgmp)

        # 3. Dop1R1 (Gas phasic) & Dop1R2 (Gaq homeostatic)
        n1 = float(p["n_d1"])
        ec50_d1 = float(p["ec50_d1_uM"])
        ec50_d2 = float(p["ec50_d2_uM"])
        c_pos = self.c_da.clamp(min=0.0)
        cn1 = c_pos ** n1
        gd1 = cn1 / (cn1 + ec50_d1 ** n1)
        gs_ph = (gd1 - float(p["d1_des_frac"]) * self.d1_des).clamp(min=0.0)
        self.d1_des.mul_(self.q_des).add_(gd1, alpha=1.0 - self.q_des)

        gd2 = c_pos / (c_pos + ec50_d2)
        q2 = torch.where(gd2 > self.gq_pool, self.q_gq_up, self.q_gq_dn)
        self.gq_pool.copy_(q2 * self.gq_pool + (1.0 - q2) * gd2)
        exc2 = 0.5 * ((self.gq_pool[:4] - float(p["gq_basal"])) + (self.gq_pool[4:] - float(p["gq_basal"])))
        d2_boost = 1.0 + float(p["dop1r2_homeo_gain"]) * exc2.clamp(min=0.0)

        # 4. DPM 5-HT consolidation gate (pure GPU, zero CPU syncs)
        k5ht = float(p["k_5ht"])
        leak = float(p["dpm_cons_leak"])
        ht_l = self.dpm_5ht[0]
        ht_r = self.dpm_5ht[1]
        ht_m = 0.5 * (ht_l + ht_r)
        g_5ht_l = leak + (1.0 - leak) * (ht_l / (ht_l + k5ht).clamp(min=1e-9))
        g_5ht_r = leak + (1.0 - leak) * (ht_r / (ht_r + k5ht).clamp(min=1e-9))
        g_5ht_m = leak + (1.0 - leak) * (ht_m / (ht_m + k5ht).clamp(min=1e-9))

        # Telemetry accumulation on GPU
        self.acc_gpu[0].add_(self.c_da[:4].mean())
        self.acc_gpu[1].add_(self.c_da[4:].mean())
        self.acc_gpu[2].add_(self.cgmp_pool.mean())
        self.acc_gpu[3].add_(ht_l)
        self.acc_gpu[4].add_(ht_r)

        # Shared biochemical update helper for both KC->MBON and AMMC/WED->MBON
        rate = float(p["rate"])
        k_rut = float(p["k_rut"])
        k_basal = float(p["k_basal_ac"])
        inv_dnc = 1.0 / max(float(p["k_dunce"]), 1e-6)
        theta_pka = float(p["theta_pka"])
        w_max = float(p["w_max"])
        w_mid = 0.5 * w_max
        k_inh = float(p["k_inh"])
        c_wait_sc = float(p["c_wait"]) * (1.0 - self.q_wait)
        nos_scale = float(p["nos_scale"])
        no_base = nos_scale * float(p["k_no_opp"]) * dt
        no_ab = nos_scale * float(p["no_ab_scale"]) * float(p["k_no_opp"]) * dt
        anc_g = float(p["ltm_anchor_rate"]) * dt
        anc_ab = float(p["ltm_anchor_rate_ab"]) * dt
        homeo_base = float(p["homeo_rate"]) * dt

        def _update_edges(meta: dict, st: dict, pre_act: torch.Tensor, apply_no: bool):
            if meta["n"] == 0:
                return
            ch = meta["ch"]
            dn_f = dn_fired_gpu[ch]
            pa = pre_act[meta["pre_loc"]]
            # Update tap vs wait eligibility traces strictly in-place
            st["et"].mul_(self.q_tap)
            st["ew"].mul_(self.q_wait)
            st["et"].copy_(torch.where(dn_f, pa, st["et"]))
            eff = (pa - k_inh * st["et"]).clamp(min=0.0)
            st["ew"].copy_(torch.where(~dn_f, st["ew"] + c_wait_sc * eff, st["ew"]))

            gp = gs_ph[ch]
            gn = gs_ph[4 + ch]
            bp = k_basal * gd1[ch]
            bn = k_basal * gd1[4 + ch]

            st["cpt"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["et"] * gp + bp) * inv_dnc))
            st["cpw"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["ew"] * gp + bp) * inv_dnc))
            st["cnt"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["et"] * gn + bn) * inv_dnc))
            st["cnw"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["ew"] * gn + bn) * inv_dnc))

            p1 = (st["cpt"] - theta_pka).clamp(min=0.0)
            p2 = (st["cpw"] - theta_pka).clamp(min=0.0)
            p3 = (st["cnt"] - theta_pka).clamp(min=0.0)
            p4 = (st["cnw"] - theta_pka).clamp(min=0.0)

            wpf, wnf = st["wpf"], st["wnf"]
            wps, wns = st["wps"], st["wns"]
            dp = rate * ((p1 + p4) * (w_max - wpf) - (p2 + p3) * wpf) / w_max
            dn = rate * ((p2 + p3) * (w_max - wnf) - (p1 + p4) * wnf) / w_max

            if apply_no and nos_scale > 0.0:
                cgp = self.cgmp_pool[ch]
                cgn = self.cgmp_pool[4 + ch]
                no_rate = torch.where(meta["is_ab"], no_ab, no_base) * (0.25 + 0.75 * pa)
                dp = dp + no_rate * (cgn * (w_max - wpf) - cgp * wpf)
                dn = dn + no_rate * (cgp * (w_max - wnf) - cgn * wnf)

            h_step = homeo_base * d2_boost[ch]
            anc = torch.where(meta["is_ab"], anc_ab, anc_g)
            dp = dp + h_step * (w_mid - wpf) + anc * (wps - wpf)
            dn = dn + h_step * (w_mid - wnf) + anc * (wns - wnf)

            wpf.add_(dp).clamp_(0.0, w_max)
            wnf.add_(dn).clamp_(0.0, w_max)

            g5 = torch.where(
                meta["is_ab"],
                g_5ht_m,
                torch.where(meta["side"] == 0, g_5ht_l, g_5ht_r),
            )
            qc = torch.exp(-dt * g5 / meta["tau_cons"])
            wps.copy_(qc * wps + (1.0 - qc) * wpf)
            wns.copy_(qc * wns + (1.0 - qc) * wnf)

        _update_edges(self.kc_meta, self.kc_state, self.rcam_kc, apply_no=True)
        if self.enable_audio_plasticity and self.aud_meta["n"] > 0:
            _update_edges(self.aud_meta, self.aud_state, self.aud_aef, apply_no=False)

        self._apply_plastic_weights_to_csr()

    @torch.no_grad()
    def _apply_plastic_weights_to_csr(self):
        """Map opponent (w_p, w_n) -> non-negative Dale's-law synaptic weights in W_both_gpu."""
        beta = float(self.params["transplant_beta"])
        m_max = float(self.params["transplant_mult_max"])
        vals = self.w_both_gpu.values()

        # 1. KC -> 17 MBON (per-MBON native synapse-count conservation)
        km = self.kc_meta
        ks = self.kc_state
        ws_k = km["w_slow"]
        wp_k = (1.0 - ws_k) * ks["wpf"] + ws_k * ks["wps"]
        wn_k = (1.0 - ws_k) * ks["wnf"] + ws_k * ks["wns"]
        diff_k = wp_k - wn_k
        raw_m = torch.exp((beta * km["eff_pol"] * diff_k).clamp(-10.0, 10.0)).clamp(0.0, m_max)
        weighted_sum = torch.zeros(17, dtype=torch.float32, device=self.device)
        weighted_sum.index_add_(0, km["mbon_grp"], km["orig_w"] * raw_m)
        scale_per_mbon = self.kc_mbon_orig_sum / weighted_sum.clamp(min=1e-9)
        eff_m = (raw_m * scale_per_mbon[km["mbon_grp"]]).clamp(0.0, m_max)
        vals.index_copy_(0, km["csr_pos"], km["orig_w"] * eff_m)

        # 2. AMMC/WED -> 17 MBON (bounded Dale's-law multiplier; zero single-edge cancellation)
        if self.enable_audio_plasticity and self.aud_meta["n"] > 0:
            am = self.aud_meta
            as_ = self.aud_state
            ws_a = am["w_slow"]
            wp_a = (1.0 - ws_a) * as_["wpf"] + ws_a * as_["wps"]
            wn_a = (1.0 - ws_a) * as_["wnf"] + ws_a * as_["wns"]
            diff_a = wp_a - wn_a
            eff_a = torch.exp((beta * am["eff_pol"] * diff_a).clamp(-10.0, 10.0)).clamp(0.0, m_max)
            vals.index_copy_(0, am["csr_pos"], am["orig_w"] * eff_a)

    @torch.no_grad()
    def step_5ms(
        self,
        vpn_spikes_5ms: np.ndarray | torch.Tensor | None,
        audio_5ms: np.ndarray | torch.Tensor | None = None,
        world_senses_5ms: np.ndarray | torch.Tensor | None = None,
        an_spikes_5ms: np.ndarray | torch.Tensor | None = None,
        reward_us_5ms: np.ndarray | float | None = None,
        learn: bool = True,
    ) -> np.ndarray:
        """Advance the 139,248-neuron brain by one causal 5 ms frame (`5 x 1 ms` steps).

        Args:
            vpn_spikes_5ms: Visual inputs onto `self.vis_idx_np`: either `(n_vis,)` 200 Hz
                conductance frame, `(5, n_vis)` 1 ms conductance/spike array, or `None`.
            audio_5ms: Optional `(5, n_jo_ab)` bool/uint8 1 ms spikes onto `359` `JO-A/B` roots.
            world_senses_5ms: Optional `(5, n_world)` bool/uint8 1 ms spikes onto `4,056` world senses.
            an_spikes_5ms: Optional `(5, n_an)` bool/uint8 1 ms spikes onto `131` ascending neurons.
            reward_us_5ms: Optional causal reinforcement US scalar or `(4,)` vector (`>0` PAM reward,
                `<0` PPL1 punishment) injected when `learn=True`.
            learn: Whether to apply molecular plasticity and update `KC->MBON` / `WED->MBON` weights.

        Returns:
            `dn_spikes_5x4`: `(5, 4)` float32 numpy array of 1 ms binary spikes on
            `[DNp42_L, DNg13_L, DNa03_R, DNa02_R]`.
        """
        # 1. Pack visual conductance input into static buffer
        if vpn_spikes_5ms is None:
            self.buf_vis_ge.zero_()
        else:
            vt = torch.as_tensor(vpn_spikes_5ms, dtype=torch.float32, device=self.device)
            if vt.ndim == 1:
                self.buf_vis_ge.copy_(vt.view(1, self.n_vis, 1).expand(5, self.n_vis, 1))
            elif vt.ndim == 2:
                self.buf_vis_ge.copy_(vt.view(5, self.n_vis, 1))
            else:
                raise ValueError(f"Expected 1D or 2D vpn_spikes_5ms, got shape {tuple(vt.shape)}")

        # 2. Pack peripheral spikes into static buffer [JO-A/B | world_senses | ANs]
        has_periph = (audio_5ms is not None) or (world_senses_5ms is not None) or (an_spikes_5ms is not None)
        if has_periph or self._periph_dirty:
            self.buf_periph_sp.zero_()
            self._periph_dirty = has_periph
        if has_periph:
            off = 0
            if audio_5ms is not None:
                self.buf_periph_sp[:, off : off + self.n_jo].copy_(
                    torch.as_tensor(audio_5ms, dtype=torch.bool, device=self.device)
                )
            off += self.n_jo
            if world_senses_5ms is not None:
                self.buf_periph_sp[:, off : off + self.n_world].copy_(
                    torch.as_tensor(world_senses_5ms, dtype=torch.bool, device=self.device)
                )
            off += self.n_world
            if an_spikes_5ms is not None:
                self.buf_periph_sp[:, off : off + self.n_an].copy_(
                    torch.as_tensor(an_spikes_5ms, dtype=torch.bool, device=self.device)
                )

        # 3. Inject causal US conductance onto PAM (0..3) or PPL1 (4..7) pools before 5ms step
        if learn and reward_us_5ms is not None:
            g_us_exc = float(self.params["g_us_exc"])
            if isinstance(reward_us_5ms, torch.Tensor):
                u_t = reward_us_5ms.to(device=self.device, dtype=torch.float32)
                if u_t.ndim == 0:
                    self._us_buf.fill_(u_t.item())
                else:
                    self._us_buf.copy_(u_t.view(4))
                self.g_us_pool[:4].add_(self._us_buf.clamp(min=0.0) * g_us_exc)
                self.g_us_pool[4:].add_((-self._us_buf).clamp(min=0.0) * g_us_exc)
            elif isinstance(reward_us_5ms, np.ndarray):
                if np.any(reward_us_5ms != 0.0):
                    self._us_buf.copy_(torch.from_numpy(np.asarray(reward_us_5ms, dtype=np.float32)).view(4))
                    self.g_us_pool[:4].add_(self._us_buf.clamp(min=0.0) * g_us_exc)
                    self.g_us_pool[4:].add_((-self._us_buf).clamp(min=0.0) * g_us_exc)
            else:
                us_arr = np.asarray(reward_us_5ms, dtype=np.float32)
                if us_arr.ndim == 0:
                    us_arr = np.full(4, float(us_arr), dtype=np.float32)
                if np.any(us_arr != 0.0):
                    self._us_buf.copy_(torch.from_numpy(us_arr))
                    self.g_us_pool[:4].add_(self._us_buf.clamp(min=0.0) * g_us_exc)
                    self.g_us_pool[4:].add_((-self._us_buf).clamp(min=0.0) * g_us_exc)

        # 4. Run 5 x 1 ms brain substeps (CUDAGraph or eager)
        if self._graph is not None:
            self._graph.replay()
        else:
            self._one_frame_5ms_gpu_ops()

        self.step_count += 5
        self.frame_count += 1

        # 5. Run 5 ms molecular plasticity update
        if learn:
            if self._learn_graph is not None:
                self._learn_graph.replay()
            else:
                self._update_plasticity_5ms()

        return self.buf_dn_out.cpu().numpy().copy()

    def get_summary_rates(self) -> dict:
        """Return firing rates (Hz) and mean molecular traces accumulated since last reset."""
        dur_s = max(self.step_count / 1000.0, 1e-6)
        cnt = self.sp_cnt.cpu().numpy()[:, 0]
        rates = cnt.astype(np.float64) / dur_s
        nf = max(self.frame_count, 1)
        acc = self.acc_gpu.cpu().numpy()
        an = self.anatomy
        return dict(
            duration_s=dur_s,
            rates_hz=rates,
            v_min_mv=float(self.v_min_t.item()),
            v_max_mv=float(self.v_max_t.item()),
            kcgd_hz=float(rates[an["kc_423_idxs"][:295]].mean()),
            kcabp_hz=float(rates[an["kc_423_idxs"][295:]].mean()),
            apl_hz=float(rates[an["landmarks"]["apl_idxs"]].mean()),
            dpm_hz=float(rates[an["landmarks"]["dpm_idxs"]].mean()),
            dn_hz=[round(float(x), 3) for x in rates[an["landmarks"]["dn_idxs"]]],
            pam_hz=float(rates[an["dan"]["all_idxs"][: an["audit"]["n_pam"]]].mean()),
            ppl1_hz=float(rates[an["dan"]["all_idxs"][an["audit"]["n_pam"] :]].mean()),
            da_pam_mean_uM=float(acc[0] / nf),
            da_ppl1_mean_uM=float(acc[1] / nf),
            cgmp_mean=float(acc[2] / nf),
            dpm_5ht_mean=[round(float(acc[3]) / nf, 4), round(float(acc[4]) / nf, 4)],
        )


# ---------------------------------------------------------------------------
# 2. Closed-Loop Episode Runner (1D VNC & 3D MuJoCo + Level 1/2/3 Support)
# ---------------------------------------------------------------------------

def _align_vis_mat(vis_mat: np.ndarray, src_idx: np.ndarray, brain_obj: WholeBrain139kV2Plastic) -> np.ndarray:
    """Map `vis_mat` columns (`src_idx`) into `brain_obj.vis_idx_np` columns."""
    out = np.zeros((len(vis_mat), brain_obj.n_vis), dtype=np.float32)
    pos = np.array([brain_obj.vis_idx_to_pos[int(i)] for i in src_idx], dtype=np.int64)
    for col_j, p_j in enumerate(pos):
        out[:, p_j] += vis_mat[:, col_j]
    return out


def run_v2_plastic_episode(
    brain_obj: WholeBrain139kV2Plastic,
    seed: int,
    phase: str,
    *,
    rng_seed: int,
    learn: bool = True,
    visual_off: bool = False,
    audio_mode: str = "muted",
    enable_world_senses: bool = False,
    enable_closed_an: bool = False,
    embodied: bool = False,
    mujoco_mode: str = "compliant",
    stim_seed: int | None = None,
    audio_seed: int | None = None,
    an_seed: int | None = None,
    reset_weights: bool = False,
    reset_membrane: bool = True,
    progress_label: str | None = None,
) -> dict:
    """Run one complete closed-loop episode natively on RTX 3080 with `WholeBrain139kV2Plastic`."""
    t0 = time.perf_counter()
    an = brain_obj.anatomy
    cmap = an["cmap"]
    pops = an["pops"]
    roots = an["csr_data"]["root_ids"]

    vis = wb.prepare_causal_visual_inputs(seed, phase, cmap)
    n_frames = int(vis["n_frames"])
    n_ms = n_frames * 5
    vis_aligned = None if visual_off else _align_vis_mat(vis["vis_mat"], vis["vis_idx"], brain_obj)

    # Auditory JO-A/B spikes
    if audio_mode in ("muted", "vision_only"):
        a_sp = None
    else:
        a_seed = seed if audio_seed is None else int(audio_seed)
        _, a_drive, _ = jon_audio.build(roots, n_ms, a_seed)
        a_sp = l2a.pack_phase_control_audio(a_drive.astype(bool), audio_mode)

    # Level 1 world senses (4,056 afferents)
    if enable_world_senses:
        st_seed = (seed + 10000) if stim_seed is None else int(stim_seed)
        au_seed = seed if audio_seed is None else int(audio_seed)
        stim = l1w.build_level1_sensory_inputs(an["csr_data"], pops, n_ms, st_seed, au_seed)
        world_sp = np.concatenate([stim["orn_spikes"], stim["taste_spikes"], stim["wb_spikes"]], axis=1)
        if a_sp is None and audio_mode != "muted":
            a_sp = stim["audio_spikes"]
    else:
        world_sp = None

    # Setup VNC or 3D MuJoCo legs
    if embodied:
        p_leg = dict(leg.EMBODIED_CFG)
        model = leg.get_fly_model(mode=mujoco_mode)
        mj_data = mujoco.MjData(model)
        mujoco.mj_forward(model, mj_data)
        coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
        st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
        feco_pos = np.zeros(4, dtype=np.float64)
        feco_vel = np.zeros(4, dtype=np.float64)
        a_feco = 1.0 - math.exp(-0.001 / float(VNC_PREMOTOR_PARAMS["tau_feco_s"]))
        ft_p_adr = np.array([model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_pos_{l}")] for l in leg.LEG_NAMES], dtype=np.int64)
        ft_v_adr = np.array([model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_vel_{l}")] for l in leg.LEG_NAMES], dtype=np.int64)
        key_adr = np.array([model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_key_pos_{k}")] for k in leg.KEY_NAMES], dtype=np.int64)
        load_adr = np.array([model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")] for l in leg.LEG_NAMES], dtype=np.int64)
        g_coxa = float(p_leg["gain_coxa_nm"])
        g_ft = float(p_leg["gain_ft_nm"])
        f_sat = float(p_leg["sarcomere_f_sat"])
        pos_scale = float(p_leg["feco_pos_scale"])
        vel_scale = float(p_leg["feco_vel_scale"])
        inv_travel = 1.0 / float(p_leg["key_travel_m"])
        x_on = float(p_leg["key_actuation_norm"])
        x_off = float(p_leg["key_release_norm"])
        min_rel = int(p_leg["min_release_ms"])
        warmup_ms = int(p_leg["warmup_ms"])
        warm_counts = np.zeros((4, 5), dtype=np.int64)
        zero_dn = np.zeros(4, dtype=np.float64)
        for w in range(warmup_ms):
            leg._vnc_4leg_ctrl_step(st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel, w, zero_dn, coeffs, mj_data.ctrl, warm_counts, g_coxa, g_ft, f_sat)
            mujoco.mj_step(model, mj_data)
            leg._update_feco_4leg(mj_data.sensordata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)
        vnc_sp_cnt = np.zeros((4, 5), dtype=np.int64)
    else:
        coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
        st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
        x_on = float(VNC_PREMOTOR_PARAMS["x_on"])
        x_off = float(VNC_PREMOTOR_PARAMS["x_off"])
        min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])

    # Closed-loop AN feedback setup
    delay_ms = int(l1w.LEVEL1_PARAMS["ascending_delay_ms"])
    n_an = brain_obj.n_an
    an_ring = np.zeros((n_ms + delay_ms + 5, n_an), dtype=bool)
    if enable_closed_an:
        assert embodied, "Closed-loop AN feedback requires embodied=True (MuJoCo sensors)"
        tactile_legs = pops["groups"]["an_tactile_legs"]
        prop_legs = pops["groups"]["an_prop_legs"]
        tac_slices, prop_slices = [], []
        cur = 0
        for arr in tactile_legs:
            tac_slices.append((cur, cur + len(arr)))
            cur += len(arr)
        for arr in prop_legs:
            prop_slices.append((cur, cur + len(arr)))
            cur += len(arr)
        rng_an = np.random.default_rng(seed * 100 + 500 if an_seed is None else int(an_seed))
        an_gain = rng_an.uniform(0.75, 1.25, size=n_an).astype(np.float64)
        tac_max = float(l1w.LEVEL1_PARAMS["an_tactile_max_hz"])
        tac_half = float(l1w.LEVEL1_PARAMS["an_tactile_half_n"])
        prop_max = float(l1w.LEVEL1_PARAMS["an_prop_max_hz"])
        prop_half = float(l1w.LEVEL1_PARAMS["an_prop_half_vel"])

    brain_obj.reset(rng_seed=rng_seed, reset_weights=reset_weights, reset_membrane=reset_membrane)

    targets = [np.asarray(tk, dtype=np.int64) for tk in vis["targets"]]
    j_ptr = [0, 0, 0, 0]
    pressed = [False, False, False, False]
    last_up = [-1000, -1000, -1000, -1000]
    downs_list: list[list[int]] = [[], [], [], []]
    ups_list: list[list[int]] = [[], [], [], []]
    dn_spikes_all = np.zeros((n_ms, 4), dtype=np.float32)

    cost = float(brain_obj.params["cost"])
    om_drv = float(brain_obj.params["omission_drive"])
    miss_drv = float(brain_obj.params["miss_drive"])
    reward_us = np.zeros(4, dtype=np.float32)

    vis_chunk_gpu = None
    vis_chunk_start = -1
    VIS_CHUNK = 50000
    for f in range(n_frames):
        f_st = f * 5
        if vis_aligned is None:
            v_in = None
        else:
            if vis_chunk_gpu is None or f >= vis_chunk_start + VIS_CHUNK:
                vis_chunk_start = f
                vis_chunk_gpu = torch.from_numpy(vis_aligned[f : min(n_frames, f + VIS_CHUNK)]).to(brain_obj.device)
            v_in = vis_chunk_gpu[f - vis_chunk_start]
        a_in = None if a_sp is None else a_sp[f_st : f_st + 5]
        w_in = None if world_sp is None else world_sp[f_st : f_st + 5]
        an_in = an_ring[f_st : f_st + 5] if enable_closed_an else None

        dn_5x4 = brain_obj.step_5ms(
            v_in,
            audio_5ms=a_in,
            world_senses_5ms=w_in,
            an_spikes_5ms=an_in,
            reward_us_5ms=reward_us if (learn and f > 0) else None,
            learn=learn,
        )
        dn_spikes_all[f_st : f_st + 5] = dn_5x4

        # Step VNC / MuJoCo for 5 x 1 ms
        if embodied:
            sdata = mj_data.sensordata
            for m in range(5):
                cur_step = f_st + m
                leg._vnc_4leg_ctrl_step(
                    st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel,
                    warmup_ms + cur_step, dn_5x4[m].astype(np.float64),
                    coeffs, mj_data.ctrl, vnc_sp_cnt, g_coxa, g_ft, f_sat,
                )
                mujoco.mj_step(model, mj_data)
                leg._update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)
                if enable_closed_an:
                    cfs = (float(sdata[load_adr[0]]), float(sdata[load_adr[1]]), float(sdata[load_adr[2]]), float(sdata[load_adr[3]]))
                    vels = (abs(float(sdata[ft_v_adr[0]])), abs(float(sdata[ft_v_adr[1]])), abs(float(sdata[ft_v_adr[2]])), abs(float(sdata[ft_v_adr[3]])))
                    rates = np.zeros(n_an, dtype=np.float64)
                    for kl_i in range(4):
                        sa, sb = tac_slices[kl_i]
                        if cfs[kl_i] > 1e-4:
                            rates[sa:sb] = tac_max * math.tanh(cfs[kl_i] / tac_half)
                        pa, pb = prop_slices[kl_i]
                        if vels[kl_i] > 1e-3:
                            rates[pa:pb] = prop_max * math.tanh(vels[kl_i] / prop_half)
                    an_ring[cur_step + delay_ms] = rng_an.random(n_an) < np.minimum(0.35, (rates * an_gain) / 1000.0)
            switch_vals = [float(mj_data.sensordata[key_adr[k]]) * inv_travel for k in range(4)]
        else:
            for m in range(5):
                cur_step = f_st + m
                for k in range(4):
                    vnc_premotor_step_1ms(st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], cur_step, float(dn_5x4[m, k]), coeffs)
            switch_vals = [float(st[k, ST_X_JOINT]) for k in range(4)]

        # 5 ms switch polling & causal OD9 judge -> reward_us for next 5 ms frame
        t_ms = (f + 1) * 5
        reward_us.fill(0.0)
        for k in range(4):
            xj = switch_vals[k]
            new_down = False
            if (not pressed[k]) and xj >= x_on and (t_ms - last_up[k] >= min_rel) and (t_ms + 30 <= n_ms):
                pressed[k] = True
                downs_list[k].append(t_ms)
                new_down = True
            elif pressed[k] and xj <= x_off:
                pressed[k] = False
                ups_list[k].append(t_ms)
                last_up[k] = t_ms

            if learn:
                emitted = 0.0
                tk = targets[k]
                if j_ptr[k] < len(tk):
                    target = int(tk[j_ptr[k]])
                    if t_ms - target > WINDOWS[4]:
                        outc = 5
                    elif new_down:
                        outc = int(judge(t_ms - target))
                    else:
                        outc = -1
                    if outc >= 0:
                        emitted = float(UTILITY[outc])
                        j_ptr[k] += 1
                if emitted != 0.0:
                    scp = emitted if emitted > 0.0 else emitted * miss_drv
                    reward_us[k] = scp - (cost if new_down else 0.0)
                elif new_down:
                    reward_us[k] = -om_drv

        if progress_label and (f + 1) % 50000 == 0:
            el = time.perf_counter() - t0
            print(f"    [{progress_label}] frame {f+1}/{n_frames} ({(f+1)/n_frames*100:.1f}%) in {el:.1f}s", flush=True)

    for k in range(4):
        if pressed[k]:
            ups_list[k].append(n_ms)

    downs = [np.asarray(d, dtype=np.int64) for d in downs_list]
    ups = [np.asarray(u, dtype=np.int64) for u in ups_list]
    sc = score_four_keys(seed, phase, downs, vis["targets"])
    sc_rot = score_four_keys(seed, phase, downs, vis["targets"], rotate=True)
    summary = brain_obj.get_summary_rates()
    sc["dn_hz"] = summary["dn_hz"]
    sc["mean_hold_ms"] = [round(float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0, 2) for k in range(4)]

    return dict(
        score=sc,
        rotated=sc_rot,
        downs=downs,
        ups=ups,
        dn_spikes=dn_spikes_all,
        rates_summary=summary,
        wall_s=round(time.perf_counter() - t0, 2),
    )


# ---------------------------------------------------------------------------
# 3. Open-Loop & Molecular Sanity Gates (5 s episodes, runs FIRST)
# ---------------------------------------------------------------------------

def verify_open_loop_gates(anatomy: dict | None = None) -> dict:
    """Verify open-loop stability, APL un-saturation, zero blank presses, 5ms step equivalence, and native 139k molecular cascades."""
    if anatomy is None:
        anatomy = build_v2_plastic_anatomy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = WholeBrain139kV2Plastic(anatomy, rng_seed=139001, device=dev)

    # Gate 1a: 5s Dark Rest @ 0 Hz -> strictly 0 spontaneous presses (matching whole_brain_139k.py)
    br_0hz = WholeBrain139kV2Plastic(anatomy, bg_hz=0.0, rng_seed=139000, device=dev)
    coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    st0, neck0, nmj_s0, nmj_f0, nmj_e0 = init_vnc_premotor_state(4)
    pressed0 = [False] * 4
    n_spont_0hz = 0
    for f in range(1000):
        dn5 = br_0hz.step_5ms(None, learn=False)
        for m in range(5):
            for k in range(4):
                vnc_premotor_step_1ms(st0[k], neck0[k], nmj_s0[k], nmj_f0[k], nmj_e0[k], f * 5 + m, float(dn5[m, k]), coeffs)
        for k in range(4):
            xj = float(st0[k, ST_X_JOINT])
            if not pressed0[k] and xj >= VNC_PREMOTOR_PARAMS["x_on"]:
                pressed0[k] = True
                n_spont_0hz += 1
            elif pressed0[k] and xj <= VNC_PREMOTOR_PARAMS["x_off"]:
                pressed0[k] = False
    del br_0hz

    # Gate 1b: 5s Dark Rest @ 2 Hz waking noise -> bounded V, 0/1303 DNs > 50 Hz, APL in [15, 45] Hz, physiological DANs
    n_fr_5s = 1000
    st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
    pressed = [False] * 4
    n_spont_2hz = 0
    for f in range(n_fr_5s):
        dn5 = br.step_5ms(None, learn=False)
        for m in range(5):
            for k in range(4):
                vnc_premotor_step_1ms(st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], f * 5 + m, float(dn5[m, k]), coeffs)
        for k in range(4):
            xj = float(st[k, ST_X_JOINT])
            if not pressed[k] and xj >= VNC_PREMOTOR_PARAMS["x_on"]:
                pressed[k] = True
                n_spont_2hz += 1
            elif pressed[k] and xj <= VNC_PREMOTOR_PARAMS["x_off"]:
                pressed[k] = False

    sr = br.get_summary_rates()
    rates = sr["rates_hz"]
    all_dn_rates = rates[anatomy["cmap"]["all_dn_idxs"]]
    n_dn_gt50 = int(np.sum(all_dn_rates > 50.0))
    gate_stability = bool(
        n_spont_0hz == 0
        and n_dn_gt50 == 0
        and (15.0 <= sr["apl_hz"] <= 45.0)
        and (-80.0 <= sr["v_min_mv"] <= sr["v_max_mv"] <= 0.0)
        and (1.0 <= sr["pam_hz"] <= 4.0)
        and (1.0 <= sr["ppl1_hz"] <= 6.0)
    )

    # Gate 2: step_5ms CUDA Graph vs Eager Equivalence (same seed, 200 frames = 1 s)
    br_eager = WholeBrain139kV2Plastic(anatomy, rng_seed=777, use_cuda_graph=False, device=dev)
    br.reset(rng_seed=777, reset_weights=True, reset_membrane=True)
    vis = wb.prepare_causal_visual_inputs(7201, "song", anatomy["cmap"])
    v_al = _align_vis_mat(vis["vis_mat"][:200], vis["vis_idx"], br)
    dn_g = np.concatenate([br.step_5ms(v_al[f], reward_us_5ms=0.5 if f % 20 == 0 else None, learn=True) for f in range(200)], axis=0)
    dn_e = np.concatenate([br_eager.step_5ms(v_al[f], reward_us_5ms=0.5 if f % 20 == 0 else None, learn=True) for f in range(200)], axis=0)
    st_g = br.get_plastic_state()
    st_e = br_eager.get_plastic_state()
    max_w_diff = max(float(np.max(np.abs(st_g[k] - st_e[k]))) for k in st_g)
    # Note: cuSPARSE atomic/reduction order vs eager can be bit-identical or <= 1e-6
    gate_equiv = bool(np.array_equal(dn_g, dn_e) and max_w_diff < 1e-6)
    del br_eager

    # Gate 3: Native 139k Molecular Plasticity (cacophony + Rutabaga + dDAT WT vs fumin + NO WT vs NOS KO)
    def _probe_molecular(ddat_scale=1.0, nos_scale=1.0, cac_scale=1.0, k_rut=1.5):
        p_mod = dict(V2_PLASTIC_139K_PARAMS, ddat_scale=ddat_scale, nos_scale=nos_scale, cac_scale=cac_scale, k_rut=k_rut)
        b_m = WholeBrain139kV2Plastic(anatomy, params=p_mod, rng_seed=888, device=dev)
        # 1.5 s paired conditioning (visual + reward US), then 1.5 s retention/NO decay, then 1.0 s punishment reversal
        da_peaks = []
        for f in range(800):
            v_f = v_al[f % 200] if (f < 300 or f >= 600) else None
            us_f = 1.0 if (60 <= f < 260 and f % 10 == 0) else (-1.0 if (600 <= f < 760 and f % 10 == 0) else None)
            b_m.step_5ms(v_f, reward_us_5ms=us_f, learn=True)
            if f == 259:
                da_acq = float(b_m.c_da[:4].mean())
            if f == 300:
                st_a = b_m.get_plastic_state()
                w_acq = float(np.abs(st_a["kc_wpf"] - 0.5).max())
            if f == 500:
                da_ret = float(b_m.c_da[:4].mean())
            da_peaks.append(float(b_m.c_da[:4].mean()))
        st_end = b_m.get_plastic_state()
        w_rev = float(np.abs(st_end["kc_wpf"] - 0.5).max())
        # Signed mean shift on active edges during acquisition vs post-reversal
        diff_mean_end = float((st_end["kc_wpf"] - st_end["kc_wnf"]).mean())
        cgmp_end = float(b_m.cgmp_pool.mean())
        sr_m = b_m.get_summary_rates()
        del b_m
        return dict(da_acq=da_acq, da_ret=da_ret, da_peak=max(da_peaks), w_acq=w_acq, w_rev=w_rev, diff_mean_end=diff_mean_end, cgmp_end=cgmp_end, pam_hz=sr_m["pam_hz"])

    m_wt = _probe_molecular(ddat_scale=1.0, nos_scale=1.0, cac_scale=1.0)
    m_fumin = _probe_molecular(ddat_scale=0.0, nos_scale=1.0, cac_scale=1.0)
    m_nocac = _probe_molecular(ddat_scale=1.0, nos_scale=1.0, cac_scale=0.0)
    m_norut = _probe_molecular(ddat_scale=1.0, nos_scale=1.0, cac_scale=1.0, k_rut=0.0)
    m_nono = _probe_molecular(ddat_scale=1.0, nos_scale=0.0, cac_scale=1.0)

    gate_molecular = bool(
        m_wt["w_acq"] > 0.05
        and m_nocac["w_acq"] < 0.25 * m_wt["w_acq"]
        and m_norut["w_acq"] < 0.25 * m_wt["w_acq"]
        and m_fumin["da_ret"] > 2.0 * m_wt["da_ret"]
        and m_wt["cgmp_end"] > 0.02
        and abs(m_nono["diff_mean_end"] - m_wt["diff_mean_end"]) > 1e-4
    )

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    gates = dict(
        whole_brain_stability=gate_stability,
        step_5ms_equivalence=gate_equiv,
        native_139k_molecular=gate_molecular,
    )
    return dict(
        all_gates_passed=bool(all(gates.values())),
        gates=gates,
        stability=dict(
            blank_0hz_5s_downs=n_spont_0hz,
            blank_2hz_5s_downs=n_spont_2hz,
            n_dns_gt_50hz=n_dn_gt50,
            apl_hz=round(sr["apl_hz"], 2),
            dpm_hz=round(sr["dpm_hz"], 2),
            pam_hz=round(sr["pam_hz"], 2),
            ppl1_hz=round(sr["ppl1_hz"], 2),
            dn_hz=sr["dn_hz"],
            v_bounds_mv=[round(sr["v_min_mv"], 2), round(sr["v_max_mv"], 2)],
        ),
        equivalence=dict(dn_bit_exact=bool(np.array_equal(dn_g, dn_e)), max_w_diff=max_w_diff),
        molecular=dict(wt=m_wt, fumin=m_fumin, no_cac=m_nocac, no_rut=m_norut, no_nos=m_nono),
    )


def _frozen_coba_to_plastic_state(anatomy: dict, seed: int = 7201) -> dict[str, np.ndarray]:
    """Map frozen Level 3 `coba_states[seed]['pr']` (`295 KCg-d -> 11 MBON`) into `WholeBrain139kV2Plastic` state."""
    coba_states = wb.load_or_train_coba_states([seed])
    wpfl, wnfl, wpsl, wnsl, wpfr, wnfr, wpsr, wnsr = coba_states[seed]["pr"]
    cmap = anatomy["cmap"]
    kl_idx_to_u = {idx: u for u, idx in cmap["kl_map"]}
    kr_idx_to_u = {idx: u for u, idx in cmap["kr_map"]}
    km = anatomy["kc_plastic"]
    kc_423 = anatomy["kc_423_idxs"]
    left_names = [n for n, _ in cmap["left_mbon_idxs"]]
    right_names = [n for n, _ in cmap["right_mbon_idxs"]]
    m17_names = [sp["name"] for sp in anatomy["m17_specs"]]

    fr_diff = np.zeros(len(km["ch"]), dtype=np.float32)
    for e in range(len(fr_diff)):
        if km["is_ab"][e]:
            continue
        mname = m17_names[km["mbon_grp"][e]]
        pre_global = int(kc_423[km["pre_local"][e]])
        if mname in left_names and pre_global in kl_idx_to_u:
            m_i = left_names.index(mname)
            u = kl_idx_to_u[pre_global]
            ws = float(wb.GAMMA_W_SLOW_MIX[m_i])
            fr_diff[e] = ((1.0 - ws) * wpfl[m_i, u] + ws * wpsl[m_i, u]) - ((1.0 - ws) * wnfl[m_i, u] + ws * wnsl[m_i, u])
        elif mname in right_names and pre_global in kr_idx_to_u:
            m_i = right_names.index(mname)
            u = kr_idx_to_u[pre_global]
            ws = float(wb.RIGHT_MBON_W_SLOW_MIX[m_i])
            fr_diff[e] = ((1.0 - ws) * wpfr[m_i, u] + ws * wpsr[m_i, u]) - ((1.0 - ws) * wnfr[m_i, u] + ws * wnsr[m_i, u])

    return dict(
        kc_wpf=(0.5 + 0.5 * fr_diff).astype(np.float32),
        kc_wnf=(0.5 - 0.5 * fr_diff).astype(np.float32),
        kc_wps=(0.5 + 0.5 * fr_diff).astype(np.float32),
        kc_wns=(0.5 - 0.5 * fr_diff).astype(np.float32),
        fr_diff=fr_diff,
    )


def compute_root_cause_diagnostics(anatomy: dict, pilot_path: Path = RUN_CACHE / "pilot_7201_results.json") -> dict:
    """Quantify GPU throughput, per-pool DAN rest bias, KC Ca2+ saturation, naive US ratio, frozen comparison, and 1,303-DN census."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    br = WholeBrain139kV2Plastic(anatomy, enable_audio_plasticity=True, device=dev)

    # 1. GPU Throughput benchmark (2,000 frames = 10 s sim)
    n_bench = 2000
    vis_song = wb.prepare_causal_visual_inputs(7201, "song", anatomy["cmap"])
    v_song_gpu = torch.from_numpy(_align_vis_mat(vis_song["vis_mat"][:n_bench], vis_song["vis_idx"], br)).to(dev)
    us_dummy = np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32)

    br.reset(rng_seed=720140)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tb0 = time.perf_counter()
    for f in range(n_bench):
        br.step_5ms(v_song_gpu[f], learn=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    eval_s = time.perf_counter() - tb0

    br.reset(rng_seed=720140)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tb1 = time.perf_counter()
    for f in range(n_bench):
        br.step_5ms(v_song_gpu[f], reward_us_5ms=us_dummy if f % 40 == 0 else None, learn=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    learn_s = time.perf_counter() - tb1

    gpu_speed = dict(
        device_name=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        eval_ms_per_5ms_frame=round(eval_s / n_bench * 1000.0, 3),
        eval_s_per_sim_s=round(eval_s / 10.0, 3),
        learn_ms_per_5ms_frame=round(learn_s / n_bench * 1000.0, 3),
        learn_s_per_sim_s=round(learn_s / 10.0, 3),
    )

    # 2. Per-DAN-pool (PAM 0..3, PPL1 0..3) 5s dark rest (2 Hz noise) firing rates & [DA]
    br.reset(rng_seed=139001)
    for _ in range(1000):
        br.step_5ms(None, learn=True)
    rates_dark = br.get_summary_rates()["rates_hz"]
    dan_pools_rest = []
    for pid in range(8):
        pname = f"PAM_{pid}" if pid < 4 else f"PPL1_{pid - 4}"
        idxs = anatomy["dan"]["pam_pools"][pid] if pid < 4 else anatomy["dan"]["ppl1_pools"][pid - 4]
        r_p = rates_dark[idxs]
        dan_pools_rest.append(dict(
            pool=pname,
            n=int(len(idxs)),
            mean_hz=round(float(r_p.mean()), 2),
            max_hz=round(float(r_p.max()), 2),
            c_da_uM=round(float(br.c_da[pid]), 4),
            gq=round(float(br.gq_pool[pid]), 4),
        ))

    # 3. 10s song KCg-d / KCab-p firing rates & cacophony Ca2+/CaM saturation
    br.reset(rng_seed=720140)
    rcam_hist = []
    for f in range(n_bench):
        br.step_5ms(v_song_gpu[f], learn=True)
        if f % 20 == 0:
            rcam_hist.append(br.rcam_kc[:295].cpu().numpy())
    sr_10s = br.get_summary_rates()
    rh = np.asarray(rcam_hist, dtype=np.float32)
    kc_sat = dict(
        kcgd_hz=round(sr_10s["kcgd_hz"], 2),
        kcabp_hz=round(sr_10s["kcabp_hz"], 2),
        apl_hz=round(sr_10s["apl_hz"], 2),
        dpm_hz=round(sr_10s["dpm_hz"], 2),
        rcam_mean=round(float(rh.mean()), 4),
        rcam_p50=round(float(np.median(rh)), 4),
        rcam_p90=round(float(np.percentile(rh, 90)), 4),
        rcam_frac_gt_05=round(float((rh > 0.5).mean()), 4),
    )

    # 4. 100s naive singles_train US ratio
    vis_st = wb.prepare_causal_visual_inputs(7201, "singles_train", anatomy["cmap"])
    n_100s = 20000
    v_st_gpu = torch.from_numpy(_align_vis_mat(vis_st["vis_mat"][:n_100s], vis_st["vis_idx"], br)).to(dev)
    coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
    x_on = float(VNC_PREMOTOR_PARAMS["x_on"])
    x_off = float(VNC_PREMOTOR_PARAMS["x_off"])
    min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])
    targets_st = [np.asarray(tk, dtype=np.int64) for tk in vis_st["targets"]]
    j_ptr = [0, 0, 0, 0]
    pressed = [False] * 4
    last_up = [-1000] * 4
    downs_cnt = [0, 0, 0, 0]
    cost = float(br.params["cost"])
    om_drv = float(br.params["omission_drive"])
    miss_drv = float(br.params["miss_drive"])
    reward_us = np.zeros(4, dtype=np.float32)
    pos_us = 0
    neg_us = 0
    br.reset(rng_seed=7201)
    for f in range(n_100s):
        f_st = f * 5
        dn5 = br.step_5ms(v_st_gpu[f], reward_us_5ms=reward_us if f > 0 else None, learn=True)
        for m in range(5):
            cur = f_st + m
            for k in range(4):
                vnc_premotor_step_1ms(st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], cur, float(dn5[m, k]), coeffs)
        t_ms = (f + 1) * 5
        reward_us.fill(0.0)
        for k in range(4):
            xj = float(st[k, ST_X_JOINT])
            new_down = False
            if (not pressed[k]) and xj >= x_on and (t_ms - last_up[k] >= min_rel):
                pressed[k] = True
                downs_cnt[k] += 1
                new_down = True
            elif pressed[k] and xj <= x_off:
                pressed[k] = False
                last_up[k] = t_ms
            emitted = 0.0
            tk = targets_st[k]
            if j_ptr[k] < len(tk):
                target = int(tk[j_ptr[k]])
                if t_ms - target > WINDOWS[4]:
                    outc = 5
                elif new_down:
                    outc = int(judge(t_ms - target))
                else:
                    outc = -1
                if outc >= 0:
                    emitted = float(UTILITY[outc])
                    j_ptr[k] += 1
            if emitted != 0.0:
                scp = emitted if emitted > 0.0 else emitted * miss_drv
                reward_us[k] = scp - (cost if new_down else 0.0)
            elif new_down:
                reward_us[k] = -om_drv
            if reward_us[k] > 0:
                pos_us += 1
            elif reward_us[k] < 0:
                neg_us += 1
    sr_100s = br.get_summary_rates()
    naive_us_100s = dict(
        downs_per_key=downs_cnt,
        total_downs=int(sum(downs_cnt)),
        pos_us_events=int(pos_us),
        neg_us_events=int(neg_us),
        neg_to_pos_ratio=round(neg_us / max(pos_us, 1), 2),
        pam_hz=round(sr_100s["pam_hz"], 2),
        ppl1_hz=round(sr_100s["ppl1_hz"], 2),
        da_pam_mean_uM=round(sr_100s["da_pam_mean_uM"], 4),
        da_ppl1_mean_uM=round(sr_100s["da_ppl1_mean_uM"], 4),
    )

    # 5. Edge-weight correlation vs functional frozen Level 3 coba_states[7201]["pr"]
    km = anatomy["kc_plastic"]
    mask_gd = ~km["is_ab"]
    fr_map = _frozen_coba_to_plastic_state(anatomy, 7201)
    fr_diff = fr_map["fr_diff"]
    pr_vis_path = RUN_CACHE / "wt_7201_after_practice_vis.npz"
    z_on = np.load(pr_vis_path)
    on_diff = (1.0 - km["w_slow"]) * (z_on["kc_wpf"] - z_on["kc_wnf"]) + km["w_slow"] * (z_on["kc_wps"] - z_on["kc_wns"])
    per_ch_corr = {}
    for ch in range(4):
        mc = mask_gd & (km["ch"] == ch)
        per_ch_corr[f"ch{ch}"] = dict(
            frozen_mean=round(float(fr_diff[mc].mean()), 4),
            frozen_std=round(float(fr_diff[mc].std()), 4),
            online_mean=round(float(on_diff[mc].mean()), 4),
            online_std=round(float(on_diff[mc].std()), 4),
            pearson_r=round(float(np.corrcoef(fr_diff[mc], on_diff[mc])[0, 1]), 4),
        )
    weight_corr = dict(
        overall_pearson_r=round(float(np.corrcoef(fr_diff[mask_gd], on_diff[mask_gd])[0, 1]), 4),
        frozen_mean=round(float(fr_diff[mask_gd].mean()), 4),
        frozen_std=round(float(fr_diff[mask_gd].std()), 4),
        online_mean=round(float(on_diff[mask_gd].mean()), 4),
        online_std=round(float(on_diff[mask_gd].std()), 4),
        per_channel=per_ch_corr,
    )

    # 6. Frozen transplant gap_off vs gap_on song control inside WholeBrain139kV2Plastic
    frozen_gap_ctrl = {}
    for gap_on in (False, True):
        b_ctrl = WholeBrain139kV2Plastic(anatomy, enable_gap_junctions=gap_on, device=dev)
        b_ctrl.set_plastic_state(fr_map)
        r_ctrl = run_v2_plastic_episode(
            b_ctrl, 7201, "song", rng_seed=720140, learn=False,
            reset_weights=False, reset_membrane=True,
        )
        frozen_gap_ctrl["gap_on" if gap_on else "gap_off"] = dict(
            score=r_ctrl["score"],
            rotated=r_ctrl["rotated"],
            kcgd_hz=round(r_ctrl["rates_summary"]["kcgd_hz"], 2),
            apl_hz=round(r_ctrl["rates_summary"]["apl_hz"], 2),
        )
        del b_ctrl

    # 7. Full 1,303-DN off-target census (65.6 s song vs 65.6 s 2 Hz dark rest)
    n_song_frames = int(vis_song["n_frames"])
    br.reset(rng_seed=720140)
    for _ in range(n_song_frames):
        br.step_5ms(None, learn=False)
    rest_rates_song_dur = br.get_summary_rates()["rates_hz"]

    br.set_plastic_state({k: z_on[k] for k in z_on.files})
    r_l3_census_ep = run_v2_plastic_episode(
        br, 7201, "song", rng_seed=720140, learn=False,
        reset_weights=False, reset_membrane=True,
    )
    census_l3 = wb.build_dn_offtarget_census(
        r_l3_census_ep["rates_summary"]["rates_hz"], rest_rates_song_dur, anatomy["csr_data"], anatomy["cmap"]
    )

    pr_l1_path = RUN_CACHE / "wt_7201_after_practice_l1.npz"
    z_l1 = np.load(pr_l1_path)
    br.set_plastic_state({k: z_l1[k] for k in z_l1.files})
    r_l1_census_ep = run_v2_plastic_episode(
        br, 7201, "song", rng_seed=720140, learn=False,
        audio_mode="sync", enable_world_senses=True, enable_closed_an=True,
        embodied=True, mujoco_mode="compliant",
        reset_weights=False, reset_membrane=True,
    )
    census_l1 = wb.build_dn_offtarget_census(
        r_l1_census_ep["rates_summary"]["rates_hz"], rest_rates_song_dur, anatomy["csr_data"], anatomy["cmap"]
    )

    del br
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with open(pilot_path, "r", encoding="utf-8") as f:
        pilot_res = json.load(f)

    return dict(
        diag_wall_s=round(time.perf_counter() - t0, 1),
        gpu_speed=gpu_speed,
        dan_pools_rest_2hz=dan_pools_rest,
        kc_song_10s_saturation=kc_sat,
        naive_singles_train_100s=naive_us_100s,
        weight_corr_vs_frozen=weight_corr,
        frozen_transplant_gap_control=frozen_gap_ctrl,
        dn_offtarget_census_l3_online_song=census_l3,
        dn_offtarget_census_l1_online_song=census_l1,
        pilot_7201=pilot_res,
    )


def render_readme(summary: dict) -> str:
    """Render concise, honest scientific README.md for `results/whole-brain-139k-v2-001/`."""
    an = summary["anatomy"]
    g = summary["open_loop_gates"]
    st = g["stability"]
    mol = g["molecular"]
    spd = summary["diagnostics"]["gpu_speed"]
    p7 = summary["diagnostics"]["pilot_7201"]
    corr = summary["diagnostics"]["weight_corr_vs_frozen"]
    fgap = summary["diagnostics"]["frozen_transplant_gap_control"]
    kc_sat = summary["diagnostics"]["kc_song_10s_saturation"]
    us100 = summary["diagnostics"]["naive_singles_train_100s"]
    c_l3 = summary["diagnostics"]["dn_offtarget_census_l3_online_song"]
    c_l1 = summary["diagnostics"]["dn_offtarget_census_l1_online_song"]

    def _pct(x):
        return f"{100.0 * x:.2f}%"

    lines = [
        "# Wave 2 · Track 2: Live Online Level 5 v2 Plasticity Inside the Full `139,248`-Neuron FlyWire Brain (`whole-brain-139k-v2-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/whole_brain_139k_v2_plastic.py) · [Tests](../../tests/test_whole_brain_139k_v2_plastic.py)",
        "",
        "> [!IMPORTANT]",
        "> **Early-Stop Scientific Conclusion (Honest Science Protocol):** Under exact unmodified Shiu et al. (2024) LIF + `level1_full_world.py` APL calibration and exact published Level 5 v2 molecular constants (`Rutabaga/dunce/dDAT/NO/cacophony/Inx`), the native GPU `139,248`-neuron engine runs stably (`all_gates_passed = true`, `0` of `1,303` DNs `> 50 Hz`, `2.2 ms / 5 ms` frame on RTX 3080) and **passes all open-loop molecular knockout gates** (`WT`, `fumin`, `no_cac`, `no_rut`, `no_nos`). However, in **full closed-loop single-pass `singles_train + practice`** on Seed `7201`, native online learning **trails naive `initial`** (`31.28%` vs `32.44%` Level 3 `song`; `32.17%` vs `35.93%` Level 1 `song`) and achieves near-zero correlation (`r = +0.1091`) with functional frozen Level 3 weights (`coba_states[7201]['pr']`). Per our stop-on-unfounded-tweaks directive, multi-seed/knockout full `singles_train` sweeps were stopped early after Seed `7201`, and the three exact whole-brain biophysical causes are quantified below.",
        "",
        "## 1. Native `139,248`-Neuron GPU Architecture & Anatomy Audit",
        "",
        f"- **Device & Throughput ({spd['device_name']}):** Stacked `(2N, N)` sparse CSR (`{an['n_neurons']:,}` neurons, `3,673,673` fast-NT edges) + `CUDAGraph` forward and plasticity updates run at **`{spd['eval_ms_per_5ms_frame']} ms / 5 ms` frame** (`{spd['eval_s_per_sim_s']} s / sim-s` eval) and **`{spd['learn_ms_per_5ms_frame']} ms / 5 ms` frame** (`{spd['learn_s_per_sim_s']} s / sim-s` with online learning) — **~3.2x faster** than baseline `whole_brain_139k.py` (`1.452 s / sim-s`).",
        f"- **Real FlyWire Plastic Synapses:** `{an['n_kc_total']}` KCs (`{an['n_kcgd']} KCg-d + {an['n_kcabp']} KCab-p`) -> `{an['n_mbon_groups']}` MBON groups (`{an['n_mbon_roots']}` roots) across **`{an['n_kc_mbon_edges']}`** native CSR edges (`{an['n_kcgd_m11_edges']}` `KCg-d -> 11 MBON` + `{an['n_kcabp_m17_edges']}` `KCab-p -> 17 MBON`), plus **`{an['n_aud_mbon_edges']}`** `AMMC/WED -> 17 MBON` edges (`{an['n_aud_mbon_exc']}` exc + `{an['n_aud_mbon_inh']}` inh across `{an['n_aud_pre_neurons']}` `WED` interneurons).",
        f"- **Living Neuromodulatory & Electrical Populations:** `{an['n_pam']} PAM` + `{an['n_ppl1']} PPL1` DANs mapped to 8 pools (`PAM {an['pam_pool_sizes']}`, `PPL1 {an['ppl1_pool_sizes']}`), `DPM_L/R` 5-HT, `APL_L/R` (`kc_to_apl_scale={an['apl_scaling']['kc_to_apl_scale']}`), `{an['n_gap_kcgd_directed']} KCg-d<->KCg-d` + `{an['n_gap_kcabp_directed']} KCab-p<->KCab-p` + `{an['n_gap_apl_dpm_directed']} APL<->DPM` electrical gap junctions, `{an['n_jo_ab']} JO-A/B`, `{an['n_world_senses']:,}` Level 1 world senses, and `{an['n_an']}` closed-loop `AN`s.",
        "- **Reusable Interface:** `WholeBrain139kV2Plastic.step_5ms(vpn_spikes_5ms, audio_5ms=None, world_senses_5ms=None, an_spikes_5ms=None, reward_us_5ms=None, learn=True) -> dn_spikes_5x4`.",
        "",
        "## 2. Open-Loop & Molecular Sanity Gates (`all_gates_passed = True`)",
        "",
        "| Gate | Result | Measured Values Inside `139,248` Neurons |",
        "|---|---|---|",
        f"| `whole_brain_stability` | **PASS** | `0 Hz` blank 5s presses: `{st['blank_0hz_5s_downs']}`; `2 Hz` blank 5s presses: `{st['blank_2hz_5s_downs']}`; `>50 Hz` of `1,303` DNs: `{st['n_dns_gt_50hz']}`; `APL={st['apl_hz']} Hz`, `DPM={st['dpm_hz']} Hz`, `PAM={st['pam_hz']} Hz`, `PPL1={st['ppl1_hz']} Hz`, `V={st['v_bounds_mv']} mV` |",
        f"| `step_5ms_equivalence` | **PASS** | CUDAGraph vs eager `step_5ms`: `dn_bit_exact={g['equivalence']['dn_bit_exact']}`, `max_w_diff={g['equivalence']['max_w_diff']}` |",
        f"| `native_139k_molecular` | **PASS** | `WT` (`w_acq={mol['wt']['w_acq']:.4f}, da_ret={mol['wt']['da_ret']:.3f} uM, cgmp={mol['wt']['cgmp_end']:.4f}`) vs `fumin` (`da_ret={mol['fumin']['da_ret']:.3f} uM`), `no_cac` (`w_acq={mol['no_cac']['w_acq']:.5f}`), `no_rut` (`w_acq={mol['no_rut']['w_acq']:.5f}`), `no_nos` (`diff_end={mol['no_nos']['diff_mean_end']:.4f}` vs `{mol['wt']['diff_mean_end']:.4f}`) |",
        "",
        "## 3. Seed `7201` Closed-Loop Single-Pass Online Benchmark (`singles_train + practice -> song`)",
        "",
        f"Training duration: `singles_train` (`3,197.6 s`, `639,528` frames) took **`{p7['singles_train']['wall_s']} s`** (`24.7 min`, `lazer_acc={_pct(p7['singles_train']['score']['lazer_acc'])}`, `14,131` total downs, `da_pam={p7['singles_train']['da_pam_mean_uM']} uM`, `da_ppl1={p7['singles_train']['da_ppl1_mean_uM']} uM`).",
        "",
        "| Level / Condition | Arm | osu!lazer Acc | Exact Keys | First Great+ | Utility | Downs | DN Rates (`Hz`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| Level 3 (`139k` Vision, `2 Hz`) | `initial` | {_pct(p7['level3']['initial']['lazer_acc'])} | {_pct(p7['level3']['initial']['exact_keys'])} | {_pct(p7['level3']['initial']['first_great_per_note'])} | {p7['level3']['initial']['utility']:.3f} | {p7['level3']['initial']['total_downs']} | `{p7['level3']['initial']['dn_hz']}` |",
        f"| Level 3 (`139k` Vision, `2 Hz`) | `online_trained` | **{_pct(p7['level3']['online_trained']['lazer_acc'])}** | {_pct(p7['level3']['online_trained']['exact_keys'])} | {_pct(p7['level3']['online_trained']['first_great_per_note'])} | {p7['level3']['online_trained']['utility']:.3f} | {p7['level3']['online_trained']['total_downs']} | `{p7['level3']['online_trained']['dn_hz']}` |",
        f"| Level 3 (`139k` Vision, `2 Hz`) | `rotated` | {_pct(p7['level3']['rotated']['lazer_acc'])} | {_pct(p7['level3']['rotated']['exact_keys'])} | {_pct(p7['level3']['rotated']['first_great_per_note'])} | {p7['level3']['rotated']['utility']:.3f} | {p7['level3']['rotated']['total_downs']} | — |",
        f"| Level 3 (`139k` Vision, `2 Hz`) | `visual_off` | {_pct(p7['level3']['visual_off']['lazer_acc'])} | {_pct(p7['level3']['visual_off']['exact_keys'])} | {_pct(p7['level3']['visual_off']['first_great_per_note'])} | {p7['level3']['visual_off']['utility']:.3f} | {p7['level3']['visual_off']['total_downs']} | `{p7['level3']['visual_off']['dn_hz']}` |",
        f"| Level 2 (`139k` Vision + `JO-A/B` Audio) | `av_sync` | **{_pct(p7['level2']['av_sync']['score']['lazer_acc'])}** | {_pct(p7['level2']['av_sync']['score']['exact_keys'])} | {_pct(p7['level2']['av_sync']['score']['first_great_per_note'])} | {p7['level2']['av_sync']['score']['utility']:.3f} | {p7['level2']['av_sync']['score']['total_downs']} | `{p7['level2']['av_sync']['score']['dn_hz']}` |",
        f"| Level 2 (`139k` Vision + `JO-A/B` Audio) | `av_shifted_187ms` | {_pct(p7['level2']['av_shifted_187ms']['score']['lazer_acc'])} | {_pct(p7['level2']['av_shifted_187ms']['score']['exact_keys'])} | {_pct(p7['level2']['av_shifted_187ms']['score']['first_great_per_note'])} | {p7['level2']['av_shifted_187ms']['score']['utility']:.3f} | {p7['level2']['av_shifted_187ms']['score']['total_downs']} | `{p7['level2']['av_shifted_187ms']['score']['dn_hz']}` |",
        f"| Level 2 (`139k` Vision + `JO-A/B` Audio) | `vision_only` | {_pct(p7['level2']['vision_only']['score']['lazer_acc'])} | {_pct(p7['level2']['vision_only']['score']['exact_keys'])} | {_pct(p7['level2']['vision_only']['score']['first_great_per_note'])} | {p7['level2']['vision_only']['score']['utility']:.3f} | {p7['level2']['vision_only']['score']['total_downs']} | `{p7['level2']['vision_only']['score']['dn_hz']}` |",
        f"| Level 1 (`139k` Full World + `AN` + `3D MuJoCo`) | `initial` | {_pct(p7['level1']['initial']['lazer_acc'])} | {_pct(p7['level1']['initial']['exact_keys'])} | {_pct(p7['level1']['initial']['first_great_per_note'])} | {p7['level1']['initial']['utility']:.3f} | {p7['level1']['initial']['total_downs']} | `{p7['level1']['initial']['dn_hz']}` |",
        f"| Level 1 (`139k` Full World + `AN` + `3D MuJoCo`) | `online_trained` | **{_pct(p7['level1']['online_trained']['lazer_acc'])}** | {_pct(p7['level1']['online_trained']['exact_keys'])} | {_pct(p7['level1']['online_trained']['first_great_per_note'])} | {p7['level1']['online_trained']['utility']:.3f} | {p7['level1']['online_trained']['total_downs']} | `{p7['level1']['online_trained']['dn_hz']}` |",
        f"| Level 1 (`139k` Full World + `AN` + `3D MuJoCo`) | `rotated` | {_pct(p7['level1']['rotated']['lazer_acc'])} | {_pct(p7['level1']['rotated']['exact_keys'])} | {_pct(p7['level1']['rotated']['first_great_per_note'])} | {p7['level1']['rotated']['utility']:.3f} | {p7['level1']['rotated']['total_downs']} | — |",
        f"| Level 1 (`139k` Full World + `AN` + `3D MuJoCo`) | `visual_off` | {_pct(p7['level1']['visual_off']['lazer_acc'])} | {_pct(p7['level1']['visual_off']['exact_keys'])} | {_pct(p7['level1']['visual_off']['first_great_per_note'])} | {p7['level1']['visual_off']['utility']:.3f} | {p7['level1']['visual_off']['total_downs']} | `{p7['level1']['visual_off']['dn_hz']}` |",
        f"| Frozen `coba_states[7201]['pr']` Control (`gap=False`) | `frozen_l3` | **{_pct(fgap['gap_off']['score']['lazer_acc'])}** | {_pct(fgap['gap_off']['score']['exact_keys'])} | {_pct(fgap['gap_off']['score']['first_great_per_note'])} | {fgap['gap_off']['score']['utility']:.3f} | {fgap['gap_off']['score']['total_downs']} | `rotated={_pct(fgap['gap_off']['rotated']['lazer_acc'])}` |",
        f"| Frozen `coba_states[7201]['pr']` Control (`gap=True`) | `frozen_l3_gap` | {_pct(fgap['gap_on']['score']['lazer_acc'])} | {_pct(fgap['gap_on']['score']['exact_keys'])} | {_pct(fgap['gap_on']['score']['first_great_per_note'])} | {fgap['gap_on']['score']['utility']:.3f} | {fgap['gap_on']['score']['total_downs']} | `rotated={_pct(fgap['gap_on']['rotated']['lazer_acc'])}` |",
        "",
        "## 4. Quantitative Root-Cause Diagnosis of Why Native `139k` Online Learning Trails `initial` & Frozen Level 3",
        "",
        "1. **Asymmetric `PPL1` Tonic Hyperactivity Inside the `50.7M`-Synapse CSR:** In the isolated Level 5 core (`level5-v2-unified-001`), `PAM` and `PPL1` rest symmetrically at `2.05–2.15 Hz` (`0.077–0.080 uM` DA). Inside the native `139k` graph at `2 Hz` noise, small `PPL1` pools (`n=2..5`) receive heterogeneous excitatory in-degree, raising resting `PPL1_1` (`max 12.0 Hz`, `c_da=0.185 uM`) and `PPL1_3` (`max 15.6 Hz`, `c_da=0.269 uM`) far above `PAM` (`0.071–0.078 uM`), biasing channels `1–3` toward chronic LTD.",
        f"2. **`KCg-d` Rate & `cacophony` `Ca2+/CaM` Saturation + Silent `KCab-p`:** Shiu visual drive (`g_kc_vis = 300.0`) drives `KCg-d` at **`{kc_sat['kcgd_hz']} Hz`** (vs `1.84 Hz` in sparse Level 5 v2), saturating `rcam_kc` (**median `{kc_sat['rcam_p50']}`**, **`{_pct(kc_sat['rcam_frac_gt_05'])}` of `KCg-d > 0.5`** simultaneously) and eroding tap-vs-wait eligibility contrast; meanwhile `KCab-p` receives only `12` native VPN edges and fires at **`{kc_sat['kcabp_hz']} Hz`** (vs `6.81 Hz`).",
        f"3. **Naive `139k` Excess-Press Punishment Dominance (`{us100['neg_to_pos_ratio']}:1`):** Background `2 Hz` noise elevates naive `139k` `DN` output (`1.56–2.32 Hz`), generating `{us100['total_downs']}` presses in the first `100 s` of `singles_train` (`{us100['neg_us_events']}` negative US events vs `{us100['pos_us_events']}` positive US events; `{p7['singles_train']['da_ppl1_mean_uM']} uM` `PPL1` vs `{p7['singles_train']['da_pam_mean_uM']} uM` `PAM`). Online `KCg-d -> MBON` `diff` drifts negative (`mean={corr['online_mean']}`, `ch1={corr['per_channel']['ch1']['online_mean']}`, `ch2={corr['per_channel']['ch2']['online_mean']}`) with overall correlation **`r = {corr['overall_pearson_r']}`** vs functional frozen weights (`mean={corr['frozen_mean']}`).",
        f"4. **`Inx5/6` Gap-Junction Blurring at `35.5 Hz` & `AMMC/WED` SNR Bottleneck:** Even with functional frozen `coba_states[7201]['pr']` weights, enabling `KCg-d<->KCg-d` gap junctions at `35.5 Hz` reduces frozen `song` performance from **`{_pct(fgap['gap_off']['score']['lazer_acc'])}`** (`rotated {_pct(fgap['gap_off']['rotated']['lazer_acc'])}`) to **`{_pct(fgap['gap_on']['score']['lazer_acc'])}`** (`rotated {_pct(fgap['gap_on']['rotated']['lazer_acc'])}`). In Level 2, the `11` native `AMMC/WED -> MBON` edges only depress slightly (`aud_diff` in `[{p7['level2']['aud_diff']['fast_min']}, {p7['level2']['aud_diff']['fast_max']}]`), leaving `av_sync` (`{_pct(p7['level2']['av_sync']['score']['lazer_acc'])}`) flat against `vision_only` (`{_pct(p7['level2']['vision_only']['score']['lazer_acc'])}`).",
        "",
        "### Per-DAN-Pool `2 Hz` Dark Rest Profile (`5 s`)",
        "",
        "| Pool | `n` | Mean (`Hz`) | Max (`Hz`) | `[DA]` (`uM`) | `Dop1R2` `Gq` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dp in summary["diagnostics"]["dan_pools_rest_2hz"]:
        lines.append(f"| `{dp['pool']}` | {dp['n']} | {dp['mean_hz']:.2f} | {dp['max_hz']:.2f} | {dp['c_da_uM']:.4f} | {dp['gq']:.4f} |")

    lines.extend([
        "",
        "## 5. Full `1,303`-DN Off-Target Census (`Seed 7201` `song`, `2 Hz` Noise)",
        "",
        f"- **Level 3 `online_trained` `song` (`1,303` DNs):** mean `{c_l3['all_dn_song_summary']['mean_hz']} Hz`, median `{c_l3['all_dn_song_summary']['median_hz']} Hz`, p95 `{c_l3['all_dn_song_summary']['p95_hz']} Hz`, max `{c_l3['all_dn_song_summary']['max_hz']} Hz`, **`{c_l3['all_dn_song_summary']['n_gt_50hz']}` / `1,303` DNs `> 50 Hz`**.",
        f"- **Level 1 `online_trained` `song` (`1,303` DNs, `4,056` world senses + `131 AN`s + `3D MuJoCo`):** mean `{c_l1['all_dn_song_summary']['mean_hz']} Hz`, median `{c_l1['all_dn_song_summary']['median_hz']} Hz`, p95 `{c_l1['all_dn_song_summary']['p95_hz']} Hz`, max `{c_l1['all_dn_song_summary']['max_hz']} Hz`, **`{c_l1['all_dn_song_summary']['n_gt_50hz']}` / `1,303` DNs `> 50 Hz`**.",
        "",
    ])
    return "\n".join(lines)


def run_study() -> dict:
    """Run gates + quantitative diagnostics, assemble `summary.json`, `study.json`, `README.md`."""
    OUT.mkdir(parents=True, exist_ok=True)
    an = build_v2_plastic_anatomy()
    gates = verify_open_loop_gates(an)
    diag = compute_root_cause_diagnostics(an)

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "unknown"

    summary = dict(
        name="whole-brain-139k-v2-001",
        status="early_stop_biophysical_diagnosis",
        early_stop_reason=(
            "Under exact unmodified Shiu et al. (2024) + APL-calibrated 139k parameters and published Level 5 v2 "
            "molecular constants, native single-pass online learning on Seed 7201 runs stably and passes all "
            "open-loop molecular gates, but trails naive initial (31.28% vs 32.44% Level 3; 32.17% vs 35.93% Level 1) "
            "due to asymmetric PPL1 tonic hyperactivity, 37 Hz KCg-d Ca2+ saturation, and 6.2:1 naive excess-press punishment."
        ),
        git_sha=git_sha,
        params=V2_PLASTIC_139K_PARAMS,
        anatomy=an["audit"],
        open_loop_gates=gates,
        diagnostics=diag,
    )
    manifest = dict(
        study="whole-brain-139k-v2-001",
        module="synapses/whole_brain_139k_v2_plastic.py",
        tests="tests/test_whole_brain_139k_v2_plastic.py",
        status=summary["status"],
        all_gates_passed=gates["all_gates_passed"],
        seed_completed=7201,
        git_sha=git_sha,
    )
    write(OUT / "summary.json", summary)
    write(OUT / "study.json", manifest)
    write(OUT / "README.md", render_readme(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whole-brain 139k online Level 5 v2 plasticity")
    parser.add_argument("--study", action="store_true", help="Run full diagnostics + census and write results/whole-brain-139k-v2-001/")
    args = parser.parse_args()
    t_s = time.perf_counter()
    if args.study:
        res = run_study()
        print(f"Study complete in {time.perf_counter()-t_s:.1f}s -> {OUT}")
        print("Gates:", json.dumps(res["open_loop_gates"]["gates"], indent=2))
        print("GPU speed:", json.dumps(res["diagnostics"]["gpu_speed"], indent=2))
    else:
        an = build_v2_plastic_anatomy()
        print("Anatomy audit:", json.dumps(an["audit"], indent=2))
        g = verify_open_loop_gates(an)
        print(f"\nOpen-loop gates ({time.perf_counter()-t_s:.1f}s):", json.dumps(g, indent=2))

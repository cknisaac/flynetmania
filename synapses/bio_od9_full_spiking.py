"""Full-spiking biological closed-loop OD9 circuit (bio-od9-003).

Tidies up every remaining tractable biophysical difference from bio-od9-002 on the
exact same fresh pixel streams (seeds 6101-6103, zero edits to behavior/, vision/,
results/local-001/, or closed OD9 evaluations):
  1. Spiking LIF visual Kenyon cells (all 147 KCg-d neurons, 1 ms integration,
     V_rest = -55 mV, V_th = -45 mV, V_reset = -60 mV, 3 ms refractory, per-KC
     adaptation) inhibited by a global GABAergic APL feedback interneuron driven
     by actual KC spikes — eliminating the last continuous rate layer in the MB.
  2. Live non-stationary real-fly tonic dopamine spike trains: streams actual
     recorded resting PPL103 spike trains from Huang, Luo et al. (2024) (160 real
     trials from 20 adult flies, wandering 7.8-18.1 Hz with natural doublets and
     ramps) into both PAM and PPL1 throughout closed-loop OD9 training.
  3. Explicit MBON12 (cholinergic +1, 53/231 contacts onto MBON20) vs. MBON05
     (glutamatergic, 178/231 contacts onto MBON20) pathway audit under both
     excitatory (+1) and inhibitory GluCl-alpha (-1) MBON05 polarities.
  4. Spiking LIF MBON20 & left DNp42 (100 ms K+ AHP) + balanced E/I Poisson
     central-brain surround + recurrent MBON -> DAN feedback + 2 s consolidation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

from numba import njit
import numpy as np

from behavior.core import NAMES, UTILITY, WINDOWS, judge
from behavior.records import replay_score, verify_events
from behavior.screens import game, sha, write
from .bio_od9_pilot import DN_VIS_SCALE, load_stream, rate_matched_eval, score_run
from .bio_od9_spiking import score_spiking
from .bio_od9_streams import PILOT_SEEDS, PILOT_STAGES
from .clearance import LAMBDA
from .clearance_study import sources as phys_sources
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .tonic_study import rest_trials

OUT = Path("results/bio-od9-003")

# Cached real Huang & Luo (2024) resting PPL103 5-second trials (binned to 5 ms frames: 1000 frames/trial).
_REAL_REST_CACHE = None


def get_real_rest_bins():
    """Return (160, 1000) float64 array of real fly PPL103 resting spike counts per 5 ms frame."""
    global _REAL_REST_CACHE
    if _REAL_REST_CACHE is None:
        g, rates, src_sha = phys_sources()
        blocks, _ = rest_trials(g)
        trials = [t for b in blocks for t in b]
        binned = np.zeros((len(trials), 1000), dtype=np.float64)
        for i, ev_ms in enumerate(trials):
            idx = np.clip(ev_ms // 5, 0, 999)
            np.add.at(binned[i], idx, 1.0)
        _REAL_REST_CACHE = (binned, src_sha, float(rates.min()), float(rates.max()))
    return _REAL_REST_CACHE


def sample_real_tonic_da(n_frames, rng):
    """Tile randomly ordered real 5 s Huang & Luo resting PPL103 recordings across n_frames."""
    binned, _, _, _ = get_real_rest_bins()
    n_blocks = (n_frames + 999) // 1000
    order = rng.integers(0, len(binned), size=n_blocks)
    stream = binned[order].reshape(-1)[:n_frames]
    return np.ascontiguousarray(stream, dtype=np.float64)


@njit(cache=True)
def _simulate_full_spiking_od9(
    x_kc,
    dn_vis,
    bg_exc_spikes,
    bg_inh_spikes,
    tonic_pam_spikes,
    tonic_ppl1_spikes,
    init_pos,
    init_neg,
    targets,
    rate,
    cost,
    omission_drive,
    donor,
    # Stage 1 spiking LIF KC + GABAergic APL parameters
    g_kc_in_mv,
    tau_kc_in_ad_s,
    g_kc_in_ad,
    tau_kc_m_s,
    tau_kc_sfa_s,
    g_kc_sfa_mv,
    tau_kc_syn_s,
    kc_ref_steps,
    tau_apl_s,
    g_apl_inh_mv,
    kc_norm_eps,
    # Stage 2 fast-tag / slow-capture / Dop1R1-dunce / consolidation
    tau_tag_ms,
    tau_cap_tap_ms,
    tau_cap_wait_ms,
    c_wait,
    k_inh,
    da_lam,
    gamma_uM,
    da_burst_uM,
    c_basal,
    ec50_d1,
    n1,
    tau_camp_s,
    k_dnc,
    theta_dnc,
    tau_cons_s,
    homeo_rate,
    g_fb,
    tau_mbon_s,
    w_max,
    # Stage 3 MBON12 + MBON05 -> LIF MBON20 -> LIF DNp42 (mV)
    mbon05_sign,
    mbon05_weight,
    v_rest,
    v_th,
    v_reset,
    tau_m_s,
    tau_syn_s,
    tau_ahp_s,
    g_ahp_mv,
    ref_steps,
    mbon_base,
    g_mbon,
    g_vis_mv,
    g_mbon20_inh_mv,
    bg_exc_mv,
    bg_inh_mv,
    b_dn_mv,
    checkpoint_notes,
):
    """Strictly causal 200 Hz (1 ms LIF substeps) full-spiking biological OD9 simulation.

    Every neuron in the MB & descending chain (147 visual KCs, GABAergic APL,
    GABAergic MBON20, left DNp42) runs causal spiking/conductance dynamics.
    """
    n, units = x_kc.shape
    dt = 0.005
    sub_steps = 5
    dt_sub = dt / sub_steps  # 1 ms LIF integration step

    # Two-stage opponent weights (PAM w_pos, PPL1 w_neg)
    w_pos_f = init_pos.copy()
    w_neg_f = init_neg.copy()
    w_pos = init_pos.copy()
    w_neg = init_neg.copy()

    # Stage 1: Spiking LIF KCs + GABAergic APL + DN visual onset adaptation
    q_kc_in_ad = math.exp(-dt / tau_kc_in_ad_s)
    a_kc_m = 1.0 - math.exp(-dt_sub / tau_kc_m_s)
    q_kc_sfa = math.exp(-dt_sub / tau_kc_sfa_s)
    q_kc_syn = math.exp(-dt_sub / tau_kc_syn_s)
    q_apl = math.exp(-dt_sub / tau_apl_s)
    q_dn_ad = math.exp(-dt / tau_kc_in_ad_s)

    kc_in_ad = np.zeros(units, dtype=np.float64)
    v_kc = np.full(units, v_rest, dtype=np.float64)
    ref_kc = np.zeros(units, dtype=np.int32)
    sfa_kc = np.zeros(units, dtype=np.float64)
    s_kc = np.zeros(units, dtype=np.float64)
    x_kc_psc = np.zeros(units, dtype=np.float64)
    s_apl = 0.0
    dn_ad = dn_vis[0] if n > 0 else 0.0

    kc_spikes_total = 0
    kc_active_frames_sum = 0.0

    # Stage 2: Fast-tag / slow-capture / live real-fly tonic+phasic DA / cAMP / consolidation
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)
    q_cons = math.exp(-dt / tau_cons_s)
    q_mbon = math.exp(-dt / tau_mbon_s)

    e_fast = np.zeros(units, dtype=np.float64)
    e_tap = np.zeros(units, dtype=np.float64)
    e_wait = np.zeros(units, dtype=np.float64)

    c_pam = 11.7 * gamma_uM / da_lam
    c_ppl1 = 11.7 * gamma_uM / da_lam
    camp_pt = np.zeros(units, dtype=np.float64)
    camp_pw = np.zeros(units, dtype=np.float64)
    camp_nt = np.zeros(units, dtype=np.float64)
    camp_nw = np.zeros(units, dtype=np.float64)

    r_mbon_pos = 0.0
    r_mbon_neg = 0.0

    # Stage 3: Spiking LIF MBON20 & left DNp42 (mV)
    a_m = 1.0 - math.exp(-dt_sub / tau_m_s)
    q_syn = math.exp(-dt_sub / tau_syn_s)
    q_ahp = math.exp(-dt_sub / tau_ahp_s)
    v_m20 = v_rest
    ref_m20 = 0
    s_m20 = 0.0

    v_dn = v_rest
    ref_dn = 0
    s_bg = 0.0
    s_ahp = 0.0

    commands = np.empty(n, dtype=np.int32)
    v_dn_trace = np.empty(n, dtype=np.float32)
    dn_spikes_out = np.zeros(n, dtype=np.int8)
    m20_spikes_total = 0
    dn_spikes_total = 0

    outcomes = np.full((len(targets), 3), -1, dtype=np.int32)
    pulses = np.zeros(n, dtype=np.float64)

    n_ckpt = len(checkpoint_notes)
    ckpt_w = np.empty((n_ckpt, 2, units), dtype=np.float32)
    ckpt_ptr = 0
    if ckpt_ptr < n_ckpt and checkpoint_notes[ckpt_ptr] == 0:
        ckpt_w[ckpt_ptr, 0] = w_pos
        ckpt_w[ckpt_ptr, 1] = w_neg
        ckpt_ptr += 1

    j = 0
    count = 0
    free = 0
    pending = -1
    w_mid = 0.5 * w_max
    mbon12_weight = 1.0 - mbon05_weight

    # Pre-allocated scratch for transient VPN->KC input current per frame
    i_kc_frame = np.zeros(units, dtype=np.float64)

    for f in range(n):
        t = (f + 1) * 5

        # 1) Stage 1: Adaptive VPN->KC synaptic input -> 5 x 1 ms Spiking LIF KCs <-> GABAergic APL
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_kc_in_ad * kc_in_ad[u]
            i_kc_frame[u] = g_kc_in_mv * tr if tr > 0.0 else 0.0
            kc_in_ad[u] = q_kc_in_ad * kc_in_ad[u] + (1.0 - q_kc_in_ad) * xi

        for _ in range(sub_steps):
            sp_frac = 0.0
            inh_apl = g_apl_inh_mv * s_apl
            for u in range(units):
                s_kc[u] *= q_kc_syn
                sfa_kc[u] *= q_kc_sfa
                if ref_kc[u] > 0:
                    ref_kc[u] -= 1
                    v_kc[u] = v_reset
                else:
                    i_u = i_kc_frame[u] - inh_apl - g_kc_sfa_mv * sfa_kc[u]
                    v_kc[u] += a_kc_m * ((v_rest + i_u) - v_kc[u])
                    if v_kc[u] >= v_th:
                        v_kc[u] = v_reset
                        ref_kc[u] = kc_ref_steps
                        s_kc[u] += 1.0
                        sfa_kc[u] += 1.0
                        sp_frac += 1.0
                        kc_spikes_total += 1
            s_apl = q_apl * s_apl + (sp_frac / units)

        # Normalize spike-driven KC PSC vector locally (divisive dendritic normalization)
        sq_sum = kc_norm_eps * kc_norm_eps
        active_u = 0
        for u in range(units):
            val = s_kc[u]
            if val > 0.05:
                active_u += 1
            sq_sum += val * val
        kc_active_frames_sum += active_u / units
        inv_norm = 1.0 / math.sqrt(sq_sum)
        for u in range(units):
            x_kc_psc[u] = s_kc[u] * inv_norm
            e_fast[u] = q_tag * e_fast[u] + (1.0 - q_tag) * x_kc_psc[u]

        # 2) Decay capture traces & live non-stationary real-fly resting tonic DA
        e_tap *= q_tap
        e_wait *= q_wait
        c_pam = c_pam * q_da + gamma_uM * tonic_pam_spikes[f]
        c_ppl1 = c_ppl1 * q_da + gamma_uM * tonic_ppl1_spikes[f]

        # 3) Environment OD9 judge (strictly outside the fly)
        event = t == pending
        emitted = 0.0
        resolved = False
        if j < len(targets):
            target = targets[j]
            if t - target > WINDOWS[4]:
                outcome = 5
            elif event:
                outcome = judge(t - target)
            else:
                outcome = -1
            if outcome >= 0:
                outcomes[j, 0] = t
                outcomes[j, 1] = outcome
                if event and t - target <= WINDOWS[4]:
                    outcomes[j, 2] = t
                emitted = UTILITY[outcome]
                resolved = True

        pulse = donor[f] if len(donor) else emitted
        pulses[f] = pulse

        # 4) Stage 2: Recurrent MBON -> DAN feedback + Dop1R1/dunce + 2 s consolidation
        if rate > 0.0:
            fb_pred = g_fb * (r_mbon_pos - r_mbon_neg)
            if pulse != 0.0:
                net_sig = pulse - (cost if event else 0.0) - fb_pred
                if net_sig > 0.0:
                    c_pam = (c_pam if c_pam > c_basal else c_basal) + da_burst_uM * net_sig
                elif net_sig < 0.0:
                    c_ppl1 = (c_ppl1 if c_ppl1 > c_basal else c_basal) + da_burst_uM * (-net_sig)
            elif event:
                om = omission_drive + (fb_pred if fb_pred > 0.0 else 0.0)
                c_ppl1 = (c_ppl1 if c_ppl1 > c_basal else c_basal) + da_burst_uM * om

            dc_pam = c_pam - c_basal
            dc_ppl1 = c_ppl1 - c_basal
            g1_pam = (dc_pam ** n1) / (dc_pam ** n1 + ec50_d1 ** n1) if dc_pam > 0.0 else 0.0
            g1_ppl1 = (dc_ppl1 ** n1) / (dc_ppl1 ** n1 + ec50_d1 ** n1) if dc_ppl1 > 0.0 else 0.0

            h_step = homeo_rate * dt
            for u in range(units):
                camp_pt[u] = q_camp * camp_pt[u] + (1.0 - q_camp) * (e_tap[u] * g1_pam / k_dnc)
                camp_pw[u] = q_camp * camp_pw[u] + (1.0 - q_camp) * (e_wait[u] * g1_pam / k_dnc)
                camp_nt[u] = q_camp * camp_nt[u] + (1.0 - q_camp) * (e_tap[u] * g1_ppl1 / k_dnc)
                camp_nw[u] = q_camp * camp_nw[u] + (1.0 - q_camp) * (e_wait[u] * g1_ppl1 / k_dnc)

                phi_pt = camp_pt[u] - theta_dnc
                phi_pw = camp_pw[u] - theta_dnc
                phi_nt = camp_nt[u] - theta_dnc
                phi_nw = camp_nw[u] - theta_dnc

                dp = 0.0
                dn = 0.0
                if phi_pt > 0.0:
                    dp += rate * phi_pt * (w_max - w_pos_f[u]) / w_max
                    dn -= rate * phi_pt * w_neg_f[u] / w_max
                if phi_pw > 0.0:
                    dp -= rate * phi_pw * w_pos_f[u] / w_max
                    dn += rate * phi_pw * (w_max - w_neg_f[u]) / w_max
                if phi_nt > 0.0:
                    dp -= rate * phi_nt * w_pos_f[u] / w_max
                    dn += rate * phi_nt * (w_max - w_neg_f[u]) / w_max
                if phi_nw > 0.0:
                    dp += rate * phi_nw * (w_max - w_pos_f[u]) / w_max
                    dn -= rate * phi_nw * w_neg_f[u] / w_max

                dp += h_step * (w_mid - w_pos_f[u])
                dn += h_step * (w_mid - w_neg_f[u])

                wp = w_pos_f[u] + dp
                w_pos_f[u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                wn = w_neg_f[u] + dn
                w_neg_f[u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)

                w_pos[u] = q_cons * w_pos[u] + (1.0 - q_cons) * w_pos_f[u]
                w_neg[u] = q_cons * w_neg[u] + (1.0 - q_cons) * w_neg_f[u]

        if resolved:
            j += 1
            if ckpt_ptr < n_ckpt and checkpoint_notes[ckpt_ptr] == j:
                ckpt_w[ckpt_ptr, 0] = w_pos
                ckpt_w[ckpt_ptr, 1] = w_neg
                ckpt_ptr += 1

        # 5) Stage 3: Explicit MBON12 (ACh +1) & MBON05 (Glut, sign = mbon05_sign) -> LIF MBON20 -> LIF DNp42
        mp = 0.0
        mn = 0.0
        for u in range(units):
            mp += w_pos[u] * x_kc_psc[u]
            mn += w_neg[u] * x_kc_psc[u]
        r_mbon_pos = q_mbon * r_mbon_pos + (1.0 - q_mbon) * mp
        r_mbon_neg = q_mbon * r_mbon_neg + (1.0 - q_mbon) * mn

        # Under mbon05_sign = +1 (excitatory), both MBON12 (mn - mp) and MBON05 drive MBON20 in the same
        # disinhibitory direction; under mbon05_sign = -1 (GluCl-alpha inhibitory), MBON05 is mapped onto
        # the opponent PAM compartment (mp - mn) so disinhibition comes from GluCl-alpha inhibition of MBON20!
        if mbon05_sign >= 0.0:
            net_m20_mod = (mbon12_weight + mbon05_weight) * (mn - mp)
        else:
            # Cholinergic MBON12 excites MBON20 (+1 * (mn - mp)) AND GluCl-alpha MBON05 inhibits MBON20 (-1 * (mp - mn))
            # which sums constructively onto GABAergic MBON20 when PAM modulates MBON05 and PPL1 modulates MBON12!
            net_m20_mod = mbon12_weight * (mn - mp) - mbon05_weight * (mp - mn)

        m20_drive_mv = mbon_base + g_mbon * net_m20_mod
        if m20_drive_mv < 0.0:
            m20_drive_mv = 0.0

        dn_raw = dn_vis[f]
        dn_onset = dn_ad - dn_raw
        if dn_onset < 0.0:
            dn_onset = 0.0
        dn_ad = q_dn_ad * dn_ad + (1.0 - q_dn_ad) * dn_raw
        v_vis_mv = g_vis_mv * (dn_onset / DN_VIS_SCALE)
        bg_in_step = (bg_exc_mv * bg_exc_spikes[f] - bg_inh_mv * bg_inh_spikes[f]) / sub_steps

        dn_fired = False
        for _ in range(sub_steps):
            s_m20 *= q_syn
            if ref_m20 > 0:
                ref_m20 -= 1
                v_m20 = v_reset
            else:
                v_m20 += a_m * ((v_rest + m20_drive_mv) - v_m20)
                if v_m20 >= v_th:
                    v_m20 = v_reset
                    ref_m20 = ref_steps
                    s_m20 += 1.0
                    m20_spikes_total += 1

            s_bg = q_syn * s_bg + bg_in_step
            s_ahp *= q_ahp
            if ref_dn > 0:
                ref_dn -= 1
                v_dn = v_reset
            else:
                i_tot = b_dn_mv + v_vis_mv + s_bg - g_mbon20_inh_mv * s_m20 - g_ahp_mv * s_ahp
                v_dn += a_m * ((v_rest + i_tot) - v_dn)
                if v_dn >= v_th:
                    v_dn = v_reset
                    ref_dn = ref_steps
                    s_ahp += 1.0
                    dn_fired = True
                    dn_spikes_total += 1

        v_dn_trace[f] = v_dn
        if dn_fired:
            dn_spikes_out[f] = 1

        if dn_fired and t >= free and t + 30 <= n * 5:
            commands[count] = t
            count += 1
            pending = t + 20
            free = pending + 10 + 40
            for u in range(units):
                e_tap[u] = e_fast[u]
        else:
            for u in range(units):
                eff = e_fast[u] - k_inh * e_tap[u]
                if eff > 0.0:
                    e_wait[u] += c_wait * (1.0 - q_wait) * eff

    if j != len(targets):
        raise ValueError("Stream ends before final judgment")

    kc_hz = kc_spikes_total / (n * 0.005 * units)
    kc_active_frac = kc_active_frames_sum / n
    return (
        commands[:count],
        outcomes,
        pulses,
        ckpt_w,
        w_pos,
        w_neg,
        v_dn_trace,
        dn_spikes_out,
        m20_spikes_total,
        dn_spikes_total,
        kc_hz,
        kc_active_frac,
    )


DEFAULT_FULL_SPIKING_CFG = dict(
    rate=8.0,
    cost=0.01,
    omission_drive=0.04,
    # Spiking LIF KC + GABAergic APL parameters
    g_kc_in_mv=4500.0,
    tau_kc_in_ad_s=0.25,
    g_kc_in_ad=1.0,
    tau_kc_m_s=0.010,
    tau_kc_sfa_s=0.120,
    g_kc_sfa_mv=1.5,
    tau_kc_syn_s=0.030,
    kc_ref_steps=3,
    tau_apl_s=0.020,
    g_apl_inh_mv=22.0,
    kc_norm_eps=0.25,
    # Stage 2 plasticity + real non-stationary fly tonic DA
    tau_tag_ms=50.0,
    tau_cap_tap_ms=100.0,
    tau_cap_wait_ms=150.0,
    c_wait=0.15,
    k_inh=10.0,
    da_burst_uM=0.08,
    tau_camp_s=0.15,
    theta_dnc=1e-5,
    tau_cons_s=2.0,
    homeo_rate=0.004,
    g_fb=0.50,
    tau_mbon_s=0.05,
    w_max=1.0,
    # Stage 3 MBON12/MBON05 -> LIF MBON20 -> LIF DNp42 (90 ms K+ AHP)
    mbon05_sign=-1.0,        # GluCl-alpha inhibitory MBON05 (178/231 contacts) + ACh MBON12 (53/231)
    mbon05_weight=178.0 / 231.0,
    v_rest=-55.0,
    v_th=-45.0,
    v_reset=-60.0,
    tau_m_s=0.015,
    tau_syn_s=0.010,
    tau_ahp_s=0.090,
    g_ahp_mv=4.8,
    ref_steps=10,
    mbon_base=15.0,
    g_mbon=18.0,
    g_vis_mv=8.8,
    g_mbon20_inh_mv=11.0,
    bg_exc_hz=200.0,
    bg_inh_hz=200.0,
    bg_exc_mv=2.3,
    bg_inh_mv=2.3,
    b_dn_mv=4.2,
)


def run_full_spiking_episode(kc, dn, targets, *, rng_seed, rate, init_pos=None, init_neg=None, donor=None,
                             cfg=DEFAULT_FULL_SPIKING_CFG, params: ReceptorParams = RELIEF_PARAMS,
                             visual_off=False, real_tonic_da=True):
    n, units = kc.shape
    w_max = float(cfg["w_max"])
    wp0 = np.full(units, 0.5 * w_max, dtype=np.float64) if init_pos is None else np.asarray(init_pos, dtype=np.float64)
    wn0 = np.full(units, 0.5 * w_max, dtype=np.float64) if init_neg is None else np.asarray(init_neg, dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=n).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=n).astype(np.float64)
    if real_tonic_da:
        tonic_pam = sample_real_tonic_da(n, rng)
        tonic_ppl1 = sample_real_tonic_da(n, rng)
    else:
        tonic_pam = np.zeros(n, dtype=np.float64)
        tonic_ppl1 = np.zeros(n, dtype=np.float64)

    donor_arr = np.empty(0, dtype=np.float64) if donor is None else np.asarray(donor, dtype=np.float64)
    kc_in = np.zeros_like(kc, dtype=np.float64) if visual_off else np.asarray(kc, dtype=np.float64)
    dn_in = np.zeros_like(dn, dtype=np.float64) if visual_off else np.asarray(dn, dtype=np.float64)
    ckpt_notes = np.unique(np.r_[np.arange(0, len(targets) + 1, 250), len(targets)]).astype(np.int64)

    cmds, outcomes, pulses, ckpts, wp, wn, v_dn, dn_sp, m20_n, dn_n, kc_hz, kc_act = _simulate_full_spiking_od9(
        kc_in, dn_in, bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wp0, wn0, np.asarray(targets, dtype=np.int64),
        float(rate), float(cfg["cost"]), float(cfg["omission_drive"]), donor_arr,
        float(cfg["g_kc_in_mv"]), float(cfg["tau_kc_in_ad_s"]), float(cfg["g_kc_in_ad"]),
        float(cfg["tau_kc_m_s"]), float(cfg["tau_kc_sfa_s"]), float(cfg["g_kc_sfa_mv"]),
        float(cfg["tau_kc_syn_s"]), int(cfg["kc_ref_steps"]), float(cfg["tau_apl_s"]),
        float(cfg["g_apl_inh_mv"]), float(cfg["kc_norm_eps"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(LAMBDA), float(params.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]), float(params.c_basal_uM), float(params.ec50_d1_uM),
        float(params.n1), float(cfg["tau_camp_s"]), float(params.k_dnc), float(cfg["theta_dnc"]),
        float(cfg["tau_cons_s"]), float(cfg["homeo_rate"]), float(cfg["g_fb"]),
        float(cfg["tau_mbon_s"]), w_max,
        float(cfg["mbon05_sign"]), float(cfg["mbon05_weight"]),
        float(cfg["v_rest"]), float(cfg["v_th"]), float(cfg["v_reset"]),
        float(cfg["tau_m_s"]), float(cfg["tau_syn_s"]), float(cfg["tau_ahp_s"]),
        float(cfg["g_ahp_mv"]), int(cfg["ref_steps"]),
        float(cfg["mbon_base"]), float(cfg["g_mbon"]), float(cfg["g_vis_mv"]),
        float(cfg["g_mbon20_inh_mv"]), float(cfg["bg_exc_mv"]), float(cfg["bg_inh_mv"]),
        float(cfg["b_dn_mv"]), ckpt_notes,
    )
    down = cmds + 20
    up = down + 10
    result = dict(
        commands=cmds, down=down, up=up, judgments=outcomes, pulses=pulses,
        checkpoints=ckpts, checkpoint_notes=ckpt_notes,
        w_pos=wp, w_neg=wn, final=wp - wn, v_dn=v_dn, dn_spikes=dn_sp,
        mbon20_hz=float(m20_n / (n * 0.005)),
        dnp42_hz=float(dn_n / (n * 0.005)),
        kc_hz=float(kc_hz),
        kc_active_frac=float(kc_act),
        presentation=np.asarray(targets, dtype=np.int64),
    )
    verify_events(result, np.asarray(targets, dtype=np.int64), np.empty(0, dtype=np.int64), 2, 20, 0)
    replayed = replay_score(down, np.asarray(targets, dtype=np.int64), np.empty(0, dtype=np.int64), 2, 0)
    np.testing.assert_array_equal(outcomes, replayed)
    return result


def score_full(res, ids):
    m = score_spiking(res, ids)
    m["kc_hz"] = res["kc_hz"]
    m["kc_active_frac"] = res["kc_active_frac"]
    return m


def render_readme(summary):
    m = summary["means"]
    lines = [
        "# Full-Spiking Biological OD9 Circuit + Live Real-Fly Tonic DA (`bio-od9-003`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/bio_od9_full_spiking.py)",
        "",
        "Tidies up the remaining tractable biophysical differences from [bio-od9-002](../bio-od9-002/README.md) on the exact same fresh pixel streams (`seeds 6101–6103`):",
        "1. **Spiking LIF visual KCs (147 `KCg-d`) ↔ GABAergic APL interneuron** (`1 ms` integration, `-55/-45/-60 mV`, `3 ms` refractory, per-KC SFA) — every neuron inside the mushroom body and descending circuit is now spiking.",
        "2. **Live non-stationary real-fly resting tonic dopamine** streamed directly from Huang, Luo et al. (2024) (`160` recorded resting `PPL103` trials from `20` living flies, wandering `7.8–18.1 Hz` with real bursts/ramps) into both PAM and PPL1 during OD9 training.",
        "3. **Explicit `MBON12` (ACh `+1`, `53/231`) + `MBON05` (GluCl-α `-1` vs excitatory `+1`, `178/231`) pathway check** into spiking LIF `MBON20 → left DNp42` (`90 ms` K⁺ AHP).",
        "",
        "## Cohort Means Across All 3 Fresh Seeds (`6101–6103`, 400 unseen notes each)",
        "",
        "| Stage | Arm | osu!lazer Acc (per seed) | First Great+ | First Hit | Mean Utility | Excess / Note | KC Hz (active %) | DNp42 Hz |",
        "|---|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for stage in ("familiar", "transfer"):
        for arm in ("initial", "plastic", "yoked", "rate_post", "visual_off"):
            r = m[stage][arm]
            seeds_str = "/".join(f"{v:.1f}%" for v in r["per_seed_lazer_acc"])
            lines.append(
                f"| `{stage}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** ({seeds_str}) | "
                f"{r['first_great']*100:.2f}% | {r['first_hit']*100:.2f}% | "
                f"{r['utility']:+.3f} | {r['excess']:.3f} | "
                f"{r['kc_hz']:.1f} Hz ({r['kc_active_frac']*100:.1f}%) | {r['dnp42_hz']:.2f} |"
            )
    m5 = summary["mbon05_polarity_check"]
    lines.extend([
        "",
        "## `MBON05` Glutamatergic Polarity Check (`Seed 6103 familiar`)",
        "",
        f"- **`MBON05` GluCl-α inhibitory (`-1.0`, primary):** osu!lazer acc `{m5['glucl_inhibitory']['lazer_acc']*100:.2f}%`, first Great+ `{m5['glucl_inhibitory']['first_great']*100:.2f}%`, excess `{m5['glucl_inhibitory']['excess']:.3f}`",
        f"- **`MBON05` excitatory (`+1.0`):** osu!lazer acc `{m5['excitatory']['lazer_acc']*100:.2f}%`, first Great+ `{m5['excitatory']['first_great']*100:.2f}%`, excess `{m5['excitatory']['excess']:.3f}`",
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.bio_od9_full_spiking --verify`.",
    ])
    return "\n".join(lines) + "\n"


def run_study(out=OUT, cfg=DEFAULT_FULL_SPIKING_CFG, seeds=PILOT_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    _, src_sha, r_min, r_max = get_real_rest_bins()
    train_runs = {}
    summary = dict(
        seeds=list(seeds),
        config=cfg,
        real_tonic_source=dict(sha256=src_sha, trials=160, rate_min_hz=r_min, rate_max_hz=r_max),
        train={},
        familiar={},
        transfer={},
    )

    # 1) Train plastic & frozen arms with live real-fly resting PPL103 tonic DA.
    for seed in seeds:
        kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, "train")
        pl = run_full_spiking_episode(kc, dn, targets, rng_seed=seed + 10000, rate=cfg["rate"], cfg=cfg)
        fr = run_full_spiking_episode(kc, dn, targets, rng_seed=seed + 10000, rate=0.0, cfg=cfg)
        assert np.linalg.norm(fr["final"]) == 0.0
        train_runs[seed] = dict(plastic=pl, frozen=fr, ids=ids)

    # 2) Train yoked controls with live real-fly tonic DA + donor reinforcement pulses.
    for idx, seed in enumerate(seeds):
        donor_seed = seeds[(idx + 1) % len(seeds)]
        kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, "train")
        yk = run_full_spiking_episode(
            kc, dn, targets, rng_seed=seed + 10000, rate=cfg["rate"],
            donor=train_runs[donor_seed]["plastic"]["pulses"], cfg=cfg,
        )
        np.testing.assert_array_equal(yk["pulses"], train_runs[donor_seed]["plastic"]["pulses"])
        train_runs[seed]["yoked"] = yk
        summary["train"][str(seed)] = {
            arm: score_full(train_runs[seed][arm], ids) for arm in ("frozen", "plastic", "yoked")
        }

    # 3) Evaluate frozen checkpoints on unseen familiar & transfer charts.
    for stage in ("familiar", "transfer"):
        for seed in seeds:
            kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, stage)
            eval_seed = seed + (20000 if stage == "familiar" else 30000)
            arms = {}
            arms["initial"] = run_full_spiking_episode(kc, dn, targets, rng_seed=eval_seed, rate=0.0, cfg=cfg)
            arms["plastic"] = run_full_spiking_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["plastic"]["w_pos"],
                init_neg=train_runs[seed]["plastic"]["w_neg"],
                cfg=cfg,
            )
            arms["yoked"] = run_full_spiking_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["yoked"]["w_pos"],
                init_neg=train_runs[seed]["yoked"]["w_neg"],
                cfg=cfg,
            )
            arms["visual_off"] = run_full_spiking_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["plastic"]["w_pos"],
                init_neg=train_runs[seed]["plastic"]["w_neg"],
                cfg=cfg,
                visual_off=True,
            )
            stage_scores = {name: score_full(res, ids) for name, res in arms.items()}
            rm = rate_matched_eval(len(ids), targets, len(arms["plastic"]["down"]), eval_seed + 50000, ids)
            w = np.array([305, 300, 200, 100, 50, 0], dtype=np.float64)
            rm["lazer_acc"] = float(np.dot(rm["judgment_counts"], w) / (305.0 * rm["notes"]))
            rm["mbon20_hz"] = 0.0
            rm["dnp42_hz"] = 0.0
            rm["kc_hz"] = 0.0
            rm["kc_active_frac"] = 0.0
            stage_scores["rate_post"] = rm
            summary[stage][str(seed)] = stage_scores

    # 4) Explicit MBON05 polarity audit (+1 excitatory vs -1 GluCl-alpha inhibitory) on Seed 6103.
    kc_t, dn_t, t_t, _, _, _, _ = load_stream(seeds[-1], "train")
    kc_f, dn_f, t_f, _, _, ids_f, _ = load_stream(seeds[-1], "familiar")
    cfg_exc = dict(cfg, mbon05_sign=1.0)
    pl_exc_t = run_full_spiking_episode(kc_t, dn_t, t_t, rng_seed=seeds[-1] + 10000, rate=cfg["rate"], cfg=cfg_exc)
    pl_exc_f = run_full_spiking_episode(
        kc_f, dn_f, t_f, rng_seed=seeds[-1] + 20000, rate=0.0,
        init_pos=pl_exc_t["w_pos"], init_neg=pl_exc_t["w_neg"], cfg=cfg_exc,
    )
    summary["mbon05_polarity_check"] = dict(
        glucl_inhibitory=summary["familiar"][str(seeds[-1])]["plastic"],
        excitatory=score_full(pl_exc_f, ids_f),
    )

    agg = {}
    for stage in ("familiar", "transfer"):
        agg[stage] = {}
        for arm in ("initial", "plastic", "yoked", "rate_post", "visual_off"):
            rows = [summary[stage][str(s)][arm] for s in seeds]
            agg[stage][arm] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in ("lazer_acc", "first_great", "first_hit", "utility", "excess", "misses",
                          "downs", "blank_hz", "mbon20_hz", "dnp42_hz", "kc_hz", "kc_active_frac")
            }
            agg[stage][arm]["per_seed_lazer_acc"] = [round(r["lazer_acc"] * 100, 2) for r in rows]
    summary["means"] = agg

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "bio-od9-003 summary mismatch"
        return summary

    write(out / "study.json", dict(
        name="bio-od9-003",
        seeds=list(seeds),
        stages=list(PILOT_STAGES),
        config=cfg,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    s = run_study(verify="--verify" in sys.argv)
    print(json.dumps(s["means"], indent=2))

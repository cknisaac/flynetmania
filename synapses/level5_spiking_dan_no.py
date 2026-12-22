"""Level 5 Upgrade A: Spiking COBA-2C Dopamine Neurons (PPL1/PAM) + Michaelis-Menten dDAT + Nitric Oxide (NO).

Upgrades the Unified Level 5 biological brain (`synapses/level5_unified_bio.py`) by
replacing the external rate/multiplier DAN approximation with real 1 ms spiking
`COBA-2C` `PPL1` and `PAM` dopaminergic neurons, nonlinear saturable `dDAT`
Michaelis-Menten dopamine reuptake, and slow opponent `NOS -> NO -> sGC/cGMP`
co-transmission grounded in FlyWire FAFB v783 and published *Drosophila* physiology:

  1. **Exact FlyWire FAFB v783 DAN Micro-Connectome (`.cache/visual-002/`):**
     - All `323` FlyWire FAFB v783 MB DANs: `16` `PPL1` (`PPL101`–`PPL108` L/R) +
       `307` `PAM` (`PAM01`–`PAM15` L/R) (Dorkenwald et al. 2024; Schlegel et al. 2024),
       pooled in Level 5 into `32` representative spiking `COBA-2C` DANs (`4` cells per
       `PAM`/`PPL1` pool × `4` compartments; `8` active DANs in `global_da`).
     - Exact `MBON17 -> DAN` (`MBON11_L -> PPL101 = 165` syn; Perisse et al. 2016),
       `FBN8 (MBON30/MBON06/SMP178/SMP116) -> DAN` (Eschbach et al. 2020),
       `KCg-d -> DAN` (`479` syn to `PPL103`, `68` to `PPL101`, `68` to `PAM08`;
       Cervantes-Sandoval et al. 2017), `KCab-p -> DAN` (`3,824` syn), and
       direct `DAN <-> DAN` couplings (`PPL101 <-> PPL101 = 209`, `PPL103 <-> PPL103 = 41`,
       `PPL106 <-> PPL106 = 59`, `PPL101 <-> PPL102 = 186/118`, `PPL101 -> PAM07 = 127`).

  2. **Spiking `COBA-2C` DANs + Tonic Resting Firing + Vesicular DA Release:**
     - Real two-compartment `COBA-2C` DANs (`E_exc = 0 mV`, `E_inh = -70 mV`,
       `E_L = -55 mV`, `E_K = -80 mV`, `V_th = -45 mV`, `V_reset = -60 mV`;
       Gouwens & Wilson 2009; Turner et al. 2008; Hige et al. 2015).
     - Resting tonic pacemaking at `~1–3 Hz` (`~2.0 Hz` per cell; Berry et al. 2012;
       Sabandal et al. 2021; cf. state-dependent `PPL103` in Huang & Luo 2024).
     - Tsodyks-Markram presynaptic facilitation + depression (`U_0 = 0.045`,
       `tau_fac = 250 ms`, `tau_rec = 800 ms`; Tsodyks & Markram 1997; Vickrey et al.
       2009 burst-facilitated DA release) driving vesicular DA quanta per spike.

  3. **Michaelis-Menten `dDAT` Reuptake + `fumin` Knockout:**
     - Saturable `dDAT` clearance `dC/dt = -V_max * C / (K_m + C) - k_diff * C`
       with `K_m = 0.25 uM`, `V_max = 0.19 uM/s` (Shin, Copeland & Venton 2020,
       *Analytical Chemistry* 92(21):14398–14405, MB medial tip; heel `K_m = 0.23 uM,
       V_max = 0.12 uM/s`; Vickrey et al. 2009/2013; Makos et al. 2009) and passive
       diffusion `k_diff = 0.05 s^-1` remaining in `fumin` (`dDAT` KO, `V_max = 0`).

  4. **Nitric Oxide (`NOS -> NO -> sGC -> cGMP`) Co-Transmission (Aso et al. 2019):**
     - `NOS` activated by DAN bursts drives slow postsynaptic `sGC -> cGMP`
       accumulation (`tau_cgmp = 18.0 s`, 10–30 s timescale; Aso et al. 2019, *eLife*
       8:e49257), acting opponently to DA on labile `KC -> MBON` weights to promote
       active forgetting and accelerate reversal / memory updating (`NOS` KO retains
       old associations longer and resists reversal).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np

from behavior.core import UTILITY, WINDOWS, judge
from behavior.screens import sha, write
from vision import fafb_audit as fafb
from vision.registration import CACHE
from . import jon_audio
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from .bio_fly_bilateral import (
    DN4_SCALES,
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
    load_bilateral_connectome,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    E_EXC_MV,
    E_INH_MV,
    E_K_MV,
    E_L_MV,
    KC_G_VPN_TO_KC,
    SPIKING_VPN_PARAMS,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .deep_mb_biochem import DAN_GROUPS, DAN_GROUP_IDX, MOLECULAR_PARAMS, NT_SIGN_MAP, _classify_dan_group
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, MBON11_SPECS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from .level5_unified_bio import (
    AB_MBON_POL,
    AB_MBON_TO_DN,
    AB_TAU_CONS_S,
    AB_W_SLOW_MIX,
    COMPARTMENT_PHASE_ARMS,
    CV_X_JOINT,
    DEFAULT_UNIFIED_CFG,
    FBN8_NAMES,
    FBN8_NT_SIGN,
    FBN8_SPECS,
    GLOBAL_PHASE_ARMS,
    MBON6_AB_SPECS,
    MBON17_NAMES,
    MBON17_NT_SIGN,
    COBA_VNC_PARAMS,
    _aggregate_phase_arms,
    coba_vnc_premotor_step_1ms,
    init_coba_vnc_state,
    load_unified_connectome,
    pack_coba_vnc_coeffs,
    unified_423kc_dpm_apl_step_1ms,
    unified_fbn8_step_1ms,
    unified_lal_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import verify_switch_events

OUT = Path("results/level5-spiking-dan-no-001")
DAN_NPZ = OUT / "dan_micro_connectome.npz"
N_DAN_PER_POOL = 4  # 323-DAN FlyWire micro-connectome pooled into 32 representative spiking COBA-2C DANs (4/pool x 2 valences x 4 compartments; 8 in global_da)

# ---------------------------------------------------------------------------
# Published Drosophila DAN + dDAT + NO Biophysical Parameters
# ---------------------------------------------------------------------------

DAN_NO_PARAMS = dict(
    # Spiking COBA-2C DAN membrane physiology (Gouwens & Wilson 2009; Hige et al. 2015)
    n_dan_per_pool=N_DAN_PER_POOL,
    dg_ahp_dan_ns=0.25,      # K+ AHP increment per DAN spike (allows ~60-90 Hz phasic bursts)
    dan_ref_steps=5,         # 5 ms absolute refractory period
    g_pace_dan_ns=0.56,      # Intrinsic tonic pacemaking -> ~2.0 Hz (1-3 Hz; Berry et al. 2012)
    dan_bg_exc_hz=150.0,     # Balanced central-brain synaptic background onto DAN dendrites
    dan_bg_inh_hz=150.0,
    g_dan_bg_ns=0.06,
    tau_dan_syn_ms=10.0,
    # Phasic US reinforcement & FlyWire DAN synaptic couplings (nS)
    tau_us_ms=65.0,          # US reinforcement synaptic volley decay (ms; Huang & Luo 2024 burst)
    g_us_exc_ns=7.5,         # US excitatory drive onto PAM/PPL1 dendrites per unit |net_score|
    g_m11_to_ppl1_ns=0.28,   # Direct 165-syn GABAergic MBON11_L -> PPL101 inhibition
    g_m17_to_dan_ns=0.10,    # Direct MBON17 -> DAN conductance scale
    g_fbn_to_dan_ns=0.20,    # 2-hop FBN8 -> DAN conductance scale (Eschbach et al. 2020)
    g_kc_to_dan_ns=0.08,     # Direct KCg-d / KCab-p -> DAN ACh drive (Cervantes-Sandoval 2017)
    g_dan_to_dan_ns=0.25,    # FlyWire DAN<->DAN Dop2R inhibitory autoreceptor/lateral coupling
    # Tsodyks-Markram vesicular DA release (Tsodyks & Markram 1997; Vickrey et al. 2009)
    da_u0=0.045,             # Low resting release prob at 2 Hz tonic firing
    tau_da_fac_ms=250.0,     # Ca2+-dependent facilitation during phasic DAN bursts
    tau_da_rec_ms=800.0,     # Vesicle pool recovery time constant
    gamma_da_max_uM=0.068,   # Max vesicular quanta per spike (facilitated burst ~0.3-0.5 uM)
    # Michaelis-Menten dDAT clearance (Shin, Copeland & Venton 2020 Analytical Chemistry 92(21):14398-14405; Vickrey et al. 2009)
    ddat_km_uM=0.25,         # Shin, Copeland & Venton (2020) MB medial tip Km = 0.25 uM (heel = 0.23 uM)
    ddat_vmax_uM_s=0.19,     # Shin, Copeland & Venton (2020) MB medial tip Vmax = 0.19 uM/s (heel = 0.12)
    ddat_k_diff_s=0.05,      # Residual passive diffusion/clearance in fumin dDAT KO
    ddat_scale=1.0,          # 1.0 = WT dDAT; 0.0 = fumin dDAT KO
    # Nitric Oxide (NOS -> NO -> sGC -> cGMP) co-transmission (Aso et al. 2019 eLife)
    nos_scale=1.0,           # 1.0 = WT NOS; 0.0 = NOS knockout
    tau_nos_s=1.5,           # Ca2+-activated NOS rise/decay time constant (s)
    k_no_half_hz=12.0,       # DAN firing rate above rest for half-maximal NOS/sGC drive
    tau_cgmp_s=18.0,         # Slow postsynaptic sGC -> cGMP timescale (~10-30 s; Aso et al. 2019)
    k_no_opp=0.09,           # Slow opponent NO/cGMP updating rate on labile KC->MBON weights
    no_ab_scale=0.20,        # Lower NO turnover in alpha/beta slow LTM vs gamma lobe
)

DEFAULT_SPIKING_DAN_CFG = dict(
    DEFAULT_UNIFIED_CFG,
    **DAN_NO_PARAMS,
    use_spiking_dan=True,
)


# ---------------------------------------------------------------------------
# 1. Extract Exact FlyWire FAFB v783 DAN Micro-Connectome
# ---------------------------------------------------------------------------

def extract_dan_micro_connectome(cache: Path = CACHE, save_path: Path | None = DAN_NPZ):
    """Extract & verify exact FlyWire FAFB v783 DAN counts and MBON/FBN/KC/DAN <-> PPL1/PAM edges."""
    cache = Path(cache)
    uconn = load_unified_connectome(cache=cache)
    neurons = fafb.annotations(cache)

    kcgd_idx = {int(r): i for i, r in enumerate(uconn["kcgd_ids"])}
    kcabp_idx = {int(r): i for i, r in enumerate(uconn["kcabp_ids"])}

    m17_specs = list(MBON11_SPECS) + [(nm, rids, nt, sgn) for nm, rids, nt, sgn, _dn in MBON6_AB_SPECS]
    m17_idx: dict[int, int] = {}
    for i, (_nm, rids, _nt, _sgn) in enumerate(m17_specs):
        for r in rids:
            m17_idx[int(r)] = i
    fbn8_idx = {int(rid): i for i, (_nm, rid, _sd, _nt, _sgn, _sh) in enumerate(FBN8_SPECS)}

    dan_root_to_grp: dict[int, int] = {}
    dan_root_meta: dict[int, tuple[str, str, str]] = {}
    ct_counts = Counter()
    ppl1_subtypes = sorted({f"PPL1{i:02d}" for i in range(1, 9)})
    ppl1_sub_idx = {ct: i for i, ct in enumerate(ppl1_subtypes)}
    n_ppl1 = 0
    n_pam = 0

    for r_str, (ct, sd, nt, _sc) in neurons.items():
        g = _classify_dan_group(ct)
        if g >= 0:
            rid = int(r_str)
            dan_root_to_grp[rid] = g
            dan_root_meta[rid] = (ct, sd, nt)
            ct_counts[(ct, sd)] += 1
            if ct.startswith("PPL1"):
                n_ppl1 += 1
            else:
                n_pam += 1

    raw = fafb.verified(
        cache / "connections_princeton.csv.gz",
        fafb.ROOT + "connections_princeton.csv.gz",
        fafb.FILTERED_SHA,
    )

    n_dan_grp = len(DAN_GROUPS)
    dan_to_dan = np.zeros((n_dan_grp, n_dan_grp), dtype=np.int32)
    ppl1_to_ppl1 = np.zeros((len(ppl1_subtypes), len(ppl1_subtypes)), dtype=np.int32)
    dan_to_kcgd = np.zeros((n_dan_grp, 295), dtype=np.int32)
    dan_to_kcabp = np.zeros((n_dan_grp, 128), dtype=np.int32)
    dan_to_m17 = np.zeros((n_dan_grp, 17), dtype=np.int32)
    dan_to_fbn8 = np.zeros((n_dan_grp, 8), dtype=np.int32)

    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        if next(stream).strip() != b"pre_root_id,post_root_id,neuropil,syn_count,nt_type":
            raise ValueError("Unexpected FlyWire v783 schema")
        for line in stream:
            pre_b, post_b, _npil, count_b, _nt = line.split(b",")
            pre = int(pre_b)
            post = int(post_b)
            syn = int(count_b)
            pg = dan_root_to_grp.get(pre, -1)
            qg = dan_root_to_grp.get(post, -1)
            if pg >= 0 and qg >= 0:
                dan_to_dan[pg, qg] += syn
                c1 = dan_root_meta[pre][0]
                c2 = dan_root_meta[post][0]
                if c1 in ppl1_sub_idx and c2 in ppl1_sub_idx:
                    ppl1_to_ppl1[ppl1_sub_idx[c1], ppl1_sub_idx[c2]] += syn
            if pg >= 0:
                if post in kcgd_idx:
                    dan_to_kcgd[pg, kcgd_idx[post]] += syn
                if post in kcabp_idx:
                    dan_to_kcabp[pg, kcabp_idx[post]] += syn
                if post in m17_idx:
                    dan_to_m17[pg, m17_idx[post]] += syn
                if post in fbn8_idx:
                    dan_to_fbn8[pg, fbn8_idx[post]] += syn

    # Build normalized signed couplings into PAM & PPL1 pools
    m17_to_dan_direct = uconn["m17_to_dan_direct"]
    m17_to_ppl1_signed = np.zeros(17, dtype=np.float64)
    m17_to_pam_signed = np.zeros(17, dtype=np.float64)
    for m in range(17):
        syn_ppl1 = float(m17_to_dan_direct[m, 0] + m17_to_dan_direct[m, 1] + 0.5 * m17_to_dan_direct[m, 5])
        syn_pam = float(m17_to_dan_direct[m, 2] + m17_to_dan_direct[m, 3] + m17_to_dan_direct[m, 4] + 0.25 * m17_to_dan_direct[m, 6])
        if syn_ppl1 > 0.0:
            m17_to_ppl1_signed[m] = MBON17_NT_SIGN[m] * math.sqrt(syn_ppl1 / 100.0)
        if syn_pam > 0.0:
            m17_to_pam_signed[m] = MBON17_NT_SIGN[m] * math.sqrt(syn_pam / 100.0)

    # Extract specific subtype sums for audit
    subtype_summary = {
        f"{ct}_{sd}": int(cnt) for (ct, sd), cnt in sorted(ct_counts.items())
    }
    data = dict(
        n_ppl1=np.int64(n_ppl1),
        n_pam=np.int64(n_pam),
        n_dan_total=np.int64(n_ppl1 + n_pam),
        dan_groups=np.asarray(DAN_GROUPS),
        ppl1_subtypes=np.asarray(ppl1_subtypes),
        dan_to_dan=dan_to_dan,
        ppl1_to_ppl1=ppl1_to_ppl1,
        dan_to_kcgd=dan_to_kcgd,
        dan_to_kcabp=dan_to_kcabp,
        dan_to_m17=dan_to_m17,
        dan_to_fbn8=dan_to_fbn8,
        m17_to_dan_direct=m17_to_dan_direct,
        m17_to_ppl1_signed=np.ascontiguousarray(m17_to_ppl1_signed, dtype=np.float64),
        m17_to_pam_signed=np.ascontiguousarray(m17_to_pam_signed, dtype=np.float64),
        fbn8_to_dan=uconn["fbn8_to_dan"],
        fbn8_to_dan_signed=uconn["fbn8_to_dan_signed"],
        kcgd_to_dan=uconn["kcgd_to_dan"],
        kcabp_to_dan=uconn["kcabp_to_dan"],
        kcgd_to_dan_w=uconn["kcgd_to_dan_w"],
        kcabp_to_dan_w=uconn["kcabp_to_dan_w"],
        mbon11_to_ppl101_lr=uconn["mbon11_to_ppl101_lr"],
        subtype_summary_json=np.asarray(json.dumps(subtype_summary)),
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **data)
    return data


def load_dan_micro_connectome(path: Path = DAN_NPZ, cache: Path = CACHE):
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return extract_dan_micro_connectome(cache=cache, save_path=path)


def summarize_dan_micro_connectome(dconn) -> dict:
    dnames = [str(x) for x in dconn["dan_groups"]]
    pnames = [str(x) for x in dconn["ppl1_subtypes"]]
    d2d = dconn["dan_to_dan"]
    p2p = dconn["ppl1_to_ppl1"]
    return dict(
        n_ppl1=int(dconn["n_ppl1"]),
        n_pam=int(dconn["n_pam"]),
        n_dan_total=int(dconn["n_dan_total"]),
        mbon11_to_ppl101_syn=int(dconn["m17_to_dan_direct"][0, 0]),
        mbon17_to_dan_total_syn=int(dconn["m17_to_dan_direct"].sum()),
        fbn8_to_dan_total_syn=int(dconn["fbn8_to_dan"].sum()),
        kcgd_to_dan_syn={dnames[d]: int(dconn["kcgd_to_dan"][:, d].sum()) for d in range(len(dnames))},
        kcabp_to_dan_syn={dnames[d]: int(dconn["kcabp_to_dan"][:, d].sum()) for d in range(len(dnames))},
        dan_to_dan_total_syn=int(d2d.sum()),
        ppl101_self_syn=int(p2p[pnames.index("PPL101"), pnames.index("PPL101")]),
        ppl103_self_syn=int(p2p[pnames.index("PPL103"), pnames.index("PPL103")]),
        ppl106_self_syn=int(p2p[pnames.index("PPL106"), pnames.index("PPL106")]),
        ppl101_to_ppl102_syn=int(p2p[pnames.index("PPL101"), pnames.index("PPL102")]),
        ppl102_to_ppl101_syn=int(p2p[pnames.index("PPL102"), pnames.index("PPL101")]),
        ppl101_to_pam_other_syn=int(d2d[0, 6]),
        dan_to_kcgd_total_syn=int(dconn["dan_to_kcgd"].sum()),
        dan_to_kcabp_total_syn=int(dconn["dan_to_kcabp"].sum()),
        dan_to_m17_total_syn=int(dconn["dan_to_m17"].sum()),
        dan_to_fbn8_total_syn=int(dconn["dan_to_fbn8"].sum()),
    )


# ---------------------------------------------------------------------------
# 2. Spiking COBA-2C DAN Pool + dDAT Michaelis-Menten + NO/cGMP Primitives
# ---------------------------------------------------------------------------

@njit(cache=True)
def dan_ddat_mm_step_1ms(
    c_da,
    sp_count,
    u_ves,
    x_ves,
    u0,
    q_fac_1ms,
    q_rec_1ms,
    gamma_max_uM,
    ddat_scale,
    ddat_vmax_uM_s,
    ddat_km_uM,
    ddat_k_diff_s,
):
    """Advance extracellular [DA] by 1 ms under Tsodyks-Markram release + Michaelis-Menten dDAT."""
    # Note: facilitation/recovery is tracked per neuron in pool or at pool level;
    # here u_ves, x_ves are pool-effective if passed scalar, or per-spike applied externally.
    c_next = c_da + sp_count
    denom = 1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_next) + ddat_k_diff_s)
    return c_next / denom


@njit(cache=True)
def _run_open_loop_dan_probe(
    n_ms,
    g_us_ext,
    s_m11_ext,
    fbn_mod_ext,
    bg_exc_1ms,
    bg_inh_1ms,
    n_per_pool,
    g_pace_ns,
    g_bg_ns,
    g_m11_ns,
    g_fbn_ns,
    g_dan_dan_ns,
    q_syn,
    dan_coeffs,
    u0,
    tau_fac_ms,
    tau_rec_ms,
    gamma_max_uM,
    ddat_scale,
    vmax_uM_s,
    km_uM,
    k_diff_s,
    c_init,
):
    """Open-loop 1 ms probe of spiking COBA-2C DAN pool + vesicular STP + dDAT Michaelis-Menten."""
    vd = np.full(n_per_pool, dan_coeffs[CC_E_L], dtype=np.float64)
    vs = np.full(n_per_pool, dan_coeffs[CC_E_L], dtype=np.float64)
    ahp = np.zeros(n_per_pool, dtype=np.float64)
    ref = np.zeros(n_per_pool, dtype=np.int32)
    ge_bg = np.zeros(n_per_pool, dtype=np.float64)
    gi_bg = np.zeros(n_per_pool, dtype=np.float64)
    u_ves = np.full(n_per_pool, u0, dtype=np.float64)
    x_ves = np.ones(n_per_pool, dtype=np.float64)

    q_fac = math.exp(-1.0 / tau_fac_ms)
    q_rec = math.exp(-1.0 / tau_rec_ms)
    s_self = 0.0
    c_da = c_init

    sp_1ms = np.zeros(n_ms, dtype=np.int64)
    da_1ms = np.zeros(n_ms, dtype=np.float64)
    v_min = 0.0
    v_max = -100.0

    for t in range(n_ms):
        f_mod = fbn_mod_ext[t]
        ge_syn = g_pace_ns + g_us_ext[t] + (g_fbn_ns * f_mod if f_mod > 0.0 else 0.0)
        gi_syn = g_m11_ns * s_m11_ext[t] + (g_fbn_ns * (-f_mod) if f_mod < 0.0 else 0.0) + g_dan_dan_ns * s_self

        sp_t = 0
        da_rel = 0.0
        for i in range(n_per_pool):
            ge_bg[i] = q_syn * ge_bg[i] + g_bg_ns * bg_exc_1ms[t, i]
            gi_bg[i] = q_syn * gi_bg[i] + g_bg_ns * bg_inh_1ms[t, i]
            u_ves[i] = u0 + q_fac * (u_ves[i] - u0)
            x_ves[i] = 1.0 - q_rec * (1.0 - x_ves[i])
            vd[i], vs[i], ahp[i], ref[i], sp = coba_2c_step_1ms(
                vd[i], vs[i], ahp[i], ref[i],
                ge_syn + ge_bg[i], gi_syn + gi_bg[i], 0.0, 0.0, dan_coeffs,
            )
            if vd[i] < v_min: v_min = vd[i]
            if vs[i] < v_min: v_min = vs[i]
            if vd[i] > v_max: v_max = vd[i]
            if vs[i] > v_max: v_max = vs[i]
            if sp:
                sp_t += 1
                u_ves[i] = u_ves[i] + u0 * (1.0 - u_ves[i])
                rel = u_ves[i] * x_ves[i]
                x_ves[i] *= (1.0 - u_ves[i])
                da_rel += gamma_max_uM * rel

        s_self = q_syn * s_self + float(sp_t) / float(n_per_pool)
        c_da = (c_da + da_rel) / (1.0 + 0.001 * (ddat_scale * vmax_uM_s / (km_uM + c_da + da_rel) + k_diff_s))
        sp_1ms[t] = sp_t
        da_1ms[t] = c_da

    return sp_1ms, da_1ms, v_min, v_max


@njit(cache=True)
def _run_open_loop_no_reversal_probe(
    n_steps,
    dt_s,
    kc_act,
    pam_burst,
    ppl1_burst,
    nos_scale,
    tau_nos_s,
    k_no_half_hz,
    tau_cgmp_s,
    k_no_opp,
):
    """Open-loop test of NO co-transmission: retention decay & reversal learning speed (WT vs NOS-KO)."""
    q_nos = math.exp(-dt_s / tau_nos_s)
    q_cgmp = math.exp(-dt_s / tau_cgmp_s)
    q_da = math.exp(-dt_s * 0.76)  # ~1.3 s clearance
    q_camp = math.exp(-dt_s / 0.35)

    # Steady-state resting 2 Hz DAN baseline
    r_rest = 2.0
    nos_p = r_rest
    nos_n = r_rest
    cgmp_0 = 2.0 / (k_no_half_hz + 2.0)  # basal cGMP reference (~0 with excess above 2 Hz)
    cgmp_0 = 0.0
    cgmp_p = 0.0
    cgmp_n = 0.0
    c_p = 0.05
    c_n = 0.05
    camp_p = 0.0
    camp_n = 0.0

    wp = 0.5
    wn = 0.5
    wp_hist = np.empty(n_steps, dtype=np.float64)
    wn_hist = np.empty(n_steps, dtype=np.float64)
    cgmp_p_hist = np.empty(n_steps, dtype=np.float64)
    cgmp_n_hist = np.empty(n_steps, dtype=np.float64)

    for t in range(n_steps):
        rp = r_rest + pam_burst[t]
        rn = r_rest + ppl1_burst[t]
        c_p = c_p * q_da + 0.005 * pam_burst[t] * dt_s
        c_n = c_n * q_da + 0.005 * ppl1_burst[t] * dt_s

        # NOS -> sGC -> cGMP slow opponent trace (Aso et al. 2019)
        nos_p = q_nos * nos_p + (1.0 - q_nos) * rp
        nos_n = q_nos * nos_n + (1.0 - q_nos) * rn
        exc_p = nos_p - r_rest
        if exc_p < 0.0: exc_p = 0.0
        exc_n = nos_n - r_rest
        if exc_n < 0.0: exc_n = 0.0
        act_p = exc_p / (k_no_half_hz + exc_p)
        act_n = exc_n / (k_no_half_hz + exc_n)
        cgmp_p = q_cgmp * cgmp_p + (1.0 - q_cgmp) * act_p
        cgmp_n = q_cgmp * cgmp_n + (1.0 - q_cgmp) * act_n

        g1p = (c_p * c_p) / (c_p * c_p + 0.61 * 0.61)
        g1n = (c_n * c_n) / (c_n * c_n + 0.61 * 0.61)
        camp_p = q_camp * camp_p + (1.0 - q_camp) * (1.5 * kc_act[t] * g1p)
        camp_n = q_camp * camp_n + (1.0 - q_camp) * (1.5 * kc_act[t] * g1n)

        pka_p = camp_p - 0.0025
        if pka_p < 0.0: pka_p = 0.0
        pka_n = camp_n - 0.0025
        if pka_n < 0.0: pka_n = 0.0

        # DA-driven acquisition + NO-driven slow opponent reversal/forgetting
        no_g = nos_scale * (0.25 + 0.75 * kc_act[t])
        dp = (10.0 * pka_p * (1.0 - wp) - 10.0 * pka_n * wp) * dt_s
        dn = (10.0 * pka_n * (1.0 - wn) - 10.0 * pka_p * wn) * dt_s
        dp += k_no_opp * no_g * (cgmp_n * (1.0 - wp) - cgmp_p * wp) * dt_s
        dn += k_no_opp * no_g * (cgmp_p * (1.0 - wn) - cgmp_n * wn) * dt_s

        wp = min(1.0, max(0.0, wp + dp))
        wn = min(1.0, max(0.0, wn + dn))
        wp_hist[t] = wp
        wn_hist[t] = wn
        cgmp_p_hist[t] = cgmp_p
        cgmp_n_hist[t] = cgmp_n

    return wp_hist, wn_hist, cgmp_p_hist, cgmp_n_hist


# ---------------------------------------------------------------------------
# 3. Open-Loop Biophysical Verification Gates
# ---------------------------------------------------------------------------

def verify_dan_no_gates(dconn=None, cfg=DEFAULT_SPIKING_DAN_CFG) -> dict:
    """Verify open-loop biophysical gates for Spiking COBA-2C DANs, dDAT MM, NO, and silence."""
    if dconn is None:
        dconn = load_dan_micro_connectome()
    dan_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS,
        dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]),
        ref_steps=int(cfg["dan_ref_steps"]),
    )
    n_pool = int(cfg["n_dan_per_pool"])
    q_syn = math.exp(-1.0 / float(cfg["tau_dan_syn_ms"]))

    # Gate A1: Spiking COBA-2C DAN resting tonic firing (~1-3 Hz) + phasic US/FBN response + MBON11 suppression
    n_ms = 12000
    rng = np.random.default_rng(7201)
    bg_e = rng.poisson(float(cfg["dan_bg_exc_hz"]) * 0.001, size=(n_ms, n_pool)).astype(np.float64)
    bg_i = rng.poisson(float(cfg["dan_bg_inh_hz"]) * 0.001, size=(n_ms, n_pool)).astype(np.float64)
    g_us = np.zeros(n_ms, dtype=np.float64)
    q_us = math.exp(-1.0 / float(cfg["tau_us_ms"]))
    for t in range(6000, 6500):
        val = float(cfg["g_us_exc_ns"]) * (q_us ** (t - 6000))
        g_us[t] = val
    s_m11 = np.zeros(n_ms, dtype=np.float64)
    fbn_m = np.zeros(n_ms, dtype=np.float64)

    sp_wt, da_wt, vmin_a, vmax_a = _run_open_loop_dan_probe(
        n_ms, g_us, s_m11, fbn_m, bg_e, bg_i, n_pool,
        float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]),
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_dan_to_dan_ns"]), q_syn, dan_coeffs,
        float(cfg["da_u0"]), float(cfg["tau_da_fac_ms"]), float(cfg["tau_da_rec_ms"]),
        float(cfg["gamma_da_max_uM"]), 1.0,
        float(cfg["ddat_vmax_uM_s"]), float(cfg["ddat_km_uM"]), float(cfg["ddat_k_diff_s"]),
        0.045,
    )
    rest_hz = float(sp_wt[1000:6000].sum()) / (5.0 * n_pool)
    burst_hz = float(sp_wt[6000:6150].sum()) / (0.15 * n_pool)

    # Check FBN excitatory & MBON11 inhibitory modulation on the spiking DAN
    fbn_exc = np.zeros(n_ms, dtype=np.float64)
    fbn_exc[6000:6500] = 3.0
    sp_fbn, _, _, _ = _run_open_loop_dan_probe(
        n_ms, np.zeros(n_ms), s_m11, fbn_exc, bg_e, bg_i, n_pool,
        float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]),
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_dan_to_dan_ns"]), q_syn, dan_coeffs,
        float(cfg["da_u0"]), float(cfg["tau_da_fac_ms"]), float(cfg["tau_da_rec_ms"]),
        float(cfg["gamma_da_max_uM"]), 1.0,
        float(cfg["ddat_vmax_uM_s"]), float(cfg["ddat_km_uM"]), float(cfg["ddat_k_diff_s"]),
        0.045,
    )
    fbn_hz = float(sp_fbn[6000:6500].sum()) / (0.5 * n_pool)

    s_m11_on = np.zeros(n_ms, dtype=np.float64)
    s_m11_on[6000:6500] = 0.60
    sp_m11, _, _, _ = _run_open_loop_dan_probe(
        n_ms, g_us, s_m11_on, fbn_m, bg_e, bg_i, n_pool,
        float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]),
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_dan_to_dan_ns"]), q_syn, dan_coeffs,
        float(cfg["da_u0"]), float(cfg["tau_da_fac_ms"]), float(cfg["tau_da_rec_ms"]),
        float(cfg["gamma_da_max_uM"]), 1.0,
        float(cfg["ddat_vmax_uM_s"]), float(cfg["ddat_km_uM"]), float(cfg["ddat_k_diff_s"]),
        0.045,
    )
    burst_m11_hz = float(sp_m11[6000:6150].sum()) / (0.15 * n_pool)

    gate_dan_spiking = bool(
        (1.0 <= rest_hz <= 3.0)
        and (burst_hz >= 25.0)
        and (fbn_hz > 3.0 * rest_hz)
        and (burst_m11_hz < burst_hz)
        and (E_K_MV <= vmin_a <= vmax_a <= E_EXC_MV)
    )

    # Gate A2: Michaelis-Menten dDAT clearance vs fumin (dDAT KO)
    _, da_fumin, _, _ = _run_open_loop_dan_probe(
        n_ms, g_us, s_m11, fbn_m, bg_e, bg_i, n_pool,
        float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]),
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_fbn_to_dan_ns"]),
        float(cfg["g_dan_to_dan_ns"]), q_syn, dan_coeffs,
        float(cfg["da_u0"]), float(cfg["tau_da_fac_ms"]), float(cfg["tau_da_rec_ms"]),
        float(cfg["gamma_da_max_uM"]), 0.0,
        float(cfg["ddat_vmax_uM_s"]), float(cfg["ddat_km_uM"]), float(cfg["ddat_k_diff_s"]),
        0.045,
    )
    wt_rest_da = float(da_wt[2000:6000].mean())
    wt_peak_da = float(da_wt[6000:6500].max())
    wt_post2s_da = float(da_wt[8000])
    fumin_rest_da = float(da_fumin[2000:6000].mean())
    fumin_peak_da = float(da_fumin[6000:6500].max())
    fumin_post2s_da = float(da_fumin[8000])

    wt_idx_pk = 6000 + int(np.argmax(da_wt[6000:6500]))
    wt_half_lvl = wt_rest_da + 0.5 * (wt_peak_da - wt_rest_da)
    wt_below = np.where(da_wt[wt_idx_pk:] <= wt_half_lvl)[0]
    wt_t_half_s = float(wt_below[0] / 1000.0) if len(wt_below) else 99.9

    fm_idx_pk = 6000 + int(np.argmax(da_fumin[6000:6500]))
    fm_half_lvl = fumin_rest_da + 0.5 * (fumin_peak_da - fumin_rest_da)
    fm_below = np.where(da_fumin[fm_idx_pk:] <= fm_half_lvl)[0]
    fm_t_half_s = float(fm_below[0] / 1000.0) if len(fm_below) else 99.9

    gate_ddat_mm = bool(
        (0.02 <= wt_rest_da <= 0.12)
        and (wt_peak_da >= 0.25)
        and (0.3 <= wt_t_half_s <= 2.5)
        and (fumin_post2s_da > 2.0 * wt_post2s_da)
        and (fm_t_half_s > 2.5 * wt_t_half_s)
    )

    # Gate A3: Nitric Oxide (NO -> sGC -> cGMP) active forgetting & reversal updating (WT vs NOS-KO)
    dt_s = 0.01
    # Protocol 1: 3 s appetitive training (t=1..4 s), then 30 s retention (t=4..34 s)
    n_ret = int(round(34.0 / dt_s))
    kc_ret = np.zeros(n_ret, dtype=np.float64)
    pam_ret = np.zeros(n_ret, dtype=np.float64)
    ppl1_ret = np.zeros(n_ret, dtype=np.float64)
    kc_ret[100:400] = 1.0
    pam_ret[110:410] = 80.0
    wp_wt_r, wn_wt_r, cg_wt_r, _ = _run_open_loop_no_reversal_probe(
        n_ret, dt_s, kc_ret, pam_ret, ppl1_ret, float(cfg["nos_scale"]),
        float(cfg["tau_nos_s"]), float(cfg["k_no_half_hz"]),
        float(cfg["tau_cgmp_s"]), float(cfg["k_no_opp"]),
    )
    wp_ko_r, wn_ko_r, _, _ = _run_open_loop_no_reversal_probe(
        n_ret, dt_s, kc_ret, pam_ret, ppl1_ret, 0.0,
        float(cfg["tau_nos_s"]), float(cfg["k_no_half_hz"]),
        float(cfg["tau_cgmp_s"]), float(cfg["k_no_opp"]),
    )
    acq_wt = float(wp_wt_r[420] - wn_wt_r[420])
    acq_ko = float(wp_ko_r[420] - wn_ko_r[420])
    ret30_wt = float(wp_wt_r[-1] - wn_wt_r[-1])
    ret30_ko = float(wp_ko_r[-1] - wn_ko_r[-1])

    # Protocol 2: Appetitive training (t=1..4 s), then contingency reversal with PPL1 (t=6..7.2 s)
    n_rev = int(round(10.0 / dt_s))
    kc_rev = np.zeros(n_rev, dtype=np.float64)
    pam_rev = np.zeros(n_rev, dtype=np.float64)
    ppl1_rev = np.zeros(n_rev, dtype=np.float64)
    kc_rev[100:400] = 1.0
    pam_rev[110:410] = 80.0
    kc_rev[600:720] = 1.0
    ppl1_rev[610:730] = 45.0
    wp_wt_v, wn_wt_v, _, _ = _run_open_loop_no_reversal_probe(
        n_rev, dt_s, kc_rev, pam_rev, ppl1_rev, float(cfg["nos_scale"]),
        float(cfg["tau_nos_s"]), float(cfg["k_no_half_hz"]),
        float(cfg["tau_cgmp_s"]), float(cfg["k_no_opp"]),
    )
    wp_ko_v, wn_ko_v, _, _ = _run_open_loop_no_reversal_probe(
        n_rev, dt_s, kc_rev, pam_rev, ppl1_rev, 0.0,
        float(cfg["tau_nos_s"]), float(cfg["k_no_half_hz"]),
        float(cfg["tau_cgmp_s"]), float(cfg["k_no_opp"]),
    )
    # Post-reversal valence (wp - wn): WT flips / reduces old appetitive bias faster than NOS-KO!
    post_rev_wt = float(wp_wt_v[750] - wn_wt_v[750])
    post_rev_ko = float(wp_ko_v[750] - wn_ko_v[750])

    gate_no_cotrans = bool(
        (acq_wt > 0.30)
        and (acq_ko > 0.30)
        and (ret30_ko > ret30_wt + 0.05)
        and (post_rev_wt < post_rev_ko - 0.025)
        and (float(cg_wt_r.max()) > 0.05)
    )

    # Gate A4: Zero spontaneous presses on 5 s blank & steady stripe with live spiking DANs
    uconn = load_unified_connectome()
    n_fr = 1000
    cfg_silent = dict(cfg, audio_scale=0.0)
    empty_t = [np.empty(0, dtype=np.int64) for _ in range(4)]
    r_blank = run_level5_spiking_dan_episode(
        np.zeros((n_fr, 147), dtype=np.float64),
        np.zeros((n_fr, 148), dtype=np.float64),
        np.zeros((n_fr, 4), dtype=np.float64),
        empty_t, seed=9301, rng_seed=9301, training=False, visual_off=True,
        cfg=cfg_silent, unified_conn=uconn, dan_conn=dconn,
    )
    r_stripe = run_level5_spiking_dan_episode(
        np.full((n_fr, 147), 0.03, dtype=np.float64),
        np.full((n_fr, 148), 0.03, dtype=np.float64),
        np.full((n_fr, 4), 0.01, dtype=np.float64),
        empty_t, seed=9302, rng_seed=9302, training=False,
        cfg=cfg_silent, unified_conn=uconn, dan_conn=dconn,
    )
    blank_downs = int(sum(len(d) for d in r_blank["downs"]))
    stripe_ge05_downs = int(sum(int((d >= 500).sum()) for d in r_stripe["downs"]))
    vmin_s = min(r_blank["v_min_mv"], r_stripe["v_min_mv"])
    vmax_s = max(r_blank["v_max_mv"], r_stripe["v_max_mv"])
    gate_zero_spont = bool(
        (blank_downs == 0)
        and (stripe_ge05_downs == 0)
        and (r_blank["kcgd_hz"] == 0.0)
        and (1.0 <= float(np.mean(r_blank["dan_pam_hz"])) <= 3.0)
        and (1.0 <= float(np.mean(r_blank["dan_ppl1_hz"])) <= 3.0)
        and (E_K_MV <= vmin_s <= vmax_s <= E_EXC_MV)
    )

    gates = dict(
        gate1_spiking_coba2c_dan=gate_dan_spiking,
        gate2_ddat_michaelis_menten=gate_ddat_mm,
        gate3_nitric_oxide_cotrans=gate_no_cotrans,
        gate4_zero_spontaneous=gate_zero_spont,
    )
    details = dict(
        gate1_spiking_coba2c_dan=dict(
            passed=gate_dan_spiking,
            rest_hz=round(rest_hz, 3),
            us_burst_hz=round(burst_hz, 2),
            fbn_exc_hz=round(fbn_hz, 2),
            us_under_mbon11_hz=round(burst_m11_hz, 2),
            v_bounds_mv=[round(float(vmin_a), 3), round(float(vmax_a), 3)],
        ),
        gate2_ddat_michaelis_menten=dict(
            passed=gate_ddat_mm,
            wt_rest_da_uM=round(wt_rest_da, 5),
            wt_peak_da_uM=round(wt_peak_da, 5),
            wt_t_half_s=round(wt_t_half_s, 3),
            wt_post2s_da_uM=round(wt_post2s_da, 5),
            fumin_rest_da_uM=round(fumin_rest_da, 5),
            fumin_peak_da_uM=round(fumin_peak_da, 5),
            fumin_t_half_s=round(fm_t_half_s, 3),
            fumin_post2s_da_uM=round(fumin_post2s_da, 5),
        ),
        gate3_nitric_oxide_cotrans=dict(
            passed=gate_no_cotrans,
            acq_wt=round(acq_wt, 4),
            acq_nos_ko=round(acq_ko, 4),
            retention_30s_wt=round(ret30_wt, 4),
            retention_30s_nos_ko=round(ret30_ko, 4),
            post_reversal_wt=round(post_rev_wt, 4),
            post_reversal_nos_ko=round(post_rev_ko, 4),
            cgmp_peak=round(float(cg_wt_r.max()), 4),
        ),
        gate4_zero_spontaneous=dict(
            passed=gate_zero_spont,
            blank_5s_downs=blank_downs,
            stripe_steady_ge05s_downs=stripe_ge05_downs,
            blank_dan_pam_hz=[round(x, 3) for x in r_blank["dan_pam_hz"]],
            blank_dan_ppl1_hz=[round(x, 3) for x in r_blank["dan_ppl1_hz"]],
            v_bounds_mv=[round(vmin_s, 3), round(vmax_s, 3)],
        ),
    )
    return dict(all_gates_passed=bool(all(gates.values())), gates=gates, details=details)


# ---------------------------------------------------------------------------
# 4. Unified 1 ms Closed-Loop Engine with Spiking COBA-2C DANs + dDAT MM + NO
# ---------------------------------------------------------------------------

@njit(cache=True)
def _simulate_level5_spiking_dan_fly(
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    dend_l, bin_l, dend_r, bin_r, dend_ab, bin_ab,
    # Unified FlyWire v783 micro-connectome arrays
    w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w,
    kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed,
    m17_to_fbn8_signed, fbn8_to_fbn8_signed, fbn8_to_dan_signed,
    kcgd_to_dan_w, kcabp_to_dan_w,
    m17_to_ppl1_signed, m17_to_pam_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    # Noise arrays
    bg_exc_sp, bg_inh_sp, dan_bg_exc_sp, dan_bg_inh_sp,
    # Initial plastic weights & homeostasis
    init_wpfl, init_wnfl, init_wpsl, init_wnsl,
    init_wpfr, init_wnfr, init_wpsr, init_wnsr,
    init_wpfa, init_wnfa, init_wpsa, init_wnsa,
    init_awpfl, init_awnfl, init_awpsl, init_awnsl,
    init_awpfr, init_awnfr, init_awpsr, init_awnsr,
    init_awpfa, init_awnfa, init_awpsa, init_awnsa,
    init_h_l, init_h_r, init_h_ab,
    aud_gains,
    targets_flat, targets_starts,
    is_global_da,
    rate,
    # Packed biophysical coefficients
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs,
    # Stage 1 & deep-MB params
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, tau_aud_ad_s, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, g_vpn_dn_drive_ns, g_vis_dn_ns,
    # Stage 2 molecular & plasticity params
    cost, omission_drive, miss_drive,
    tau_ca_ms, k_ca, tau_cam_prime_ms,
    tau_tag_ms, tau_cap_tap_ms, tau_cap_wait_ms, c_wait, k_inh,
    ec50_d1, n1, tau_d1_des_ms, d1_des_frac,
    ec50_d2, tau_gq_up_s, tau_gq_dn_s,
    k_rut, k_basal_ac, tau_camp_s, k_dunce, theta_pka, dop1r2_homeo_gain,
    k_5ht, dpm_cons_leak, ltm_anchor_rate, ltm_anchor_rate_ab, homeo_rate,
    fbn_dan_scale,
    tau_mbon_s, w_max,
    tau_cons_l, w_slow_l, tau_cons_r, w_slow_r, tau_cons_ab, w_slow_ab,
    # Spiking DAN + dDAT MM + NO params
    n_dan_pool, g_pace_dan_ns, g_dan_bg_ns, tau_dan_syn_ms,
    tau_us_ms, g_us_exc_ns,
    g_m11_to_ppl1_ns, g_m17_to_dan_ns, g_fbn_to_dan_ns, g_kc_to_dan_ns, g_dan_to_dan_ns,
    da_u0, tau_da_fac_ms, tau_da_rec_ms, gamma_da_max_uM,
    ddat_scale, ddat_vmax_uM_s, ddat_km_uM, ddat_k_diff_s,
    nos_scale, tau_nos_s, k_no_half_hz, tau_cgmp_s, k_no_opp, no_ab_scale,
    # Global-DA Mechanism C params
    gda_cd_frames, gda_k_vis_target, gda_tau_rate_s, gda_eta_h_syn,
    gda_h_min, gda_h_max, gda_tau_p_s,
    # Stage 3 COBA-2C conductances
    tau_syn_ms, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    # Stage 4: 100% COBA VNC + NMJ STP + FeCO
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e,
    vnc_coeffs, x_on, x_off, min_rel,
):
    """Unified 100% COBA 1 ms causal bilateral brain with spiking COBA-2C DANs, dDAT MM & NO."""
    n = x_kc_l.shape[0]
    u_l = 147
    u_r = 148
    u_ab = 128
    n_aud = len(aud_gains)
    n_in = lal_w_in_dn.shape[0]
    dt = 0.005
    sub = 5

    wpf_l = init_wpfl.copy() * bin_l
    wnf_l = init_wnfl.copy() * bin_l
    wps_l = init_wpsl.copy() * bin_l
    wns_l = init_wnsl.copy() * bin_l
    wpf_r = init_wpfr.copy() * bin_r
    wnf_r = init_wnfr.copy() * bin_r
    wps_r = init_wpsr.copy() * bin_r
    wns_r = init_wnsr.copy() * bin_r
    wpf_a = init_wpfa.copy() * bin_ab
    wnf_a = init_wnfa.copy() * bin_ab
    wps_a = init_wpsa.copy() * bin_ab
    wns_a = init_wnsa.copy() * bin_ab

    awpf_l = init_awpfl.copy()
    awnf_l = init_awnfl.copy()
    awps_l = init_awpsl.copy()
    awns_l = init_awnsl.copy()
    awpf_r = init_awpfr.copy()
    awnf_r = init_awnfr.copy()
    awps_r = init_awpsr.copy()
    awns_r = init_awnsr.copy()
    awpf_a = init_awpfa.copy()
    awnf_a = init_awnfa.copy()
    awps_a = init_awpsa.copy()
    awns_a = init_awnsa.copy()

    h_l = init_h_l.copy()
    h_r = init_h_r.copy()
    h_ab = init_h_ab.copy()
    w_mid = 0.5 * w_max

    # Stage 1: Spiking VPNs -> 423 COBA KCs + DPM + APL + 24 JO Audio
    q_vad = math.exp(-dt / tau_vpn_ad_s)
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]
    q_ca_1ms = math.exp(-1.0 / tau_ca_ms)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    v_g = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.int32)
    sf_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.int32)
    sf_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64)
    g_drv_a = np.zeros(u_ab, dtype=np.float64)
    buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)
    kc_sp_g = 0
    kc_sp_a = 0
    dpm_5ht_acc_l = 0.0
    dpm_5ht_acc_r = 0.0

    # 24 JO-A/B auditory units
    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)
    aud_sp_tot = 0

    # Direct Spiking VPN -> DN pool
    q_dn_ad = math.exp(-dt / 0.25)
    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)

    # Stage 2: Molecular plasticity + Spiking COBA-2C DANs + dDAT MM + NO/cGMP states
    k_ca2 = k_ca * k_ca
    q_cam = math.exp(-5.0 / tau_cam_prime_ms)
    a_cam_on = 1.0 - math.exp(-5.0 / 10.0)
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_des = math.exp(-5.0 / tau_d1_des_ms)
    q_gq_up = math.exp(-dt / tau_gq_up_s)
    q_gq_dn = math.exp(-dt / tau_gq_dn_s)
    q_camp = math.exp(-k_dunce * dt / tau_camp_s)
    q_nos = math.exp(-dt / tau_nos_s)
    q_cgmp = math.exp(-dt / tau_cgmp_s)

    rcam_g = np.zeros(295, dtype=np.float64)
    rcam_a = np.zeros(u_ab, dtype=np.float64)

    et_l = np.zeros((7, u_l), dtype=np.float64)
    ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

    et_r = np.zeros((4, u_r), dtype=np.float64)
    ew_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64)
    cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64)
    cnw_r = np.zeros((4, u_r), dtype=np.float64)

    et_a = np.zeros((6, u_ab), dtype=np.float64)
    ew_a = np.zeros((6, u_ab), dtype=np.float64)
    cpt_a = np.zeros((6, u_ab), dtype=np.float64)
    cpw_a = np.zeros((6, u_ab), dtype=np.float64)
    cnt_a = np.zeros((6, u_ab), dtype=np.float64)
    cnw_a = np.zeros((6, u_ab), dtype=np.float64)

    aef_l = np.zeros((7, n_aud), dtype=np.float64)
    aet_l = np.zeros((7, n_aud), dtype=np.float64)
    aew_l = np.zeros((7, n_aud), dtype=np.float64)
    acpt_l = np.zeros((7, n_aud), dtype=np.float64)
    acpw_l = np.zeros((7, n_aud), dtype=np.float64)
    acnt_l = np.zeros((7, n_aud), dtype=np.float64)
    acnw_l = np.zeros((7, n_aud), dtype=np.float64)

    aef_r = np.zeros((4, n_aud), dtype=np.float64)
    aet_r = np.zeros((4, n_aud), dtype=np.float64)
    aew_r = np.zeros((4, n_aud), dtype=np.float64)
    acpt_r = np.zeros((4, n_aud), dtype=np.float64)
    acpw_r = np.zeros((4, n_aud), dtype=np.float64)
    acnt_r = np.zeros((4, n_aud), dtype=np.float64)
    acnw_r = np.zeros((4, n_aud), dtype=np.float64)

    aef_a = np.zeros((6, n_aud), dtype=np.float64)
    aet_a = np.zeros((6, n_aud), dtype=np.float64)
    aew_a = np.zeros((6, n_aud), dtype=np.float64)
    acpt_a = np.zeros((6, n_aud), dtype=np.float64)
    acpw_a = np.zeros((6, n_aud), dtype=np.float64)
    acnt_a = np.zeros((6, n_aud), dtype=np.float64)
    acnw_a = np.zeros((6, n_aud), dtype=np.float64)

    # Analytical resting [DA] at 2 Hz/cell under MM dDAT for clean t=0 initialization
    r_rest_hz = 2.0
    q_in_rest = float(n_dan_pool) * r_rest_hz * (gamma_da_max_uM * da_u0)
    lam_lin = (ddat_scale * ddat_vmax_uM_s / ddat_km_uM) + ddat_k_diff_s
    c0_da = q_in_rest / (lam_lin if lam_lin > 1e-6 else 1e-6)
    g1_0 = (c0_da ** n1) / (c0_da ** n1 + ec50_d1 ** n1)
    g2_0 = c0_da / (c0_da + ec50_d2)
    gq_basal = g2_0

    c_pam = np.full(4, c0_da, dtype=np.float64)
    c_ppl1 = np.full(4, c0_da, dtype=np.float64)
    d1_des_pam = np.full(4, g1_0, dtype=np.float64)
    d1_des_ppl1 = np.full(4, g1_0, dtype=np.float64)
    gq_pam = np.full(4, g2_0, dtype=np.float64)
    gq_ppl1 = np.full(4, g2_0, dtype=np.float64)

    # Spiking COBA-2C DAN pool state: 4 compartments x n_dan_pool for PAM & PPL1
    vd_pam = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    vs_pam = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    ahp_pam = np.zeros((4, n_dan_pool), dtype=np.float64)
    ref_pam = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_pam = np.full((4, n_dan_pool), da_u0, dtype=np.float64)
    x_ves_pam = np.ones((4, n_dan_pool), dtype=np.float64)
    ge_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float64)
    gi_bg_pam = np.zeros((4, n_dan_pool), dtype=np.float64)
    s_pam_pool = np.zeros(4, dtype=np.float64)
    g_us_pam = np.zeros(4, dtype=np.float64)
    pam_sp_tot = np.zeros(4, dtype=np.int64)

    vd_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    vs_ppl1 = np.full((4, n_dan_pool), e_l, dtype=np.float64)
    ahp_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64)
    ref_ppl1 = np.zeros((4, n_dan_pool), dtype=np.int32)
    u_ves_ppl1 = np.full((4, n_dan_pool), da_u0, dtype=np.float64)
    x_ves_ppl1 = np.ones((4, n_dan_pool), dtype=np.float64)
    ge_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64)
    gi_bg_ppl1 = np.zeros((4, n_dan_pool), dtype=np.float64)
    s_ppl1_pool = np.zeros(4, dtype=np.float64)
    g_us_ppl1 = np.zeros(4, dtype=np.float64)
    ppl1_sp_tot = np.zeros(4, dtype=np.int64)

    q_dan_syn = math.exp(-1.0 / tau_dan_syn_ms)
    q_us_1ms = math.exp(-1.0 / tau_us_ms)
    q_fac_1ms = math.exp(-1.0 / tau_da_fac_ms)
    q_rec_1ms = math.exp(-1.0 / tau_da_rec_ms)

    # Nitric Oxide (NOS -> NO -> sGC -> cGMP) state
    nos_pam = np.full(4, r_rest_hz, dtype=np.float64)
    nos_ppl1 = np.full(4, r_rest_hz, dtype=np.float64)
    cgmp_pam = np.zeros(4, dtype=np.float64)
    cgmp_ppl1 = np.zeros(4, dtype=np.float64)
    da_pam_acc = 0.0
    da_ppl1_acc = 0.0
    cgmp_acc = 0.0

    # Global-DA Mechanism C state
    q_rate = math.exp(-dt / gda_tau_rate_s)
    alpha_p = 1.0 - math.exp(-dt / gda_tau_p_s)
    r_dn_hz = np.zeros(4, dtype=np.float64)
    r_vis_dn_ema = np.zeros(4, dtype=np.float64)
    p_dn = np.full(4, 0.02, dtype=np.float64)
    any_dn_cd = 0

    # Stage 3: 17 COBA-2C MBONs + 6 dedicated COBA-2C FBNs + 2 Relays + 18 LAL INs + 4 DNs
    q_syn = math.exp(-1.0 / tau_syn_ms)
    vd_mbl = np.full(7, e_l, dtype=np.float64)
    vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64)
    ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64)
    ge_mbl = np.zeros(7, dtype=np.float64)
    gi_mbl = np.zeros(7, dtype=np.float64)
    sp_mbl = np.zeros(7, dtype=np.int64)

    vd_mbr = np.full(4, e_l, dtype=np.float64)
    vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64)
    ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64)
    ge_mbr = np.zeros(4, dtype=np.float64)
    gi_mbr = np.zeros(4, dtype=np.float64)
    sp_mbr = np.zeros(4, dtype=np.int64)

    vd_mbab = np.full(6, e_l, dtype=np.float64)
    vs_mbab = np.full(6, e_l, dtype=np.float64)
    ahp_mbab = np.zeros(6, dtype=np.float64)
    ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float64)
    ge_mbab = np.zeros(6, dtype=np.float64)
    gi_mbab = np.zeros(6, dtype=np.float64)
    sp_mbab = np.zeros(6, dtype=np.int64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float64)
    vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64)
    ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64)
    s_fbn_prev = np.zeros(8, dtype=np.float64)
    s17 = np.zeros(17, dtype=np.float64)
    gsp = np.zeros(4, dtype=np.float64)
    gsn = np.zeros(4, dtype=np.float64)
    gd1p = np.zeros(4, dtype=np.float64)
    gd1n = np.zeros(4, dtype=np.float64)
    d2_boost = np.zeros(4, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)

    vd_m20 = e_l; vs_m20 = e_l; ahp_m20 = 0.0; ref_m20 = 0; s_m20 = 0.0
    vd_lal = e_l; vs_lal = e_l; ahp_lal = 0.0; ref_lal = 0; s_lal = 0.0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)
    dn_sp_tot = np.zeros(4, dtype=np.int64)
    dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l, dtype=np.float64)
    vs_in = np.full(n_in, e_l, dtype=np.float64)
    ahp_in = np.zeros(n_in, dtype=np.float64)
    ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in, dtype=np.float64)
    s_in_prev = np.zeros(n_in, dtype=np.float64)
    s_dn_in = np.zeros(4, dtype=np.float64)
    s_dn_dir = np.zeros(4, dtype=np.float64)
    g_dn_exc_dir = np.zeros(4, dtype=np.float64)
    g_dn_inh_lal = np.zeros(4, dtype=np.float64)
    in_sp_tot = np.zeros(n_in, dtype=np.int64)

    v_min_all = 0.0
    v_max_all = -100.0
    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

        # 1a) Causal onset adaptation for 295 bilateral spiking VPNs
        for u in range(u_l):
            xi = x_kc_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[u]
            gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
        for u in range(u_r):
            idx = u_l + u
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[idx]
            gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

        # 1b) Direct spiking VPN -> DN pool
        csum = 0.0
        for k in range(4):
            rk = dn4_vis[f, k]
            ok = dn_ad[k] - rk
            if ok < 0.0:
                ok = 0.0
            dn_ad[k] = q_dn_ad * dn_ad[k] + (1.0 - q_dn_ad) * rk
            nk = ok / dn4_scales[k]
            if nk > 2.5:
                nk = 2.5
            dn_on[k] = nk
            csum += nk
        cmean = csum * 0.25
        for k in range(4):
            blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
            if is_global_da:
                r_vis_dn_ema[k] = q_rate * r_vis_dn_ema[k] + (1.0 - q_rate) * blend_k
            base_idx = k * 4
            for p in range(4):
                g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

        # 1c) 5 x 1 ms substeps: Spiking VPN -> 423 KCs + DPM + APL & 24 JO Audio
        for s_i in range(sub):
            _, mn_v, mx_v = spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            if mn_v < v_min_all: v_min_all = mn_v
            if mx_v > v_max_all: v_max_all = mx_v
            for u in range(295):
                g_exc_g[u] = g_v2k * s_vpn[u]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    g_drv_a[u] = 0.0
                for j in range(295):
                    svj = s_vpn[j]
                    if svj > 1e-6:
                        sc_j = g_kcabp_drive_ns * svj
                        for u in range(u_ab):
                            g_drv_a[u] += sc_j * w_shared_kc_to_kcabp[j, u]
            sgl, sgr, sal, sar, mn_k, mx_k = unified_423kc_dpm_apl_step_1ms(
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, buf_g, buf_a,
            )
            kc_sp_g += sgl + sgr
            kc_sp_a += sal + sar
            if mn_k < v_min_all: v_min_all = mn_k
            if mx_k > v_max_all: v_max_all = mx_k

            if audio_scale > 0.0:
                ms_idx = f * 5 + s_i
                for ua in range(n_aud):
                    b_idx = ua % 6
                    xa = aud_band_1ms[ms_idx, b_idx]
                    ona = xa - g_aud_ad * ad_aud[ua]
                    ad_aud[ua] = q_aad * ad_aud[ua] + (1.0 - q_aad) * xa
                    gin_aud[ua] = audio_scale * g_aud_drive_ns * aud_gains[ua] * ona if ona > 0.0 else 0.0
                spa, mn_a, mx_a = spiking_vpn_step_1ms(v_aud, r_aud, sf_aud, s_aud, gin_aud, aud_vpn_coeffs)
                aud_sp_tot += spa
                if mn_a < v_min_all: v_min_all = mn_a
                if mx_a > v_max_all: v_max_all = mx_a

        dpm_5ht_acc_l += dpm_5ht[0]
        dpm_5ht_acc_r += dpm_5ht[1]

        # Presynaptic Ca2+/Calmodulin -> CaM-primed AC1
        act_kc_tot = 0
        if rate > 0.0:
            for u in range(295):
                cau = ca_g[u]
                if s_g[u] > 0.05:
                    act_kc_tot += 1
                c2 = cau * cau
                cacam = c2 / (c2 + k_ca2) if cau > 0.0 else 0.0
                if cacam > rcam_g[u]:
                    rcam_g[u] = rcam_g[u] + a_cam_on * (cacam - rcam_g[u])
                else:
                    rcam_g[u] = q_cam * rcam_g[u] + (1.0 - q_cam) * cacam
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    cau = ca_a[u]
                    c2 = cau * cau
                    cacam = c2 / (c2 + k_ca2) if cau > 0.0 else 0.0
                    if cacam > rcam_a[u]:
                        rcam_a[u] = rcam_a[u] + a_cam_on * (cacam - rcam_a[u])
                    else:
                        rcam_a[u] = q_cam * rcam_a[u] + (1.0 - q_cam) * cacam
        kc_vis_active = 1.0 if act_kc_tot >= 4 else 0.0

        # 2) Dendritic conductances onto 17 COBA-2C MBONs
        g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
        if kcabp_scale > 0.0:
            kcabp_m11_exc = g_kcabp_mbon11_ns * (float(s_a.sum()) / 128.0)
        else:
            kcabp_m11_exc = 0.0

        for m in range(7):
            mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = s_g[u] * kc_syn_scale
                    if rate > 0.0:
                        et_l[m, u] *= q_tap
                        ew_l[m, u] *= q_wait
                    if xk > 1e-8 or is_global_da:
                        wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                        wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                        du = dend_l[m, u] * xk
                        mp += wpe * du
                        mn += wne * du
                        du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_l[m, ua] = q_tag * aef_l[m, ua] + (1.0 - q_tag) * xa
                        aet_l[m, ua] *= q_tap
                        aew_l[m, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_l[m, ua] + ws * awps_l[m, ua]
                        awne = (1.0 - ws) * awnf_l[m, ua] + ws * awns_l[m, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = LEFT_MBON_POL[m]
            h_eff = pol * h_l[m] * du_sum if is_global_da else 0.0
            if pol > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
            if m == 0:
                ge_mbl[0] += kcabp_m11_exc
                gi_mbl[0] += g_dpm_m11

        for r in range(4):
            mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = s_g[u_l + u] * kc_syn_scale
                    if rate > 0.0:
                        et_r[r, u] *= q_tap
                        ew_r[r, u] *= q_wait
                    if xk > 1e-8 or is_global_da:
                        wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                        wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                        du = dend_r[r, u] * xk
                        mp += wpe * du
                        mn += wne * du
                        du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_r[r, ua] = q_tag * aef_r[r, ua] + (1.0 - q_tag) * xa
                        aet_r[r, ua] *= q_tap
                        aew_r[r, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_r[r, ua] + ws * awps_r[r, ua]
                        awne = (1.0 - ws) * awnf_r[r, ua] + ws * awns_r[r, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = RIGHT_MBON_POL[r]
            h_eff = pol * h_r[r] * du_sum if is_global_da else 0.0
            if pol > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kc_mbon_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kc_mbon_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)

        for a in range(6):
            mp = 0.0; mn = 0.0; du_sum = 0.0; ws = w_slow_ab[a]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        xk = s_a[u] * kc_syn_scale
                        if rate > 0.0:
                            et_a[a, u] *= q_tap
                            ew_a[a, u] *= q_wait
                        if xk > 1e-8 or is_global_da:
                            wpe = (1.0 - ws) * wpf_a[a, u] + ws * wps_a[a, u]
                            wne = (1.0 - ws) * wnf_a[a, u] + ws * wns_a[a, u]
                            du = dend_ab[a, u] * xk
                            mp += wpe * du
                            mn += wne * du
                            du_sum += du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if rate > 0.0:
                        aef_a[a, ua] = q_tag * aef_a[a, ua] + (1.0 - q_tag) * xa
                        aet_a[a, ua] *= q_tap
                        aew_a[a, ua] *= q_wait
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_a[a, ua] + ws * awps_a[a, ua]
                        awne = (1.0 - ws) * awnf_a[a, ua] + ws * awns_a[a, ua]
                        amp += awpe * xa
                        amn += awne * xa
            pol = AB_MBON_POL[a]
            h_eff = pol * h_ab[a] * du_sum if is_global_da else 0.0
            if pol > 0.0:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mp + g_aud_mbon_exc_ns * amp + (g_kcabp_ab_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbab[a] = g_kcabp_ab_inh_ns * mn + g_aud_mbon_inh_ns * amn + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)
            else:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mn + g_aud_mbon_exc_ns * amn + (g_kcabp_ab_exc_ns * h_eff if h_eff > 0.0 else 0.0)
                gi_mbab[a] = g_kcabp_ab_inh_ns * mp + g_aud_mbon_inh_ns * amp + (g_kcabp_ab_inh_ns * (-h_eff) if h_eff < 0.0 else 0.0)

        for k in range(4):
            dn_fired_f[k] = 0

        # Precompute KC->DAN synaptic drive for this 5 ms frame
        kc_drv_ppl1 = 0.0
        kc_drv_pam = 0.0
        if fbn_dan_scale > 0.0 and g_kc_to_dan_ns > 0.0:
            for u in range(295):
                sgu = s_g[u]
                if sgu > 1e-6:
                    kc_drv_ppl1 += (0.5 * kcgd_to_dan_w[u, 0] + 0.5 * kcgd_to_dan_w[u, 1]) * sgu
                    kc_drv_pam += (0.5 * kcgd_to_dan_w[u, 3] + 0.5 * kcgd_to_dan_w[u, 4]) * sgu
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    sau = s_a[u]
                    if sau > 1e-6:
                        kc_drv_ppl1 += (0.5 * kcabp_to_dan_w[u, 0] + 0.5 * kcabp_to_dan_w[u, 5]) * sau
                        kc_drv_pam += kcabp_to_dan_w[u, 6] * sau
        g_kc_dan_ppl1 = g_kc_to_dan_ns * (kc_drv_ppl1 / (1.0 + kc_drv_ppl1)) if fbn_dan_scale > 0.0 else 0.0
        g_kc_dan_pam = g_kc_to_dan_ns * (kc_drv_pam / (1.0 + kc_drv_pam)) if fbn_dan_scale > 0.0 else 0.0

        sp_pam_f = np.zeros(4, dtype=np.int64)
        sp_ppl1_f = np.zeros(4, dtype=np.int64)

        # 3) 5 x 1 ms substeps: 17 MBONs -> 8 FBNs -> COBA-2C DANs -> Relays -> 18 LAL INs -> 4 DNs -> VNC
        for s_i in range(sub):
            _, mn_vdn, mx_vdn = spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            if mn_vdn < v_min_all: v_min_all = mn_vdn
            if mx_vdn > v_max_all: v_max_all = mx_vdn

            for m in range(7):
                s17[m] = s_mbl[m]
            for r in range(4):
                s17[7 + r] = s_mbr[r]
            for a in range(6):
                s17[11 + a] = s_mbab[a]

            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, m]
                        if w_jm != 0.0:
                            g_x = g_m2m_ns if j < 7 else g_ab_m2m_ns
                            if w_jm > 0.0: ce += g_x * w_jm * sj
                            else: ci += g_x * (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
                    ge_mbl[m] + ce, gi_mbl[m] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbl[m] += 1.0
                    sp_mbl[m] += 1
                if vd_mbl[m] < v_min_all: v_min_all = vd_mbl[m]
                if vs_mbl[m] < v_min_all: v_min_all = vs_mbl[m]
                if vd_mbl[m] > v_max_all: v_max_all = vd_mbl[m]
                if vs_mbl[m] > v_max_all: v_max_all = vs_mbl[m]

            for r in range(4):
                s_mbr[r] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 7 + r]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r],
                    ge_mbr[r] + ce, gi_mbr[r] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbr[r] += 1.0
                    sp_mbr[r] += 1
                if vd_mbr[r] < v_min_all: v_min_all = vd_mbr[r]
                if vs_mbr[r] < v_min_all: v_min_all = vs_mbr[r]
                if vd_mbr[r] > v_max_all: v_max_all = vd_mbr[r]
                if vs_mbr[r] > v_max_all: v_max_all = vs_mbr[r]

            for a in range(6):
                s_mbab[a] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 11 + a]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], sp = coba_2c_step_1ms(
                    vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a],
                    ge_mbab[a] + ce, gi_mbab[a] + ci, 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbab[a] += 1.0
                    sp_mbab[a] += 1
                if vd_mbab[a] < v_min_all: v_min_all = vd_mbab[a]
                if vs_mbab[a] < v_min_all: v_min_all = vs_mbab[a]
                if vd_mbab[a] > v_max_all: v_max_all = vd_mbab[a]
                if vs_mbab[a] > v_max_all: v_max_all = vs_mbab[a]

            # 8 real FlyWire COBA-2C FBN/SMP feedback interneurons
            mn_fb, mx_fb = unified_fbn8_step_1ms(
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
                s_mbl, s_mbr, s_mbab,
                m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
                q_syn, fbn_coba_coeffs, fbn_sp_tot,
            )
            if mn_fb < v_min_all: v_min_all = mn_fb
            if mx_fb > v_max_all: v_max_all = mx_fb

            # Real spiking COBA-2C PAM & PPL1 DANs driven by FlyWire MBON17 + FBN8 + KC + DAN<->DAN + US
            ge_fbn_pam = 0.0; gi_fbn_pam = 0.0
            ge_fbn_ppl1 = 0.0; gi_fbn_ppl1 = 0.0
            g_m11_inh = 0.0
            if fbn_dan_scale > 0.0:
                g_m11_inh = g_m11_to_ppl1_ns * s_mbl[0]
                fbn_pam_raw = 0.0
                fbn_ppl1_raw = 0.0
                for fi in range(8):
                    sf = s_fbn8[fi]
                    if sf > 1e-6:
                        fbn_pam_raw += (fbn8_to_dan_signed[fi, 3] + 0.5 * fbn8_to_dan_signed[fi, 6]) * sf
                        fbn_ppl1_raw += (0.4 * fbn8_to_dan_signed[fi, 0] + 0.4 * fbn8_to_dan_signed[fi, 1] + 0.2 * fbn8_to_dan_signed[fi, 5]) * sf
                # Direct MBON17 -> DAN (excluding MBON11->PPL1 handled above)
                m17_pam_raw = 0.0
                m17_ppl1_raw = 0.0
                for mi in range(1, 17):
                    sm_i = s_mbl[mi] if mi < 7 else (s_mbr[mi - 7] if mi < 11 else s_mbab[mi - 11])
                    if sm_i > 1e-6:
                        m17_pam_raw += m17_to_pam_signed[mi] * sm_i
                        m17_ppl1_raw += m17_to_ppl1_signed[mi] * sm_i
                val_p = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_pam_raw + g_m17_to_dan_ns * m17_pam_raw)
                if val_p > 0.0: ge_fbn_pam = val_p
                else: gi_fbn_pam = -val_p
                val_n = fbn_dan_scale * (g_fbn_to_dan_ns * fbn_ppl1_raw + g_m17_to_dan_ns * m17_ppl1_raw)
                if val_n > 0.0: ge_fbn_ppl1 = val_n
                else: gi_fbn_ppl1 = -val_n

            n_active_pools = 1 if is_global_da else 4
            for k in range(n_active_pools):
                g_us_pam[k] *= q_us_1ms
                g_us_ppl1[k] *= q_us_1ms
                ge_p = g_pace_dan_ns + g_us_pam[k] + g_kc_dan_pam + ge_fbn_pam
                gi_p = gi_fbn_pam + g_dan_to_dan_ns * (0.5 * s_pam_pool[k] + 0.5 * s_ppl1_pool[k])
                ge_n = g_pace_dan_ns + g_us_ppl1[k] + g_kc_dan_ppl1 + ge_fbn_ppl1
                gi_n = g_m11_inh + gi_fbn_ppl1 + g_dan_to_dan_ns * s_ppl1_pool[k]

                sp_pk = 0
                da_rel_p = 0.0
                for i in range(n_dan_pool):
                    idx_bg = k * n_dan_pool + i
                    ge_bg_pam[k, i] = q_dan_syn * ge_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
                    gi_bg_pam[k, i] = q_dan_syn * gi_bg_pam[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
                    u_ves_pam[k, i] = da_u0 + q_fac_1ms * (u_ves_pam[k, i] - da_u0)
                    x_ves_pam[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_pam[k, i])
                    vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i], sp = coba_2c_step_1ms(
                        vd_pam[k, i], vs_pam[k, i], ahp_pam[k, i], ref_pam[k, i],
                        ge_p + ge_bg_pam[k, i], gi_p + gi_bg_pam[k, i], 0.0, 0.0, dan_coba_coeffs,
                    )
                    if vd_pam[k, i] < v_min_all: v_min_all = vd_pam[k, i]
                    if vs_pam[k, i] < v_min_all: v_min_all = vs_pam[k, i]
                    if vd_pam[k, i] > v_max_all: v_max_all = vd_pam[k, i]
                    if vs_pam[k, i] > v_max_all: v_max_all = vs_pam[k, i]
                    if sp:
                        sp_pk += 1
                        u_ves_pam[k, i] = u_ves_pam[k, i] + da_u0 * (1.0 - u_ves_pam[k, i])
                        rel = u_ves_pam[k, i] * x_ves_pam[k, i]
                        x_ves_pam[k, i] *= (1.0 - u_ves_pam[k, i])
                        da_rel_p += gamma_da_max_uM * rel

                sp_nk = 0
                da_rel_n = 0.0
                for i in range(n_dan_pool):
                    idx_bg = (4 + k) * n_dan_pool + i
                    ge_bg_ppl1[k, i] = q_dan_syn * ge_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_exc_sp[f, idx_bg]) / sub
                    gi_bg_ppl1[k, i] = q_dan_syn * gi_bg_ppl1[k, i] + (g_dan_bg_ns * dan_bg_inh_sp[f, idx_bg]) / sub
                    u_ves_ppl1[k, i] = da_u0 + q_fac_1ms * (u_ves_ppl1[k, i] - da_u0)
                    x_ves_ppl1[k, i] = 1.0 - q_rec_1ms * (1.0 - x_ves_ppl1[k, i])
                    vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i], sp = coba_2c_step_1ms(
                        vd_ppl1[k, i], vs_ppl1[k, i], ahp_ppl1[k, i], ref_ppl1[k, i],
                        ge_n + ge_bg_ppl1[k, i], gi_n + gi_bg_ppl1[k, i], 0.0, 0.0, dan_coba_coeffs,
                    )
                    if vd_ppl1[k, i] < v_min_all: v_min_all = vd_ppl1[k, i]
                    if vs_ppl1[k, i] < v_min_all: v_min_all = vs_ppl1[k, i]
                    if vd_ppl1[k, i] > v_max_all: v_max_all = vd_ppl1[k, i]
                    if vs_ppl1[k, i] > v_max_all: v_max_all = vs_ppl1[k, i]
                    if sp:
                        sp_nk += 1
                        u_ves_ppl1[k, i] = u_ves_ppl1[k, i] + da_u0 * (1.0 - u_ves_ppl1[k, i])
                        rel = u_ves_ppl1[k, i] * x_ves_ppl1[k, i]
                        x_ves_ppl1[k, i] *= (1.0 - u_ves_ppl1[k, i])
                        da_rel_n += gamma_da_max_uM * rel

                s_pam_pool[k] = q_dan_syn * s_pam_pool[k] + float(sp_pk) / float(n_dan_pool)
                s_ppl1_pool[k] = q_dan_syn * s_ppl1_pool[k] + float(sp_nk) / float(n_dan_pool)
                pam_sp_tot[k] += sp_pk
                ppl1_sp_tot[k] += sp_nk
                sp_pam_f[k] += sp_pk
                sp_ppl1_f[k] += sp_nk

                # Michaelis-Menten dDAT clearance (1 ms semi-implicit Euler)
                c_pam[k] = (c_pam[k] + da_rel_p) / (
                    1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_pam[k] + da_rel_p) + ddat_k_diff_s)
                )
                c_ppl1[k] = (c_ppl1[k] + da_rel_n) / (
                    1.0 + 0.001 * (ddat_scale * ddat_vmax_uM_s / (ddat_km_uM + c_ppl1[k] + da_rel_n) + ddat_k_diff_s)
                )

            if is_global_da:
                for k in range(1, 4):
                    c_pam[k] = c_pam[0]
                    c_ppl1[k] = c_ppl1[0]

            # 2 COBA-2C Relays
            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_lal += 1.0

            # 18 Real COBA-2C LAL/PS Premotor Interneurons + Direct DNa03<->DNa02
            if enable_lal:
                _, mn_in, mx_in = unified_lal_step_1ms(
                    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                    s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp,
                    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                    lal_coeffs, in_coba_coeffs, g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                )
                if mn_in < v_min_all: v_min_all = mn_in
                if mx_in > v_max_all: v_max_all = mx_in
            else:
                for k in range(4):
                    g_dn_exc_dir[k] = 0.0
                    g_dn_inh_lal[k] = 0.0

            # 4 Real COBA-2C DNs -> 4 100% COBA VNC legs
            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (
                    s_vdn_each[base_idx] + s_vdn_each[base_idx + 1]
                    + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3]
                )
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0] + g_dn_inh_lal[0]
                elif k == 1:
                    ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1]
                    gi_d = s_bgi[1] + g_dn_inh_lal[1]
                elif k == 2:
                    ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2]
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal + g_dn_exc_dir[3]
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3] + g_dn_inh_lal[3]

                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k],
                    ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs,
                )
                dn_prev_sp[k] = sp
                if vd_dn[k] < v_min_all: v_min_all = vd_dn[k]
                if vs_dn[k] < v_min_all: v_min_all = vs_dn[k]
                if vd_dn[k] > v_max_all: v_max_all = vd_dn[k]
                if vs_dn[k] > v_max_all: v_max_all = vs_dn[k]
                if sp:
                    dn_fired_f[k] = 1
                    dn_sp_tot[k] += 1

                _, _, _, _, _, _, mn_v2, mx_v2 = coba_vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
                if mn_v2 < v_min_all: v_min_all = mn_v2
                if mx_v2 > v_max_all: v_max_all = mx_v2
            step_ms += 1

        da_pam_acc += float(c_pam.mean())
        da_ppl1_acc += float(c_ppl1.mean())

        if is_global_da:
            any_dn_now = (dn_fired_f[0] + dn_fired_f[1] + dn_fired_f[2] + dn_fired_f[3]) > 0
            if any_dn_now:
                any_dn_cd = gda_cd_frames
            elif any_dn_cd > 0:
                any_dn_cd -= 1

        # 4) Physical micro-switch polling
        for k in range(4):
            xj = vnc_st[k, CV_X_JOINT]
            new_down_k[k] = 0
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up[k] = t

            if is_global_da:
                a_k = 1.0 if dn_fired_f[k] == 1 else 0.0
                if kc_vis_active > 0.0:
                    p_dn[k] += alpha_p * (a_k - p_dn[k])
                r_dn_hz[k] = q_rate * r_dn_hz[k] + (1.0 - q_rate) * (a_k / dt)

        # 5) Causal DN motor efference copy + OD9 judge + Reinforcement -> DAN US conductance + NO/cGMP
        if rate > 0.0:
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                if dn_fired_f[kd] == 1:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0:
                            et_l[m, u] = rcam_g[u]
                    for ua in range(n_aud):
                        aet_l[m, ua] = aef_l[m, ua]
                elif not is_global_da:
                    for u in range(u_l):
                        if bin_l[m, u] > 0.0:
                            eff = rcam_g[u] - k_inh * et_l[m, u]
                            if eff > 0.0:
                                ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                        if effa > 0.0:
                            aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa
                if is_global_da:
                    rt = gda_k_vis_target * r_vis_dn_ema[kd]
                    hs = h_l[m] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
                    h_l[m] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            for r in range(4):
                if dn_fired_f[r] == 1:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0:
                            et_r[r, u] = rcam_g[u_l + u]
                    for ua in range(n_aud):
                        aet_r[r, ua] = aef_r[r, ua]
                elif not is_global_da:
                    for u in range(u_r):
                        if bin_r[r, u] > 0.0:
                            eff = rcam_g[u_l + u] - k_inh * et_r[r, u]
                            if eff > 0.0:
                                ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
                    for ua in range(n_aud):
                        effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                        if effa > 0.0:
                            aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa
                if is_global_da:
                    rt = gda_k_vis_target * r_vis_dn_ema[r]
                    hs = h_r[r] + gda_eta_h_syn * (rt - r_dn_hz[r]) * dt
                    h_r[r] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            if kcabp_scale > 0.0:
                for a in range(6):
                    kd = AB_MBON_TO_DN[a]
                    if dn_fired_f[kd] == 1:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0:
                                et_a[a, u] = rcam_a[u]
                        for ua in range(n_aud):
                            aet_a[a, ua] = aef_a[a, ua]
                    elif not is_global_da:
                        for u in range(u_ab):
                            if bin_ab[a, u] > 0.0:
                                eff = rcam_a[u] - k_inh * et_a[a, u]
                                if eff > 0.0:
                                    ew_a[a, u] += c_wait * (1.0 - q_wait) * eff
                        for ua in range(n_aud):
                            effa = aef_a[a, ua] - k_inh * aet_a[a, ua]
                            if effa > 0.0:
                                aew_a[a, ua] += c_wait * (1.0 - q_wait) * effa
                    if is_global_da:
                        rt = gda_k_vis_target * r_vis_dn_ema[kd]
                        hs = h_ab[a] + gda_eta_h_syn * (rt - r_dn_hz[kd]) * dt
                        h_ab[a] = gda_h_max if hs > gda_h_max else (gda_h_min if hs < gda_h_min else hs)

            # 6) Environment OD9 judge (strictly outside the fly)
            for k in range(4):
                emitted_k[k] = 0.0
                st = targets_starts[k]
                en = targets_starts[k + 1]
                ev = new_down_k[k] == 1
                if st + j_ptr[k] < en:
                    target = targets_flat[st + j_ptr[k]]
                    if t - target > WINDOWS[4]:
                        outc = 5
                    elif ev:
                        outc = judge(t - target)
                    else:
                        outc = -1
                    if outc >= 0:
                        emitted_k[k] = UTILITY[outc]
                        j_ptr[k] += 1

            # Inject US synaptic conductances into spiking COBA-2C PAM & PPL1 DANs
            if is_global_da:
                any_pos = 0.0; any_neg = 0.0; any_om = 0.0
                for k in range(4):
                    ps = emitted_k[k]
                    ev = new_down_k[k] == 1
                    if ps > 0.0:
                        any_pos += ps
                    elif ps < 0.0:
                        any_neg += (-ps) * miss_drive
                    elif ev:
                        any_om += omission_drive
                if any_pos > 0.0:
                    net_p = any_pos - cost
                    if net_p > 0.0:
                        g_us_pam[0] += g_us_exc_ns * net_p
                neg_s = any_neg + any_om
                if neg_s > 0.0:
                    g_us_ppl1[0] += g_us_exc_ns * neg_s
            else:
                for k in range(4):
                    ev = new_down_k[k] == 1
                    ps = emitted_k[k]
                    if ps != 0.0:
                        scp = ps if ps > 0.0 else ps * miss_drive
                        ns = scp - (cost if ev else 0.0)
                        if ns > 0.0:
                            g_us_pam[k] += g_us_exc_ns * ns
                        elif ns < 0.0:
                            g_us_ppl1[k] += g_us_exc_ns * (-ns)
                    elif ev:
                        g_us_ppl1[k] += g_us_exc_ns * omission_drive

            # Update Nitric Oxide (NOS -> NO -> sGC -> cGMP) per compartment
            n_active_pools = 1 if is_global_da else 4
            for k in range(n_active_pools):
                rp_k = float(sp_pam_f[k]) / (float(n_dan_pool) * dt)
                rn_k = float(sp_ppl1_f[k]) / (float(n_dan_pool) * dt)
                nos_pam[k] = q_nos * nos_pam[k] + (1.0 - q_nos) * rp_k
                nos_ppl1[k] = q_nos * nos_ppl1[k] + (1.0 - q_nos) * rn_k
                ep = nos_pam[k] - r_rest_hz
                if ep < 0.0: ep = 0.0
                en_ = nos_ppl1[k] - r_rest_hz
                if en_ < 0.0: en_ = 0.0
                cgmp_pam[k] = q_cgmp * cgmp_pam[k] + (1.0 - q_cgmp) * (ep / (k_no_half_hz + ep))
                cgmp_ppl1[k] = q_cgmp * cgmp_ppl1[k] + (1.0 - q_cgmp) * (en_ / (k_no_half_hz + en_))
            if is_global_da:
                for k in range(1, 4):
                    cgmp_pam[k] = cgmp_pam[0]
                    cgmp_ppl1[k] = cgmp_ppl1[0]
            cgmp_acc += 0.5 * (float(cgmp_pam.mean()) + float(cgmp_ppl1.mean()))

            # Dop1R1 (Gas phasic) & Dop1R2 (Gaq slow homeostatic recovery)
            for k in range(4):
                cp = c_pam[k]
                cn = c_ppl1[k]
                gp1 = (cp ** n1) / (cp ** n1 + ec50_d1 ** n1) if cp > 0.0 else 0.0
                gn1 = (cn ** n1) / (cn ** n1 + ec50_d1 ** n1) if cn > 0.0 else 0.0
                gd1p[k] = gp1
                gd1n[k] = gn1
                ph_p = gp1 - d1_des_frac * d1_des_pam[k]
                if ph_p < 0.0: ph_p = 0.0
                ph_n = gn1 - d1_des_frac * d1_des_ppl1[k]
                if ph_n < 0.0: ph_n = 0.0
                gsp[k] = ph_p
                gsn[k] = ph_n
                d1_des_pam[k] = q_des * d1_des_pam[k] + (1.0 - q_des) * gp1
                d1_des_ppl1[k] = q_des * d1_des_ppl1[k] + (1.0 - q_des) * gn1

                gp2 = cp / (cp + ec50_d2) if cp > 0.0 else 0.0
                gn2 = cn / (cn + ec50_d2) if cn > 0.0 else 0.0
                q2p = q_gq_up if gp2 > gq_pam[k] else q_gq_dn
                q2n = q_gq_up if gn2 > gq_ppl1[k] else q_gq_dn
                gq_pam[k] = q2p * gq_pam[k] + (1.0 - q2p) * gp2
                gq_ppl1[k] = q2n * gq_ppl1[k] + (1.0 - q2n) * gn2
                exc2 = 0.5 * ((gq_pam[k] - gq_basal) + (gq_ppl1[k] - gq_basal))
                if exc2 < 0.0: exc2 = 0.0
                d2_boost[k] = 1.0 + dop1r2_homeo_gain * exc2

            # DPM 5-HT-gated MTM -> LTM consolidation + NO opponent updating
            ht_l = dpm_5ht[0]
            ht_r = dpm_5ht[1]
            ht_m = 0.5 * (ht_l + ht_r)
            g_5ht_l = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_l / (ht_l + k_5ht) if ht_l > 0.0 else 0.0)
            g_5ht_r = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_r / (ht_r + k_5ht) if ht_r > 0.0 else 0.0)
            g_5ht_m = dpm_cons_leak + (1.0 - dpm_cons_leak) * (ht_m / (ht_m + k_5ht) if ht_m > 0.0 else 0.0)
            anc_g = ltm_anchor_rate * dt
            anc_ab = ltm_anchor_rate_ab * dt
            inv_dnc = 1.0 / (k_dunce if k_dunce > 1e-6 else 1e-6)
            no_dt_g = nos_scale * k_no_opp * dt
            no_dt_ab = nos_scale * no_ab_scale * k_no_opp * dt

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp = gsp[kd]; gn = gsn[kd]
                b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
                h_step = homeo_rate * d2_boost[kd] * dt
                qc = math.exp(-dt * g_5ht_l / tau_cons_l[m])
                pk = p_dn[kd]
                cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    if is_global_da:
                        zk = et_l[m, u] - pk * rcam_g[u]
                        zt = zk if zk > 0.0 else 0.0
                        zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    else:
                        zt = et_l[m, u]
                        zw = ew_l[m, u]
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_l[m, u] - theta_pka; p2 = cpw_l[m, u] - theta_pka
                    p3 = cnt_l[m, u] - theta_pka; p4 = cnw_l[m, u] - theta_pka
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * p1 * wnf_l[m, u] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * wpf_l[m, u] / w_max
                        dn += rate * p2 * (w_max - wnf_l[m, u]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * wpf_l[m, u] / w_max
                        dn += rate * p3 * (w_max - wnf_l[m, u]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * p4 * wnf_l[m, u] / w_max
                    # NO/cGMP opponent updating (Aso et al. 2019)
                    if no_dt_g > 0.0:
                        nog = no_dt_g * (0.25 + 0.75 * rcam_g[u])
                        dp += nog * (cgn * (w_max - wpf_l[m, u]) - cgp * wpf_l[m, u])
                        dn += nog * (cgp * (w_max - wnf_l[m, u]) - cgn * wnf_l[m, u])
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_g * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_g * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp
                    wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn
                    wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]

                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        if is_global_da:
                            zk = aet_l[m, ua] - pk * aef_l[m, ua]
                            zt = zk if zk > 0.0 else 0.0
                            zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = aet_l[m, ua]
                            zw = aew_l[m, ua]
                        acpt_l[m, ua] = q_camp * acpt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_l[m, ua] = q_camp * acpw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_l[m, ua] = q_camp * acnt_l[m, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_l[m, ua] = q_camp * acnw_l[m, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_l[m, ua] - theta_pka; p2 = acpw_l[m, ua] - theta_pka
                        p3 = acnt_l[m, ua] - theta_pka; p4 = acnw_l[m, ua] - theta_pka
                        if p1 > 0.0:
                            dp += rate * p1 * (w_max - awpf_l[m, ua]) / w_max
                            dn -= rate * p1 * awnf_l[m, ua] / w_max
                        if p2 > 0.0:
                            dp -= rate * p2 * awpf_l[m, ua] / w_max
                            dn += rate * p2 * (w_max - awnf_l[m, ua]) / w_max
                        if p3 > 0.0:
                            dp -= rate * p3 * awpf_l[m, ua] / w_max
                            dn += rate * p3 * (w_max - awnf_l[m, ua]) / w_max
                        if p4 > 0.0:
                            dp += rate * p4 * (w_max - awpf_l[m, ua]) / w_max
                            dn -= rate * p4 * awnf_l[m, ua] / w_max
                        dp += h_step * (w_mid - awpf_l[m, ua]) + anc_g * (awps_l[m, ua] - awpf_l[m, ua])
                        dn += h_step * (w_mid - awnf_l[m, ua]) + anc_g * (awns_l[m, ua] - awnf_l[m, ua])
                        wp = awpf_l[m, ua] + dp
                        awpf_l[m, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_l[m, ua] + dn
                        awnf_l[m, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        awps_l[m, ua] = qc * awps_l[m, ua] + (1.0 - qc) * awpf_l[m, ua]
                        awns_l[m, ua] = qc * awns_l[m, ua] + (1.0 - qc) * awnf_l[m, ua]

            for r in range(4):
                gp = gsp[r]; gn = gsn[r]
                b_p = k_basal_ac * gd1p[r]; b_n = k_basal_ac * gd1n[r]
                h_step = homeo_rate * d2_boost[r] * dt
                qc = math.exp(-dt * g_5ht_r / tau_cons_r[r])
                pk = p_dn[r]
                cgp = cgmp_pam[r]; cgn = cgmp_ppl1[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    if is_global_da:
                        zk = et_r[r, u] - pk * rcam_g[u_l + u]
                        zt = zk if zk > 0.0 else 0.0
                        zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                    else:
                        zt = et_r[r, u]
                        zw = ew_r[r, u]
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                    dp = 0.0; dn = 0.0
                    p1 = cpt_r[r, u] - theta_pka; p2 = cpw_r[r, u] - theta_pka
                    p3 = cnt_r[r, u] - theta_pka; p4 = cnw_r[r, u] - theta_pka
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * p1 * wnf_r[r, u] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * wpf_r[r, u] / w_max
                        dn += rate * p2 * (w_max - wnf_r[r, u]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * wpf_r[r, u] / w_max
                        dn += rate * p3 * (w_max - wnf_r[r, u]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * p4 * wnf_r[r, u] / w_max
                    if no_dt_g > 0.0:
                        nog = no_dt_g * (0.25 + 0.75 * rcam_g[u_l + u])
                        dp += nog * (cgn * (w_max - wpf_r[r, u]) - cgp * wpf_r[r, u])
                        dn += nog * (cgp * (w_max - wnf_r[r, u]) - cgn * wnf_r[r, u])
                    dp += h_step * (w_mid - wpf_r[r, u]) + anc_g * (wps_r[r, u] - wpf_r[r, u])
                    dn += h_step * (w_mid - wnf_r[r, u]) + anc_g * (wns_r[r, u] - wnf_r[r, u])
                    wp = wpf_r[r, u] + dp
                    wpf_r[r, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_r[r, u] + dn
                    wnf_r[r, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_r[r, u] = qc * wps_r[r, u] + (1.0 - qc) * wpf_r[r, u]
                    wns_r[r, u] = qc * wns_r[r, u] + (1.0 - qc) * wnf_r[r, u]

                if audio_scale > 0.0:
                    for ua in range(n_aud):
                        if is_global_da:
                            zk = aet_r[r, ua] - pk * aef_r[r, ua]
                            zt = zk if zk > 0.0 else 0.0
                            zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = aet_r[r, ua]
                            zw = aew_r[r, ua]
                        acpt_r[r, ua] = q_camp * acpt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        acpw_r[r, ua] = q_camp * acpw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        acnt_r[r, ua] = q_camp * acnt_r[r, ua] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        acnw_r[r, ua] = q_camp * acnw_r[r, ua] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = acpt_r[r, ua] - theta_pka; p2 = acpw_r[r, ua] - theta_pka
                        p3 = acnt_r[r, ua] - theta_pka; p4 = acnw_r[r, ua] - theta_pka
                        if p1 > 0.0:
                            dp += rate * p1 * (w_max - awpf_r[r, ua]) / w_max
                            dn -= rate * p1 * awnf_r[r, ua] / w_max
                        if p2 > 0.0:
                            dp -= rate * p2 * awpf_r[r, ua] / w_max
                            dn += rate * p2 * (w_max - awnf_r[r, ua]) / w_max
                        if p3 > 0.0:
                            dp -= rate * p3 * awpf_r[r, ua] / w_max
                            dn += rate * p3 * (w_max - awnf_r[r, ua]) / w_max
                        if p4 > 0.0:
                            dp += rate * p4 * (w_max - awpf_r[r, ua]) / w_max
                            dn -= rate * p4 * awnf_r[r, ua] / w_max
                        dp += h_step * (w_mid - awpf_r[r, ua]) + anc_g * (awps_r[r, ua] - awpf_r[r, ua])
                        dn += h_step * (w_mid - awnf_r[r, ua]) + anc_g * (awns_r[r, ua] - awnf_r[r, ua])
                        wp = awpf_r[r, ua] + dp
                        awpf_r[r, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = awnf_r[r, ua] + dn
                        awnf_r[r, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        awps_r[r, ua] = qc * awps_r[r, ua] + (1.0 - qc) * awpf_r[r, ua]
                        awns_r[r, ua] = qc * awns_r[r, ua] + (1.0 - qc) * awnf_r[r, ua]

            if kcabp_scale > 0.0:
                for a in range(6):
                    kd = AB_MBON_TO_DN[a]
                    gp = gsp[kd]; gn = gsn[kd]
                    b_p = k_basal_ac * gd1p[kd]; b_n = k_basal_ac * gd1n[kd]
                    h_step = homeo_rate * d2_boost[kd] * dt
                    qc = math.exp(-dt * g_5ht_m / tau_cons_ab[a])
                    pk = p_dn[kd]
                    cgp = cgmp_pam[kd]; cgn = cgmp_ppl1[kd]
                    for u in range(u_ab):
                        if bin_ab[a, u] <= 0.0:
                            continue
                        if is_global_da:
                            zk = et_a[a, u] - pk * rcam_a[u]
                            zt = zk if zk > 0.0 else 0.0
                            zw = (-zk) if (zk < 0.0 and any_dn_cd > 0) else 0.0
                        else:
                            zt = et_a[a, u]
                            zw = ew_a[a, u]
                        cpt_a[a, u] = q_camp * cpt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gp + b_p) * inv_dnc)
                        cpw_a[a, u] = q_camp * cpw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gp + b_p) * inv_dnc)
                        cnt_a[a, u] = q_camp * cnt_a[a, u] + (1.0 - q_camp) * ((k_rut * zt * gn + b_n) * inv_dnc)
                        cnw_a[a, u] = q_camp * cnw_a[a, u] + (1.0 - q_camp) * ((k_rut * zw * gn + b_n) * inv_dnc)
                        dp = 0.0; dn = 0.0
                        p1 = cpt_a[a, u] - theta_pka; p2 = cpw_a[a, u] - theta_pka
                        p3 = cnt_a[a, u] - theta_pka; p4 = cnw_a[a, u] - theta_pka
                        if p1 > 0.0:
                            dp += rate * p1 * (w_max - wpf_a[a, u]) / w_max
                            dn -= rate * p1 * wnf_a[a, u] / w_max
                        if p2 > 0.0:
                            dp -= rate * p2 * wpf_a[a, u] / w_max
                            dn += rate * p2 * (w_max - wnf_a[a, u]) / w_max
                        if p3 > 0.0:
                            dp -= rate * p3 * wpf_a[a, u] / w_max
                            dn += rate * p3 * (w_max - wnf_a[a, u]) / w_max
                        if p4 > 0.0:
                            dp += rate * p4 * (w_max - wpf_a[a, u]) / w_max
                            dn -= rate * p4 * wnf_a[a, u] / w_max
                        if no_dt_ab > 0.0:
                            nog = no_dt_ab * (0.25 + 0.75 * rcam_a[u])
                            dp += nog * (cgn * (w_max - wpf_a[a, u]) - cgp * wpf_a[a, u])
                            dn += nog * (cgp * (w_max - wnf_a[a, u]) - cgn * wnf_a[a, u])
                        dp += h_step * (w_mid - wpf_a[a, u]) + anc_ab * (wps_a[a, u] - wpf_a[a, u])
                        dn += h_step * (w_mid - wnf_a[a, u]) + anc_ab * (wns_a[a, u] - wnf_a[a, u])
                        wp = wpf_a[a, u] + dp
                        wpf_a[a, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                        wn = wnf_a[a, u] + dn
                        wnf_a[a, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                        wps_a[a, u] = qc * wps_a[a, u] + (1.0 - qc) * wpf_a[a, u]
                        wns_a[a, u] = qc * wns_a[a, u] + (1.0 - qc) * wnf_a[a, u]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    dur = n * 0.005
    return (
        downs, ups, n_down, n_up,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        kc_sp_g / (dur * 295.0),
        kc_sp_a / (dur * 128.0),
        aud_sp_tot / (dur * n_aud),
        dn_sp_tot / dur,
        in_sp_tot / dur,
        fbn_sp_tot / dur,
        pam_sp_tot / (dur * float(n_dan_pool)),
        ppl1_sp_tot / (dur * float(n_dan_pool)),
        da_pam_acc / max(n, 1),
        da_ppl1_acc / max(n, 1),
        cgmp_acc / max(n, 1),
        dpm_5ht_acc_l / max(n, 1),
        dpm_5ht_acc_r / max(n, 1),
        v_min_all,
        v_max_all,
    )


def run_level5_spiking_dan_episode(
    kc_l, kc_r, dn4, targets_per_key,
    *,
    seed: int,
    rng_seed: int,
    regime: str = "compartment_da",
    training: bool = True,
    init_state=None,
    cfg=DEFAULT_SPIKING_DAN_CFG,
    unified_conn=None,
    dan_conn=None,
    visual_off: bool = False,
    audio_mode: str = "sync",
):
    """Run one complete 4-key episode with Spiking COBA-2C DANs + dDAT MM + NO co-transmission."""
    if regime not in ("compartment_da", "global_da"):
        raise ValueError(f"Unknown regime {regime!r}")
    is_global = regime == "global_da"

    bconn = load_bilateral_connectome()
    uconn = load_unified_connectome() if unified_conn is None else unified_conn
    dconn = load_dan_micro_connectome() if dan_conn is None else dan_conn
    n = kc_l.shape[0]
    dur_ms = n * 5
    w_max = float(cfg["w_max"])
    w_mid = 0.5 * w_max
    n_aud = int(cfg["n_aud_relays"])
    n_pool = int(cfg["n_dan_per_pool"])

    if init_state is None:
        wpf_l = np.full((7, 147), w_mid, dtype=np.float64) * bconn["bin_l"]
        wnf_l = wpf_l.copy(); wps_l = wpf_l.copy(); wns_l = wpf_l.copy()
        wpf_r = np.full((4, 148), w_mid, dtype=np.float64) * bconn["bin_r"]
        wnf_r = wpf_r.copy(); wps_r = wpf_r.copy(); wns_r = wpf_r.copy()
        wpf_a = np.full((6, 128), w_mid, dtype=np.float64) * uconn["bin_ab"]
        wnf_a = wpf_a.copy(); wps_a = wpf_a.copy(); wns_a = wpf_a.copy()
        awpf_l = np.full((7, n_aud), w_mid, dtype=np.float64)
        awnf_l = awpf_l.copy(); awps_l = awpf_l.copy(); awns_l = awpf_l.copy()
        awpf_r = np.full((4, n_aud), w_mid, dtype=np.float64)
        awnf_r = awpf_r.copy(); awps_r = awpf_r.copy(); awns_r = awpf_r.copy()
        awpf_a = np.full((6, n_aud), w_mid, dtype=np.float64)
        awnf_a = awpf_a.copy(); awps_a = awpf_a.copy(); awns_a = awpf_a.copy()
        h_l = np.zeros(7, dtype=np.float64)
        h_r = np.zeros(4, dtype=np.float64)
        h_ab = np.zeros(6, dtype=np.float64)
    else:
        (
            wpf_l, wnf_l, wps_l, wns_l,
            wpf_r, wnf_r, wps_r, wns_r,
            wpf_a, wnf_a, wps_a, wns_a,
            awpf_l, awnf_l, awps_l, awns_l,
            awpf_r, awnf_r, awps_r, awns_r,
            awpf_a, awnf_a, awps_a, awns_a,
            h_l, h_r, h_ab,
        ) = [np.asarray(a, dtype=np.float64) for a in init_state]

    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
        aud_band = np.zeros((dur_ms, 6), dtype=np.float64)
    else:
        pcm = jon_audio.waveform(dur_ms, seed)
        band = compute_auditory_6band_1ms(pcm)
        aud_band = np.ascontiguousarray(pack_phase_control_audio(band, audio_mode), dtype=np.float64)

    gains_list = cfg["aud_gains"]
    aud_gains = np.array([gains_list[ua // 6] for ua in range(n_aud)], dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    dan_bg_exc = rng.poisson(float(cfg["dan_bg_exc_hz"]) * 0.005, size=(n, 8 * n_pool)).astype(np.float64)
    dan_bg_inh = rng.poisson(float(cfg["dan_bg_inh_hz"]) * 0.005, size=(n, 8 * n_pool)).astype(np.float64)

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets_per_key]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays) if starts[4] > 0 else np.empty(0, dtype=np.int64)

    kl_in = np.zeros_like(kc_l, dtype=np.float64) if visual_off else np.asarray(kc_l, dtype=np.float64)
    kr_in = np.zeros_like(kc_r, dtype=np.float64) if visual_off else np.asarray(kc_r, dtype=np.float64)
    d4_in = np.zeros_like(dn4, dtype=np.float64) if visual_off else np.asarray(dn4, dtype=np.float64)

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    )
    aud_vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(cfg["dg_aud_sfa_ns"]),
        ref_steps=int(cfg["aud_ref_steps"]),
        tau_syn_ms=float(cfg["tau_aud_syn_ms"]),
    )
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    ))
    mbon_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    fbn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    dan_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dan_ns"]), ref_steps=int(cfg["dan_ref_steps"]))
    dn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = pack_coba_vnc_coeffs(COBA_VNC_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_coba_vnc_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])
    eff_rate = (float(cfg["gda_rate"]) if is_global else float(cfg["rate"])) if training else 0.0

    res = _simulate_level5_spiking_dan_fly(
        kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["bin_l"], bconn["dend_r"], bconn["bin_r"],
        uconn["dend_ab"], uconn["bin_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["m17_to_m17_signed"],
        uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"], uconn["fbn8_to_dan_signed"],
        uconn["kcgd_to_dan_w"], uconn["kcabp_to_dan_w"],
        dconn["m17_to_ppl1_signed"], dconn["m17_to_pam_signed"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"],
        uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        bg_exc, bg_inh, dan_bg_exc, dan_bg_inh,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        h_l, h_r, h_ab,
        aud_gains,
        t_flat, starts,
        is_global, eff_rate,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dan_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale, float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale, float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale, dpm_scale,
        float(cfg["g_aud_drive_ns"]), float(cfg["tau_aud_ad_s"]), float(cfg["g_aud_ad"]),
        float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["cost"]),
        float(cfg["gda_omission_drive"]) if is_global else float(cfg["omission_drive"]),
        float(cfg["gda_miss_drive"]) if is_global else float(cfg["miss_drive"]),
        float(cfg["tau_ca_ms"]), float(cfg["k_ca"]), float(cfg["tau_cam_prime_ms"]),
        float(cfg["tau_tag_ms"]),
        float(cfg["gda_tau_cap_tap_ms"]) if is_global else float(cfg["tau_cap_tap_ms"]),
        float(cfg["tau_cap_wait_ms"]), float(cfg["c_wait"]), float(cfg["k_inh"]),
        float(MOLECULAR_PARAMS["ec50_d1_uM"]), float(MOLECULAR_PARAMS["n_d1"]),
        float(cfg["tau_d1_des_ms"]), float(cfg["d1_des_frac"]),
        float(MOLECULAR_PARAMS["ec50_d2_uM"]),
        float(MOLECULAR_PARAMS["tau_gq_up_s"]), float(MOLECULAR_PARAMS["tau_gq_dn_s"]),
        float(cfg["k_rut"]), float(cfg["k_basal_ac"]),
        float(cfg["tau_camp_s"]), float(cfg["k_dunce"]),
        float(cfg["theta_pka"]), float(cfg["dop1r2_homeo_gain"]),
        float(cfg["k_5ht"]), float(cfg["dpm_cons_leak"]),
        float(cfg["gda_ltm_anchor_rate"]) if is_global else float(cfg["ltm_anchor_rate"]),
        float(cfg["ltm_anchor_rate_ab"]),
        float(cfg["gda_homeo_rate"]) if is_global else float(cfg["homeo_rate"]),
        float(cfg["fbn_dan_scale"]),
        float(cfg["tau_mbon_s"]), w_max,
        np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        AB_TAU_CONS_S, AB_W_SLOW_MIX,
        n_pool, float(cfg["g_pace_dan_ns"]), float(cfg["g_dan_bg_ns"]), float(cfg["tau_dan_syn_ms"]),
        float(cfg["tau_us_ms"]), float(cfg["g_us_exc_ns"]),
        float(cfg["g_m11_to_ppl1_ns"]), float(cfg["g_m17_to_dan_ns"]),
        float(cfg["g_fbn_to_dan_ns"]), float(cfg["g_kc_to_dan_ns"]), float(cfg["g_dan_to_dan_ns"]),
        float(cfg["da_u0"]), float(cfg["tau_da_fac_ms"]), float(cfg["tau_da_rec_ms"]),
        float(cfg["gamma_da_max_uM"]),
        float(cfg["ddat_scale"]), float(cfg["ddat_vmax_uM_s"]),
        float(cfg["ddat_km_uM"]), float(cfg["ddat_k_diff_s"]),
        float(cfg["nos_scale"]), float(cfg["tau_nos_s"]), float(cfg["k_no_half_hz"]),
        float(cfg["tau_cgmp_s"]), float(cfg["k_no_opp"]), float(cfg["no_ab_scale"]),
        int(cfg["gda_cd_frames"]), float(cfg["gda_k_vis_target"]),
        float(cfg["gda_damped_tau_rate_s"]), float(cfg["gda_damped_eta_h_syn"]),
        float(cfg["gda_h_syn_min"]), float(cfg["gda_h_syn_max"]), float(cfg["gda_tau_p_s"]),
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(COBA_VNC_PARAMS["x_on"]), float(COBA_VNC_PARAMS["x_off"]),
        int(COBA_VNC_PARAMS["min_release_ms"]),
    )

    downs_mat, ups_mat, n_down, n_up = res[0], res[1], res[2], res[3]
    downs = [downs_mat[k, : n_down[k]].copy() for k in range(4)]
    ups = [ups_mat[k, : n_up[k]].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(COBA_VNC_PARAMS["min_release_ms"]))
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        state=res[4:31],
        kcgd_hz=float(res[31]),
        kcabp_hz=float(res[32]),
        aud_hz=float(res[33]),
        dn_hz=[float(x) for x in res[34]],
        lal_in_hz_mean=float(np.mean(res[35])),
        fbn_hz=[float(x) for x in res[36]],
        dan_pam_hz=[float(x) for x in res[37]],
        dan_ppl1_hz=[float(x) for x in res[38]],
        da_pam_mean_uM=float(res[39]),
        da_ppl1_mean_uM=float(res[40]),
        cgmp_mean=float(res[41]),
        dpm_5ht_mean_lr=[float(res[42]), float(res[43])],
        mean_hold_ms=holds,
        v_min_mv=float(res[44]),
        v_max_mv=float(res[45]),
    )


# ---------------------------------------------------------------------------
# 5. Closed-Loop Evaluation, Knockouts & Baseline Comparison
# ---------------------------------------------------------------------------

def _eval_seed(seed: int, cfg: dict, uconn: dict, dconn: dict, *, regime: str = "compartment_da", full_controls: bool = True) -> dict:
    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    def run_ep(kl, kr, d4, t_k, rseed, train_flag, st=None, voff=False, amode="sync"):
        return run_level5_spiking_dan_episode(
            kl, kr, d4, t_k, seed=seed, rng_seed=rseed, regime=regime,
            training=train_flag, init_state=st, cfg=cfg,
            unified_conn=uconn, dan_conn=dconn, visual_off=voff, audio_mode=amode,
        )

    def meta_of(r):
        return dict(
            kcgd_hz=round(r["kcgd_hz"], 3),
            kcabp_hz=round(r["kcabp_hz"], 3),
            aud_hz=round(r["aud_hz"], 3),
            dn_hz=[round(x, 3) for x in r["dn_hz"]],
            dan_pam_hz=[round(x, 3) for x in r["dan_pam_hz"]],
            dan_ppl1_hz=[round(x, 3) for x in r["dan_ppl1_hz"]],
            da_pam_mean_uM=round(r["da_pam_mean_uM"], 5),
            da_ppl1_mean_uM=round(r["da_ppl1_mean_uM"], 5),
            cgmp_mean=round(r["cgmp_mean"], 5),
            mean_hold_ms=[round(x, 2) for x in r["mean_hold_ms"]],
            v_bounds_mv=[round(r["v_min_mv"], 3), round(r["v_max_mv"], 3)],
        )

    off = 0 if regime == "compartment_da" else 5000
    tr = run_ep(kl_st, kr_st, d4_st, t_st, seed * 100 + off + 1, True)
    pr = run_ep(kl_pr, kr_pr, d4_pr, t_pr, seed * 100 + off + 30, True, st=tr["state"])

    row = {}
    phases = (
        (("singles", (kl_si, kr_si, d4_si, t_si, off + 10, tr["state"])),
         ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, off + 35, pr["state"])))
        if regime == "global_da" else
        (("singles", (kl_si, kr_si, d4_si, t_si, 10, tr["state"])),
         ("chords", (kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"])),
         ("chords_post", (kl_ch, kr_ch, d4_ch, t_ch, 35, pr["state"])))
    )
    for phase, (kl_e, kr_e, d4_e, t_e, p_off, st_tr) in phases:
        sc_phase = "chords" if phase == "chords_post" else phase
        arms = ("trained",) if not full_controls else (
            ("trained", "visual_off") if (phase == "chords_post" or regime == "global_da") else ("initial", "trained", "visual_off")
        )
        row[phase] = {}
        for arm in arms:
            st_in = None if arm == "initial" else st_tr
            r = run_ep(kl_e, kr_e, d4_e, t_e, seed * 100 + p_off, False, st=st_in, voff=(arm == "visual_off"))
            m = meta_of(r)
            row[phase][arm] = score_four_keys(seed, sc_phase, r["downs"], t_e, meta_rates=m)
            if arm == "trained" and full_controls:
                row[phase]["rotated"] = score_four_keys(seed, sc_phase, r["downs"], t_e, rotate=True, meta_rates=m)

    row["song"] = {}
    if not full_controls:
        song_arms = (("av_sync", pr["state"], False, "sync"),)
    elif regime == "global_da":
        song_arms = (("trained", pr["state"], False, "sync"), ("visual_off", pr["state"], True, "muted"))
    else:
        song_arms = (
            ("initial", None, False, "sync"),
            ("av_sync", pr["state"], False, "sync"),
            ("av_shifted_187ms", pr["state"], False, "shifted_187ms"),
            ("visual_off", pr["state"], True, "muted"),
        )
    for arm, st_in, voff, amode in song_arms:
        r = run_ep(kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + off + 40, False, st=st_in, voff=voff, amode=amode)
        m = meta_of(r)
        row["song"][arm] = score_four_keys(seed, "song", r["downs"], t_sg, meta_rates=m)
        if arm in ("av_sync", "trained") and full_controls:
            row["song"]["rotated"] = score_four_keys(seed, "song", r["downs"], t_sg, rotate=True, meta_rates=m)
    row["train_dan_meta"] = dict(
        singles_train_pam_hz=[round(x, 2) for x in tr["dan_pam_hz"]],
        singles_train_ppl1_hz=[round(x, 2) for x in tr["dan_ppl1_hz"]],
        singles_train_da_uM=[round(tr["da_pam_mean_uM"], 4), round(tr["da_ppl1_mean_uM"], 4)],
        practice_cgmp_mean=round(pr["cgmp_mean"], 4),
    )
    return row


def render_readme(summary: dict) -> str:
    an = summary["anatomy"]
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    comp_dev = summary["regime_a_compartment_da"]["dev_3seed"]
    comp_oos = summary["regime_a_compartment_da"].get("oos_3seed")
    comp_all = summary["regime_a_compartment_da"].get("all_6seed")
    ko = summary["seed7201_knockouts"]
    base = summary["baseline_unified_ref"]

    lines = [
        "# Level 5 Upgrade A: Spiking `COBA-2C` DANs + Michaelis-Menten `dDAT` + Nitric Oxide (`NO`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [DAN Connectome NPZ](dan_micro_connectome.npz) · [Implementation](../../synapses/level5_spiking_dan_no.py) · [Tests](../../tests/test_level5_spiking_dan_no.py)",
        "",
        "Replaces the external rate/multiplier DAN approximation in `synapses/level5_unified_bio.py` with:",
        "1. **Real 1 ms spiking `COBA-2C` `PPL1` & `PAM` DANs** (`323`-DAN FlyWire micro-connectome pooled into `32` representative spiking `COBA-2C` DANs [`8` in `global_da`]; `~2 Hz` resting pacemaking + Tsodyks-Markram vesicular DA release + FlyWire `MBON17/FBN8/KC/DAN <-> DAN` conductances),",
        "2. **Saturable Michaelis-Menten `dDAT` reuptake** (`K_m = 0.25 uM`, `V_max = 0.19 uM/s`; Shin, Copeland & Venton 2020 *Analytical Chemistry* 92(21):14398–14405; Vickrey et al. 2009; `fumin` KO), and",
        "3. **Slow opponent Nitric Oxide (`NOS -> NO -> sGC -> cGMP`) co-transmission** (`tau_cgmp = 18.0 s`; Aso et al. 2019 *eLife*).",
        "",
        "## 1. FlyWire FAFB v783 DAN Micro-Connectome (`dan_micro_connectome.npz`)",
        "",
        f"- **Total FlyWire v783 DANs:** `{an['n_dan_total']}` (`{an['n_ppl1']}` `PPL1` [`PPL101`–`PPL108` L/R] + `{an['n_pam']}` `PAM` [`PAM01`–`PAM15` L/R]).",
        f"- **Afferent Drive onto DANs:** `MBON17 -> DAN` = `{an['mbon17_to_dan_total_syn']:,}` syn (`MBON11_L -> PPL101` = `{an['mbon11_to_ppl101_syn']}` syn), `FBN8 -> DAN` = `{an['fbn8_to_dan_total_syn']:,}` syn, `KCg-d -> DAN` = `{sum(an['kcgd_to_dan_syn'].values()):,}` syn (`PPL103={an['kcgd_to_dan_syn']['PPL103']}`), `KCab-p -> DAN` = `{sum(an['kcabp_to_dan_syn'].values()):,}` syn.",
        f"- **Direct `DAN <-> DAN` Coupling:** `{an['dan_to_dan_total_syn']:,}` syn total (`PPL101<->PPL101 = {an['ppl101_self_syn']}`, `PPL103<->PPL103 = {an['ppl103_self_syn']}`, `PPL106<->PPL106 = {an['ppl106_self_syn']}`, `PPL101<->PPL102 = {an['ppl101_to_ppl102_syn']}/{an['ppl102_to_ppl101_syn']}`, `PPL101->PAM_other = {an['ppl101_to_pam_other_syn']}`).",
        "",
        f"## 2. Open-Loop Biophysical Verification Gates (`all_gates_passed = {summary['all_gates_passed']}`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `spiking_coba2c_dan` | **{'PASS' if g['gate1_spiking_coba2c_dan'] else 'FAIL'}** | Rest **`{gd['gate1_spiking_coba2c_dan']['rest_hz']:.2f} Hz`**, US burst **`{gd['gate1_spiking_coba2c_dan']['us_burst_hz']:.1f} Hz`**, FBN exc **`{gd['gate1_spiking_coba2c_dan']['fbn_exc_hz']:.1f} Hz`**, MBON11 inh `{gd['gate1_spiking_coba2c_dan']['us_burst_hz']:.1f} -> {gd['gate1_spiking_coba2c_dan']['us_under_mbon11_hz']:.1f} Hz`, `V ∈ {gd['gate1_spiking_coba2c_dan']['v_bounds_mv']} mV` |",
        f"| 2. `ddat_michaelis_menten` | **{'PASS' if g['gate2_ddat_michaelis_menten'] else 'FAIL'}** | WT rest `{gd['gate2_ddat_michaelis_menten']['wt_rest_da_uM']:.4f} uM`, peak `{gd['gate2_ddat_michaelis_menten']['wt_peak_da_uM']:.4f} uM`, `t_1/2 = {gd['gate2_ddat_michaelis_menten']['wt_t_half_s']:.2f} s` vs `fumin` KO `t_1/2 = {gd['gate2_ddat_michaelis_menten']['fumin_t_half_s']:.2f} s` (`+2 s`: `{gd['gate2_ddat_michaelis_menten']['wt_post2s_da_uM']:.4f} -> {gd['gate2_ddat_michaelis_menten']['fumin_post2s_da_uM']:.4f} uM`) |",
        f"| 3. `nitric_oxide_cotrans` | **{'PASS' if g['gate3_nitric_oxide_cotrans'] else 'FAIL'}** | Acq WT/KO `{gd['gate3_nitric_oxide_cotrans']['acq_wt']:+.3f}/{gd['gate3_nitric_oxide_cotrans']['acq_nos_ko']:+.3f}`, 30 s ret WT `{gd['gate3_nitric_oxide_cotrans']['retention_30s_wt']:+.3f}` vs KO `{gd['gate3_nitric_oxide_cotrans']['retention_30s_nos_ko']:+.3f}`, post-reversal WT `{gd['gate3_nitric_oxide_cotrans']['post_reversal_wt']:+.3f}` vs KO `{gd['gate3_nitric_oxide_cotrans']['post_reversal_nos_ko']:+.3f}` |",
        f"| 4. `zero_spontaneous` | **{'PASS' if g['gate4_zero_spontaneous'] else 'FAIL'}** | 5 s blank: `{gd['gate4_zero_spontaneous']['blank_5s_downs']}` presses (`PAM/PPL1={np.mean(gd['gate4_zero_spontaneous']['blank_dan_pam_hz']):.2f}/{np.mean(gd['gate4_zero_spontaneous']['blank_dan_ppl1_hz']):.2f} Hz`); steady stripe (`t>=0.5 s`): `{gd['gate4_zero_spontaneous']['stripe_steady_ge05s_downs']}` presses |",
        "",
        "## 3. Closed-Loop Benchmark vs `level5_unified_bio` Baseline (`compartment_da`)",
        "",
        "| Task | Arm | Upgrade A Dev (`7201–7203`) | Baseline Dev (`7201–7203`) | Upgrade A OOS (`7301–7303`) | Upgrade A 6-Seed Mean |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for phase, arms in COMPARTMENT_PHASE_ARMS:
        for arm in arms:
            d = comp_dev[phase][arm]
            b = base["dev_3seed"][phase][arm]
            is_ch = phase in ("chords", "chords_post")
            de = d["chord_exact_keys"] if is_ch and d["chord_exact_keys"] is not None else d["exact_keys"]
            be = b["chord_exact_keys"] if is_ch and b["chord_exact_keys"] is not None else b["exact_keys"]
            if comp_oos and comp_all:
                o = comp_oos[phase][arm]
                a = comp_all[phase][arm]
                oe = o["chord_exact_keys"] if is_ch and o["chord_exact_keys"] is not None else o["exact_keys"]
                ae = a["chord_exact_keys"] if is_ch and a["chord_exact_keys"] is not None else a["exact_keys"]
                oos_s = f"{o['lazer_acc']*100:.2f}% / {oe*100:.2f}%"
                all_s = f"{a['lazer_acc']*100:.2f}% / {ae*100:.2f}%"
            else:
                oos_s = "—"
                all_s = "—"
            lines.append(
                f"| `{phase}` | `{arm}` | **{d['lazer_acc']*100:.2f}% / {de*100:.2f}%** | "
                f"{b['lazer_acc']*100:.2f}% / {be*100:.2f}% | {oos_s} | {all_s} |"
            )

    lines.extend([
        "",
        "## 4. Seed `7201` Knockouts & Rate-DAN Comparison (`compartment_da`)",
        "",
        "| Condition | Singles Acc / Exact | Chords Post Acc / Dual FG+ | Song (`av_sync`) Acc / Exact | Song Utility |",
        "|---|---:|---:|---:|---:|",
    ])
    intact7201 = summary["regime_a_compartment_da"]["per_seed"]["7201"]
    for label, row in (
        ("`intact_spiking_dan_no`", intact7201),
        ("`fumin_ddat_ko`", ko["fumin_ddat_ko"]),
        ("`no_nitric_oxide`", ko["no_nitric_oxide"]),
        ("`rate_dan_baseline`", ko["rate_dan_baseline"]),
    ):
        si = row["singles"]["trained"]
        cp = row["chords_post"]["trained"]
        sg = row["song"]["av_sync"]
        lines.append(
            f"| {label} | {si['lazer_acc']*100:.2f}% / {si['exact_keys']*100:.2f}% | "
            f"{cp['lazer_acc']*100:.2f}% / {cp['chord_all_first_great']*100:.2f}% | "
            f"**{sg['lazer_acc']*100:.2f}% / {sg['exact_keys']*100:.2f}%** | {sg['utility']:+.3f} |"
        )
    lines.extend([
        "",
        "## Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.level5_spiking_dan_no",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level5_spiking_dan_no.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, seeds=ALL_SEEDS, verify: bool = False, cache: Path = CACHE) -> dict:
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    uconn = load_unified_connectome(cache=cache)
    if not verify:
        dconn = extract_dan_micro_connectome(cache=cache, save_path=out / "dan_micro_connectome.npz")
    else:
        dconn = load_dan_micro_connectome(path=out / "dan_micro_connectome.npz", cache=cache)
    anatomy = summarize_dan_micro_connectome(dconn)

    gate_res = verify_dan_no_gates(dconn, DEFAULT_SPIKING_DAN_CFG)
    print(f"Open-loop gates ({time.perf_counter() - t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)

    comp_per_seed = {}
    for seed in seeds:
        comp_per_seed[str(seed)] = _eval_seed(int(seed), DEFAULT_SPIKING_DAN_CFG, uconn, dconn, regime="compartment_da", full_controls=True)
        r = comp_per_seed[str(seed)]
        dm = r["train_dan_meta"]
        print(
            f"Seed {seed} [Upgrade A]: "
            f"singles={r['singles']['trained']['lazer_acc']*100:5.1f}%/{r['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chPost={r['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={r['song']['av_sync']['lazer_acc']*100:4.1f}%/{r['song']['av_sync']['exact_keys']*100:4.1f}% | "
            f"DAN_train(PAM/PPL1)={np.mean(dm['singles_train_pam_hz']):.1f}/{np.mean(dm['singles_train_ppl1_hz']):.1f} Hz",
            flush=True,
        )

    # Seed 7201 knockouts + archived rate_dan_baseline
    knockouts = {}
    for ko_name, patch in (
        ("fumin_ddat_ko", dict(ddat_scale=0.0)),
        ("no_nitric_oxide", dict(nos_scale=0.0)),
    ):
        cfg_k = dict(DEFAULT_SPIKING_DAN_CFG, **patch)
        knockouts[ko_name] = _eval_seed(7201, cfg_k, uconn, dconn, regime="compartment_da", full_controls=False)
        rk = knockouts[ko_name]
        print(
            f"Seed 7201 KO [{ko_name:16s}]: "
            f"singles={rk['singles']['trained']['lazer_acc']*100:5.1f}%/{rk['singles']['trained']['exact_keys']*100:5.1f}% | "
            f"chPost={rk['chords_post']['trained']['lazer_acc']*100:4.1f}% | "
            f"song={rk['song']['av_sync']['lazer_acc']*100:4.1f}%/{rk['song']['av_sync']['exact_keys']*100:4.1f}%",
            flush=True,
        )

    base_summary = json.loads(Path("results/level5-unified-bio-001/summary.json").read_text(encoding="utf8"))
    knockouts["rate_dan_baseline"] = base_summary["regime_a_compartment_da"]["per_seed"]["7201"]

    dev_seeds = [int(s) for s in seeds if s in LANE_SEEDS]
    oos_seeds = [int(s) for s in seeds if s not in LANE_SEEDS]
    summary = dict(
        study="level5-spiking-dan-no-001",
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=[int(s) for s in seeds],
        all_gates_passed=gate_res["all_gates_passed"],
        gates=gate_res["gates"],
        anatomy=anatomy,
        open_loop_gates=gate_res["details"],
        regime_a_compartment_da=dict(
            dev_3seed=_aggregate_phase_arms(comp_per_seed, dev_seeds, COMPARTMENT_PHASE_ARMS),
            oos_3seed=_aggregate_phase_arms(comp_per_seed, oos_seeds, COMPARTMENT_PHASE_ARMS) if oos_seeds else None,
            all_6seed=_aggregate_phase_arms(comp_per_seed, seeds, COMPARTMENT_PHASE_ARMS) if oos_seeds else None,
            per_seed=comp_per_seed,
        ),
        seed7201_knockouts=knockouts,
        baseline_unified_ref=dict(
            dev_3seed=base_summary["regime_a_compartment_da"]["dev_3seed"],
            oos_3seed=base_summary["regime_a_compartment_da"]["oos_3seed"],
            all_6seed=base_summary["regime_a_compartment_da"]["all_6seed"],
        ),
    )
    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "level5-spiking-dan-no-001 summary mismatch!"
        assert summary["all_gates_passed"], f"Gates failed: {summary['gates']}"
        return summary

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="level5-spiking-dan-no-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=dev_seeds,
        oos_seeds=oos_seeds,
        all_seeds=[int(s) for s in seeds],
        connectome_npz=str(out / "dan_micro_connectome.npz"),
        connectome_sha256=sha(out / "dan_micro_connectome.npz"),
        dan_no_params=DAN_NO_PARAMS,
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    dev_only = "--dev" in sys.argv[1:]
    verify_flag = "--verify" in sys.argv[1:]
    seeds_arg = LANE_SEEDS if dev_only else ALL_SEEDS
    res = run_study(seeds=seeds_arg, verify=verify_flag)
    print(f"Completed level5-spiking-dan-no-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)

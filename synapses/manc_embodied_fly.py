"""Wave 2 · Track 1 (`manc-embodied-001`): Literal 1,394-Neuron MANC v1.2.3 VNC Coupled Live to 3D MuJoCo NeuroMechFly v2.

Closes the full Thorax (`MANC v1.2.3`, 1,394 COBA neurons) <-> Body (3D articulated
MuJoCo NeuroMechFly v2 legs, `tethered` & `compliant` 2-DoF thorax) sensorimotor loop
using uniform global conductance scaling (ZERO per-neuron weight hacks):

  1. Cervical Connective (`5 ms` delay): 4 playing DNs (`DNp42_L`->L1/J, `DNg13_L`->L2/D,
     `DNa03_R`->R1/K, `DNa02_R`->R2/F) excite real MANC v1.2.3 targets.
  2. Conductance-Based VNC (`1,394` neurons, 1 ms): `796` VNC INs (`11,681` L<->R
     commissural & `5,443` T1<->T2 inter-leg edges) -> `265` T1/T2 MNs (`Ti_ext`
     initialized in physiological half-cycle anti-phase to hold tarsi cleanly lifted
     at rest) -> `selective_ensemble` premotor readout proxy (`246` VNC interneurons +
     `11` motor neurons across the 4 playing DNs, since steering/grooming DNs drive
     bilateral premotor pools; open-loop `literal_mn` MN-only readout is also exposed
     for anatomical honesty).
  3. NMJ & 3D Body (`5 ms` leg-nerve/NMJ delay): Tsodyks-Markram presynaptic STP
     + 2nd-order sarcomere twitch drive `coxa_pitch` & `femur_tibia` actuators in
     MuJoCo (`embodied_fly_leg.py`), physically pressing 4 spring-damper keycaps.
  4. Real 3D Mechanosensory Feedback (`5 ms` sensory delay): MuJoCo `femur_tibia`
     `jointpos`/`jointvel` and tarsus `<touch>` contact force sensors drive the real
     `204` MANC `FeCO_club/claw/hook` & `CS_trochanter` sensory neurons -> `796` VNC
     INs -> `121` Ascending Neurons (`ANs`).
  5. Optional Optic-to-VNC Hold/Snap Bridge (`g_manc_lc10_hold_ns`, `g_manc_l2_off_ext_ns`):
     Modeling shortcut injecting `LC10` bar-hold / `L2 OFF` release conductances directly
     onto `Ti_flex`/`Ti_ext` MNs (bypassing central-brain DNs); `tonic_delay_ms=0` keeps
     strict backward parity with archived `results/*`, while `tonic_delay_ms >= 5` routes
     those conductances through a causal cervical conduction ring buffer.
  6. Modular `MancEmbodiedBody` class with exact `5 ms` causal `step_5ms(dn_spikes_5x4)`
     and `step_1ms(dn_spikes_1x4)` methods ready for plug-and-play `139k` GPU brain
     integration.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
from numba import njit
import numpy as np

from behavior.screens import sha, write
from . import level5_unified_bio as l5
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import load_bilateral_connectome
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .embodied_fly_leg import (
    EMBODIED_CFG,
    KEY_NAMES,
    LEG_NAMES,
    MODEL_N_TO_REAL_UN,
    get_fly_model,
)
from .level5_embodied_closed_loop import simulate_coba_vnc_mujoco
from .manc_v12_vnc import (
    CONNECTOME_NPZ,
    LEG_NEUROMERE_NAMES,
    MANC_VNC_PARAMS,
    PLAYING_DN_INDICES,
    PLAYING_DN_NAMES,
    build_literal_mn_readout,
    build_manc_membrane_vectors,
    compute_selective_ensemble_readout,
    extract_level5_eval_dn_spikes,
    load_manc_v12_connectome,
)
from .vnc_motor import verify_switch_events

OUT = Path("results/manc-embodied-001")

MANC_EMBODIED_PARAMS = dict(
    sensory_delay_ms=5,
    warmup_ms=200,
    feco_claw_max_hz=120.0,
    feco_claw_pos_thresh=0.005,
    feco_claw_pos_sat=0.25,
    feco_hook_max_hz=140.0,
    feco_hook_vel_thresh=0.25,
    feco_hook_vel_sat=8.0,
    feco_club_max_hz=100.0,
    feco_club_acc_thresh=0.05,
    feco_club_acc_sat=2.0,
    cs_max_hz=140.0,
    cs_load_thresh_n=0.05,
    cs_load_sat_n=4.0,
)


# ---------------------------------------------------------------------------
# 1. Numba-Compiled 1 ms MANC v1.2.3 <-> 3D MuJoCo Sensorimotor Step
# ---------------------------------------------------------------------------

@njit(cache=True)
def _manc_embodied_substep_1ms(
    gstep,
    dn_row,
    sens_pos,
    sens_vel,
    sens_acc,
    sens_load,
    v,
    ref,
    g_dn_in,
    ge,
    gi,
    neck_buf,
    nmj_buf,
    nmj_ext_buf,
    sens_pos_buf,
    sens_vel_buf,
    sens_acc_buf,
    sens_load_buf,
    u_fl,
    x_fl,
    u_ex,
    x_ex,
    ca_fl,
    f_fl,
    ca_ex,
    f_ex,
    sn_phase,
    dn_map,
    exc_ip,
    exc_idx,
    exc_w,
    exc_cr,
    inh_ip,
    inh_idx,
    inh_w,
    inh_cr,
    inv_c,
    v_th,
    ref_len,
    g_tonic,
    sn_leg,
    sn_sub,
    mn_leg,
    mn_role,
    mn_is_ti_flex,
    mn_ti_flex_count,
    lc10_hold_4,
    l2_off_ext_4,
    ext_snap_gain,
    ro_w,
    ro_gain,
    g_dn,
    g_exc,
    g_inh,
    g_sn,
    e_exc,
    e_inh,
    e_l,
    v_reset,
    gl,
    q_dn,
    q_exc,
    q_inh,
    neck_delay,
    nmj_delay,
    sens_delay,
    u0_f,
    q_fac_f,
    q_rec_f,
    u0_e,
    q_fac_e,
    q_rec_e,
    q_ca_f,
    a_f_f,
    k_f_f,
    q_ca_e,
    a_f_e,
    k_f_e,
    g_coxa,
    g_ft,
    f_sat,
    feco_pos_scale,
    sn_thresholds,
    sn_sats,
    sn_max_hz,
    ablate_comm,
    ablate_feco,
    ablate_ext,
    n_nodes,
    sn_start,
    in_start,
    mn_start,
    an_start,
    ctrl_out,
    an_fired_out,
    sn_fired_out,
    sp_counts,
    record_stats,
):
    """Advance the 1,394-neuron COBA MANC VNC + NMJ STP by 1 ms and emit MuJoCo torques."""
    g_dn_in *= q_dn
    ge *= q_exc
    gi *= q_inh

    neck_len = neck_delay + 1
    nmj_len = nmj_delay + 1
    sens_len = sens_delay + 1

    # 1. Cervical connective conduction delay (5 ms): DN -> MANC
    neck_buf[gstep % neck_len] = dn_row
    if gstep >= neck_delay:
        dn_arr = neck_buf[(gstep - neck_delay) % neck_len]
        for k in range(4):
            if dn_arr[k] > 0:
                d = dn_map[k]
                for e in range(exc_ip[d], exc_ip[d + 1]):
                    if ablate_comm and exc_cr[e]:
                        continue
                    g_dn_in[exc_idx[e]] += g_dn * exc_w[e]

    # 2. Delayed (5 ms) real 3D MuJoCo FeCO & CS load feedback -> 204 MANC SNs
    n_sn = in_start - sn_start
    for si in range(n_sn):
        sn_fired_out[si] = 0

    if (not ablate_feco) and gstep >= sens_delay:
        si_idx = (gstep - sens_delay) % sens_len
        for si in range(n_sn):
            lg = sn_leg[si]
            sb = sn_sub[si]
            if sb == 0:
                val = sens_pos_buf[si_idx, lg] * feco_pos_scale
            elif sb == 1:
                val = sens_vel_buf[si_idx, lg]
            elif sb == 2:
                val = sens_acc_buf[si_idx, lg]
            else:
                val = sens_load_buf[si_idx, lg]

            rate = 0.0
            if val > sn_thresholds[sb]:
                frac = val / sn_sats[sb]
                if frac > 1.0:
                    frac = 1.0
                rate = sn_max_hz[sb] * frac

            if rate > 0.0:
                sn_phase[si] += rate * 0.001
                if sn_phase[si] >= 1.0:
                    sn_phase[si] -= 1.0
                    sn_fired_out[si] = 1
                    u_sn = sn_start + si
                    if record_stats:
                        sp_counts[u_sn] += 1
                    for e in range(exc_ip[u_sn], exc_ip[u_sn + 1]):
                        if ablate_comm and exc_cr[e]:
                            continue
                        ge[exc_idx[e]] += g_sn * exc_w[e]

    # 3. 1 ms exponential-Euler COBA update across 1,182 internal VNC neurons (IN + MN + AN)
    fired = np.zeros(n_nodes, dtype=np.int8)
    v_min = e_l
    v_max = e_l
    for i in range(in_start, n_nodes):
        gt_ton = 0.0 if ablate_ext else g_tonic[i]
        if ref[i] > 0.5:
            v[i] = v_reset
            ref[i] -= 1.0
            continue
        ge_i = ge[i] + g_dn_in[i] + gt_ton
        gi_i = gi[i] if gi[i] > 0.0 else 0.0
        if i >= mn_start and i < an_start:
            mi = i - mn_start
            lg = mn_leg[mi]
            if mn_is_ti_flex[mi] != 0:
                if lc10_hold_4[lg] > 0.0:
                    ge_i += lc10_hold_4[lg]
                if l2_off_ext_4[lg] > 0.0:
                    gi_i += 0.5 * l2_off_ext_4[lg]
            elif mn_role[mi] == 2 and (not ablate_ext):
                if lc10_hold_4[lg] > 0.0:
                    gi_i += 0.5 * lc10_hold_4[lg]
                if l2_off_ext_4[lg] > 0.0:
                    ge_i += l2_off_ext_4[lg]
        if ge_i < 0.0:
            ge_i = 0.0
        gt = gl + ge_i + gi_i
        vinf = (gl * e_l + ge_i * e_exc + gi_i * e_inh) / gt
        vn = vinf + (v[i] - vinf) * math.exp(-inv_c[i] * gt)
        if vn >= v_th[i]:
            v[i] = v_reset
            ref[i] = ref_len[i]
            fired[i] = 1
            if record_stats:
                sp_counts[i] += 1
        else:
            v[i] = vn
            if vn < v_min:
                v_min = vn
            if vn > v_max:
                v_max = vn

    for i in range(in_start, n_nodes):
        if fired[i]:
            for e in range(exc_ip[i], exc_ip[i + 1]):
                if ablate_comm and exc_cr[e]:
                    continue
                ge[exc_idx[e]] += g_exc * exc_w[e]
            for e in range(inh_ip[i], inh_ip[i + 1]):
                if ablate_comm and inh_cr[e]:
                    continue
                gi[inh_idx[e]] += g_inh * inh_w[e]

    n_an = n_nodes - an_start
    for ai in range(n_an):
        an_fired_out[ai] = fired[an_start + ai]

    # 4. 5 ms NMJ delay + Tsodyks-Markram STP + sarcomere twitch -> 3D MuJoCo torques
    bidx = gstep % nmj_len
    n_mn = an_start - mn_start
    for k in range(4):
        drv = 0.0
        for i in range(in_start, an_start):
            if fired[i] and ro_w[i, k] != 0.0:
                drv += ro_w[i, k]
        if lc10_hold_4[k] > 0.0:
            tf_sp = 0.0
            for mi in range(n_mn):
                if mn_leg[mi] == k and mn_is_ti_flex[mi] != 0 and fired[mn_start + mi] and ro_w[mn_start + mi, k] == 0.0:
                    tf_sp += 1.0
            if tf_sp > 0.0:
                drv += 0.4 * (tf_sp / mn_ti_flex_count[k])
        drv *= ro_gain[k]
        nmj_buf[k, bidx] = drv if drv > 0.0 else 0.0

        ext_sp = 0.0
        if not ablate_ext:
            for mi in range(n_mn):
                if mn_leg[mi] == k and mn_role[mi] == 2 and fired[mn_start + mi]:
                    ext_sp += 1.0
            if l2_off_ext_4[k] > 0.0 and ext_sp > 0.0:
                ext_sp *= ext_snap_gain
        nmj_ext_buf[k, bidx] = ext_sp

        arr_f = nmj_buf[k, (gstep - nmj_delay) % nmj_len] if gstep >= nmj_delay else 0.0
        arr_e = nmj_ext_buf[k, (gstep - nmj_delay) % nmj_len] if gstep >= nmj_delay else 0.0

        u_f = u0_f + (u_fl[k] - u0_f) * q_fac_f
        x_f = 1.0 - (1.0 - x_fl[k]) * q_rec_f
        rel_f = 0.0
        if arr_f > 0.0:
            p_drv = arr_f if arr_f < 2.2 else 2.2
            u_f = u_f + u0_f * (1.0 - u_f)
            rel_f = p_drv * (u_f * x_f) / u0_f
            x_f = x_f * max(0.0, 1.0 - 0.65 * u_f * min(1.0, arr_f))
        u_fl[k] = u_f
        x_fl[k] = x_f

        u_e = u0_e + (u_ex[k] - u0_e) * q_fac_e
        x_e = 1.0 - (1.0 - x_ex[k]) * q_rec_e
        rel_e = 0.0
        if arr_e > 0.0:
            u_e = u_e + u0_e * (1.0 - u_e)
            rel_e = arr_e * (u_e * x_e) / u0_e
            x_ex[k] = x_e * (1.0 - u_e)
        else:
            x_ex[k] = x_e
        u_ex[k] = u_e

        ca_fl[k] = q_ca_f * ca_fl[k] + rel_f
        f_fl[k] = f_fl[k] + a_f_f * (k_f_f * ca_fl[k] - f_fl[k])
        ca_ex[k] = q_ca_e * ca_ex[k] + rel_e
        f_ex[k] = f_ex[k] + a_f_e * (k_f_e * ca_ex[k] - f_ex[k])

        f_net = f_fl[k] - f_ex[k]
        f_eff = f_sat * math.tanh(f_net / f_sat) if f_net > 0.0 else f_net
        ctrl_out[2 * k] = g_coxa * f_eff
        ctrl_out[2 * k + 1] = g_ft * f_eff

    # 5. Buffer current step's MuJoCo sensor values for 5 ms delayed sensory feedback
    s_idx = gstep % sens_len
    for k in range(4):
        sens_pos_buf[s_idx, k] = sens_pos[k]
        sens_vel_buf[s_idx, k] = sens_vel[k]
        sens_acc_buf[s_idx, k] = sens_acc[k]
        sens_load_buf[s_idx, k] = sens_load[k]

    return v_min, v_max


def _build_an_leg_mask(conn: dict) -> tuple[np.ndarray, np.ndarray]:
    """Assign each of the 121 MANC ANs to its neuromere/side leg (T1_L, T2_L, T1_R, T2_R)."""
    an_s = int(conn["an_start"])
    n_an = int(conn["n_nodes"]) - an_s
    mask = np.zeros((n_an, 4), dtype=np.float64)
    for ai in range(n_an):
        gi = an_s + ai
        side = int(conn["node_side"][gi])
        neu = str(conn["node_neu"][gi])
        if side in (0, 1) and neu in ("T1", "T2"):
            lg = (0 if side == 0 else 2) + (0 if neu == "T1" else 1)
            mask[ai, lg] = 1.0
    counts = np.maximum(1.0, mask.sum(axis=0))
    return mask, counts


# ---------------------------------------------------------------------------
# 2. Modular MancEmbodiedBody Class (`step_5ms` + `step_1ms` + `reset`)
# ---------------------------------------------------------------------------

class MancEmbodiedBody:
    """Real-time causal bridge between the 1,394-neuron MANC v1.2.3 VNC and 3D MuJoCo legs.

    Designed for plug-and-play `5 ms` block-synchronized closed-loop integration with the
    `139,248`-neuron GPU whole-brain engine (and `level5_unified_bio` / `level5_v2_unified`).

    Modeling notes:
      - `readout="selective_ensemble"` aggregates `246` VNC premotor interneurons + `11`
        motor neurons across the 4 playing DNs (premotor readout proxy); `readout="literal_mn"`
        restricts NMJ actuation strictly to T1/T2 motor neurons.
      - When `g_manc_lc10_hold_ns > 0` or `g_manc_l2_off_ext_ns > 0`, optic-lobe `LC10` hold /
        `L2 OFF` release signals are applied via a direct descending-bridge shortcut onto VNC
        `Ti_flex`/`Ti_ext` MNs. Keep `tonic_delay_ms=0` (default) for strict parity with archived
        benchmarks, or pass `tonic_delay_ms >= 5` to enforce causal cervical conduction delay.
    """

    def __init__(
        self,
        *,
        conn: dict | None = None,
        mode: str = "tethered",
        readout: str = "selective_ensemble",
        readout_w: np.ndarray | None = None,
        ro_gain: float | np.ndarray | None = None,
        params: dict | None = None,
        embodied_params: dict | None = None,
        mujoco_cfg: dict | None = None,
        ablate_commissural: bool = False,
        ablate_feco: bool = False,
        ablate_ext: bool = False,
        g_manc_lc10_hold_ns: float = 0.0,
        g_manc_l2_off_ext_ns: float = 0.0,
        tonic_hold_thresh: float = 0.18,
        tonic_ref: float = 0.3538,
        tonic_delay_ms: int = 0,
    ):
        if mode not in ("tethered", "compliant"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'tethered' or 'compliant'")
        if readout not in ("selective_ensemble", "literal_mn"):
            raise ValueError(f"Unknown readout {readout!r}; expected 'selective_ensemble' or 'literal_mn'")
        if int(tonic_delay_ms) < 0:
            raise ValueError(f"tonic_delay_ms must be >= 0, got {tonic_delay_ms}")

        self.mode = mode
        self.readout_mode = readout
        self.ablate_commissural = bool(ablate_commissural)
        self.ablate_feco = bool(ablate_feco)
        self.ablate_ext = bool(ablate_ext)
        self.g_manc_lc10_hold_ns = float(g_manc_lc10_hold_ns)
        self.g_manc_l2_off_ext_ns = float(g_manc_l2_off_ext_ns)
        self.tonic_hold_thresh = float(tonic_hold_thresh)
        self.tonic_ref = float(tonic_ref)
        self._tonic_delay_ms = int(tonic_delay_ms)

        self.conn = load_manc_v12_connectome(CONNECTOME_NPZ) if conn is None else conn
        self.p = dict(MANC_VNC_PARAMS)
        if params is not None:
            self.p.update(params)
        self.ep = dict(MANC_EMBODIED_PARAMS)
        if embodied_params is not None:
            self.ep.update(embodied_params)
        self.mp = dict(EMBODIED_CFG)
        if mujoco_cfg is not None:
            self.mp.update(mujoco_cfg)

        if readout_w is not None:
            self.ro_w = np.ascontiguousarray(readout_w, dtype=np.float64)
            default_gain = float(self.p["selective_ensemble_gain"])
            self.ro_meta = {}
        elif readout == "selective_ensemble":
            self.ro_w, self.ro_meta = compute_selective_ensemble_readout(self.conn, self.p)
            default_gain = float(self.p["selective_ensemble_gain"])
        else:
            self.ro_w = build_literal_mn_readout(self.conn)
            default_gain = float(self.p["literal_mn_gain"])

        if ro_gain is None:
            self.ro_gain = np.full(4, default_gain, dtype=np.float64)
        elif np.ndim(ro_gain) == 0:
            self.ro_gain = np.full(4, float(ro_gain), dtype=np.float64)
        else:
            self.ro_gain = np.ascontiguousarray(ro_gain, dtype=np.float64)

        self.n_nodes = int(self.conn["n_nodes"])
        self.sn_start = int(self.conn["sn_start"])
        self.in_start = int(self.conn["in_start"])
        self.mn_start = int(self.conn["mn_start"])
        self.an_start = int(self.conn["an_start"])
        self.n_sn = self.in_start - self.sn_start
        self.n_an = self.n_nodes - self.an_start

        self.inv_c, self.v_th, self.ref_len, self.g_tonic = build_manc_membrane_vectors(self.conn, self.p)
        self.an_leg_mask, self.an_leg_counts = _build_an_leg_mask(self.conn)

        self.mj_model = get_fly_model(mode=mode, cfg=mujoco_cfg)
        self.mj_data = mujoco.MjData(self.mj_model)
        self._ft_p_adr = [
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_pos_{l}")])
            for l in LEG_NAMES
        ]
        self._ft_v_adr = [
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_vel_{l}")])
            for l in LEG_NAMES
        ]
        self._key_adr = [
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_key_pos_{k}")])
            for k in KEY_NAMES
        ]
        self._load_adr = [
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")])
            for l in LEG_NAMES
        ]
        self._is_compliant = mode == "compliant"
        self._tp_adr = (
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pitch")])
            if self._is_compliant
            else -1
        )
        self._tr_adr = (
            int(self.mj_model.sensor_adr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_roll")])
            if self._is_compliant
            else -1
        )

        # Precompute discrete-time biophysical constants
        self._neck_delay = int(self.p["neck_delay_ms"])
        self._nmj_delay = int(self.p["nmj_delay_ms"])
        self._sens_delay = int(self.ep["sensory_delay_ms"])
        self._warmup_ms = int(self.ep["warmup_ms"])
        self._q_dn = math.exp(-1.0 / float(self.p["tau_dn_syn_ms"]))
        self._q_exc = math.exp(-1.0 / float(self.p["tau_exc_syn_ms"]))
        self._q_inh = math.exp(-1.0 / float(self.p["tau_inh_syn_ms"]))
        self._q_fac_f = math.exp(-1.0 / float(self.p["nmj_tau_fac_flex_ms"]))
        self._q_rec_f = math.exp(-1.0 / float(self.p["nmj_tau_rec_flex_ms"]))
        self._q_fac_e = math.exp(-1.0 / float(self.p["nmj_tau_fac_ext_ms"]))
        self._q_rec_e = math.exp(-1.0 / float(self.p["nmj_tau_rec_ext_ms"]))
        self._q_ca_f = math.exp(-1.0 / float(self.p["tau_ca_flex_ms"]))
        self._a_f_f = 1.0 - math.exp(-1.0 / float(self.p["tau_force_flex_ms"]))
        self._q_ca_e = math.exp(-1.0 / float(self.p["tau_ca_ext_ms"]))
        self._a_f_e = 1.0 - math.exp(-1.0 / float(self.p["tau_force_ext_ms"]))

        self._inv_travel = 1.0 / float(self.mp["key_travel_m"])
        self._key_on = float(self.mp["key_actuation_norm"])
        self._key_off = float(self.mp["key_release_norm"])
        self._min_rel = int(self.mp["min_release_ms"])

        self._sn_thresholds = np.array(
            [
                float(self.ep["feco_claw_pos_thresh"]),
                float(self.ep["feco_hook_vel_thresh"]),
                float(self.ep["feco_club_acc_thresh"]),
                float(self.ep["cs_load_thresh_n"]),
            ],
            dtype=np.float64,
        )
        self._sn_sats = np.array(
            [
                float(self.ep["feco_claw_pos_sat"]),
                float(self.ep["feco_hook_vel_sat"]),
                float(self.ep["feco_club_acc_sat"]),
                float(self.ep["cs_load_sat_n"]),
            ],
            dtype=np.float64,
        )
        self._sn_max_hz = np.array(
            [
                float(self.ep["feco_claw_max_hz"]),
                float(self.ep["feco_hook_max_hz"]),
                float(self.ep["feco_club_max_hz"]),
                float(self.ep["cs_max_hz"]),
            ],
            dtype=np.float64,
        )

        self._an_fired_scratch = np.zeros(self.n_an, dtype=np.int8)
        self._sn_fired_scratch = np.zeros(self.n_sn, dtype=np.int8)
        self._zero_dn = np.zeros(4, dtype=np.int8)
        mn_muscle = self.conn["mn_muscle"]
        mn_leg = self.conn["mn_leg"]
        self._mn_is_ti_flex = np.array(
            [1 if str(m) in ("Ti_flex", "Ti_pt_dep") else 0 for m in mn_muscle],
            dtype=np.int8,
        )
        self._mn_ti_flex_count = np.array(
            [max(1.0, float(np.sum((mn_leg == k) & (self._mn_is_ti_flex == 1)))) for k in range(4)],
            dtype=np.float64,
        )
        self._lc10_hold_4 = np.zeros(4, dtype=np.float64)
        self._l2_off_ext_4 = np.zeros(4, dtype=np.float64)
        self._lc10_hold_raw_4 = np.zeros(4, dtype=np.float64)
        self._l2_off_ext_raw_4 = np.zeros(4, dtype=np.float64)
        self._lc10_hold_buf = np.zeros((self._tonic_delay_ms + 1, 4), dtype=np.float64)
        self._l2_off_ext_buf = np.zeros((self._tonic_delay_ms + 1, 4), dtype=np.float64)
        self._ext_snap_gain = 6.0

        self.reset()

    def reset(self) -> None:
        """Reset MuJoCo physics and MANC VNC state, then settle resting Ti_ext posture."""
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self._v = np.full(self.n_nodes, float(self.p["e_l_mv"]), dtype=np.float64)
        # Physiological asynchronous initial phase for each leg's 2 Ti_ext MNs
        # prevents artificial t=0 lockstep droop between ~9.5 Hz tonic spikes.
        if not self.ablate_ext:
            seen = [0, 0, 0, 0]
            mn_leg = self.conn["mn_leg"]
            mn_role = self.conn["mn_role"]
            for mi in range(len(mn_leg)):
                if int(mn_role[mi]) == 2:
                    lg = int(mn_leg[mi])
                    self._v[self.mn_start + mi] = -46.0 if (seen[lg] % 2 == 1) else -60.0
                    seen[lg] += 1

        self._ref = np.zeros(self.n_nodes, dtype=np.float64)
        self._g_dn_in = np.zeros(self.n_nodes, dtype=np.float64)
        self._ge = np.zeros(self.n_nodes, dtype=np.float64)
        self._gi = np.zeros(self.n_nodes, dtype=np.float64)

        self._neck_buf = np.zeros((self._neck_delay + 1, 4), dtype=np.int8)
        self._nmj_buf = np.zeros((4, self._nmj_delay + 1), dtype=np.float64)
        self._nmj_ext_buf = np.zeros((4, self._nmj_delay + 1), dtype=np.float64)
        self._sens_pos_buf = np.zeros((self._sens_delay + 1, 4), dtype=np.float64)
        self._sens_vel_buf = np.zeros((self._sens_delay + 1, 4), dtype=np.float64)
        self._sens_acc_buf = np.zeros((self._sens_delay + 1, 4), dtype=np.float64)
        self._sens_load_buf = np.zeros((self._sens_delay + 1, 4), dtype=np.float64)

        self._u_fl = np.full(4, float(self.p["nmj_u0_flex"]), dtype=np.float64)
        self._x_fl = np.ones(4, dtype=np.float64)
        self._u_ex = np.full(4, float(self.p["nmj_u0_ext"]), dtype=np.float64)
        self._x_ex = np.ones(4, dtype=np.float64)
        self._ca_fl = np.zeros(4, dtype=np.float64)
        self._f_fl = np.zeros(4, dtype=np.float64)
        self._ca_ex = np.zeros(4, dtype=np.float64)
        self._f_ex = np.zeros(4, dtype=np.float64)
        self._sn_phase = np.zeros(self.n_sn, dtype=np.float64)
        self._prev_vel = np.zeros(4, dtype=np.float64)
        self._sens_pos = np.zeros(4, dtype=np.float64)
        self._sens_vel = np.zeros(4, dtype=np.float64)
        self._sens_acc = np.zeros(4, dtype=np.float64)
        self._sens_load = np.zeros(4, dtype=np.float64)

        self._sp_counts = np.zeros(self.n_nodes, dtype=np.int32)
        self._v_min_mv = float(self.p["e_l_mv"])
        self._v_max_mv = float(self.p["e_l_mv"])

        self._gstep = 0
        self._lc10_hold_4.fill(0.0)
        self._l2_off_ext_4.fill(0.0)
        self._lc10_hold_raw_4.fill(0.0)
        self._l2_off_ext_raw_4.fill(0.0)
        self._lc10_hold_buf.fill(0.0)
        self._l2_off_ext_buf.fill(0.0)
        for _ in range(self._warmup_ms):
            self._advance_1ms_raw(self._zero_dn, record_stats=False)
        self._sens_pos_buf.fill(0.0)
        self._sens_vel_buf.fill(0.0)
        self._sens_acc_buf.fill(0.0)
        self._sens_load_buf.fill(0.0)
        self._prev_vel.fill(0.0)
        self._sens_pos.fill(0.0)
        self._sens_vel.fill(0.0)
        self._sens_acc.fill(0.0)
        self._sens_load.fill(0.0)
        self._sn_phase.fill(0.0)

        sdata = self.mj_data.sensordata
        self._base_pitch_deg = math.degrees(float(sdata[self._tp_adr])) if self._is_compliant else 0.0
        self._base_roll_deg = math.degrees(float(sdata[self._tr_adr])) if self._is_compliant else 0.0

        self._step_ms = 0
        self._pressed_1ms = [False, False, False, False]
        self._last_up_1ms = [-1000, -1000, -1000, -1000]
        self._pressed_5ms = [False, False, False, False]
        self._last_up_5ms = [-1000, -1000, -1000, -1000]
        self._downs_5ms: list[list[int]] = [[], [], [], []]
        self._ups_5ms: list[list[int]] = [[], [], [], []]
        self._events_finalized = False

        self._peak_key_norm = np.zeros(4, dtype=np.float64)
        self._peak_contact_n = np.zeros(4, dtype=np.float64)
        self._sum_contact_n = np.zeros(4, dtype=np.float64)
        self._contact_steps = np.zeros(4, dtype=np.int64)
        self._first_contact_ms = [-1, -1, -1, -1]
        self._first_actuation_1ms = [-1, -1, -1, -1]
        self._max_abs_pitch_deg = 0.0
        self._max_abs_roll_deg = 0.0
        self._last_tilt_deg = np.zeros(2, dtype=np.float64)
        self._prev_thorax_tilt_deg = np.zeros(2, dtype=np.float64)
        self._last_tilt_5x2 = np.zeros((5, 2), dtype=np.float64)
        self._v_min_mv = float(self.p["e_l_mv"])
        self._v_max_mv = float(self.p["e_l_mv"])

    @property
    def prev_thorax_tilt_deg(self) -> np.ndarray:
        """Thorax `(pitch, roll)` degrees snapshotted strictly BEFORE the latest `step_5ms` call."""
        return self._prev_thorax_tilt_deg.copy()

    @property
    def last_thorax_tilt_deg_5x2(self) -> np.ndarray:
        """Exact 1 ms `(5, 2)` thorax `(pitch, roll)` degrees recorded during the latest `step_5ms` call."""
        return self._last_tilt_5x2.copy()

    def _advance_1ms_raw(self, dn_row: np.ndarray, *, record_stats: bool) -> tuple[float, float]:
        vmin, vmax = _manc_embodied_substep_1ms(
            self._gstep,
            dn_row,
            self._sens_pos,
            self._sens_vel,
            self._sens_acc,
            self._sens_load,
            self._v,
            self._ref,
            self._g_dn_in,
            self._ge,
            self._gi,
            self._neck_buf,
            self._nmj_buf,
            self._nmj_ext_buf,
            self._sens_pos_buf,
            self._sens_vel_buf,
            self._sens_acc_buf,
            self._sens_load_buf,
            self._u_fl,
            self._x_fl,
            self._u_ex,
            self._x_ex,
            self._ca_fl,
            self._f_fl,
            self._ca_ex,
            self._f_ex,
            self._sn_phase,
            PLAYING_DN_INDICES,
            self.conn["exc_indptr"],
            self.conn["exc_indices"],
            self.conn["exc_weights"],
            self.conn["exc_cross_lr"],
            self.conn["inh_indptr"],
            self.conn["inh_indices"],
            self.conn["inh_weights"],
            self.conn["inh_cross_lr"],
            self.inv_c,
            self.v_th,
            self.ref_len,
            self.g_tonic,
            self.conn["sn_leg"],
            self.conn["sn_sub"],
            self.conn["mn_leg"],
            self.conn["mn_role"],
            self._mn_is_ti_flex,
            self._mn_ti_flex_count,
            self._lc10_hold_4,
            self._l2_off_ext_4,
            self._ext_snap_gain,
            self.ro_w,
            self.ro_gain,
            float(self.p["g_dn_per_syn_ns"]),
            float(self.p["g_exc_per_syn_ns"]),
            float(self.p["g_inh_per_syn_ns"]),
            float(self.p["g_sn_per_syn_ns"]),
            float(self.p["e_exc_mv"]),
            float(self.p["e_inh_mv"]),
            float(self.p["e_l_mv"]),
            float(self.p["v_reset_mv"]),
            float(self.p["gl_ns"]),
            self._q_dn,
            self._q_exc,
            self._q_inh,
            self._neck_delay,
            self._nmj_delay,
            self._sens_delay,
            float(self.p["nmj_u0_flex"]),
            self._q_fac_f,
            self._q_rec_f,
            float(self.p["nmj_u0_ext"]),
            self._q_fac_e,
            self._q_rec_e,
            self._q_ca_f,
            self._a_f_f,
            float(self.p["k_force_flex"]),
            self._q_ca_e,
            self._a_f_e,
            float(self.p["k_force_ext"]),
            float(self.mp["gain_coxa_nm"]),
            float(self.mp["gain_ft_nm"]),
            float(self.mp["sarcomere_f_sat"]),
            float(self.mp["feco_pos_scale"]),
            self._sn_thresholds,
            self._sn_sats,
            self._sn_max_hz,
            self.ablate_commissural,
            self.ablate_feco or (not record_stats),
            self.ablate_ext,
            self.n_nodes,
            self.sn_start,
            self.in_start,
            self.mn_start,
            self.an_start,
            self.mj_data.ctrl,
            self._an_fired_scratch,
            self._sn_fired_scratch,
            self._sp_counts,
            record_stats,
        )
        mujoco.mj_step(self.mj_model, self.mj_data)
        sdata = self.mj_data.sensordata
        for k in range(4):
            pos = float(sdata[self._ft_p_adr[k]])
            vel = float(sdata[self._ft_v_adr[k]])
            acc = abs(vel - self._prev_vel[k])
            self._prev_vel[k] = vel
            self._sens_pos[k] = pos if pos > 0.0 else 0.0
            self._sens_vel[k] = vel if vel > 0.0 else 0.0
            self._sens_acc[k] = acc if pos > 0.0 else 0.0
            self._sens_load[k] = float(sdata[self._load_adr[k]])
        self._gstep += 1
        return vmin, vmax

    def step_1ms(self, dn_spikes_1x4: np.ndarray, tonic4_row: np.ndarray | None = None) -> dict:
        """Advance the closed-loop MANC v1.2.3 + 3D MuJoCo body by exactly 1 ms."""
        dn_row = np.ascontiguousarray(dn_spikes_1x4, dtype=np.int8).reshape(4)
        if tonic4_row is not None and (self.g_manc_lc10_hold_ns > 0.0 or self.g_manc_l2_off_ext_ns > 0.0):
            t4 = np.asarray(tonic4_row, dtype=np.float64).reshape(4)
            tref = self.tonic_ref if self.tonic_ref > 1e-6 else 1e-6
            inv_tref = 1.0 / tref
            sdata_pre = self.mj_data.sensordata
            for k in range(4):
                tk = float(t4[k])
                kn_cur = float(sdata_pre[self._key_adr[k]]) * self._inv_travel
                is_holding = self._pressed_1ms[k] or (kn_cur >= 0.5 * self._key_off)
                if self.g_manc_lc10_hold_ns > 0.0 and is_holding and tk > self.tonic_hold_thresh:
                    ratio = tk * inv_tref
                    if ratio > 1.25:
                        ratio = 1.25
                    self._lc10_hold_raw_4[k] = self.g_manc_lc10_hold_ns * ratio
                    self._l2_off_ext_raw_4[k] = 0.0
                elif self.g_manc_l2_off_ext_ns > 0.0 and self._pressed_1ms[k] and tk < 0.0:
                    off_ratio = (-tk) * inv_tref
                    if off_ratio > 1.5:
                        off_ratio = 1.5
                    self._lc10_hold_raw_4[k] = 0.0
                    self._l2_off_ext_raw_4[k] = self.g_manc_l2_off_ext_ns * off_ratio
                else:
                    self._lc10_hold_raw_4[k] = 0.0
                    self._l2_off_ext_raw_4[k] = 0.0
        else:
            self._lc10_hold_raw_4.fill(0.0)
            self._l2_off_ext_raw_4.fill(0.0)

        if self._tonic_delay_ms > 0:
            t_len = self._tonic_delay_ms + 1
            w_slot = self._step_ms % t_len
            self._lc10_hold_buf[w_slot] = self._lc10_hold_raw_4
            self._l2_off_ext_buf[w_slot] = self._l2_off_ext_raw_4
            if self._step_ms >= self._tonic_delay_ms:
                r_slot = (self._step_ms - self._tonic_delay_ms) % t_len
                self._lc10_hold_4[:] = self._lc10_hold_buf[r_slot]
                self._l2_off_ext_4[:] = self._l2_off_ext_buf[r_slot]
            else:
                self._lc10_hold_4.fill(0.0)
                self._l2_off_ext_4.fill(0.0)
        else:
            self._lc10_hold_4[:] = self._lc10_hold_raw_4
            self._l2_off_ext_4[:] = self._l2_off_ext_raw_4
        vmin, vmax = self._advance_1ms_raw(dn_row, record_stats=True)
        if vmin < self._v_min_mv:
            self._v_min_mv = vmin
        if vmax > self._v_max_mv:
            self._v_max_mv = vmax

        self._step_ms += 1
        t_ms = self._step_ms
        sdata = self.mj_data.sensordata
        key_down = np.zeros(4, dtype=np.int8)
        key_norm = np.empty(4, dtype=np.float64)
        contact_n = np.empty(4, dtype=np.float64)

        for k in range(4):
            kn = float(sdata[self._key_adr[k]]) * self._inv_travel
            cf = float(sdata[self._load_adr[k]])
            key_norm[k] = kn
            contact_n[k] = cf
            if kn > self._peak_key_norm[k]:
                self._peak_key_norm[k] = kn
            if kn >= self._key_on and self._first_actuation_1ms[k] < 0:
                self._first_actuation_1ms[k] = t_ms
            if cf > 1e-4:
                if self._first_contact_ms[k] < 0:
                    self._first_contact_ms[k] = t_ms
                if cf > self._peak_contact_n[k]:
                    self._peak_contact_n[k] = cf
                self._sum_contact_n[k] += cf
                self._contact_steps[k] += 1

            if (not self._pressed_1ms[k]) and kn >= self._key_on and (t_ms - self._last_up_1ms[k] >= self._min_rel):
                self._pressed_1ms[k] = True
            elif self._pressed_1ms[k] and kn <= self._key_off:
                self._pressed_1ms[k] = False
                self._last_up_1ms[k] = t_ms
            key_down[k] = 1 if self._pressed_1ms[k] else 0

            if t_ms % 5 == 0:
                if (not self._pressed_5ms[k]) and kn >= self._key_on and (t_ms - self._last_up_5ms[k] >= self._min_rel):
                    self._pressed_5ms[k] = True
                    self._downs_5ms[k].append(t_ms)
                elif self._pressed_5ms[k] and kn <= self._key_off:
                    self._pressed_5ms[k] = False
                    self._ups_5ms[k].append(t_ms)
                    self._last_up_5ms[k] = t_ms

        if self._is_compliant:
            dp = math.degrees(float(sdata[self._tp_adr])) - self._base_pitch_deg
            dr = math.degrees(float(sdata[self._tr_adr])) - self._base_roll_deg
            if abs(dp) > self._max_abs_pitch_deg:
                self._max_abs_pitch_deg = abs(dp)
            if abs(dr) > self._max_abs_roll_deg:
                self._max_abs_roll_deg = abs(dr)
            self._last_tilt_deg[0] = dp
            self._last_tilt_deg[1] = dr

        an_sp = self._an_fired_scratch.copy()
        feco_sp = self._sn_fired_scratch.copy()
        an_rate_hz = (an_sp.astype(np.float64) @ self.an_leg_mask) / (0.001 * self.an_leg_counts)
        return {
            "key_down_4": key_down,
            "key_norm_4": key_norm,
            "contact_n_4": contact_n,
            "an_spikes_121": an_sp,
            "an_rate_hz_4legs": an_rate_hz,
            "feco_spikes_204": feco_sp,
            "thorax_tilt_deg": self._last_tilt_deg.copy(),
        }

    def step_5ms(self, dn_spikes_5x4: np.ndarray, tonic4_row: np.ndarray | None = None) -> dict:
        """Advance the closed-loop MANC v1.2.3 + 3D MuJoCo body by one 5 ms causal frame."""
        dn = np.ascontiguousarray(dn_spikes_5x4, dtype=np.int8)
        assert dn.shape == (5, 4), f"Expected dn_spikes_5x4 shape (5, 4), got {dn.shape}"
        t4_arr = None if tonic4_row is None else np.asarray(tonic4_row, dtype=np.float64)

        # Snapshot pre-step thorax tilt before the 5 ms MuJoCo step to prevent causal leakage
        self._prev_thorax_tilt_deg = self._last_tilt_deg.copy()

        key_down_5x4 = np.empty((5, 4), dtype=np.int8)
        key_norm_5x4 = np.empty((5, 4), dtype=np.float64)
        contact_n_5x4 = np.empty((5, 4), dtype=np.float64)
        an_spikes_5x121 = np.empty((5, self.n_an), dtype=np.int8)
        feco_spikes_5x204 = np.empty((5, self.n_sn), dtype=np.int8)
        thorax_tilt_deg_5x2 = np.empty((5, 2), dtype=np.float64)

        for s_i in range(5):
            t4_i = None if t4_arr is None else (t4_arr if t4_arr.ndim == 1 else t4_arr[s_i])
            r1 = self.step_1ms(dn[s_i], tonic4_row=t4_i)
            key_down_5x4[s_i] = r1["key_down_4"]
            key_norm_5x4[s_i] = r1["key_norm_4"]
            contact_n_5x4[s_i] = r1["contact_n_4"]
            an_spikes_5x121[s_i] = r1["an_spikes_121"]
            feco_spikes_5x204[s_i] = r1["feco_spikes_204"]
            thorax_tilt_deg_5x2[s_i] = r1["thorax_tilt_deg"]

        self._last_tilt_5x2 = thorax_tilt_deg_5x2
        an_counts_4 = an_spikes_5x121.sum(axis=0).astype(np.float64) @ self.an_leg_mask
        an_rate_hz_4legs = an_counts_4 / (0.005 * self.an_leg_counts)
        return {
            "key_down_5x4": key_down_5x4,
            "key_norm_5x4": key_norm_5x4,
            "contact_n_5x4": contact_n_5x4,
            "an_spikes_5x121": an_spikes_5x121,
            "an_rate_hz_4legs": an_rate_hz_4legs,
            "feco_spikes_5x204": feco_spikes_5x204,
            "thorax_tilt_deg": self._last_tilt_deg.copy(),
        }

    def finalize_events(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return verified 5 ms OD9 key-down and key-up event arrays."""
        end_5ms = (self._step_ms // 5) * 5
        downs = []
        ups = []
        for k in range(4):
            d_list = list(self._downs_5ms[k])
            u_list = list(self._ups_5ms[k])
            while d_list and d_list[-1] + 30 > self._step_ms:
                d_list.pop()
                if len(u_list) > len(d_list):
                    u_list.pop()
            if len(u_list) < len(d_list):
                u_list.append(end_5ms)
            d_arr = np.asarray(d_list, dtype=np.int64)
            u_arr = np.asarray(u_list, dtype=np.int64)
            verify_switch_events(d_arr, u_arr, self._min_rel)
            downs.append(d_arr)
            ups.append(u_arr)
        return downs, ups

    def get_metrics(self) -> dict:
        """Return full episode biomechanical and neurobiological summary metrics."""
        downs, ups = self.finalize_events()
        dur_s = max(self._step_ms * 0.001, 1e-6)
        mn_leg = self.conn["mn_leg"]
        mn_role = self.conn["mn_role"]
        mn_sp_by_leg = [
            int(
                sum(
                    self._sp_counts[self.mn_start + mi]
                    for mi in range(len(mn_leg))
                    if int(mn_leg[mi]) == k and int(mn_role[mi]) != 2
                )
            )
            for k in range(4)
        ]
        mn_ext_spikes = int(
            sum(self._sp_counts[self.mn_start + mi] for mi in range(len(mn_leg)) if int(mn_role[mi]) == 2)
        )
        an_sp_vec = self._sp_counts[self.an_start :].astype(np.float64)
        an_rate_hz_4legs = (an_sp_vec @ self.an_leg_mask) / (dur_s * self.an_leg_counts)
        mean_contact_active_n = [
            float(self._sum_contact_n[k] / self._contact_steps[k]) if self._contact_steps[k] > 0 else 0.0
            for k in range(4)
        ]
        holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]

        return dict(
            mode=self.mode,
            readout=self.readout_mode,
            step_ms=int(self._step_ms),
            downs=downs,
            ups=ups,
            mean_hold_ms=holds,
            peak_key_norm=[float(x) for x in self._peak_key_norm],
            peak_contact_n=[float(x) for x in self._peak_contact_n],
            mean_contact_active_n=mean_contact_active_n,
            peak_contact_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in self._peak_contact_n],
            mean_contact_active_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in mean_contact_active_n],
            contact_ms=[int(x) for x in self._contact_steps],
            first_contact_ms=list(self._first_contact_ms),
            first_actuation_1ms=list(self._first_actuation_1ms),
            max_abs_pitch_deg=float(self._max_abs_pitch_deg),
            max_abs_roll_deg=float(self._max_abs_roll_deg),
            v_min_mv=float(self._v_min_mv),
            v_max_mv=float(self._v_max_mv),
            sn_spikes=int(self._sp_counts[self.sn_start : self.in_start].sum()),
            in_spikes=int(self._sp_counts[self.in_start : self.mn_start].sum()),
            mn_spikes_by_leg=mn_sp_by_leg,
            mn_ext_spikes=mn_ext_spikes,
            mn_ext_hz=float(mn_ext_spikes / (float(max(1, int(np.sum(mn_role == 2)))) * dur_s)),
            an_spikes=int(an_sp_vec.sum()),
            an_rate_hz_4legs=[float(x) for x in an_rate_hz_4legs],
            sp_counts=self._sp_counts.copy(),
        )


def simulate_manc_embodied(
    dn_spikes_1ms: np.ndarray,
    *,
    conn: dict | None = None,
    mode: str = "tethered",
    readout: str = "selective_ensemble",
    readout_w: np.ndarray | None = None,
    ablate_commissural: bool = False,
    ablate_feco: bool = False,
    ablate_ext: bool = False,
    step_mode: str = "5ms",
    record_traces: bool = False,
) -> dict:
    """Simulate a 1 ms DN spike train `[n_ms, 4]` through `MancEmbodiedBody`."""
    dn = np.ascontiguousarray(dn_spikes_1ms, dtype=np.int8)
    assert dn.ndim == 2 and dn.shape[1] == 4, f"Expected (n_ms, 4), got {dn.shape}"
    n_ms = int(dn.shape[0])
    body = MancEmbodiedBody(
        conn=conn,
        mode=mode,
        readout=readout,
        readout_w=readout_w,
        ablate_commissural=ablate_commissural,
        ablate_feco=ablate_feco,
        ablate_ext=ablate_ext,
    )
    t0 = time.perf_counter()
    if record_traces:
        key_1ms = np.empty((n_ms, 4), dtype=np.float32)
        cf_1ms = np.empty((n_ms, 4), dtype=np.float32)
        an_1ms = np.empty((n_ms, body.n_an), dtype=np.int8)
        feco_1ms = np.empty((n_ms, body.n_sn), dtype=np.int8)
        tilt_1ms = np.empty((n_ms, 2), dtype=np.float32)
    else:
        key_1ms = cf_1ms = an_1ms = feco_1ms = tilt_1ms = None

    if step_mode == "5ms" and n_ms % 5 == 0:
        n_frames = n_ms // 5
        for f in range(n_frames):
            s0 = f * 5
            res = body.step_5ms(dn[s0 : s0 + 5])
            if record_traces:
                key_1ms[s0 : s0 + 5] = res["key_norm_5x4"]
                cf_1ms[s0 : s0 + 5] = res["contact_n_5x4"]
                an_1ms[s0 : s0 + 5] = res["an_spikes_5x121"]
                feco_1ms[s0 : s0 + 5] = res["feco_spikes_5x204"]
                tilt_1ms[s0 : s0 + 5] = body.last_thorax_tilt_deg_5x2
    else:
        for s in range(n_ms):
            res = body.step_1ms(dn[s])
            if record_traces:
                key_1ms[s] = res["key_norm_4"]
                cf_1ms[s] = res["contact_n_4"]
                an_1ms[s] = res["an_spikes_121"]
                feco_1ms[s] = res["feco_spikes_204"]
                tilt_1ms[s] = res["thorax_tilt_deg"]

    wall_s = time.perf_counter() - t0
    out = body.get_metrics()
    out["wall_s"] = round(wall_s, 3)
    out["ms_per_sim_s"] = round((wall_s * 1000.0) / max(n_ms * 0.001, 1e-6), 2)
    if record_traces:
        out["key_1ms"] = key_1ms
        out["cf_1ms"] = cf_1ms
        out["an_1ms"] = an_1ms
        out["feco_1ms"] = feco_1ms
        out["tilt_1ms"] = tilt_1ms
    return out


# ---------------------------------------------------------------------------
# 3. Five Open-Loop Biomechanics & Neurobiology Verification Gates
# ---------------------------------------------------------------------------

def _verify_live_brain_chunk5ms_vs_1ms(conn: dict, ro_sel: np.ndarray) -> dict:
    """Verify live `level5_unified_bio` Brain <-> `MancEmbodiedBody` 5 ms vs 1 ms equivalence."""
    uconn = l5.load_unified_connectome()
    bconn = load_bilateral_connectome()
    kl, kr, d4, _, _, _ = load_any_bilateral_stream(7201, "song")
    n_sub = 120  # 600 ms closed-loop episode
    kl_s = np.asarray(kl[:n_sub], dtype=np.float64)
    kr_s = np.asarray(kr[:n_sub], dtype=np.float64)
    d4_s = np.asarray(d4[:n_sub], dtype=np.float64)
    cfg = l5.DEFAULT_UNIFIED_CFG

    # Build default initial brain state and extract exact 1 ms DN spikes for 600 ms
    w_mid = 0.5 * float(cfg["w_max"])
    n_aud = int(cfg["n_aud_relays"])
    wpf_l = np.full((7, 147), w_mid, dtype=np.float64) * bconn["bin_l"]
    wpf_r = np.full((4, 148), w_mid, dtype=np.float64) * bconn["bin_r"]
    wpf_a = np.full((6, 128), w_mid, dtype=np.float64) * uconn["bin_ab"]
    aw_l = np.full((7, n_aud), w_mid, dtype=np.float64)
    aw_r = np.full((4, n_aud), w_mid, dtype=np.float64)
    aw_a = np.full((6, n_aud), w_mid, dtype=np.float64)
    init_st = (
        wpf_l, wpf_l.copy(), wpf_l.copy(), wpf_l.copy(),
        wpf_r, wpf_r.copy(), wpf_r.copy(), wpf_r.copy(),
        wpf_a, wpf_a.copy(), wpf_a.copy(), wpf_a.copy(),
        aw_l, aw_l.copy(), aw_l.copy(), aw_l.copy(),
        aw_r, aw_r.copy(), aw_r.copy(), aw_r.copy(),
        aw_a, aw_a.copy(), aw_a.copy(), aw_a.copy(),
        np.zeros(7, dtype=np.float64), np.zeros(4, dtype=np.float64), np.zeros(6, dtype=np.float64),
    )
    dn_sp, _ = extract_level5_eval_dn_spikes(
        kl_s, kr_s, d4_s, seed=7201, rng_seed=720140, init_state=init_st, cfg=cfg, bconn=bconn, uconn=uconn
    )

    out_modes = {}
    for mname in ("tethered", "compliant"):
        b5 = MancEmbodiedBody(conn=conn, mode=mname, readout_w=ro_sel)
        b1 = MancEmbodiedBody(conn=conn, mode=mname, readout_w=ro_sel)
        t5_list, t1_list = [], []
        t0 = time.perf_counter()
        for f in range(n_sub):
            t5_list.append(b5.step_5ms(dn_sp[f * 5 : (f + 1) * 5]))
        w5 = time.perf_counter() - t0

        t0 = time.perf_counter()
        for f in range(n_sub):
            kd = np.empty((5, 4), dtype=np.int8)
            kn = np.empty((5, 4), dtype=np.float64)
            cf = np.empty((5, 4), dtype=np.float64)
            an = np.empty((5, b1.n_an), dtype=np.int8)
            fc = np.empty((5, b1.n_sn), dtype=np.int8)
            for s_i in range(5):
                r1 = b1.step_1ms(dn_sp[f * 5 + s_i])
                kd[s_i] = r1["key_down_4"]
                kn[s_i] = r1["key_norm_4"]
                cf[s_i] = r1["contact_n_4"]
                an[s_i] = r1["an_spikes_121"]
                fc[s_i] = r1["feco_spikes_204"]
            an_rate = (an.sum(axis=0).astype(np.float64) @ b1.an_leg_mask) / (0.005 * b1.an_leg_counts)
            t1_list.append(
                {
                    "key_down_5x4": kd,
                    "key_norm_5x4": kn,
                    "contact_n_5x4": cf,
                    "an_spikes_5x121": an,
                    "an_rate_hz_4legs": an_rate,
                    "feco_spikes_5x204": fc,
                    "thorax_tilt_deg": r1["thorax_tilt_deg"],
                }
            )
        w1 = time.perf_counter() - t0

        bit_exact = all(
            np.array_equal(a["key_down_5x4"], b["key_down_5x4"])
            and np.array_equal(a["key_norm_5x4"], b["key_norm_5x4"])
            and np.array_equal(a["contact_n_5x4"], b["contact_n_5x4"])
            and np.array_equal(a["an_spikes_5x121"], b["an_spikes_5x121"])
            and np.array_equal(a["an_rate_hz_4legs"], b["an_rate_hz_4legs"])
            and np.array_equal(a["feco_spikes_5x204"], b["feco_spikes_5x204"])
            and np.array_equal(a["thorax_tilt_deg"], b["thorax_tilt_deg"])
            for a, b in zip(t5_list, t1_list)
        )
        m5 = b5.get_metrics()
        m1 = b1.get_metrics()
        events_eq = all(np.array_equal(m5["downs"][k], m1["downs"][k]) and np.array_equal(m5["ups"][k], m1["ups"][k]) for k in range(4))
        out_modes[mname] = {
            "bit_exact": bool(bit_exact and events_eq),
            "wall_5ms_s": round(w5, 3),
            "wall_1ms_s": round(w1, 3),
            "throughput_ms_per_sim_s": round((w5 * 1000.0) / (n_sub * 0.005), 2),
        }
    return {"passed": all(v["bit_exact"] for v in out_modes.values()), "modes": out_modes}


def verify_open_loop_gates(conn: dict | None = None) -> dict:
    """Run all 5 open-loop 3D MuJoCo + MANC v1.2.3 biomechanical & neurobiological gates."""
    if conn is None:
        conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    ro_sel, sel_meta = compute_selective_ensemble_readout(conn, MANC_VNC_PARAMS)
    ro_lit = build_literal_mn_readout(conn)
    e_k = float(MANC_VNC_PARAMS["e_k_mv"])
    e_exc = float(MANC_VNC_PARAMS["e_exc_mv"])

    # Gate 1: Zero spontaneous rest (2,000 ms silent DNs -> 0 presses, 0.0 N, ~9.5 Hz Ti_ext, bounded V)
    rest = simulate_manc_embodied(np.zeros((2000, 4), dtype=np.int8), conn=conn, mode="tethered", readout_w=ro_sel)
    g1 = (
        all(len(d) == 0 for d in rest["downs"])
        and max(rest["peak_contact_n"]) == 0.0
        and max(rest["peak_key_norm"]) < 0.05
        and rest["sn_spikes"] == 0
        and rest["in_spikes"] == 0
        and rest["an_spikes"] == 0
        and sum(rest["mn_spikes_by_leg"]) == 0
        and 7.5 <= rest["mn_ext_hz"] <= 12.5
        and e_k <= rest["v_min_mv"] <= rest["v_max_mv"] <= e_exc
    )

    # Gate 2: Single-spike 3D actuation (~25-32 ms latency) & 3D FeCO/CS -> MANC IN -> AN recruitment
    # Plus compliant 2-DoF thorax recoil & honest literal_mn open-loop report
    lat_1sp, hold_1sp, cf_1sp, cf_lat_1sp = {}, {}, {}, {}
    tap10_an_intact, tap10_an_nofeco, tap10_sn = {}, {}, {}
    lit_burst = {}

    for k, name in enumerate(PLAYING_DN_NAMES):
        dn1 = np.zeros((300, 4), dtype=np.int8)
        dn1[19, k] = 1  # spike at t=20 ms
        r1 = simulate_manc_embodied(dn1, conn=conn, mode="tethered", readout_w=ro_sel)
        lat_1sp[name] = int(r1["downs"][k][0]) - 20 if len(r1["downs"][k]) == 1 else -1
        hold_1sp[name] = int(r1["ups"][k][0] - r1["downs"][k][0]) if (len(r1["downs"][k]) == 1 and len(r1["ups"][k]) == 1) else -1
        cf_1sp[name] = round(r1["peak_contact_n"][k], 3)
        cf_lat_1sp[name] = int(r1["first_contact_ms"][k]) - 20 if r1["first_contact_ms"][k] > 0 else -1

        dn10 = np.zeros((1200, 4), dtype=np.int8)
        dn10[49:1000:100, k] = 1
        r10_int = simulate_manc_embodied(dn10, conn=conn, mode="tethered", readout_w=ro_sel)
        r10_nf = simulate_manc_embodied(dn10, conn=conn, mode="tethered", readout_w=ro_sel, ablate_feco=True)
        tap10_an_intact[name] = int(r10_int["an_spikes"])
        tap10_an_nofeco[name] = int(r10_nf["an_spikes"])
        tap10_sn[name] = int(r10_int["sn_spikes"])

        # Honest open-loop literal_mn readout (5x100Hz burst)
        dn_lit = np.zeros((300, 4), dtype=np.int8)
        dn_lit[19:69:10, k] = 1
        rl = simulate_manc_embodied(dn_lit, conn=conn, mode="tethered", readout="literal_mn", readout_w=ro_lit)
        lit_burst[name] = {
            "downs_counts": [len(d) for d in rl["downs"]],
            "peak_key_norm": [round(x, 3) for x in rl["peak_key_norm"]],
            "peak_contact_n": [round(x, 2) for x in rl["peak_contact_n"]],
        }

    # Compliant 4-leg quad check
    dn_quad = np.zeros((500, 4), dtype=np.int8)
    dn_quad[49, :] = 1
    rq_teth = simulate_manc_embodied(dn_quad, conn=conn, mode="tethered", readout_w=ro_sel)
    rq_comp = simulate_manc_embodied(dn_quad, conn=conn, mode="compliant", readout_w=ro_sel)

    tot_an_intact = sum(tap10_an_intact.values())
    tot_an_nofeco = sum(tap10_an_nofeco.values())
    g2 = (
        all(20 <= lat_1sp[nm] <= 35 and 10 <= cf_lat_1sp[nm] < lat_1sp[nm] and cf_1sp[nm] > 5.0 for nm in PLAYING_DN_NAMES)
        and all(tap10_sn[nm] > 200 and tap10_an_intact[nm] > tap10_an_nofeco[nm] for nm in PLAYING_DN_NAMES)
        and tot_an_intact >= tot_an_nofeco + 50
        and rq_teth["max_abs_pitch_deg"] == 0.0
        and rq_comp["max_abs_pitch_deg"] > 1.0
    )

    # Gate 3: Sustained 500 ms @ 60 Hz hold + 10 Hz tapping (>= 9/10) + empirical 16-18 Hz fusion ceiling
    hold_500, taps_10hz, taps_16hz, taps_18hz, max_hold_16hz = {}, {}, {}, {}, {}
    for k, name in enumerate(PLAYING_DN_NAMES):
        dn_b = np.zeros((750, 4), dtype=np.int8)
        dn_b[19:519:16, k] = 1
        rb = simulate_manc_embodied(dn_b, conn=conn, mode="tethered", readout_w=ro_sel)
        hold_500[name] = int(rb["ups"][k][0] - rb["downs"][k][0]) if (len(rb["downs"][k]) == 1 and len(rb["ups"][k]) == 1) else -1

        dn10 = np.zeros((1200, 4), dtype=np.int8)
        dn10[49:1000:100, k] = 1
        r10 = simulate_manc_embodied(dn10, conn=conn, mode="tethered", readout_w=ro_sel)
        taps_10hz[name] = int(len(r10["downs"][k]))

        dn16 = np.zeros((1200, 4), dtype=np.int8)
        dn16[49:1049:62, k] = 1
        r16 = simulate_manc_embodied(dn16, conn=conn, mode="tethered", readout_w=ro_sel)
        taps_16hz[name] = int(len(r16["downs"][k]))
        max_hold_16hz[name] = int(max(r16["ups"][k] - r16["downs"][k])) if len(r16["downs"][k]) else 0

        dn18 = np.zeros((1200, 4), dtype=np.int8)
        dn18[49:1049:55, k] = 1
        r18 = simulate_manc_embodied(dn18, conn=conn, mode="tethered", readout_w=ro_sel)
        taps_18hz[name] = int(len(r18["downs"][k]))

    g3 = (
        all(h >= 480 for h in hold_500.values())
        and all(taps_10hz[nm] >= 9 for nm in PLAYING_DN_NAMES)
        and all(taps_16hz[nm] < 16 and taps_18hz[nm] < 16 for nm in PLAYING_DN_NAMES)
    )

    # Gate 4: Commissural L<->R crosstalk in 3D during unilateral DNg13_L leg tapping
    in_s = int(conn["in_start"])
    an_s = int(conn["an_start"])
    opp_r_mask = conn["node_side"] == 1
    opp_r_mask[:in_s] = False
    opp_r_mask[an_s:] = False

    dn_g13 = np.zeros((600, 4), dtype=np.int8)
    dn_g13[49:500:100, 1] = 1  # unilateral L2/D 10 Hz tapping
    r_comm_int = simulate_manc_embodied(dn_g13, conn=conn, mode="tethered", readout_w=ro_sel)
    r_comm_abl = simulate_manc_embodied(dn_g13, conn=conn, mode="tethered", readout_w=ro_sel, ablate_commissural=True)
    contra_int_in_mn = int(r_comm_int["sp_counts"][opp_r_mask].sum())
    contra_abl_in_mn = int(r_comm_abl["sp_counts"][opp_r_mask].sum())
    contra_int_mn = r_comm_int["mn_spikes_by_leg"][2] + r_comm_int["mn_spikes_by_leg"][3]
    contra_abl_mn = r_comm_abl["mn_spikes_by_leg"][2] + r_comm_abl["mn_spikes_by_leg"][3]
    g4 = contra_int_in_mn >= 200 and contra_abl_in_mn <= 0.15 * contra_int_in_mn and contra_abl_mn == 0

    # Gate 5: 5 ms causal chunking vs 1 ms interleaved stepping bit-exact equivalence
    g5_res = _verify_live_brain_chunk5ms_vs_1ms(conn, ro_sel)
    g5 = g5_res["passed"]

    gates = {
        "gate1_zero_spontaneous_rest": bool(g1),
        "gate2_3d_actuation_and_feco": bool(g2),
        "gate3_sustained_hold_and_ceiling": bool(g3),
        "gate4_commissural_crosstalk_3d": bool(g4),
        "gate5_5ms_chunk_equivalence": bool(g5),
    }
    details = {
        "selective_ensemble_meta": sel_meta,
        "gate1_rest": {
            "downs": [len(d) for d in rest["downs"]],
            "peak_contact_n": [round(x, 5) for x in rest["peak_contact_n"]],
            "peak_key_norm": [round(x, 5) for x in rest["peak_key_norm"]],
            "sn_spikes": rest["sn_spikes"],
            "in_spikes": rest["in_spikes"],
            "an_spikes": rest["an_spikes"],
            "mn_ext_hz": round(rest["mn_ext_hz"], 3),
            "v_bounds_mv": [round(rest["v_min_mv"], 3), round(rest["v_max_mv"], 3)],
        },
        "gate2_3d_actuation_and_feco": {
            "single_spike_latency_ms": lat_1sp,
            "single_spike_contact_onset_ms": cf_lat_1sp,
            "single_spike_hold_ms": hold_1sp,
            "single_spike_peak_contact_n": cf_1sp,
            "tap10hz_sn_spikes": tap10_sn,
            "tap10hz_an_intact_spikes": tap10_an_intact,
            "tap10hz_an_nofeco_spikes": tap10_an_nofeco,
            "tap10hz_an_delta_spikes": {nm: tap10_an_intact[nm] - tap10_an_nofeco[nm] for nm in PLAYING_DN_NAMES},
            "total_10hz_an_intact": tot_an_intact,
            "total_10hz_an_nofeco": tot_an_nofeco,
            "compliant_quad_pitch_deg": round(rq_comp["max_abs_pitch_deg"], 3),
            "tethered_quad_pitch_deg": round(rq_teth["max_abs_pitch_deg"], 3),
            "literal_mn_5x100hz_open_loop": lit_burst,
        },
        "gate3_sustained_and_ceiling": {
            "sustained_500ms_hold_ms": hold_500,
            "taps_10hz_of_10": taps_10hz,
            "taps_16hz_of_17": taps_16hz,
            "taps_18hz_of_19": taps_18hz,
            "max_hold_16hz_ms": max_hold_16hz,
        },
        "gate4_commissural_crosstalk": {
            "contra_in_mn_intact_sp": contra_int_in_mn,
            "contra_in_mn_ablated_sp": contra_abl_in_mn,
            "contra_mn_intact_sp": contra_int_mn,
            "contra_mn_ablated_sp": contra_abl_mn,
        },
        "gate5_5ms_chunk_equivalence": g5_res,
    }
    return {
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "details": details,
        "ro_sel": ro_sel,
    }


# ---------------------------------------------------------------------------
# 4. Apples-to-Apples Dev 3-Seed Closed-Loop Replay Benchmark
# ---------------------------------------------------------------------------

def _score_embodied(seed: int, phase: str, res: dict, targets_per_key, *, rotate: bool = False) -> dict:
    row = score_four_keys(seed, phase, res["downs"], targets_per_key, rotate=rotate)
    row["peak_contact_n"] = round(float(max(res["peak_contact_n"])), 3)
    active_cfs = [x for x in res.get("mean_contact_active_n", ()) if x > 0.0]
    row["mean_contact_active_n"] = round(float(np.mean(active_cfs)) if active_cfs else 0.0, 3)
    row["peak_contact_real_uN"] = round(row["peak_contact_n"] * MODEL_N_TO_REAL_UN, 1)
    row["max_abs_pitch_deg"] = round(float(res["max_abs_pitch_deg"]), 3)
    row["max_abs_roll_deg"] = round(float(res["max_abs_roll_deg"]), 3)
    if "an_spikes" in res:
        row["sn_spikes"] = int(res["sn_spikes"])
        row["in_spikes"] = int(res["in_spikes"])
        row["an_spikes"] = int(res["an_spikes"])
        row["an_rate_hz_4legs"] = [round(float(x), 2) for x in res["an_rate_hz_4legs"]]
        row["ms_per_sim_s"] = float(res["ms_per_sim_s"])
    return row


def _eval_one_seed_worker(seed: int) -> tuple[str, dict]:
    """Run exact Level 5 (`level5_unified_bio.py`) DN extraction + 4-model replay for one seed."""
    seed = int(seed)
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(conn, MANC_VNC_PARAMS)
    bconn = load_bilateral_connectome()
    uconn = l5.load_unified_connectome()
    cfg = l5.DEFAULT_UNIFIED_CFG

    kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
    kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
    kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
    kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
    kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

    tr = l5.run_unified_level5_episode(
        kl_st, kr_st, d4_st, t_st, seed=seed, rng_seed=seed * 100 + 1,
        regime="compartment_da", training=True, init_state=None, cfg=cfg, unified_conn=uconn,
    )
    pr = l5.run_unified_level5_episode(
        kl_pr, kr_pr, d4_pr, t_pr, seed=seed, rng_seed=seed * 100 + 30,
        regime="compartment_da", training=True, init_state=tr["state"], cfg=cfg, unified_conn=uconn,
    )

    seed_res: dict = {
        "stylized_20_1d": {},
        "stylized_20_mujoco_3d": {},
        "manc_1394_mujoco_3d_tethered": {},
    }
    if seed == 7201:
        seed_res["manc_1394_mujoco_3d_compliant"] = {}

    eval_specs = (
        ("singles", "singles", "trained", kl_si, kr_si, d4_si, t_si, seed * 100 + 10, tr["state"], False, "sync"),
        ("singles", "singles", "visual_off", kl_si, kr_si, d4_si, t_si, seed * 100 + 10, tr["state"], True, "muted"),
        ("chords_post", "chords", "trained", kl_ch, kr_ch, d4_ch, t_ch, seed * 100 + 35, pr["state"], False, "sync"),
        ("chords_post", "chords", "visual_off", kl_ch, kr_ch, d4_ch, t_ch, seed * 100 + 35, pr["state"], True, "muted"),
        ("song", "song", "av_sync", kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, pr["state"], False, "sync"),
        ("song", "song", "visual_off", kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, pr["state"], True, "muted"),
    )

    for phase, sc_phase, arm, kl_e, kr_e, d4_e, t_e, rseed, st_in, voff, amode in eval_specs:
        dn_sp, downs_1d = extract_level5_eval_dn_spikes(
            kl_e, kr_e, d4_e, seed=seed, rng_seed=rseed, init_state=st_in,
            cfg=cfg, bconn=bconn, uconn=uconn, visual_off=voff, audio_mode=amode,
        )
        r_sty3d = simulate_coba_vnc_mujoco(dn_sp.astype(np.float64), mode="tethered")
        r_manc_t = simulate_manc_embodied(dn_sp, conn=conn, mode="tethered", readout_w=ro_sel)

        seed_res["stylized_20_1d"].setdefault(phase, {})[arm] = score_four_keys(seed, sc_phase, downs_1d, t_e)
        seed_res["stylized_20_mujoco_3d"].setdefault(phase, {})[arm] = _score_embodied(seed, sc_phase, r_sty3d, t_e)
        seed_res["manc_1394_mujoco_3d_tethered"].setdefault(phase, {})[arm] = _score_embodied(seed, sc_phase, r_manc_t, t_e)

        if arm in ("trained", "av_sync"):
            seed_res["stylized_20_1d"][phase]["rotated"] = score_four_keys(seed, sc_phase, downs_1d, t_e, rotate=True)
            seed_res["stylized_20_mujoco_3d"][phase]["rotated"] = _score_embodied(seed, sc_phase, r_sty3d, t_e, rotate=True)
            seed_res["manc_1394_mujoco_3d_tethered"][phase]["rotated"] = _score_embodied(seed, sc_phase, r_manc_t, t_e, rotate=True)

        if seed == 7201:
            r_manc_c = simulate_manc_embodied(dn_sp, conn=conn, mode="compliant", readout_w=ro_sel)
            seed_res["manc_1394_mujoco_3d_compliant"].setdefault(phase, {})[arm] = _score_embodied(seed, sc_phase, r_manc_c, t_e)
            if arm in ("trained", "av_sync"):
                seed_res["manc_1394_mujoco_3d_compliant"][phase]["rotated"] = _score_embodied(seed, sc_phase, r_manc_c, t_e, rotate=True)

    return str(seed), seed_res


def benchmark_dev_3seed_replay(seeds=LANE_SEEDS) -> dict:
    """Apples-to-apples dev 3-seed comparison using identical trained Level 5 DN spikes."""
    phase_arms = (
        ("singles", ("trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("av_sync", "rotated", "visual_off")),
    )
    per_seed = {}
    with ProcessPoolExecutor(max_workers=min(3, len(seeds))) as pool:
        for s_key, s_res in pool.map(_eval_one_seed_worker, [int(s) for s in seeds]):
            per_seed[s_key] = s_res

    agg = {}
    for mkey in ("stylized_20_1d", "stylized_20_mujoco_3d", "manc_1394_mujoco_3d_tethered"):
        model_per_seed = {s: per_seed[s][mkey] for s in per_seed}
        agg[mkey] = l5._aggregate_phase_arms(model_per_seed, seeds, phase_arms)
        # Preserve extra physical & AN telemetry averages
        for phase, arms in phase_arms:
            for arm in arms:
                rows = [per_seed[str(int(s))][mkey][phase][arm] for s in seeds]
                if "peak_contact_n" in rows[0]:
                    agg[mkey][phase][arm]["peak_contact_n"] = round(float(np.mean([r["peak_contact_n"] for r in rows])), 3)
                if "an_spikes" in rows[0]:
                    agg[mkey][phase][arm]["an_spikes"] = round(float(np.mean([r["an_spikes"] for r in rows])), 1)
                    agg[mkey][phase][arm]["an_rate_hz_4legs"] = [
                        round(float(np.mean([r["an_rate_hz_4legs"][k] for r in rows])), 2) for k in range(4)
                    ]
                    agg[mkey][phase][arm]["ms_per_sim_s"] = round(float(np.mean([r["ms_per_sim_s"] for r in rows])), 2)

    return {
        "dn_source": "level5_unified_bio.py (Level 5 v1 compartment_da, exact bit-identical DN spike extractor)",
        "per_seed": per_seed,
        "dev_3seed": agg,
        "compliant_7201": per_seed.get("7201", {}).get("manc_1394_mujoco_3d_compliant", {}),
    }


# ---------------------------------------------------------------------------
# 5. Report Rendering & CLI Runner
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    dev = summary["dev_3seed_comparison"]
    comp = summary["compliant_7201"]

    lines = [
        "# Wave 2 · Track 1: Literal `1,394`-Neuron `MANC v1.2.3` VNC Coupled Live to 3D MuJoCo Fly (`manc-embodied-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/manc_embodied_fly.py) · [Tests](../../tests/test_manc_embodied_fly.py)",
        "",
        "Couples the unmodified **1,394-neuron 100% conductance-based (`COBA`, 1 ms) Janelia FlyEM `MANC v1.2.3`** VNC (`manc_v12_vnc.py`) directly to the **3D articulated NeuroMechFly v2 MuJoCo legs** (`embodied_fly_leg.py`, `tethered` & `compliant` 2-DoF thorax) with real 3D `FeCO_club/claw/hook` + `<touch>` `CS_trochanter` feedback (`5 ms` delay) driving `796` VNC INs and `121` Ascending Neurons (`ANs`). Exposes the modular `MancEmbodiedBody` class with `reset()` and `step_5ms(dn_spikes_5x4)`.",
        "",
        "## 1. Five Open-Loop 3D Biomechanics & Neurobiology Gates (`all_gates_passed = " + str(summary["all_gates_passed"]) + "`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `zero_spontaneous_rest` | **{'PASS' if g['gate1_zero_spontaneous_rest'] else 'FAIL'}** | `0` rest presses over 2 s, `0.0 N` keycap force, `0` SN/IN/AN/flexor spikes, `Ti_ext = {gd['gate1_rest']['mn_ext_hz']:.2f} Hz`, `V in {gd['gate1_rest']['v_bounds_mv']} mV` |",
        f"| 2. `3d_actuation_and_feco` | **{'PASS' if g['gate2_3d_actuation_and_feco'] else 'FAIL'}** | 1-spike latency `{list(gd['gate2_3d_actuation_and_feco']['single_spike_latency_ms'].values())} ms` (contact onset `{list(gd['gate2_3d_actuation_and_feco']['single_spike_contact_onset_ms'].values())} ms`, force `{list(gd['gate2_3d_actuation_and_feco']['single_spike_peak_contact_n'].values())} N`); 10 Hz tapping `AN` spikes `{gd['gate2_3d_actuation_and_feco']['total_10hz_an_intact']}` intact vs `{gd['gate2_3d_actuation_and_feco']['total_10hz_an_nofeco']}` FeCO-ablated (`+{gd['gate2_3d_actuation_and_feco']['total_10hz_an_intact'] - gd['gate2_3d_actuation_and_feco']['total_10hz_an_nofeco']}` AN spikes vs `0` at rest); compliant quad pitch `{gd['gate2_3d_actuation_and_feco']['compliant_quad_pitch_deg']:.2f}°` |",
        f"| 3. `sustained_hold_and_ceiling` | **{'PASS' if g['gate3_sustained_hold_and_ceiling'] else 'FAIL'}** | 500 ms@60 Hz holds `{list(gd['gate3_sustained_and_ceiling']['sustained_500ms_hold_ms'].values())} ms`; 10 Hz taps `{list(gd['gate3_sustained_and_ceiling']['taps_10hz_of_10'].values())}/10` vs 16 Hz `{list(gd['gate3_sustained_and_ceiling']['taps_16hz_of_17'].values())}` & 18 Hz `{list(gd['gate3_sustained_and_ceiling']['taps_18hz_of_19'].values())}` fused |",
        f"| 4. `commissural_crosstalk_3d` | **{'PASS' if g['gate4_commissural_crosstalk_3d'] else 'FAIL'}** | `DNg13_L` unilateral 3D tapping contralateral `R` `IN+MN` spikes: `{gd['gate4_commissural_crosstalk']['contra_in_mn_intact_sp']}` intact -> `{gd['gate4_commissural_crosstalk']['contra_in_mn_ablated_sp']}` cross-LR ablated (`MN {gd['gate4_commissural_crosstalk']['contra_mn_intact_sp']}->{gd['gate4_commissural_crosstalk']['contra_mn_ablated_sp']}`) |",
        f"| 5. `5ms_chunk_equivalence` | **{'PASS' if g['gate5_5ms_chunk_equivalence'] else 'FAIL'}** | Bit-exact `step_5ms` vs `1 ms` interleaved: tethered=`{gd['gate5_5ms_chunk_equivalence']['modes']['tethered']['bit_exact']}` (`{gd['gate5_5ms_chunk_equivalence']['modes']['tethered']['throughput_ms_per_sim_s']:.1f} ms/sim-s`), compliant=`{gd['gate5_5ms_chunk_equivalence']['modes']['compliant']['bit_exact']}` (`{gd['gate5_5ms_chunk_equivalence']['modes']['compliant']['throughput_ms_per_sim_s']:.1f} ms/sim-s`) |",
        "",
        "### Honest Open-Loop `manc_literal_mn` 3D Readout (5x100 Hz Burst)",
        "",
        "| DN | `selective_ensemble` 1-sp Latency / Peak Force | `literal_mn` 5x100Hz 3D Downs `[L1, L2, R1, R2]` | `literal_mn` Peak Force `[L1, L2, R1, R2]` (N) |",
        "|---|---|---:|---:|",
    ]
    for nm in PLAYING_DN_NAMES:
        lit = gd["gate2_3d_actuation_and_feco"]["literal_mn_5x100hz_open_loop"][nm]
        lines.append(
            f"| `{nm}` | {gd['gate2_3d_actuation_and_feco']['single_spike_latency_ms'][nm]} ms / {gd['gate2_3d_actuation_and_feco']['single_spike_peak_contact_n'][nm]:.2f} N | `{lit['downs_counts']}` | `{lit['peak_contact_n']}` |"
        )

    lines.extend([
        "",
        "## 2. Apples-to-Apples Dev 3-Seed (`7201–7203`) Closed-Loop Replay Benchmark",
        "",
        f"Identical trained Level 5 (`level5_unified_bio.py`, `compartment_da`) 1 ms DN spike trains replayed across all VNC/body configurations (**zero retraining**):",
        "",
        "| Phase | Arm | `stylized_20_1d` Acc / Exact | `stylized_20_mujoco_3d` Acc / Exact | **`manc_1394_mujoco_3d_tethered` Acc / Exact** | MANC `AN` Spikes (`Hz` L1/L2/R1/R2) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for phase, arms in (
        ("singles", ("trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("av_sync", "rotated", "visual_off")),
    ):
        for arm in arms:
            s1 = dev["stylized_20_1d"][phase][arm]
            s3 = dev["stylized_20_mujoco_3d"][phase][arm]
            m3 = dev["manc_1394_mujoco_3d_tethered"][phase][arm]
            is_ch = phase == "chords_post"
            e1 = s1["chord_exact_keys"] if is_ch and s1["chord_exact_keys"] is not None else s1["exact_keys"]
            e3 = s3["chord_exact_keys"] if is_ch and s3["chord_exact_keys"] is not None else s3["exact_keys"]
            em = m3["chord_exact_keys"] if is_ch and m3["chord_exact_keys"] is not None else m3["exact_keys"]
            an_s = f"{m3['an_spikes']:.0f} ({'/'.join(f'{x:.1f}' for x in m3['an_rate_hz_4legs'])})"
            lines.append(
                f"| `{phase}` | `{arm}` | {s1['lazer_acc']*100:.2f}% / {e1*100:.2f}% | "
                f"{s3['lazer_acc']*100:.2f}% / {e3*100:.2f}% | "
                f"**{m3['lazer_acc']*100:.2f}% / {em*100:.2f}%** | `{an_s}` |"
            )

    lines.extend([
        "",
        "### Seed `7201` Compliant 2-DoF Thorax (`manc_1394_mujoco_3d_compliant`)",
        "",
        "| Phase | Arm | Acc / Exact | Peak Contact (N) | Max Tilt Pitch / Roll (°) | `AN` Spikes (`Hz` L1/L2/R1/R2) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for phase, arms in (
        ("singles", ("trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("av_sync", "rotated", "visual_off")),
    ):
        for arm in arms:
            c = comp[phase][arm]
            is_ch = phase == "chords_post"
            ec = c["chord_exact_keys"] if is_ch and c["chord_exact_keys"] is not None else c["exact_keys"]
            an_s = f"{c['an_spikes']} ({'/'.join(f'{x:.1f}' for x in c['an_rate_hz_4legs'])})"
            lines.append(
                f"| `{phase}` | `{arm}` | {c['lazer_acc']*100:.2f}% / {ec*100:.2f}% | "
                f"{c['peak_contact_n']:.2f} | {c['max_abs_pitch_deg']:.2f}° / {c['max_abs_roll_deg']:.2f}° | `{an_s}` |"
            )

    lines.extend([
        "",
        "## Verification",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.manc_embodied_fly --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_manc_embodied_fly.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


_NON_DETERMINISTIC_TIMING_KEYS = frozenset({
    "wall_s",
    "wall_5ms_s",
    "wall_1ms_s",
    "ms_per_sim_s",
    "throughput_ms_per_sim_s",
    "step_5ms_throughput_ms_per_sim_s",
    "speed_x_rt",
    "elapsed_s",
})


def strip_timing_fields(obj):
    """Recursively strip non-deterministic wall-clock/throughput keys for deterministic `--verify`."""
    if isinstance(obj, dict):
        return {
            k: strip_timing_fields(v)
            for k, v in obj.items()
            if k not in _NON_DETERMINISTIC_TIMING_KEYS
        }
    if isinstance(obj, list):
        return [strip_timing_fields(v) for v in obj]
    return obj


def run_study(out: Path = OUT, seeds=LANE_SEEDS, verify: bool = False) -> dict:
    t0 = time.perf_counter()
    conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    gate_res = verify_open_loop_gates(conn)
    print(f"5 MANC-Embodied Open-loop gates ({time.perf_counter()-t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)

    bench = benchmark_dev_3seed_replay(seeds=seeds)
    for mkey in ("stylized_20_1d", "stylized_20_mujoco_3d", "manc_1394_mujoco_3d_tethered"):
        d = bench["dev_3seed"][mkey]
        print(
            f"  [{mkey:29s}] singles={d['singles']['trained']['lazer_acc']*100:5.2f}%/{d['singles']['trained']['exact_keys']*100:5.2f}% "
            f"(rot={d['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"chPost={d['chords_post']['trained']['lazer_acc']*100:5.2f}% | "
            f"song={d['song']['av_sync']['lazer_acc']*100:5.2f}%/{d['song']['av_sync']['exact_keys']*100:5.2f}%",
            flush=True,
        )

    tp_teth = bench["dev_3seed"]["manc_1394_mujoco_3d_tethered"]["singles"]["trained"]["ms_per_sim_s"]
    summary = dict(
        study="manc-embodied-001",
        dev_seeds=[int(s) for s in seeds],
        dn_source=bench["dn_source"],
        all_gates_passed=bool(gate_res["all_gates_passed"]),
        gates=gate_res["gates"],
        open_loop_gates=gate_res["details"],
        step_5ms_throughput_ms_per_sim_s=float(tp_teth),
        dev_3seed_comparison=bench["dev_3seed"],
        compliant_7201=bench["compliant_7201"],
        per_seed=bench["per_seed"],
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert strip_timing_fields(archived) == strip_timing_fields(summary), "manc-embodied-001 summary mismatch!"
        assert summary["all_gates_passed"], f"Gates failed: {summary['gates']}"
        return summary

    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="manc-embodied-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        connectome_npz=str(CONNECTOME_NPZ),
        connectome_sha256=sha(CONNECTOME_NPZ),
        dev_seeds=[int(s) for s in seeds],
        manc_vnc_params=MANC_VNC_PARAMS,
        manc_embodied_params=MANC_EMBODIED_PARAMS,
        embodied_cfg=EMBODIED_CFG,
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    res = run_study(verify=verify_flag)
    print(f"Completed manc-embodied-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)

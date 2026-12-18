"""Biophysical Drosophila VNC premotor, size-principle motor pool, antagonist extensor,
and FeCO proprioceptive feedback module (`vnc-premotor-001`).

Upgrades the single-MN stub in `synapses/vnc_motor.py` with published Drosophila
VNC / MANC circuit physiology at 1 ms causal resolution (pure CPU + Numba, zero
hardcoded hold timer):

  1. Cervical connective axonal conduction delay (5 ms, DN -> VNC; Ache et al. 2019).
  2. Spiking VNC premotor interneuron layer (MANC-inspired; Cheong et al. 2024):
       - Excitatory cholinergic premotor interneuron (`IN_exc`) driving the flexor pool.
       - Reciprocal GABAergic premotor interneuron (`IN_inh`) suppressing the antagonist
         extensor during active flexion.
  3. Size-principle tibial flexor motor pool (Azevedo et al. 2020 eLife, 2024 Nature)
     plus antagonist tibial extensor MN:
       - Slow flexor MN (`MN_slow`): high input resistance / lower threshold (-49 mV),
         recruits FIRST on weak drive, produces low-amplitude slow graded posture force
         (tau_f = 55 ms) that does NOT falsely close the switch on stray noise.
       - Fast flexor MN (`MN_fast`): lower input resistance / higher threshold (-42 mV),
         recruits on strong DN drive, drives high-force ballistic twitch
         (5 ms NMJ delay, tau_ca = 8 ms, tau_f = 20 ms) to execute rapid key taps.
       - Antagonist extensor MN (`MN_ext`): tonically active at rest (~10 Hz posture
         tone holding tibia lifted off switch), transiently inhibited by GABAergic
         `IN_inh` during flexion, and rebounds to actively lift the tibia upon DN offset.
  4. Femoral Chordotonal Organ (FeCO) proprioceptive feedback (Mamiya et al. 2018):
       - Causal flexion position (`feco_pos`) and flexion velocity (`feco_vel`) afferents
         driven by net joint displacement (`x_joint = force_flex - force_ext`), feeding
         back onto `MN_ext` (excitatory braking/rebound) and `IN_inh` (disinhibition) to
         damp mechanical overshoot/bounce and sharpen clean switch release.
  5. Physical micro-switch interface:
       - Closes at `x_joint >= x_on`, releases naturally at `x_joint <= x_off` on the
         5 ms (200 Hz) OD9 polling grid, verified with `verify_switch_events` and
         `replay_score`.

The core `@njit` step function `vnc_premotor_step_1ms` mutates a single leg's flat
state vector and ring buffers in-place with zero heap allocation so it can be dropped
directly into the 1 ms substep loop of a multi-leg / unified 4-DN brain.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from numba import njit
import numpy as np

from behavior.records import replay_score
from behavior.screens import write
from synapses.vnc_motor import verify_switch_events

OUT = Path("results/vnc-premotor-001")

# Biophysical VNC premotor + size-principle motor pool + antagonist + FeCO parameters.
VNC_PREMOTOR_PARAMS = dict(
    # Membrane potentials (mV)
    v_rest=-55.0,
    v_reset=-60.0,
    v_inh_floor=-70.0,          # GABA_A Cl- reversal floor (mV)
    # Axonal & neuromuscular conduction delays (ms)
    neck_delay_ms=5,            # 5 ms cervical connective delay (DN -> VNC; Ache et al. 2019)
    nmj_delay_ms=5,             # 5 ms leg-nerve + NMJ delay (VNC MN -> tibial muscle)
    # Spiking MANC-inspired VNC premotor interneurons (Cheong et al. 2024)
    tau_dn_syn_s=0.008,         # 8 ms cholinergic DN -> premotor IN EPSP decay
    tau_in_m_s=0.004,           # 4 ms fast premotor interneuron membrane tau
    v_th_in_exc=-45.0,          # Excitatory cholinergic premotor IN threshold (mV)
    v_th_in_inh=-45.0,          # Reciprocal GABAergic premotor IN threshold (mV)
    in_ref_steps=2,             # 2 ms premotor interneuron refractory period
    g_dn_to_in_exc_mv=48.0,     # DN -> IN_exc gain (weak drive: 1 spike; strong DN spike: 2-spike volley)
    g_dn_to_in_inh_mv=46.0,     # DN -> IN_inh gain (reciprocal inhibition of MN_ext during flexion)
    tau_premotor_exc_s=0.007,   # 7 ms cholinergic IN_exc -> flexor MN EPSP decay
    tau_premotor_inh_s=0.009,   # 9 ms GABAergic IN_inh -> extensor MN IPSP decay
    # Size-principle tibial flexor motor pool (Azevedo et al. 2020/2024)
    tau_mn_slow_m_s=0.014,      # 14 ms slow MN membrane tau (higher R_in)
    v_th_mn_slow=-49.0,         # Lower spike threshold (+6 mV above rest): recruits FIRST
    mn_slow_ref_steps=5,        # 5 ms slow MN refractory period
    g_in_to_slow_mv=26.0,       # Single IN_exc spike recruits MN_slow
    tau_mn_fast_m_s=0.008,      # 8 ms fast MN membrane tau (lower R_in)
    v_th_mn_fast=-42.0,         # Higher spike threshold (+13 mV above rest): recruits on strong drive
    mn_fast_ref_steps=5,        # 5 ms fast MN refractory period
    g_in_to_fast_mv=27.0,       # Single IN_exc spike stays subthreshold; 2-spike volley recruits MN_fast
    # Antagonist tibial extensor MN (tonic ~10 Hz posture tone + reciprocal inhibition + rebound)
    tau_mn_ext_m_s=0.025,       # 25 ms postural extensor MN membrane tau
    v_th_mn_ext=-45.0,          # Extensor MN threshold (mV)
    mn_ext_ref_steps=5,         # 5 ms extensor MN refractory period
    i_ext_tonic_mv=10.35,       # Tonic resting drive -> ~10.0 Hz posture tone holding leg lifted
    g_in_inh_to_ext_mv=42.0,    # Reciprocal GABAergic IN_inh -| MN_ext inhibition
    # 2nd-order neuromuscular twitch dynamics (Ca2+ -> sarcomere force)
    tau_ca_slow_s=0.014,        # 14 ms slow flexor Ca2+ transient
    tau_force_slow_s=0.055,     # 55 ms slow graded posture force relaxation
    k_force_slow=0.14,          # Low force/spike: cannot close switch alone on stray weak drive
    tau_ca_fast_s=0.008,        # 8 ms fast flexor sarcoplasmic Ca2+ transient
    tau_force_fast_s=0.020,     # 20 ms fast ballistic twitch relaxation (Azevedo et al. 2020)
    k_force_fast=1.00,          # High force/spike for ballistic key tap
    tau_ca_ext_s=0.010,         # 10 ms extensor Ca2+ transient
    tau_force_ext_s=0.035,      # 35 ms extensor relaxation (smooth 10 Hz tone + brisk rebound lift)
    k_force_ext=0.26,           # Extensor force scale holding resting x_joint < 0
    # Femoral Chordotonal Organ (FeCO) proprioceptive feedback (Mamiya et al. 2018)
    tau_feco_s=0.003,           # 3 ms FeCO mechanotransduction low-pass filter
    g_feco_pos_to_ext_mv=110.0, # Flexion-position feedback -> MN_ext (active restoring lift)
    g_feco_vel_to_ext_mv=4.5,   # Flexion-velocity feedback -> MN_ext (viscous overshoot braking)
    g_feco_pos_to_in_inh_mv=25.0,  # Flexion-position feedback -| IN_inh (disinhibits MN_ext on DN offset)
    # Physical micro-switch interface (5 ms OD9 poll grid, zero hardcoded hold timer)
    x_on=0.12,                  # Switch closure net joint displacement threshold
    x_off=0.045,                # Switch mechanical release hysteresis threshold
    min_release_ms=10,          # Minimum switch contact mechanical settling (ms)
)

# Per-leg state layout (float64[VNC_STATE_DIM]) for zero-allocation @njit stepping
ST_S_DN = 0
ST_V_IN_EXC = 1
ST_REF_IN_EXC = 2
ST_S_IN_EXC = 3
ST_V_IN_INH = 4
ST_REF_IN_INH = 5
ST_S_IN_INH = 6
ST_V_MN_SLOW = 7
ST_REF_MN_SLOW = 8
ST_V_MN_FAST = 9
ST_REF_MN_FAST = 10
ST_V_MN_EXT = 11
ST_REF_MN_EXT = 12
ST_CA_SLOW = 13
ST_F_SLOW = 14
ST_CA_FAST = 15
ST_F_FAST = 16
ST_CA_EXT = 17
ST_F_EXT = 18
ST_X_JOINT = 19
ST_FECO_POS = 20
ST_FECO_VEL = 21
VNC_STATE_DIM = 22

# Packed precomputed coefficient layout (float64[N_VNC_COEFFS])
C_V_REST = 0
C_V_RESET = 1
C_V_INH_FLOOR = 2
C_NECK_DELAY = 3
C_NMJ_DELAY = 4
C_Q_DN = 5
C_A_IN = 6
C_V_TH_IN_EXC = 7
C_V_TH_IN_INH = 8
C_IN_REF = 9
C_G_DN_TO_IN_EXC = 10
C_G_DN_TO_IN_INH = 11
C_Q_PE = 12
C_Q_PI = 13
C_A_SLOW = 14
C_V_TH_SLOW = 15
C_SLOW_REF = 16
C_G_IN_TO_SLOW = 17
C_A_FAST = 18
C_V_TH_FAST = 19
C_FAST_REF = 20
C_G_IN_TO_FAST = 21
C_A_EXT = 22
C_V_TH_EXT = 23
C_EXT_REF = 24
C_I_EXT_TONIC = 25
C_G_IN_INH_TO_EXT = 26
C_Q_CA_SLOW = 27
C_A_F_SLOW = 28
C_K_F_SLOW = 29
C_Q_CA_FAST = 30
C_A_F_FAST = 31
C_K_F_FAST = 32
C_Q_CA_EXT = 33
C_A_F_EXT = 34
C_K_F_EXT = 35
C_A_FECO = 36
C_G_FECO_POS_EXT = 37
C_G_FECO_VEL_EXT = 38
C_G_FECO_POS_IN_INH = 39
C_EXT_ENABLED = 40
C_FECO_ENABLED = 41
N_VNC_COEFFS = 42


def pack_vnc_premotor_coeffs(params=None, ablate_ext=False, ablate_feco=False):
    """Precompute 1 ms discrete-time integration coefficients into a flat float64 array.

    Pass the returned array directly to `vnc_premotor_step_1ms` inside any `@njit` loop.
    """
    p = dict(VNC_PREMOTOR_PARAMS)
    if params is not None:
        p.update(params)
    dt = 0.001
    c = np.empty(N_VNC_COEFFS, dtype=np.float64)
    c[C_V_REST] = float(p["v_rest"])
    c[C_V_RESET] = float(p["v_reset"])
    c[C_V_INH_FLOOR] = float(p["v_inh_floor"])
    c[C_NECK_DELAY] = float(int(p["neck_delay_ms"]))
    c[C_NMJ_DELAY] = float(int(p["nmj_delay_ms"]))
    c[C_Q_DN] = math.exp(-dt / float(p["tau_dn_syn_s"]))
    c[C_A_IN] = 1.0 - math.exp(-dt / float(p["tau_in_m_s"]))
    c[C_V_TH_IN_EXC] = float(p["v_th_in_exc"])
    c[C_V_TH_IN_INH] = float(p["v_th_in_inh"])
    c[C_IN_REF] = float(int(p["in_ref_steps"]))
    c[C_G_DN_TO_IN_EXC] = float(p["g_dn_to_in_exc_mv"])
    c[C_G_DN_TO_IN_INH] = float(p["g_dn_to_in_inh_mv"])
    c[C_Q_PE] = math.exp(-dt / float(p["tau_premotor_exc_s"]))
    c[C_Q_PI] = math.exp(-dt / float(p["tau_premotor_inh_s"]))
    c[C_A_SLOW] = 1.0 - math.exp(-dt / float(p["tau_mn_slow_m_s"]))
    c[C_V_TH_SLOW] = float(p["v_th_mn_slow"])
    c[C_SLOW_REF] = float(int(p["mn_slow_ref_steps"]))
    c[C_G_IN_TO_SLOW] = float(p["g_in_to_slow_mv"])
    c[C_A_FAST] = 1.0 - math.exp(-dt / float(p["tau_mn_fast_m_s"]))
    c[C_V_TH_FAST] = float(p["v_th_mn_fast"])
    c[C_FAST_REF] = float(int(p["mn_fast_ref_steps"]))
    c[C_G_IN_TO_FAST] = float(p["g_in_to_fast_mv"])
    c[C_A_EXT] = 1.0 - math.exp(-dt / float(p["tau_mn_ext_m_s"]))
    c[C_V_TH_EXT] = float(p["v_th_mn_ext"])
    c[C_EXT_REF] = float(int(p["mn_ext_ref_steps"]))
    c[C_I_EXT_TONIC] = float(p["i_ext_tonic_mv"])
    c[C_G_IN_INH_TO_EXT] = float(p["g_in_inh_to_ext_mv"])
    c[C_Q_CA_SLOW] = math.exp(-dt / float(p["tau_ca_slow_s"]))
    c[C_A_F_SLOW] = 1.0 - math.exp(-dt / float(p["tau_force_slow_s"]))
    c[C_K_F_SLOW] = float(p["k_force_slow"])
    c[C_Q_CA_FAST] = math.exp(-dt / float(p["tau_ca_fast_s"]))
    c[C_A_F_FAST] = 1.0 - math.exp(-dt / float(p["tau_force_fast_s"]))
    c[C_K_F_FAST] = float(p["k_force_fast"])
    c[C_Q_CA_EXT] = math.exp(-dt / float(p["tau_ca_ext_s"]))
    c[C_A_F_EXT] = 1.0 - math.exp(-dt / float(p["tau_force_ext_s"]))
    c[C_K_F_EXT] = float(p["k_force_ext"])
    c[C_A_FECO] = 1.0 - math.exp(-dt / float(p["tau_feco_s"]))
    c[C_G_FECO_POS_EXT] = float(p["g_feco_pos_to_ext_mv"])
    c[C_G_FECO_VEL_EXT] = float(p["g_feco_vel_to_ext_mv"])
    c[C_G_FECO_POS_IN_INH] = float(p["g_feco_pos_to_in_inh_mv"])
    c[C_EXT_ENABLED] = 0.0 if ablate_ext else 1.0
    c[C_FECO_ENABLED] = 0.0 if ablate_feco else 1.0
    return c


def init_vnc_premotor_state(n_channels=1, params=None):
    """Allocate initialized state and causal delay buffers for `n_channels` legs.

    For drop-in integration in a 4-DN brain, call `init_vnc_premotor_state(4)` and
    pass channel slices `state[k], neck_buf[k], nmj_slow_buf[k], nmj_fast_buf[k],
    nmj_ext_buf[k]` to `vnc_premotor_step_1ms`.
    """
    p = dict(VNC_PREMOTOR_PARAMS)
    if params is not None:
        p.update(params)
    v_rest = float(p["v_rest"])
    neck_len = int(p["neck_delay_ms"]) + 1
    nmj_len = int(p["nmj_delay_ms"]) + 1

    state = np.zeros((n_channels, VNC_STATE_DIM), dtype=np.float64)
    state[:, ST_V_IN_EXC] = v_rest
    state[:, ST_V_IN_INH] = v_rest
    state[:, ST_V_MN_SLOW] = v_rest
    state[:, ST_V_MN_FAST] = v_rest
    state[:, ST_V_MN_EXT] = v_rest

    neck_buf = np.zeros((n_channels, neck_len), dtype=np.float64)
    nmj_slow_buf = np.zeros((n_channels, nmj_len), dtype=np.int8)
    nmj_fast_buf = np.zeros((n_channels, nmj_len), dtype=np.int8)
    nmj_ext_buf = np.zeros((n_channels, nmj_len), dtype=np.int8)
    return state, neck_buf, nmj_slow_buf, nmj_fast_buf, nmj_ext_buf


@njit(cache=True)
def vnc_premotor_step_1ms(
    state,
    neck_buf,
    nmj_slow_buf,
    nmj_fast_buf,
    nmj_ext_buf,
    step_ms,
    dn_drive,
    coeffs,
):
    """Advance ONE leg's causal 1 ms VNC premotor + motor pool + FeCO circuit in-place.

    Args:
        state: 1D float64[VNC_STATE_DIM] per-leg state vector (mutated in-place).
        neck_buf: 1D float64[neck_delay_ms + 1] cervical connective ring buffer.
        nmj_slow_buf: 1D int8[nmj_delay_ms + 1] slow flexor NMJ delay ring buffer.
        nmj_fast_buf: 1D int8[nmj_delay_ms + 1] fast flexor NMJ delay ring buffer.
        nmj_ext_buf: 1D int8[nmj_delay_ms + 1] extensor NMJ delay ring buffer.
        step_ms: 0-based integer millisecond index.
        dn_drive: Descending neuron input at `step_ms` (0.0/1.0 binary spike or weak drive).
        coeffs: 1D float64[N_VNC_COEFFS] from `pack_vnc_premotor_coeffs`.

    Returns:
        (x_joint, sp_in_exc, sp_in_inh, sp_slow, sp_fast, sp_ext)
        where `x_joint = (force_slow + force_fast) - force_ext` is net flexion displacement.
    """
    v_rest = coeffs[C_V_REST]
    v_reset = coeffs[C_V_RESET]
    v_inh_floor = coeffs[C_V_INH_FLOOR]
    neck_delay = int(coeffs[C_NECK_DELAY])
    nmj_delay = int(coeffs[C_NMJ_DELAY])
    neck_len = len(neck_buf)
    nmj_len = len(nmj_fast_buf)

    # 1. Cervical connective conduction delay (5 ms causal ring buffer)
    neck_buf[step_ms % neck_len] = dn_drive
    dn_arr = neck_buf[(step_ms - neck_delay) % neck_len] if step_ms >= neck_delay else 0.0
    s_dn = coeffs[C_Q_DN] * state[ST_S_DN] + dn_arr
    state[ST_S_DN] = s_dn

    feco_enabled = coeffs[C_FECO_ENABLED] > 0.5
    feco_pos = state[ST_FECO_POS] if feco_enabled else 0.0
    feco_vel = state[ST_FECO_VEL] if feco_enabled else 0.0

    # 2a. Excitatory cholinergic VNC premotor interneuron (IN_exc)
    s_ie = coeffs[C_Q_PE] * state[ST_S_IN_EXC]
    sp_ie = 0
    if state[ST_REF_IN_EXC] > 0.5:
        state[ST_REF_IN_EXC] -= 1.0
        state[ST_V_IN_EXC] = v_reset
    else:
        v_ie = state[ST_V_IN_EXC] + coeffs[C_A_IN] * (
            (v_rest + coeffs[C_G_DN_TO_IN_EXC] * s_dn) - state[ST_V_IN_EXC]
        )
        if v_ie >= coeffs[C_V_TH_IN_EXC]:
            v_ie = v_reset
            state[ST_REF_IN_EXC] = coeffs[C_IN_REF]
            s_ie += 1.0
            sp_ie = 1
        state[ST_V_IN_EXC] = v_ie
    state[ST_S_IN_EXC] = s_ie

    # 2b. Reciprocal GABAergic VNC premotor interneuron (IN_inh)
    # Driven by DN, attenuated by FeCO flexion position so MN_ext disinhibits briskly on DN offset.
    s_ii = coeffs[C_Q_PI] * state[ST_S_IN_INH]
    sp_ii = 0
    if state[ST_REF_IN_INH] > 0.5:
        state[ST_REF_IN_INH] -= 1.0
        state[ST_V_IN_INH] = v_reset
    else:
        i_ii = coeffs[C_G_DN_TO_IN_INH] * s_dn - coeffs[C_G_FECO_POS_IN_INH] * feco_pos
        v_ii = state[ST_V_IN_INH] + coeffs[C_A_IN] * ((v_rest + i_ii) - state[ST_V_IN_INH])
        if v_ii < v_inh_floor:
            v_ii = v_inh_floor
        if v_ii >= coeffs[C_V_TH_IN_INH]:
            v_ii = v_reset
            state[ST_REF_IN_INH] = coeffs[C_IN_REF]
            s_ii += 1.0
            sp_ii = 1
        state[ST_V_IN_INH] = v_ii
    state[ST_S_IN_INH] = s_ii

    # 3a. Slow tibial flexor MN (high R_in, lower threshold -> recruits FIRST on weak drive)
    sp_slow = 0
    if state[ST_REF_MN_SLOW] > 0.5:
        state[ST_REF_MN_SLOW] -= 1.0
        state[ST_V_MN_SLOW] = v_reset
    else:
        v_ms = state[ST_V_MN_SLOW] + coeffs[C_A_SLOW] * (
            (v_rest + coeffs[C_G_IN_TO_SLOW] * s_ie) - state[ST_V_MN_SLOW]
        )
        if v_ms >= coeffs[C_V_TH_SLOW]:
            v_ms = v_reset
            state[ST_REF_MN_SLOW] = coeffs[C_SLOW_REF]
            sp_slow = 1
        state[ST_V_MN_SLOW] = v_ms

    # 3b. Fast tibial flexor MN (lower R_in, higher threshold -> recruits on strong drive)
    sp_fast = 0
    if state[ST_REF_MN_FAST] > 0.5:
        state[ST_REF_MN_FAST] -= 1.0
        state[ST_V_MN_FAST] = v_reset
    else:
        v_mf = state[ST_V_MN_FAST] + coeffs[C_A_FAST] * (
            (v_rest + coeffs[C_G_IN_TO_FAST] * s_ie) - state[ST_V_MN_FAST]
        )
        if v_mf >= coeffs[C_V_TH_FAST]:
            v_mf = v_reset
            state[ST_REF_MN_FAST] = coeffs[C_FAST_REF]
            sp_fast = 1
        state[ST_V_MN_FAST] = v_mf

    # 3c. Antagonist tibial extensor MN (tonic ~10 Hz posture tone, inhibited by IN_inh,
    # excited by FeCO flexion position + velocity for active braking & release rebound)
    sp_ext = 0
    if coeffs[C_EXT_ENABLED] > 0.5:
        if state[ST_REF_MN_EXT] > 0.5:
            state[ST_REF_MN_EXT] -= 1.0
            state[ST_V_MN_EXT] = v_reset
        else:
            i_ext = (
                coeffs[C_I_EXT_TONIC]
                + coeffs[C_G_FECO_POS_EXT] * feco_pos
                + coeffs[C_G_FECO_VEL_EXT] * feco_vel
                - coeffs[C_G_IN_INH_TO_EXT] * s_ii
            )
            v_me = state[ST_V_MN_EXT] + coeffs[C_A_EXT] * ((v_rest + i_ext) - state[ST_V_MN_EXT])
            if v_me < v_inh_floor:
                v_me = v_inh_floor
            if v_me >= coeffs[C_V_TH_EXT]:
                v_me = v_reset
                state[ST_REF_MN_EXT] = coeffs[C_EXT_REF]
                sp_ext = 1
            state[ST_V_MN_EXT] = v_me

    # 4. Leg-nerve + NMJ delays (5 ms causal ring buffers) & 2nd-order muscle twitch ODEs
    nmj_idx = step_ms % nmj_len
    nmj_slow_buf[nmj_idx] = sp_slow
    nmj_fast_buf[nmj_idx] = sp_fast
    nmj_ext_buf[nmj_idx] = sp_ext

    if step_ms >= nmj_delay:
        src = (step_ms - nmj_delay) % nmj_len
        arr_s = nmj_slow_buf[src]
        arr_f = nmj_fast_buf[src]
        arr_e = nmj_ext_buf[src]
    else:
        arr_s = 0
        arr_f = 0
        arr_e = 0

    ca_s = coeffs[C_Q_CA_SLOW] * state[ST_CA_SLOW] + float(arr_s)
    f_s = state[ST_F_SLOW] + coeffs[C_A_F_SLOW] * (coeffs[C_K_F_SLOW] * ca_s - state[ST_F_SLOW])
    state[ST_CA_SLOW] = ca_s
    state[ST_F_SLOW] = f_s

    ca_f = coeffs[C_Q_CA_FAST] * state[ST_CA_FAST] + float(arr_f)
    f_f = state[ST_F_FAST] + coeffs[C_A_F_FAST] * (coeffs[C_K_F_FAST] * ca_f - state[ST_F_FAST])
    state[ST_CA_FAST] = ca_f
    state[ST_F_FAST] = f_f

    ca_e = coeffs[C_Q_CA_EXT] * state[ST_CA_EXT] + float(arr_e)
    f_e = state[ST_F_EXT] + coeffs[C_A_F_EXT] * (coeffs[C_K_F_EXT] * ca_e - state[ST_F_EXT])
    state[ST_CA_EXT] = ca_e
    state[ST_F_EXT] = f_e

    # 5. Net tibial joint displacement & FeCO proprioceptive transduction (Mamiya et al. 2018)
    x_prev = state[ST_X_JOINT]
    x_joint = (f_s + f_f) - f_e
    state[ST_X_JOINT] = x_joint

    if x_joint > 0.0:
        pos_raw = x_joint
        vel_raw = (x_joint - x_prev) * 1000.0  # units / s (dt = 0.001 s)
        vel_pos = vel_raw if vel_raw > 0.0 else 0.0
    else:
        pos_raw = 0.0
        vel_pos = 0.0

    a_feco = coeffs[C_A_FECO]
    state[ST_FECO_POS] += a_feco * (pos_raw - state[ST_FECO_POS])
    state[ST_FECO_VEL] += a_feco * (vel_pos - state[ST_FECO_VEL])

    return x_joint, sp_ie, sp_ii, sp_slow, sp_fast, sp_ext


@njit(cache=True)
def simulate_vnc_premotor_switch_compiled(
    dn_drive_1ms,
    coeffs,
    x_on,
    x_off,
    min_release_ms,
):
    """Run causal 1 ms VNC premotor + motor pool + FeCO + 5 ms micro-switch simulation.

    Zero hardcoded hold timer: switch closes when `x_joint >= x_on` and opens naturally
    when `x_joint <= x_off` on the 5 ms (200 Hz) OD9 polling clock.
    """
    n_ms = len(dn_drive_1ms)
    v_rest = coeffs[C_V_REST]
    neck_len = int(coeffs[C_NECK_DELAY]) + 1
    nmj_len = int(coeffs[C_NMJ_DELAY]) + 1

    state = np.zeros(VNC_STATE_DIM, dtype=np.float64)
    state[ST_V_IN_EXC] = v_rest
    state[ST_V_IN_INH] = v_rest
    state[ST_V_MN_SLOW] = v_rest
    state[ST_V_MN_FAST] = v_rest
    state[ST_V_MN_EXT] = v_rest

    neck_buf = np.zeros(neck_len, dtype=np.float64)
    nmj_slow_buf = np.zeros(nmj_len, dtype=np.int8)
    nmj_fast_buf = np.zeros(nmj_len, dtype=np.int8)
    nmj_ext_buf = np.zeros(nmj_len, dtype=np.int8)

    pressed = False
    last_up_ms = -1000
    max_ev = n_ms // 10 + 16
    downs = np.empty(max_ev, dtype=np.int64)
    ups = np.empty(max_ev, dtype=np.int64)
    n_down = 0
    n_up = 0

    spike_counts = np.zeros(5, dtype=np.int64)
    first_spike_ms = np.full(5, -1, dtype=np.int64)

    n_frames = n_ms // 5
    x_joint_5ms = np.empty(n_frames, dtype=np.float32)
    f_slow_5ms = np.empty(n_frames, dtype=np.float32)
    f_fast_5ms = np.empty(n_frames, dtype=np.float32)
    f_ext_5ms = np.empty(n_frames, dtype=np.float32)
    feco_pos_5ms = np.empty(n_frames, dtype=np.float32)
    feco_vel_5ms = np.empty(n_frames, dtype=np.float32)
    x_joint_1ms = np.empty(n_ms, dtype=np.float32)

    x_peak = -1e9
    x_min = 1e9

    for step in range(n_ms):
        t_ms = step + 1
        x_joint, sp_ie, sp_ii, sp_s, sp_f, sp_e = vnc_premotor_step_1ms(
            state,
            neck_buf,
            nmj_slow_buf,
            nmj_fast_buf,
            nmj_ext_buf,
            step,
            dn_drive_1ms[step],
            coeffs,
        )
        x_joint_1ms[step] = x_joint
        if x_joint > x_peak:
            x_peak = x_joint
        if x_joint < x_min:
            x_min = x_joint

        if sp_ie:
            spike_counts[0] += 1
            if first_spike_ms[0] < 0:
                first_spike_ms[0] = t_ms
        if sp_ii:
            spike_counts[1] += 1
            if first_spike_ms[1] < 0:
                first_spike_ms[1] = t_ms
        if sp_s:
            spike_counts[2] += 1
            if first_spike_ms[2] < 0:
                first_spike_ms[2] = t_ms
        if sp_f:
            spike_counts[3] += 1
            if first_spike_ms[3] < 0:
                first_spike_ms[3] = t_ms
        if sp_e:
            spike_counts[4] += 1
            if first_spike_ms[4] < 0:
                first_spike_ms[4] = t_ms

        if t_ms % 5 == 0:
            f_idx = step // 5
            x_joint_5ms[f_idx] = x_joint
            f_slow_5ms[f_idx] = state[ST_F_SLOW]
            f_fast_5ms[f_idx] = state[ST_F_FAST]
            f_ext_5ms[f_idx] = state[ST_F_EXT]
            feco_pos_5ms[f_idx] = state[ST_FECO_POS]
            feco_vel_5ms[f_idx] = state[ST_FECO_VEL]

            if (not pressed) and x_joint >= x_on and (t_ms - last_up_ms >= min_release_ms) and (t_ms + 30 <= n_ms):
                pressed = True
                downs[n_down] = t_ms
                n_down += 1
            elif pressed and x_joint <= x_off:
                pressed = False
                ups[n_up] = t_ms
                n_up += 1
                last_up_ms = t_ms

    if pressed:
        ups[n_up] = n_frames * 5
        n_up += 1

    return (
        downs[:n_down],
        ups[:n_up],
        x_joint_5ms,
        f_slow_5ms,
        f_fast_5ms,
        f_ext_5ms,
        feco_pos_5ms,
        feco_vel_5ms,
        x_joint_1ms,
        spike_counts,
        first_spike_ms,
        x_peak,
        x_min,
    )


def simulate_vnc_premotor_switch(
    dn_drive_1ms,
    params=None,
    ablate_ext=False,
    ablate_feco=False,
):
    """High-level wrapper around `simulate_vnc_premotor_switch_compiled`."""
    p = dict(VNC_PREMOTOR_PARAMS)
    if params is not None:
        p.update(params)
    drive = np.ascontiguousarray(dn_drive_1ms, dtype=np.float64)
    coeffs = pack_vnc_premotor_coeffs(p, ablate_ext=ablate_ext, ablate_feco=ablate_feco)
    (
        downs,
        ups,
        x_joint_5ms,
        f_slow_5ms,
        f_fast_5ms,
        f_ext_5ms,
        feco_pos_5ms,
        feco_vel_5ms,
        x_joint_1ms,
        spike_counts,
        first_spike_ms,
        x_peak,
        x_min,
    ) = simulate_vnc_premotor_switch_compiled(
        drive,
        coeffs,
        float(p["x_on"]),
        float(p["x_off"]),
        int(p["min_release_ms"]),
    )
    return dict(
        downs=downs,
        ups=ups,
        x_joint_5ms=x_joint_5ms,
        f_slow_5ms=f_slow_5ms,
        f_fast_5ms=f_fast_5ms,
        f_ext_5ms=f_ext_5ms,
        feco_pos_5ms=feco_pos_5ms,
        feco_vel_5ms=feco_vel_5ms,
        x_joint_1ms=x_joint_1ms,
        spikes=dict(
            in_exc=int(spike_counts[0]),
            in_inh=int(spike_counts[1]),
            mn_slow=int(spike_counts[2]),
            mn_fast=int(spike_counts[3]),
            mn_ext=int(spike_counts[4]),
        ),
        first_spike_ms=dict(
            in_exc=int(first_spike_ms[0]),
            in_inh=int(first_spike_ms[1]),
            mn_slow=int(first_spike_ms[2]),
            mn_fast=int(first_spike_ms[3]),
            mn_ext=int(first_spike_ms[4]),
        ),
        x_joint_peak=float(x_peak),
        x_joint_min=float(x_min),
    )


def _peak_to_release_ms(x_joint_1ms, start_idx, end_idx, x_off):
    """Exact 1 ms fall time from peak joint displacement to release threshold `x_off`."""
    seg = x_joint_1ms[start_idx:end_idx]
    pk_i = int(np.argmax(seg))
    for i in range(pk_i, len(seg)):
        if float(seg[i]) <= x_off:
            return i - pk_i
    return -1


def run_vnc_premotor_audit(out=OUT, verify=False):
    """Run all open-loop VNC premotor + size-principle + antagonist + FeCO gates."""
    p = VNC_PREMOTOR_PARAMS
    min_rel = int(p["min_release_ms"])
    x_off = float(p["x_off"])

    # Gate 1: Silence control (5000 ms of 0 DN input -> 0 presses, ~10 Hz tonic MN_ext, leg lifted)
    r_sil = simulate_vnc_premotor_switch(np.zeros(5000, dtype=np.float64), p)
    ext_rest_hz = r_sil["spikes"]["mn_ext"] / 5.0
    g_silent = bool(
        len(r_sil["downs"]) == 0
        and r_sil["spikes"]["in_exc"] == 0
        and r_sil["spikes"]["in_inh"] == 0
        and r_sil["spikes"]["mn_slow"] == 0
        and r_sil["spikes"]["mn_fast"] == 0
        and 8.0 <= ext_rest_hz <= 12.0
        and r_sil["x_joint_peak"] <= 0.0
        and r_sil["x_joint_min"] < -0.02
    )

    # Gate 2: Size-principle recruitment (Azevedo et al. 2020/2024)
    # Weak/low-rate DN drive recruits MN_slow BEFORE MN_fast (slow > 0, fast == 0, 0 presses),
    # plus full amplitude sweep verifying amp_recruit_slow < amp_recruit_fast.
    sweep_amps = [0.30, 0.40, 0.50, 0.60, 0.70, 0.85, 1.00]
    recruitment_curve = []
    for amp in sweep_amps:
        sp_w = np.zeros(2000, dtype=np.float64)
        sp_w[500:1500:100] = amp  # 10 Hz low-rate train (10 pulses)
        rw = simulate_vnc_premotor_switch(sp_w, p)
        recruitment_curve.append(dict(
            dn_amp=amp,
            in_exc_spikes=rw["spikes"]["in_exc"],
            mn_slow_spikes=rw["spikes"]["mn_slow"],
            mn_fast_spikes=rw["spikes"]["mn_fast"],
            presses=int(len(rw["downs"])),
            peak_x_joint=round(rw["x_joint_peak"], 6),
        ))
    # Isolated weak stray noise pulse (amp=0.50 at t=1000 ms)
    sp_stray = np.zeros(2000, dtype=np.float64)
    sp_stray[999] = 0.50
    r_stray = simulate_vnc_premotor_switch(sp_stray, p)

    weak_entry = next(row for row in recruitment_curve if row["dn_amp"] == 0.50)
    strong_entry = next(row for row in recruitment_curve if row["dn_amp"] == 1.00)
    amp_recruit_slow = next((row["dn_amp"] for row in recruitment_curve if row["mn_slow_spikes"] > 0), None)
    amp_recruit_fast = next((row["dn_amp"] for row in recruitment_curve if row["mn_fast_spikes"] > 0), None)
    g_size = bool(
        weak_entry["mn_slow_spikes"] > 0
        and weak_entry["mn_fast_spikes"] == 0
        and weak_entry["presses"] == 0
        and r_stray["spikes"]["mn_slow"] > 0
        and r_stray["spikes"]["mn_fast"] == 0
        and len(r_stray["downs"]) == 0
        and strong_entry["mn_fast_spikes"] > 0
        and amp_recruit_slow is not None
        and amp_recruit_fast is not None
        and amp_recruit_slow < amp_recruit_fast
    )

    # Gate 3: Single strong DN spike (+ doublet + phase sweep) -> 15-25 ms latency, 25-65 ms hold, Marvelous hit
    sp_one = np.zeros(2500, dtype=np.float64)
    sp_one[999] = 1.0
    r_one = simulate_vnc_premotor_switch(sp_one, p)
    lat_one = int(r_one["downs"][0] - 1000) if len(r_one["downs"]) else -1
    hold_one = int(r_one["ups"][0] - r_one["downs"][0]) if len(r_one["downs"]) else -1
    fall_one = _peak_to_release_ms(r_one["x_joint_1ms"], 999, 1300, x_off)
    slow_delay_one = r_one["first_spike_ms"]["mn_slow"] - 1000
    fast_delay_one = r_one["first_spike_ms"]["mn_fast"] - 1000
    ev_one_ok = len(r_one["downs"]) == 1 and verify_switch_events(r_one["downs"], r_one["ups"], min_rel)
    marvelous_ok = False
    if ev_one_ok:
        rs = replay_score(r_one["downs"], np.array([1020], dtype=np.int64), np.empty(0, dtype=np.int64), 2, 0)
        marvelous_ok = bool(rs[0, 1] == 0)

    # Phase sweep across all 20 phases (0..95 ms) of the 100 ms resting tonic extensor cycle
    phase_lats = []
    phase_holds = []
    for off in range(0, 100, 5):
        sp_ph = np.zeros(2500, dtype=np.float64)
        t0 = 1000 + off
        sp_ph[t0 - 1] = 1.0
        rph = simulate_vnc_premotor_switch(sp_ph, p)
        if len(rph["downs"]) == 1:
            phase_lats.append(int(rph["downs"][0] - t0))
            phase_holds.append(int(rph["ups"][0] - rph["downs"][0]))
        else:
            phase_lats.append(-1)
            phase_holds.append(-1)

    # Brief physiological doublet (t=1000, 1012 ms) -> still 1 clean press, 0 chatter
    sp_dbl = np.zeros(2500, dtype=np.float64)
    sp_dbl[999] = 1.0
    sp_dbl[1011] = 1.0
    r_dbl = simulate_vnc_premotor_switch(sp_dbl, p)
    lat_dbl = int(r_dbl["downs"][0] - 1000) if len(r_dbl["downs"]) else -1
    hold_dbl = int(r_dbl["ups"][0] - r_dbl["downs"][0]) if len(r_dbl["downs"]) else -1
    dbl_ok = (
        len(r_dbl["downs"]) == 1
        and verify_switch_events(r_dbl["downs"], r_dbl["ups"], min_rel)
        and 15 <= lat_dbl <= 25
        and 25 <= hold_dbl <= 65
    )

    g_single = bool(
        ev_one_ok
        and marvelous_ok
        and 15 <= lat_one <= 25
        and 25 <= hold_one <= 65
        and 0 < slow_delay_one < fast_delay_one
        and all(15 <= x <= 25 for x in phase_lats)
        and all(25 <= h <= 65 for h in phase_holds)
        and dbl_ok
    )

    # Gate 4: Antagonist extensor & FeCO proprioceptive damping ablations
    r_no_feco = simulate_vnc_premotor_switch(sp_one, p, ablate_ext=False, ablate_feco=True)
    r_no_ext = simulate_vnc_premotor_switch(sp_one, p, ablate_ext=True, ablate_feco=False)
    r_no_both = simulate_vnc_premotor_switch(sp_one, p, ablate_ext=True, ablate_feco=True)

    hold_no_feco = int(r_no_feco["ups"][0] - r_no_feco["downs"][0]) if len(r_no_feco["downs"]) else -1
    hold_no_ext = int(r_no_ext["ups"][0] - r_no_ext["downs"][0]) if len(r_no_ext["downs"]) else -1
    hold_no_both = int(r_no_both["ups"][0] - r_no_both["downs"][0]) if len(r_no_both["downs"]) else -1

    fall_no_feco = _peak_to_release_ms(r_no_feco["x_joint_1ms"], 999, 1300, x_off)
    fall_no_ext = _peak_to_release_ms(r_no_ext["x_joint_1ms"], 999, 1300, x_off)
    fall_no_both = _peak_to_release_ms(r_no_both["x_joint_1ms"], 999, 1300, x_off)

    # Also quantify high-rate 80 ms (12.5 Hz) release margin under intact vs ablated
    sp_125hz = np.zeros(3000, dtype=np.float64)
    for i in range(10):
        sp_125hz[500 + 80 * i - 1] = 1.0
    r_80_intact = simulate_vnc_premotor_switch(sp_125hz, p, ablate_ext=False, ablate_feco=False)
    r_80_no_feco = simulate_vnc_premotor_switch(sp_125hz, p, ablate_ext=False, ablate_feco=True)
    r_80_no_ext = simulate_vnc_premotor_switch(sp_125hz, p, ablate_ext=True, ablate_feco=False)

    def _min_gap(res):
        if len(res["downs"]) < 2:
            return -1
        return int(np.min(res["downs"][1:] - res["ups"][:-1]))

    gap_80_intact = _min_gap(r_80_intact)
    gap_80_no_feco = _min_gap(r_80_no_feco)
    gap_80_no_ext = _min_gap(r_80_no_ext)

    g_ablation = bool(
        hold_one < hold_no_feco < hold_no_ext
        and fall_one < fall_no_feco < fall_no_ext
        and r_one["x_joint_peak"] < r_no_feco["x_joint_peak"] < r_no_ext["x_joint_peak"]
        and r_one["spikes"]["mn_ext"] > r_no_feco["spikes"]["mn_ext"]
        and gap_80_intact > gap_80_no_feco
        and gap_80_intact > gap_80_no_ext
    )

    # Gate 5: Sustained 500 ms 50 Hz DN burst (1000..1500 ms) -> 1 held press (> 450 ms), 0 chatter
    sp_burst = np.zeros(3000, dtype=np.float64)
    sp_burst[999:1500:20] = 1.0
    r_burst = simulate_vnc_premotor_switch(sp_burst, p)
    hold_burst = int(r_burst["ups"][0] - r_burst["downs"][0]) if len(r_burst["downs"]) else -1
    ev_burst_ok = len(r_burst["downs"]) == 1 and verify_switch_events(r_burst["downs"], r_burst["ups"], min_rel)
    g_burst = bool(ev_burst_ok and hold_burst > 450 and hold_burst > hold_one + 300)

    # Gate 6: Rapid song-tempo separation — 125 ms (8 Hz, 8/8) AND 100 ms (10 Hz, 10/10)
    sp_8hz = np.zeros(3000, dtype=np.float64)
    t_8hz = [500 + 125 * i for i in range(8)]
    for tt in t_8hz:
        sp_8hz[tt - 1] = 1.0
    r_8hz = simulate_vnc_premotor_switch(sp_8hz, p)
    ev_8hz_ok = len(r_8hz["downs"]) == 8 and verify_switch_events(r_8hz["downs"], r_8hz["ups"], min_rel)
    lats_8hz = [int(r_8hz["downs"][i] - t_8hz[i]) for i in range(min(len(r_8hz["downs"]), 8))]
    holds_8hz = [int(r_8hz["ups"][i] - r_8hz["downs"][i]) for i in range(len(r_8hz["downs"]))]

    sp_10hz = np.zeros(3000, dtype=np.float64)
    t_10hz = [500 + 100 * i for i in range(10)]
    for tt in t_10hz:
        sp_10hz[tt - 1] = 1.0
    r_10hz = simulate_vnc_premotor_switch(sp_10hz, p)
    ev_10hz_ok = len(r_10hz["downs"]) == 10 and verify_switch_events(r_10hz["downs"], r_10hz["ups"], min_rel)
    lats_10hz = [int(r_10hz["downs"][i] - t_10hz[i]) for i in range(min(len(r_10hz["downs"]), 10))]
    holds_10hz = [int(r_10hz["ups"][i] - r_10hz["downs"][i]) for i in range(len(r_10hz["downs"]))]

    g_rapid = bool(
        ev_8hz_ok
        and all(15 <= x <= 25 for x in lats_8hz)
        and ev_10hz_ok
        and all(15 <= x <= 25 for x in lats_10hz)
    )

    # Gate 7: Strict causality (perturbing future DN input at t >= 1200 ms leaves past < 1200 ms bit-identical)
    sp_ca = np.zeros(2000, dtype=np.float64)
    sp_ca[499] = 1.0
    sp_cb = sp_ca.copy()
    sp_cb[1199] = 1.0
    sp_cb[1400:1700:20] = 1.0
    r_ca = simulate_vnc_premotor_switch(sp_ca, p)
    r_cb = simulate_vnc_premotor_switch(sp_cb, p)
    cut_5ms = 1195 // 5  # all 5 ms frames strictly before future perturbation at t = 1200 ms
    g_causal = bool(
        np.array_equal(r_ca["x_joint_1ms"][:1199], r_cb["x_joint_1ms"][:1199])
        and np.array_equal(r_ca["x_joint_5ms"][:cut_5ms], r_cb["x_joint_5ms"][:cut_5ms])
        and np.array_equal(r_ca["f_slow_5ms"][:cut_5ms], r_cb["f_slow_5ms"][:cut_5ms])
        and np.array_equal(r_ca["f_fast_5ms"][:cut_5ms], r_cb["f_fast_5ms"][:cut_5ms])
        and np.array_equal(r_ca["f_ext_5ms"][:cut_5ms], r_cb["f_ext_5ms"][:cut_5ms])
        and np.array_equal(r_ca["feco_pos_5ms"][:cut_5ms], r_cb["feco_pos_5ms"][:cut_5ms])
        and np.array_equal(r_ca["feco_vel_5ms"][:cut_5ms], r_cb["feco_vel_5ms"][:cut_5ms])
        and len(r_ca["downs"]) == 1
        and len(r_cb["downs"]) >= 2
        and int(r_ca["downs"][0]) == int(r_cb["downs"][0])
        and int(r_ca["ups"][0]) == int(r_cb["ups"][0])
    )

    gates = dict(
        silent_zero_presses=g_silent,
        size_principle_recruitment=g_size,
        single_twitch_latency_and_release=g_single,
        antagonist_and_feco_damping=g_ablation,
        sustained_burst_no_chatter=g_burst,
        rapid_song_tempo_separation=g_rapid,
        strict_causality=g_causal,
    )
    all_passed = all(gates.values())

    summary = dict(
        all_gates_passed=all_passed,
        gates=gates,
        vnc_premotor_params=VNC_PREMOTOR_PARAMS,
        measurements=dict(
            silence=dict(
                presses=int(len(r_sil["downs"])),
                mn_ext_tonic_hz=round(ext_rest_hz, 3),
                x_joint_peak=round(r_sil["x_joint_peak"], 6),
                x_joint_min=round(r_sil["x_joint_min"], 6),
                flexor_spikes=r_sil["spikes"]["mn_slow"] + r_sil["spikes"]["mn_fast"],
            ),
            size_principle=dict(
                amp_recruit_slow=amp_recruit_slow,
                amp_recruit_fast=amp_recruit_fast,
                weak_10hz_slow_spikes=weak_entry["mn_slow_spikes"],
                weak_10hz_fast_spikes=weak_entry["mn_fast_spikes"],
                weak_10hz_presses=weak_entry["presses"],
                stray_noise_slow_spikes=r_stray["spikes"]["mn_slow"],
                stray_noise_fast_spikes=r_stray["spikes"]["mn_fast"],
                stray_noise_presses=int(len(r_stray["downs"])),
                recruitment_curve=recruitment_curve,
            ),
            single_twitch=dict(
                presses=int(len(r_one["downs"])),
                latency_ms=lat_one,
                natural_hold_ms=hold_one,
                peak_to_release_fall_ms=fall_one,
                peak_x_joint=round(r_one["x_joint_peak"], 6),
                first_mn_slow_delay_ms=slow_delay_one,
                first_mn_fast_delay_ms=fast_delay_one,
                spikes=r_one["spikes"],
                replay_score_marvelous=marvelous_ok,
                phase_sweep_min_max_latency_ms=[min(phase_lats), max(phase_lats)],
                phase_sweep_min_max_hold_ms=[min(phase_holds), max(phase_holds)],
                doublet_presses=int(len(r_dbl["downs"])),
                doublet_latency_ms=lat_dbl,
                doublet_hold_ms=hold_dbl,
            ),
            ablations=dict(
                intact=dict(
                    hold_ms=hold_one,
                    fall_ms=fall_one,
                    peak_x_joint=round(r_one["x_joint_peak"], 6),
                    mn_ext_spikes=r_one["spikes"]["mn_ext"],
                    rapid_80ms_min_release_gap_ms=gap_80_intact,
                ),
                no_feco=dict(
                    hold_ms=hold_no_feco,
                    fall_ms=fall_no_feco,
                    peak_x_joint=round(r_no_feco["x_joint_peak"], 6),
                    mn_ext_spikes=r_no_feco["spikes"]["mn_ext"],
                    rapid_80ms_min_release_gap_ms=gap_80_no_feco,
                ),
                no_ext=dict(
                    hold_ms=hold_no_ext,
                    fall_ms=fall_no_ext,
                    peak_x_joint=round(r_no_ext["x_joint_peak"], 6),
                    mn_ext_spikes=r_no_ext["spikes"]["mn_ext"],
                    rapid_80ms_min_release_gap_ms=gap_80_no_ext,
                ),
                no_ext_no_feco=dict(
                    hold_ms=hold_no_both,
                    fall_ms=fall_no_both,
                    peak_x_joint=round(r_no_both["x_joint_peak"], 6),
                    mn_ext_spikes=r_no_both["spikes"]["mn_ext"],
                ),
            ),
            sustained_burst_500ms_50hz=dict(
                presses=int(len(r_burst["downs"])),
                natural_hold_ms=hold_burst,
                peak_x_joint=round(r_burst["x_joint_peak"], 6),
                spikes=r_burst["spikes"],
            ),
            rapid_song_tempo=dict(
                tap_125ms_8hz_count=int(len(r_8hz["downs"])),
                tap_125ms_8hz_latencies_ms=lats_8hz,
                tap_125ms_8hz_holds_ms=holds_8hz,
                tap_100ms_10hz_count=int(len(r_10hz["downs"])),
                tap_100ms_10hz_latencies_ms=lats_10hz,
                tap_100ms_10hz_holds_ms=holds_10hz,
            ),
        ),
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "vnc-premotor-001 summary mismatch"
        assert all_passed, f"vnc-premotor-001 gates failed: {gates}"
        return summary

    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", summary)

    readme = "\n".join([
        "# Biophysical VNC Premotor + Size-Principle Motor Pool + Antagonist + FeCO Circuit (`vnc-premotor-001`)",
        "",
        "[Summary](summary.json) · [Implementation](../../synapses/vnc_premotor_circuit.py) · [Tests](../../tests/test_vnc_premotor.py)",
        "",
        "Upgrades the single-MN stub in `synapses/vnc_motor.py` to a causal `1 ms` CPU/Numba *Drosophila* VNC premotor and tibial biomechanics circuit grounded in published physiology (Azevedo et al. 2020 *eLife*, 2024 *Nature*; Cheong et al. 2024 MANC; Ache et al. 2019 *eLife*; Mamiya et al. 2018 *Neuron*).",
        "",
        "## Circuit Architecture (Zero Hardcoded Hold Timer)",
        "",
        "1. **Cervical connective delay (`5 ms`):** strictly causal ring buffer from descending neuron (`DN`) to VNC.",
        "2. **MANC-inspired VNC premotor interneuron layer:** spiking cholinergic `IN_exc` (flexor drive) + reciprocal GABAergic `IN_inh` (suppresses antagonist extensor during active flexion).",
        "3. **Size-principle tibial flexor motor pool + antagonist extensor:**",
        "   - `MN_slow` (`v_th = -49 mV`, `tau_m = 14 ms`, `tau_f = 55 ms`, `k_f = 0.14`): recruits **first** on weak drive for low-amplitude graded posture force without closing the micro-switch on stray noise.",
        "   - `MN_fast` (`v_th = -42 mV`, `tau_m = 8 ms`, `5 ms` NMJ, `tau_ca = 8 ms`, `tau_f = 20 ms`, `k_f = 1.00`): recruits on strong DN drive for ballistic key taps.",
        "   - `MN_ext` (`~10.0 Hz` tonic resting tone, `tau_f = 35 ms`, `k_f = 0.26`): holds tibia lifted off switch at rest (`x_joint < 0`), silenced by `IN_inh` during flexion, and rebounds to actively lift the tibia upon DN offset.",
        "4. **FeCO proprioceptive feedback (`feco_pos`, `feco_vel`):** driven by net joint displacement `x_joint = (force_slow + force_fast) - force_ext`, feeding back onto `MN_ext` (braking/rebound) and `IN_inh` (disinhibition) to damp overshoot and sharpen release.",
        "5. **Micro-switch interface:** closes at `x_joint >= 0.12`, releases naturally at `x_joint <= 0.045` on the `5 ms` (`200 Hz`) OD9 polling clock.",
        "",
        f"## Open-Loop Biomechanical Gates (`{'7/7 PASS' if all_passed else 'FAILED'}`)",
        "",
        f"- **`silent_zero_presses` (`{g_silent}`):** `0` presses over `5000 ms`, `{ext_rest_hz:.2f} Hz` tonic `MN_ext` tone holding `x_joint <= {r_sil['x_joint_peak']:.4f}` (min `{r_sil['x_joint_min']:.4f}`).",
        f"- **`size_principle_recruitment` (`{g_size}`):** weak `10 Hz` drive (`amp=0.50`) recruits `MN_slow` (`{weak_entry['mn_slow_spikes']}` spikes) with `0` `MN_fast` spikes and `0` presses; recruitment thresholds `amp_slow = {amp_recruit_slow}` < `amp_fast = {amp_recruit_fast}`.",
        f"- **`single_twitch_latency_and_release` (`{g_single}`):** single strong DN spike recruits `MN_slow` (`+{slow_delay_one} ms`) before `MN_fast` (`+{fast_delay_one} ms`) -> **`{lat_one} ms` DN→switch latency** (Ache et al. `21 ± 4 ms`), **`{hold_one} ms` natural hold**, `replay_score` Marvelous hit (`{marvelous_ok}`); 20-phase tonic cycle sweep latency `[{min(phase_lats)}, {max(phase_lats)}] ms`, hold `[{min(phase_holds)}, {max(phase_holds)}] ms`; physiological doublet (`12 ms` ISI) -> `1` clean press (`{lat_dbl} ms` lat, `{hold_dbl} ms` hold).",
        f"- **`antagonist_and_feco_damping` (`{g_ablation}`):**",
        "",
        "| Condition | Natural Hold (`ms`) | Peak→Release Fall (`ms`) | Peak Overshoot (`x_joint`) | `MN_ext` Spikes | `12.5 Hz` (`80 ms`) Min Release Gap (`ms`) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **Intact VNC (`MN_ext` + FeCO)** | **`{hold_one}`** | **`{fall_one}`** | **`{r_one['x_joint_peak']:.4f}`** | `{r_one['spikes']['mn_ext']}` | **`{gap_80_intact}`** |",
        f"| FeCO ablated (`ablate_feco=True`) | `{hold_no_feco}` | `{fall_no_feco}` | `{r_no_feco['x_joint_peak']:.4f}` | `{r_no_feco['spikes']['mn_ext']}` | `{gap_80_no_feco}` |",
        f"| Extensor ablated (`ablate_ext=True`) | `{hold_no_ext}` | `{fall_no_ext}` | `{r_no_ext['x_joint_peak']:.4f}` | `{r_no_ext['spikes']['mn_ext']}` | `{gap_80_no_ext}` |",
        f"| Both ablated | `{hold_no_both}` | `{fall_no_both}` | `{r_no_both['x_joint_peak']:.4f}` | `{r_no_both['spikes']['mn_ext']}` | — |",
        "",
        f"- **`sustained_burst_no_chatter` (`{g_burst}`):** `500 ms` `50 Hz` DN burst -> **`{len(r_burst['downs'])}` held press** (`0` chatter), **`{hold_burst} ms` natural hold**.",
        f"- **`rapid_song_tempo_separation` (`{g_rapid}`):** `125 ms` (`8 Hz`) -> **`{len(r_8hz['downs'])}/8` taps** (latencies `{lats_8hz} ms`); `100 ms` (`10 Hz`) -> **`{len(r_10hz['downs'])}/10` taps** (latencies `{lats_10hz} ms`).",
        f"- **`strict_causality` (`{g_causal}`):** future DN perturbations leave all prior `1 ms` / `5 ms` muscle, FeCO, and switch traces bit-identical.",
        "",
        "## Drop-In Integration & Verification",
        "",
        "Call `init_vnc_premotor_state(4)` and `pack_vnc_premotor_coeffs()`, then invoke `vnc_premotor_step_1ms(state[k], neck_buf[k], nmj_slow_buf[k], nmj_fast_buf[k], nmj_ext_buf[k], step_ms, dn_sp, coeffs)` inside any `@njit` 1 ms substep loop.",
        "",
        "Replay & verify: `python -m synapses.vnc_premotor_circuit --verify`.",
        "",
    ])
    (out / "README.md").write_text(readme, encoding="utf8")
    return summary


if __name__ == "__main__":
    verify = "--verify" in sys.argv[1:]
    res = run_vnc_premotor_audit(verify=verify)
    print(json.dumps(res["gates"], indent=2))
    print(json.dumps(res["measurements"]["single_twitch"], indent=2))
    print(json.dumps(res["measurements"]["ablations"], indent=2))
    if not res["all_gates_passed"]:
        raise SystemExit(1)

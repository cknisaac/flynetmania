"""Embodied 3D Drosophila Leg Biomechanics in MuJoCo (Layer 2: Physical Fly Limit).

Builds a real MuJoCo 4.2.0 3D articulated 4-leg (+ 2 rear stabilizing legs) adult
female *Drosophila melanogaster* biomechanical rig physically pressing 4 spring-damper
micro-travel keycaps, driven directly by our spiking VNC premotor / size-principle
motor pool / tonic antagonist extensor circuit (`synapses/vnc_premotor_circuit.py`)
and evaluated apples-to-apples on the exact trained `COBA-2C + Spiking VPN` DN spike
trains from `synapses/bio_fly_6seed_coba.py` (zero retraining!).

Anatomical proportions (NeuroMechFly v1: Lobato-Rios et al. 2022, *Nature Methods* 19:620; NeuroMechFly v2: Wang-Chen et al. 2024, *Nature Methods* 21:2353–2362):
  - Coxa:              0.35 mm  -> 0.035 m (100x geometric length scaling)
  - Trochanter-Femur:  0.70 mm  -> 0.070 m
  - Tibia:             0.65 mm  -> 0.065 m
  - Tarsus:            0.55 mm  -> 0.055 m
  - Time is unscaled (1.0 s MuJoCo == 1.0 s biological time, dt = 1 ms) so all
    conduction delays, joint angular velocities, actuation latencies, hold durations,
    and physical tempo ceilings remain strictly invariant in real biological time.

Closed-loop biomechanical wiring (zero software press shortcuts):
  1. Exact 1 ms spiking VNC circuit (`vnc_premotor_step_1ms`) drives coordinated
     Coxa-Trochanter depression and Femur-Tibia flexion torque from
     `(F_slow + F_fast) - F_ext`.
  2. Real MuJoCo `jointpos` & `jointvel` sensors on each leg's `femur_tibia` hinge
     drive the causal 3 ms FeCO proprioceptive afferents fed back into the VNC on the
     next 1 ms step.
  3. Real MuJoCo `<touch>` sensors on each tarsus tip record physical normal contact
     force (Campaniform Sensilla load sensor).
  4. Key-down / key-up events come STRICTLY from each physical MuJoCo keycap slide
     joint crossing its actuation (`0.45`) and release hysteresis (`0.25`) thresholds
     on the 5 ms (200 Hz) OD9 polling clock.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys

import mujoco
from numba import njit
import numpy as np

from behavior.core import NAMES
from behavior.lanes import KEYS, events, movie
from behavior.records import replay_score
from behavior.screens import sha, write
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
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
    COBA_2C_PARAMS,
    DEFAULT_COBA_BRAIN_CFG,
    SPIKING_VPN_PARAMS,
    VC_REF_STEPS,
    coba_2c_step_1ms,
    coba_kc_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    run_coba_bilateral_episode,
    spiking_vpn_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .vnc_motor import DN_ORDER, verify_switch_events
from .vnc_premotor_circuit import (
    ST_F_EXT,
    ST_F_FAST,
    ST_F_SLOW,
    ST_FECO_POS,
    ST_FECO_VEL,
    ST_X_JOINT,
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/embodied-leg-001")

# ---------------------------------------------------------------------------
# Anatomical & Biomechanical Parameters (NeuroMechFly v1: Lobato-Rios et al. 2022 Nature Methods 19:620; NeuroMechFly v2: Wang-Chen et al. 2024 Nature Methods 21:2353-2362)
# ---------------------------------------------------------------------------

SCALE_LENGTH = 100.0  # 100x geometric length scaling (1 mm -> 0.10 m); time is 1x
# Dimensional scaling with matched cuticle density rho = 1000 kg/m^3, S_T = 1:
#   Real body weight (~1 mg = 1e-6 kg -> ~9.81 uN); scaled leg+body mass ~0.4 kg.
#   Typical Drosophila fast tibial flexor peak force is ~350 uN (~35 body weights;
#   Azevedo et al. 2020). For transparent reporting we record raw MuJoCo model Newtons
#   and calibrated real-fly micro-Newton equivalence (1.0 model N == 25.0 uN real).
MODEL_N_TO_REAL_UN = 25.0

KEY_TRAVEL_M = 0.010       # 1.0 scaled travel unit = 0.010 m (0.10 mm real micro-travel)
KEY_ACTUATION_NORM = 0.45  # Physical keycap actuation threshold (45% travel)
KEY_RELEASE_NORM = 0.25    # Physical keycap release hysteresis threshold (25% travel)

FLY_ANATOMY = dict(
    source="Lobato-Rios et al. 2022 (Nature Methods 19:620, NeuroMechFly v1) & Wang-Chen et al. 2024 (Nature Methods 21:2353-2362, NeuroMechFly v2)",
    length_scale=SCALE_LENGTH,
    time_scale=1.0,
    cuticle_density_kg_m3=1000.0,
    segments_mm=dict(
        coxa=0.35,
        trochanter_femur=0.70,
        tibia=0.65,
        tarsus=0.55,
    ),
    segments_model_m=dict(
        coxa=0.035,
        trochanter_femur=0.070,
        tibia=0.065,
        tarsus=0.055,
    ),
)

EMBODIED_CFG = dict(
    timestep_s=0.001,
    thorax_z_m=0.160,
    key_top_z_m=0.0410,
    key_travel_m=KEY_TRAVEL_M,
    key_actuation_norm=KEY_ACTUATION_NORM,
    key_release_norm=KEY_RELEASE_NORM,
    key_stiffness_n_m=800.0,
    key_damping_n_s_m=10.0,
    key_preload_m=-0.0005,
    key_mass_kg=0.006,
    leg_stiffness_nm_rad=0.22,
    leg_damping_nms_rad=0.0085,
    tarsus_stiffness_nm_rad=0.09,
    tarsus_damping_nms_rad=0.004,
    thorax_pitch_stiffness_nm_rad=0.20,
    thorax_roll_stiffness_nm_rad=0.20,
    thorax_damping_nms_rad=0.026,
    gain_coxa_nm=6.6,
    gain_ft_nm=1.9,
    sarcomere_f_sat=0.45,
    feco_pos_scale=1.6,
    feco_vel_scale=0.14,
    warmup_ms=100,
    min_release_ms=int(VNC_PREMOTOR_PARAMS["min_release_ms"]),
)

# Channel order k=0..3 matches DN_ORDER = ("DNp42_L", "DNg13_L", "DNa03_R", "DNa02_R")
LEG_SPECS = (
    # (leg_name, key_name, dn_name, socket_xyz, yaw_deg, rgba_rest, rgba_active, hex_color)
    ("L1", "J", "DNp42_L", (0.032, 0.026, -0.015), 48.0, "0.18 0.82 0.66 1", "0.35 1.00 0.84 1", "#2ee6b8"),
    ("L2", "D", "DNg13_L", (-0.004, 0.030, -0.015), 96.0, "0.22 0.60 0.94 1", "0.48 0.84 1.00 1", "#38a6fa"),
    ("R1", "K", "DNa03_R", (0.032, -0.026, -0.015), -48.0, "0.94 0.72 0.20 1", "1.00 0.90 0.42 1", "#fac238"),
    ("R2", "F", "DNa02_R", (-0.004, -0.030, -0.015), -96.0, "0.92 0.34 0.50 1", "1.00 0.56 0.70 1", "#f55c85"),
)

REAR_LEG_SPECS = (
    ("L3", (-0.038, 0.024, -0.015), 135.0),
    ("R3", (-0.038, -0.024, -0.015), -135.0),
)

KEY_NAMES = tuple(spec[1] for spec in LEG_SPECS)   # ("J", "D", "K", "F")
LEG_NAMES = tuple(spec[0] for spec in LEG_SPECS)   # ("L1", "L2", "R1", "R2")


# ---------------------------------------------------------------------------
# Reusable MJCF XML Model Builder
# ---------------------------------------------------------------------------

def build_fly_mjcf_xml(mode: str = "tethered", cfg: dict | None = None) -> str:
    """Build the 3D articulated *Drosophila* + 4 spring-damper keycaps MJCF XML.

    Args:
        mode: `"tethered"` (rigid dorsal electrophysiology tether) or `"compliant"`
              (spring-damper 2-DoF pitch/roll thorax suspension).
        cfg: Optional parameter overrides merged into `EMBODIED_CFG`.
    """
    if mode not in ("tethered", "compliant"):
        raise ValueError(f"Unknown mounting mode {mode!r}; expected 'tethered' or 'compliant'")
    p = dict(EMBODIED_CFG)
    if cfg is not None:
        p.update(cfg)

    thorax_z = float(p["thorax_z_m"])
    key_top_z = float(p["key_top_z_m"])
    key_travel = float(p["key_travel_m"])
    key_half_z = 0.006
    key_center_z = key_top_z - key_half_z
    key_stiff = float(p["key_stiffness_n_m"])
    key_damp = float(p["key_damping_n_s_m"])
    key_preload = float(p["key_preload_m"])
    key_mass = float(p["key_mass_kg"])
    leg_stiff = float(p["leg_stiffness_nm_rad"])
    leg_damp = float(p["leg_damping_nms_rad"])
    tars_stiff = float(p["tarsus_stiffness_nm_rad"])
    tars_damp = float(p["tarsus_damping_nms_rad"])

    if mode == "compliant":
        thorax_joints = f"""
      <joint name="thorax_pitch" type="hinge" pos="-0.042 0 0.014" axis="0 1 0"
             limited="true" range="-0.35 0.35"
             stiffness="{float(p['thorax_pitch_stiffness_nm_rad']):.4f}"
             damping="{float(p['thorax_damping_nms_rad']):.4f}"/>
      <joint name="thorax_roll" type="hinge" pos="-0.042 0 0.014" axis="1 0 0"
             limited="true" range="-0.35 0.35"
             stiffness="{float(p['thorax_roll_stiffness_nm_rad']):.4f}"
             damping="{float(p['thorax_damping_nms_rad']):.4f}"/>
"""
        tether_visual = """
    <geom name="gimbal_post" type="cylinder" fromto="-0.042 0 0.255 -0.042 0 0.193" size="0.005" contype="0" conaffinity="0" rgba="0.55 0.62 0.72 1"/>
    <geom name="gimbal_ring" type="sphere" pos="-0.042 0 0.190" size="0.011" contype="0" conaffinity="0" rgba="0.88 0.56 0.22 1"/>
"""
    else:
        thorax_joints = ""
        tether_visual = """
    <geom name="tether_pin" type="cylinder" fromto="-0.012 0 0.255 -0.012 0 0.188" size="0.0045" contype="0" conaffinity="0" rgba="0.65 0.72 0.80 1"/>
    <geom name="tether_collar" type="cylinder" fromto="-0.012 0 0.194 -0.012 0 0.184" size="0.0085" contype="0" conaffinity="0" rgba="0.35 0.42 0.52 1"/>
"""

    legs_xml: list[str] = []
    keys_xml: list[str] = []
    actuators_xml: list[str] = []
    sensors_xml: list[str] = []

    # 4 Articulated playing legs (NeuroMechFly v1/v2 proportions: Lobato-Rios et al. 2022 / Wang-Chen et al. 2024; 0.35, 0.70, 0.65, 0.55 mm @ 100x)
    #   Coxa:   (0.022, 0, -0.027) -> L = 0.0348 m
    #   Femur:  (0.060, 0, +0.036) -> L = 0.0700 m
    #   Tibia:  (0.034, 0, -0.055) -> L = 0.0647 m
    #   Tarsus: (0.018, 0, -0.052) -> L = 0.0550 m
    for leg_name, key_name, _dn_name, (sx, sy, sz), yaw_deg, rgba, _rgba_hi, _hex in LEG_SPECS:
        yaw_rad = math.radians(yaw_deg)
        r_key = 0.128
        kx = sx + r_key * math.cos(yaw_rad)
        ky = sy + r_key * math.sin(yaw_rad)
        legs_xml.append(f"""
      <body name="coxa_{leg_name}" pos="{sx:.4f} {sy:.4f} {sz:.4f}" euler="0 0 {yaw_deg:.1f}">
        <geom name="coxa_geom_{leg_name}" type="capsule" fromto="0 0 0 0.022 0 -0.027" size="0.0082" density="1000" contype="0" conaffinity="0" rgba="0.30 0.19 0.11 1"/>
        <body name="femur_{leg_name}" pos="0.022 0 -0.027">
          <joint name="coxa_pitch_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-0.40 0.35" stiffness="{leg_stiff:.4f}" damping="{leg_damp:.5f}"/>
          <geom name="femur_geom_{leg_name}" type="capsule" fromto="0 0 0 0.060 0 0.036" size="0.0074" density="1000" contype="0" conaffinity="0" rgba="0.54 0.35 0.16 1"/>
          <geom name="knee_joint_{leg_name}" type="sphere" pos="0.060 0 0.036" size="0.0078" density="1" contype="0" conaffinity="0" rgba="0.24 0.15 0.09 1"/>
          <body name="tibia_{leg_name}" pos="0.060 0 0.036">
            <joint name="femur_tibia_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-0.45 0.35" stiffness="{leg_stiff * 0.9:.4f}" damping="{leg_damp * 0.9:.5f}"/>
            <geom name="tibia_geom_{leg_name}" type="capsule" fromto="0 0 0 0.034 0 -0.055" size="0.0054" density="1000" contype="0" conaffinity="0" rgba="0.64 0.43 0.20 1"/>
            <body name="tarsus_{leg_name}" pos="0.034 0 -0.055">
              <joint name="tibia_tarsus_{leg_name}" type="hinge" axis="0 1 0" limited="true" range="-0.45 0.45" stiffness="{tars_stiff:.4f}" damping="{tars_damp:.5f}"/>
              <geom name="tarsus_geom_{leg_name}" type="capsule" fromto="0 0 0 0.018 0 -0.052" size="0.0039" density="1000" contype="0" conaffinity="0" rgba="0.72 0.50 0.25 1"/>
              <geom name="tarsus_tip_{leg_name}" type="sphere" pos="0.018 0 -0.052" size="0.0075" density="1000" contype="1" conaffinity="14" friction="1.0 0.01 0.001" solref="0.003 1.0" rgba="{rgba}"/>
              <site name="tarsus_site_{leg_name}" pos="0.018 0 -0.052" size="0.0092" rgba="1 1 1 0"/>
            </body>
          </body>
        </body>
      </body>
""")
        keys_xml.append(f"""
    <body name="key_base_{key_name}" pos="{kx:.4f} {ky:.4f} 0.013">
      <geom name="key_housing_{key_name}" type="box" size="0.033 0.033 0.013" contype="8" conaffinity="1" solref="0.001 1.0" solmix="100" rgba="0.11 0.14 0.19 1"/>
      <geom name="key_rim_{key_name}" type="box" pos="0 0 0.012" size="0.034 0.034 0.0018" contype="8" conaffinity="1" solref="0.001 1.0" solmix="100" rgba="0.20 0.25 0.33 1"/>
      <geom name="key_spring_stem_{key_name}" type="cylinder" pos="0 0 0.016" size="0.006 0.008" contype="0" conaffinity="0" rgba="0.50 0.55 0.62 1"/>
      <body name="key_cap_{key_name}" pos="0 0 {key_center_z - 0.013:.4f}">
        <joint name="key_slide_{key_name}" type="slide" axis="0 0 -1" limited="true"
               range="0.0 {key_travel:.4f}" springref="{key_preload:.5f}"
               stiffness="{key_stiff:.2f}" damping="{key_damp:.3f}"
               solreflimit="0.0015 1.0" solimplimit="0.96 0.995 0.0005"/>
        <geom name="keycap_geom_{key_name}" type="box" size="0.028 0.028 {key_half_z:.4f}"
              mass="{key_mass:.5f}" contype="2" conaffinity="1"
              friction="1.0 0.01 0.001" solref="0.003 1.0" rgba="{rgba}"/>
        <geom name="keycap_top_{key_name}" type="box" pos="0 0 {key_half_z + 0.0005:.4f}"
              size="0.023 0.023 0.0008" contype="0" conaffinity="0" rgba="0.08 0.11 0.16 0.55"/>
        <geom name="keycap_plunger_{key_name}" type="box" pos="0 0 -0.015"
              size="0.028 0.028 0.010" density="0" contype="2" conaffinity="1"
              friction="0.3 0.01 0.001" solref="0.001 1.0" solmix="100" rgba="0.11 0.14 0.19 0"/>
      </body>
    </body>
""")
        actuators_xml.append(f"""
    <motor name="act_coxa_{leg_name}" joint="coxa_pitch_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-2.2 3.3"/>
    <motor name="act_ft_{leg_name}" joint="femur_tibia_{leg_name}" gear="1.0" ctrllimited="true" ctrlrange="-0.7 1.0"/>
""")
        sensors_xml.append(f"""
    <jointpos name="s_ft_pos_{leg_name}" joint="femur_tibia_{leg_name}"/>
    <jointvel name="s_ft_vel_{leg_name}" joint="femur_tibia_{leg_name}"/>
    <jointpos name="s_key_pos_{key_name}" joint="key_slide_{key_name}"/>
    <touch name="s_load_{leg_name}" site="tarsus_site_{leg_name}"/>
""")

    # 2 Rear stabilizing legs (L3, R3) resting passively on the stage floor
    for rname, (sx, sy, sz), yaw_deg in REAR_LEG_SPECS:
        legs_xml.append(f"""
      <body name="coxa_{rname}" pos="{sx:.4f} {sy:.4f} {sz:.4f}" euler="0 0 {yaw_deg:.1f}">
        <geom name="coxa_geom_{rname}" type="capsule" fromto="0 0 0 0.022 0 -0.027" size="0.0080" density="1000" contype="0" conaffinity="0" rgba="0.28 0.18 0.10 1"/>
        <body name="femur_{rname}" pos="0.022 0 -0.027">
          <joint name="coxa_pitch_{rname}" type="hinge" axis="0 1 0" limited="true" range="-0.35 0.45" stiffness="0.35" damping="0.025"/>
          <geom name="femur_geom_{rname}" type="capsule" fromto="0 0 0 0.066 0 0.024" size="0.0072" density="1000" contype="0" conaffinity="0" rgba="0.46 0.30 0.14 1"/>
          <body name="tibia_{rname}" pos="0.066 0 0.024">
            <joint name="femur_tibia_{rname}" type="hinge" axis="0 1 0" limited="true" range="-0.35 0.55" stiffness="0.30" damping="0.020"/>
            <geom name="tibia_geom_{rname}" type="capsule" fromto="0 0 0 0.026 0 -0.072" size="0.0052" density="1000" contype="0" conaffinity="0" rgba="0.54 0.36 0.18 1"/>
            <body name="tarsus_{rname}" pos="0.026 0 -0.072">
              <joint name="tibia_tarsus_{rname}" type="hinge" axis="0 1 0" limited="true" range="-0.40 0.40" stiffness="0.12" damping="0.008"/>
              <geom name="tarsus_geom_{rname}" type="capsule" fromto="0 0 0 0.020 0 -0.0625" size="0.0038" density="1000" contype="0" conaffinity="0" rgba="0.62 0.42 0.22 1"/>
              <geom name="tarsus_tip_{rname}" type="sphere" pos="0.020 0 -0.0625" size="0.0075" density="1000" contype="4" conaffinity="4" friction="1.0 0.005 0.0001" solref="0.005 1.0" rgba="0.55 0.42 0.26 1"/>
            </body>
          </body>
        </body>
      </body>
""")

    if mode == "compliant":
        sensors_xml.append("""
    <jointpos name="s_thorax_pitch" joint="thorax_pitch"/>
    <jointpos name="s_thorax_roll" joint="thorax_roll"/>
""")

    xml = f"""
<mujoco model="drosophila_embodied_{mode}">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="{float(p['timestep_s']):.4f}" gravity="0 0 -9.81" integrator="implicitfast" iterations="28" tolerance="1e-8"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.35 0.38 0.44" ambient="0.28 0.30 0.35" specular="0.35 0.35 0.38"/>
    <rgba haze="0.05 0.07 0.11 1"/>
  </visual>
  <asset>
    <texture name="stage_grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.075 0.095 0.135" rgb2="0.095 0.120 0.168"/>
    <material name="stage_mat" texture="stage_grid" texrepeat="12 12" texuniform="true" reflectance="0.12" specular="0.25"/>
  </asset>
  <worldbody>
    <light name="key_light" pos="0.35 0.25 0.72" dir="-0.45 -0.32 -0.90" diffuse="0.92 0.90 0.86" specular="0.45 0.45 0.45" castshadow="true"/>
    <light name="rim_light" pos="-0.38 -0.35 0.55" dir="0.55 0.48 -0.70" diffuse="0.36 0.46 0.62" specular="0.25 0.30 0.40" castshadow="false"/>
    <camera name="hero_cam" pos="0.365 -0.255 0.275" xyaxes="0.58 0.81 0.0 -0.40 0.29 0.87" fovy="44"/>
    <camera name="front_cam" pos="0.44 0.0 0.25" xyaxes="0.0 1.0 0.0 -0.45 0.0 0.89" fovy="44"/>
    <geom name="stage" type="plane" size="0.65 0.65 0.05" material="stage_mat" contype="4" conaffinity="5"/>
    <geom name="key_deck" type="box" pos="0.052 0 0.002" size="0.135 0.205 0.002" contype="8" conaffinity="1" solref="0.001 1.0" solmix="100" rgba="0.07 0.09 0.13 1"/>
    <geom name="key_switch_plate" type="box" pos="0.052 0 0.015" size="0.35 0.35 0.015" contype="8" conaffinity="1" friction="0.3 0.01 0.001" solref="0.001 1.0" solmix="100" solimp="0.96 0.995 0.0005" rgba="0.07 0.09 0.13 0"/>
    {tether_visual}
    <body name="thorax" pos="0 0 {thorax_z:.4f}">
      {thorax_joints}
      <geom name="thorax_geom" type="ellipsoid" size="0.052 0.034 0.032" density="400" contype="0" conaffinity="0" rgba="0.68 0.45 0.18 1"/>
      <geom name="scutellum_geom" type="ellipsoid" pos="-0.044 0 0.015" size="0.018 0.020 0.014" density="1" contype="0" conaffinity="0" rgba="0.58 0.36 0.14 1"/>
      <geom name="head_geom" type="ellipsoid" pos="0.068 0 0.005" size="0.023 0.028 0.023" density="300" contype="0" conaffinity="0" rgba="0.56 0.36 0.14 1"/>
      <geom name="eye_left" type="ellipsoid" pos="0.072 0.022 0.009" size="0.016 0.014 0.018" density="1" contype="0" conaffinity="0" rgba="0.82 0.12 0.09 1"/>
      <geom name="eye_right" type="ellipsoid" pos="0.072 -0.022 0.009" size="0.016 0.014 0.018" density="1" contype="0" conaffinity="0" rgba="0.82 0.12 0.09 1"/>
      <geom name="ant_left" type="capsule" fromto="0.088 0.009 0.004 0.106 0.016 -0.003" size="0.0024" density="1" contype="0" conaffinity="0" rgba="0.22 0.14 0.09 1"/>
      <geom name="ant_right" type="capsule" fromto="0.088 -0.009 0.004 0.106 -0.016 -0.003" size="0.0024" density="1" contype="0" conaffinity="0" rgba="0.22 0.14 0.09 1"/>
      <geom name="abdomen_geom" type="ellipsoid" pos="-0.096 0 -0.006" size="0.066 0.036 0.033" density="180" contype="0" conaffinity="0" rgba="0.72 0.50 0.20 1"/>
      <geom name="abd_band1" type="ellipsoid" pos="-0.076 0 -0.003" size="0.008 0.0355 0.0325" density="1" contype="0" conaffinity="0" rgba="0.16 0.10 0.06 1"/>
      <geom name="abd_band2" type="ellipsoid" pos="-0.102 0 -0.005" size="0.009 0.0362 0.0330" density="1" contype="0" conaffinity="0" rgba="0.16 0.10 0.06 1"/>
      <geom name="abd_band3" type="ellipsoid" pos="-0.128 0 -0.008" size="0.011 0.0300 0.0275" density="1" contype="0" conaffinity="0" rgba="0.14 0.09 0.06 1"/>
      <geom name="wing_left" type="ellipsoid" pos="-0.082 0.044 0.036" euler="-14 14 20" size="0.092 0.030 0.0018" density="1" contype="0" conaffinity="0" rgba="0.80 0.89 0.98 0.30"/>
      <geom name="wing_right" type="ellipsoid" pos="-0.082 -0.044 0.036" euler="14 14 -20" size="0.092 0.030 0.0018" density="1" contype="0" conaffinity="0" rgba="0.80 0.89 0.98 0.30"/>
      {''.join(legs_xml)}
    </body>
    {''.join(keys_xml)}
  </worldbody>
  <actuator>
    {''.join(actuators_xml)}
  </actuator>
  <sensor>
    {''.join(sensors_xml)}
  </sensor>
</mujoco>
"""
    return xml


# ---------------------------------------------------------------------------
# Fast @njit Closed-Loop VNC <-> MuJoCo Coupling Helpers
# ---------------------------------------------------------------------------

@njit(cache=True)
def _vnc_4leg_ctrl_step(
    st,
    neck,
    nmj_s,
    nmj_f,
    nmj_e,
    feco_pos,
    feco_vel,
    step_vnc,
    dn_row,
    coeffs,
    ctrl_out,
    spike_counts,
    g_coxa,
    g_ft,
    f_sat,
):
    for k in range(4):
        st[k, ST_FECO_POS] = feco_pos[k]
        st[k, ST_FECO_VEL] = feco_vel[k]
        _, sp_ie, sp_ii, sp_s, sp_f, sp_e = vnc_premotor_step_1ms(
            st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], step_vnc, dn_row[k], coeffs
        )
        spike_counts[k, 0] += sp_ie
        spike_counts[k, 1] += sp_ii
        spike_counts[k, 2] += sp_s
        spike_counts[k, 3] += sp_f
        spike_counts[k, 4] += sp_e
        f_net = (st[k, ST_F_SLOW] + st[k, ST_F_FAST]) - st[k, ST_F_EXT]
        f_eff = f_sat * math.tanh(f_net / f_sat) if f_net > 0.0 else f_net
        ctrl_out[2 * k] = g_coxa * f_eff
        ctrl_out[2 * k + 1] = g_ft * f_eff


@njit(cache=True)
def _update_feco_4leg(sensordata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale):
    for k in range(4):
        qf = sensordata[ft_p_adr[k]]
        qdf = sensordata[ft_v_adr[k]]
        pr = qf * pos_scale if qf > 0.0 else 0.0
        vr = qdf * vel_scale if qdf > 0.0 else 0.0
        feco_pos[k] += a_feco * (pr - feco_pos[k])
        feco_vel[k] += a_feco * (vr - feco_vel[k])


# Cache compiled MjModel templates per mode for instant reuse
_MODEL_CACHE: dict[tuple[str, str], mujoco.MjModel] = {}


def get_fly_model(mode: str = "tethered", cfg: dict | None = None) -> mujoco.MjModel:
    """Return a compiled `mujoco.MjModel` for the requested mounting mode."""
    cfg_key = json.dumps(cfg, sort_keys=True) if cfg is not None else ""
    key = (mode, cfg_key)
    if key not in _MODEL_CACHE:
        xml = build_fly_mjcf_xml(mode=mode, cfg=cfg)
        _MODEL_CACHE[key] = mujoco.MjModel.from_xml_string(xml)
    return _MODEL_CACHE[key]


def simulate_embodied_legs(
    dn_spikes_1ms: np.ndarray,
    *,
    mode: str = "tethered",
    cfg: dict | None = None,
    record_1ms: bool = False,
    record_5ms: bool = False,
    record_qpos_stride: int = 0,
    ablate_feco: bool = False,
):
    """Run closed-loop 1 ms spiking VNC <-> 3D MuJoCo articulated 4-leg simulation.

    Args:
        dn_spikes_1ms: `float64[n_ms, 4]` binary (or continuous) DN drives for
            `(DNp42_L/L1/J, DNg13_L/L2/D, DNa03_R/R1/K, DNa02_R/R2/F)`.
        mode: `"tethered"` or `"compliant"`.
        cfg: Optional overrides for `EMBODIED_CFG`.
        record_1ms: Store full 1 ms keycap travel, contact force, FeCO, and thorax tilt traces.
        record_5ms: Store 200 Hz (5 ms) keycap travel, contact force, and thorax tilt traces.
        record_qpos_stride: If > 0, snapshot full MuJoCo `qpos` every `record_qpos_stride` ms
            for deterministic 3D video rendering.
        ablate_feco: Optional ablation of real MuJoCo FeCO proprioceptive feedback.
    """
    p = dict(EMBODIED_CFG)
    if cfg is not None:
        p.update(cfg)

    dn = np.ascontiguousarray(dn_spikes_1ms, dtype=np.float64)
    assert dn.ndim == 2 and dn.shape[1] == 4, f"Expected (n_ms, 4) DN spikes, got {dn.shape}"
    n_ms = int(dn.shape[0])

    model = get_fly_model(mode=mode, cfg=cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS, ablate_feco=ablate_feco)
    st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
    feco_pos = np.zeros(4, dtype=np.float64)
    feco_vel = np.zeros(4, dtype=np.float64)
    a_feco = 1.0 - math.exp(-0.001 / float(VNC_PREMOTOR_PARAMS["tau_feco_s"]))

    ft_p_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_pos_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    ft_v_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_ft_vel_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    key_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_key_pos_{k}")] for k in KEY_NAMES],
        dtype=np.int64,
    )
    load_adr = np.array(
        [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")] for l in LEG_NAMES],
        dtype=np.int64,
    )
    is_compliant = mode == "compliant"
    if is_compliant:
        tp_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_pitch")])
        tr_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "s_thorax_roll")])
    else:
        tp_adr = -1
        tr_adr = -1

    g_coxa = float(p["gain_coxa_nm"])
    g_ft = float(p["gain_ft_nm"])
    f_sat = float(p["sarcomere_f_sat"])
    pos_scale = float(p["feco_pos_scale"])
    vel_scale = float(p["feco_vel_scale"])
    key_travel = float(p["key_travel_m"])
    inv_travel = 1.0 / key_travel
    key_on = float(p["key_actuation_norm"])
    key_off = float(p["key_release_norm"])
    min_rel = int(p["min_release_ms"])
    warmup_ms = int(p["warmup_ms"])

    zero_dn = np.zeros(4, dtype=np.float64)
    warm_counts = np.zeros((4, 5), dtype=np.int64)
    for w in range(warmup_ms):
        _vnc_4leg_ctrl_step(
            st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel,
            w, zero_dn, coeffs, data.ctrl, warm_counts, g_coxa, g_ft, f_sat,
        )
        mujoco.mj_step(model, data)
        _update_feco_4leg(data.sensordata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)

    base_pitch_deg = math.degrees(float(data.sensordata[tp_adr])) if is_compliant else 0.0
    base_roll_deg = math.degrees(float(data.sensordata[tr_adr])) if is_compliant else 0.0

    spike_counts = np.zeros((4, 5), dtype=np.int64)
    pressed = [False, False, False, False]
    last_up = [-1000, -1000, -1000, -1000]
    downs_list: list[list[int]] = [[], [], [], []]
    ups_list: list[list[int]] = [[], [], [], []]

    # Running physical statistics
    peak_key_norm = np.full(4, -1e9, dtype=np.float64)
    peak_contact_n = np.zeros(4, dtype=np.float64)
    sum_contact_n = np.zeros(4, dtype=np.float64)
    contact_steps = np.zeros(4, dtype=np.int64)
    max_abs_pitch_deg = 0.0
    max_abs_roll_deg = 0.0
    first_contact_ms = [-1, -1, -1, -1]
    first_actuation_1ms = [-1, -1, -1, -1]

    key_1ms = np.empty((n_ms, 4), dtype=np.float32) if record_1ms else None
    cf_1ms = np.empty((n_ms, 4), dtype=np.float32) if record_1ms else None
    feco_1ms = np.empty((n_ms, 4), dtype=np.float32) if record_1ms else None
    tilt_1ms = np.empty((n_ms, 2), dtype=np.float32) if record_1ms else None

    n_5ms = n_ms // 5
    key_5ms = np.empty((n_5ms, 4), dtype=np.float32) if record_5ms else None
    cf_5ms = np.empty((n_5ms, 4), dtype=np.float32) if record_5ms else None
    tilt_5ms = np.empty((n_5ms, 2), dtype=np.float32) if record_5ms else None

    if record_qpos_stride > 0:
        n_qsnap = (n_ms + record_qpos_stride - 1) // record_qpos_stride
        qpos_snaps = np.empty((n_qsnap, model.nq), dtype=np.float64)
        qsnap_idx = 0
    else:
        qpos_snaps = None
        qsnap_idx = 0

    sdata = data.sensordata
    ctrl = data.ctrl
    k0, k1, k2, k3 = int(key_adr[0]), int(key_adr[1]), int(key_adr[2]), int(key_adr[3])
    l0, l1, l2, l3 = int(load_adr[0]), int(load_adr[1]), int(load_adr[2]), int(load_adr[3])

    for step in range(n_ms):
        t_ms = step + 1
        _vnc_4leg_ctrl_step(
            st, neck, nmj_s, nmj_f, nmj_e, feco_pos, feco_vel,
            warmup_ms + step, dn[step], coeffs, ctrl, spike_counts, g_coxa, g_ft, f_sat,
        )
        mujoco.mj_step(model, data)
        _update_feco_4leg(sdata, ft_p_adr, ft_v_adr, feco_pos, feco_vel, a_feco, pos_scale, vel_scale)

        kn0 = sdata[k0] * inv_travel
        kn1 = sdata[k1] * inv_travel
        kn2 = sdata[k2] * inv_travel
        kn3 = sdata[k3] * inv_travel
        c0 = sdata[l0]
        c1 = sdata[l1]
        c2 = sdata[l2]
        c3 = sdata[l3]
        kns = (kn0, kn1, kn2, kn3)
        cfs = (c0, c1, c2, c3)

        for k in range(4):
            kn = kns[k]
            cf = cfs[k]
            if kn > peak_key_norm[k]:
                peak_key_norm[k] = kn
            if kn >= key_on and first_actuation_1ms[k] < 0:
                first_actuation_1ms[k] = t_ms
            if cf > 1e-4:
                if first_contact_ms[k] < 0:
                    first_contact_ms[k] = t_ms
                if cf > peak_contact_n[k]:
                    peak_contact_n[k] = cf
                sum_contact_n[k] += cf
                contact_steps[k] += 1

        if is_compliant:
            dp = math.degrees(sdata[tp_adr]) - base_pitch_deg
            dr = math.degrees(sdata[tr_adr]) - base_roll_deg
            ap = abs(dp)
            ar = abs(dr)
            if ap > max_abs_pitch_deg:
                max_abs_pitch_deg = ap
            if ar > max_abs_roll_deg:
                max_abs_roll_deg = ar
        else:
            dp = 0.0
            dr = 0.0

        if record_1ms:
            key_1ms[step, 0] = kn0
            key_1ms[step, 1] = kn1
            key_1ms[step, 2] = kn2
            key_1ms[step, 3] = kn3
            cf_1ms[step, 0] = c0
            cf_1ms[step, 1] = c1
            cf_1ms[step, 2] = c2
            cf_1ms[step, 3] = c3
            feco_1ms[step] = feco_pos
            tilt_1ms[step, 0] = dp
            tilt_1ms[step, 1] = dr

        if record_qpos_stride > 0 and (step % record_qpos_stride == 0):
            qpos_snaps[qsnap_idx] = data.qpos
            qsnap_idx += 1

        if t_ms % 5 == 0:
            if record_5ms:
                f_idx = step // 5
                key_5ms[f_idx, 0] = kn0
                key_5ms[f_idx, 1] = kn1
                key_5ms[f_idx, 2] = kn2
                key_5ms[f_idx, 3] = kn3
                cf_5ms[f_idx, 0] = c0
                cf_5ms[f_idx, 1] = c1
                cf_5ms[f_idx, 2] = c2
                cf_5ms[f_idx, 3] = c3
                tilt_5ms[f_idx, 0] = dp
                tilt_5ms[f_idx, 1] = dr

            for k in range(4):
                kn = kns[k]
                if (not pressed[k]) and kn >= key_on and (t_ms - last_up[k] >= min_rel) and (t_ms + 30 <= n_ms):
                    pressed[k] = True
                    downs_list[k].append(t_ms)
                elif pressed[k] and kn <= key_off:
                    pressed[k] = False
                    ups_list[k].append(t_ms)
                    last_up[k] = t_ms

    end_5ms = (n_ms // 5) * 5
    for k in range(4):
        if pressed[k]:
            ups_list[k].append(end_5ms)

    downs = [np.asarray(d, dtype=np.int64) for d in downs_list]
    ups = [np.asarray(u, dtype=np.int64) for u in ups_list]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], min_rel)

    mean_contact_active_n = [
        float(sum_contact_n[k] / contact_steps[k]) if contact_steps[k] > 0 else 0.0
        for k in range(4)
    ]
    holds = [float(np.mean(ups[k] - downs[k])) if len(downs[k]) else 0.0 for k in range(4)]

    out = dict(
        mode=mode,
        downs=downs,
        ups=ups,
        mean_hold_ms=holds,
        peak_key_norm=[float(x) for x in peak_key_norm],
        peak_contact_n=[float(x) for x in peak_contact_n],
        mean_contact_active_n=mean_contact_active_n,
        peak_contact_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in peak_contact_n],
        mean_contact_active_real_uN=[float(x * MODEL_N_TO_REAL_UN) for x in mean_contact_active_n],
        contact_ms=[int(x) for x in contact_steps],
        first_contact_ms=first_contact_ms,
        first_actuation_1ms=first_actuation_1ms,
        max_abs_pitch_deg=float(max_abs_pitch_deg),
        max_abs_roll_deg=float(max_abs_roll_deg),
        base_pitch_deg=float(base_pitch_deg),
        base_roll_deg=float(base_roll_deg),
        spikes=dict(
            in_exc=[int(spike_counts[k, 0]) for k in range(4)],
            in_inh=[int(spike_counts[k, 1]) for k in range(4)],
            mn_slow=[int(spike_counts[k, 2]) for k in range(4)],
            mn_fast=[int(spike_counts[k, 3]) for k in range(4)],
            mn_ext=[int(spike_counts[k, 4]) for k in range(4)],
        ),
    )
    if record_1ms:
        out["key_1ms"] = key_1ms
        out["cf_1ms"] = cf_1ms
        out["feco_1ms"] = feco_1ms
        out["tilt_1ms"] = tilt_1ms
    if record_5ms:
        out["key_5ms"] = key_5ms
        out["cf_5ms"] = cf_5ms
        out["tilt_5ms"] = tilt_5ms
    if record_qpos_stride > 0:
        out["qpos_snaps"] = qpos_snaps
        out["qpos_stride_ms"] = int(record_qpos_stride)
    return out


# ---------------------------------------------------------------------------
# Bit-Identical COBA-2C + Spiking VPN DN Spike Extractor (Zero Retraining)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _extract_coba_dn_spikes_compiled(
    kc_l_vis,
    kc_r_vis,
    dn4_vis,
    dend_l,
    bin_l,
    m2m_signed,
    dend_r,
    bin_r,
    bg_exc_sp,
    bg_inh_sp,
    wpf_l,
    wnf_l,
    wps_l,
    wns_l,
    wpf_r,
    wnf_r,
    wps_r,
    wns_r,
    vpn_coeffs,
    vpn_dn_coeffs,
    kc_coeffs,
    mbon_coba_coeffs,
    dn_coba_coeffs,
    g_vpn_drive_ns,
    tau_vpn_ad_s,
    g_vpn_ad,
    kc_syn_scale,
    dn4_own_mix,
    dn4_scales,
    g_vpn_dn_drive_ns,
    g_vis_dn_ns,
    w_slow_l,
    w_slow_r,
    tau_syn_ms,
    g_mbon_base_ns,
    g_kc_mbon_exc_ns,
    g_kc_mbon_inh_ns,
    g_m2m_ns,
    g_m20_base_ns,
    g_05L_m20_ns,
    g_05R_m20_ns,
    g_09L_m20_ns,
    g_lal_base_ns,
    g_32L_lal_ns,
    g_32R_lal_ns,
    g_27L_lal_ns,
    g_dn0_base_ns,
    g_m20_dn0_ns,
    g_dn1_base_ns,
    g_35L_dn1_ns,
    g_09R_dn1_ns,
    g_dn2_base_ns,
    g_27L_dn2_ns,
    g_27R_dn2_ns,
    g_32L_dn2_ns,
    g_dn3_base_ns,
    g_lal_dn3_ns,
    g_32L_dn3_ns,
    g_bg_exc_ns,
    g_bg_inh_ns,
    vnc_st,
    vnc_neck,
    vnc_nmj_s,
    vnc_nmj_f,
    vnc_nmj_e,
    vnc_coeffs,
    x_on,
    x_off,
    min_rel,
):
    """Exact bit-identical evaluation pass of `coba_spiking_vpn` recording 1 ms DN spikes."""
    n = kc_l_vis.shape[0]
    u_l = kc_l_vis.shape[1]
    u_r = kc_r_vis.shape[1]
    sub = 5
    dt = 0.005

    q_vpn_ad = math.exp(-dt / tau_vpn_ad_s)
    q_dn_ad = math.exp(-dt / 0.25)
    q_syn = math.exp(-1.0 / tau_syn_ms)
    g_v2k = kc_coeffs[15]
    e_l = -55.0

    ad_l = np.zeros(u_l, dtype=np.float64)
    ad_r = np.zeros(u_r, dtype=np.float64)
    vv_l = np.full(u_l, e_l, dtype=np.float64)
    rv_l = np.zeros(u_l, dtype=np.int32)
    sfv_l = np.zeros(u_l, dtype=np.float64)
    sv_l = np.zeros(u_l, dtype=np.float64)
    gin_l = np.zeros(u_l, dtype=np.float64)

    vv_r = np.full(u_r, e_l, dtype=np.float64)
    rv_r = np.zeros(u_r, dtype=np.int32)
    sfv_r = np.zeros(u_r, dtype=np.float64)
    sv_r = np.zeros(u_r, dtype=np.float64)
    gin_r = np.zeros(u_r, dtype=np.float64)

    vk_l = np.full(u_l, e_l, dtype=np.float64)
    rk_l = np.zeros(u_l, dtype=np.int32)
    sfk_l = np.zeros(u_l, dtype=np.float64)
    sk_l = np.zeros(u_l, dtype=np.float64)
    gk_exc_l = np.zeros(u_l, dtype=np.float64)
    s_apl_l = 0.0

    vk_r = np.full(u_r, e_l, dtype=np.float64)
    rk_r = np.zeros(u_r, dtype=np.int32)
    sfk_r = np.zeros(u_r, dtype=np.float64)
    sk_r = np.zeros(u_r, dtype=np.float64)
    gk_exc_r = np.zeros(u_r, dtype=np.float64)
    s_apl_r = 0.0

    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)

    vd_mbl = np.full(7, e_l, dtype=np.float64)
    vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64)
    ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64)
    ge_mbl = np.zeros(7, dtype=np.float64)
    gi_mbl = np.zeros(7, dtype=np.float64)

    vd_mbr = np.full(4, e_l, dtype=np.float64)
    vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64)
    ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64)
    ge_mbr = np.zeros(4, dtype=np.float64)
    gi_mbr = np.zeros(4, dtype=np.float64)

    vd_m20, vs_m20, ahp_m20, ref_m20, s_m20 = e_l, e_l, 0.0, 0, 0.0
    vd_lal, vs_lal, ahp_lal, ref_lal, s_lal = e_l, e_l, 0.0, 0, 0.0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)

    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 2 + 16
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    dn_spikes_1ms = np.zeros((n * sub, 4), dtype=np.uint8)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5

        for u in range(u_l):
            x = kc_l_vis[f, u]
            if x < 0.0:
                x = 0.0
            on = x - g_vpn_ad * ad_l[u]
            ad_l[u] = q_vpn_ad * ad_l[u] + (1.0 - q_vpn_ad) * x
            gin_l[u] = g_vpn_drive_ns * on if on > 0.0 else 0.0

        for u in range(u_r):
            x = kc_r_vis[f, u]
            if x < 0.0:
                x = 0.0
            on = x - g_vpn_ad * ad_r[u]
            ad_r[u] = q_vpn_ad * ad_r[u] + (1.0 - q_vpn_ad) * x
            gin_r[u] = g_vpn_drive_ns * on if on > 0.0 else 0.0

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
            base_idx = k * 4
            for pp in range(4):
                g_in_vdn[base_idx + pp] = g_vpn_dn_drive_ns * pool_gain[pp] * blend_k

        for _ in range(sub):
            spiking_vpn_step_1ms(vv_l, rv_l, sfv_l, sv_l, gin_l, vpn_coeffs)
            for u in range(u_l):
                gk_exc_l[u] = g_v2k * sv_l[u]
            s_apl_l, _, _, _ = coba_kc_step_1ms(vk_l, rk_l, sfk_l, sk_l, s_apl_l, gk_exc_l, kc_coeffs)

            spiking_vpn_step_1ms(vv_r, rv_r, sfv_r, sv_r, gin_r, vpn_coeffs)
            for u in range(u_r):
                gk_exc_r[u] = g_v2k * sv_r[u]
            s_apl_r, _, _, _ = coba_kc_step_1ms(vk_r, rk_r, sfk_r, sk_r, s_apl_r, gk_exc_r, kc_coeffs)

        for m in range(7):
            mp = 0.0
            mn = 0.0
            ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = sk_l[u] * kc_syn_scale
                    wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                    wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                    du = dend_l[m, u] * xk
                    mp += wpe * du
                    mn += wne * du
            if LEFT_MBON_POL[m] > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp
                gi_mbl[m] = g_kc_mbon_inh_ns * mn
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn
                gi_mbl[m] = g_kc_mbon_inh_ns * mp

        for r in range(4):
            mp = 0.0
            mn = 0.0
            ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = sk_r[u] * kc_syn_scale
                    wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                    wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                    du = dend_r[r, u] * xk
                    mp += wpe * du
                    mn += wne * du
            if RIGHT_MBON_POL[r] > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp
                gi_mbr[r] = g_kc_mbon_inh_ns * mn
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn
                gi_mbr[r] = g_kc_mbon_inh_ns * mp

        for _ in range(sub):
            spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)

            sp0, sp1, sp2, sp3, sp4, sp5, sp6 = (
                s_mbl[0], s_mbl[1], s_mbl[2], s_mbl[3], s_mbl[4], s_mbl[5], s_mbl[6]
            )
            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0
                ci = 0.0
                for j in range(7):
                    w_jm = m2m_signed[j, m]
                    if w_jm != 0.0:
                        sj = (
                            sp0 if j == 0 else (
                                sp1 if j == 1 else (
                                    sp2 if j == 2 else (
                                        sp3 if j == 3 else (
                                            sp4 if j == 4 else (sp5 if j == 5 else sp6)
                                        )
                                    )
                                )
                            )
                        )
                        if w_jm > 0.0:
                            ce += w_jm * sj
                        else:
                            ci += (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
                    ge_mbl[m] + g_m2m_ns * ce, gi_mbl[m] + g_m2m_ns * ci,
                    0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbl[m] += 1.0

            for r in range(4):
                s_mbr[r] *= q_syn
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r],
                    ge_mbr[r], gi_mbr[r], 0.0, 0.0, mbon_coba_coeffs,
                )
                if sp:
                    s_mbr[r] += 1.0

            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp:
                s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3],
                0.0, 0.0, mbon_coba_coeffs,
            )
            if sp:
                s_lal += 1.0

            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (
                    s_vdn_each[base_idx]
                    + s_vdn_each[base_idx + 1]
                    + s_vdn_each[base_idx + 2]
                    + s_vdn_each[base_idx + 3]
                )
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0]
                elif k == 1:
                    ge_d = (
                        g_dn1_base_ns
                        + g_vis
                        + s_bge[1]
                        + g_35L_dn1_ns * s_mbl[2]
                        + g_09R_dn1_ns * s_mbr[1]
                    )
                    gi_d = s_bgi[1]
                elif k == 2:
                    ge_d = (
                        g_dn2_base_ns
                        + g_vis
                        + s_bge[2]
                        + g_27L_dn2_ns * s_mbl[5]
                        + g_27R_dn2_ns * s_mbr[2]
                    )
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3]

                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k],
                    ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs,
                )
                if sp:
                    dn_spikes_1ms[step_ms, k] = 1

                vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
            step_ms += 1

        for k in range(4):
            xj = vnc_st[k, ST_X_JOINT]
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up[k] = t

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1

    return dn_spikes_1ms, downs, ups, n_down, n_up


def extract_coba_dn_spikes(
    kc_l,
    kc_r,
    dn4,
    *,
    rng_seed: int,
    init_state=None,
    cfg=DEFAULT_COBA_BRAIN_CFG,
    visual_off: bool = False,
):
    """Extract exact 1 ms DN spike trains + Layer 3 (1D VNC) downs/ups from COBA-2C brain."""
    conn = load_bilateral_connectome()
    n = kc_l.shape[0]
    w_max = float(cfg["w_max"])
    if init_state is None:
        wpf_l = np.full((7, 147), 0.5 * w_max, dtype=np.float64) * conn["bin_l"]
        wnf_l = wpf_l.copy()
        wps_l = wpf_l.copy()
        wns_l = wpf_l.copy()
        wpf_r = np.full((4, 148), 0.5 * w_max, dtype=np.float64) * conn["bin_r"]
        wnf_r = wpf_r.copy()
        wps_r = wpf_r.copy()
        wns_r = wpf_r.copy()
    else:
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r = [
            np.asarray(a, dtype=np.float64) for a in init_state
        ]

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)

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
    kc_coeffs = pack_coba_kc_coeffs(
        dict(
            SPIKING_VPN_PARAMS,
            g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
            g_apl_max_ns=float(cfg["g_apl_max_ns"]),
            k_apl_sat=float(cfg["k_apl_sat"]),
            dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
        )
    )
    mbon_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"])
    )
    dn_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"])
    )
    vnc_coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_vnc_premotor_state(4)

    dn_sp, downs_m, ups_m, n_down, n_up = _extract_coba_dn_spikes_compiled(
        kl_in, kr_in, d4_in,
        conn["dend_l"], conn["bin_l"], conn["m2m_signed"],
        conn["dend_r"], conn["bin_r"],
        bg_exc, bg_inh,
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        vpn_coeffs, vpn_dn_coeffs, kc_coeffs, mbon_coba_coeffs, dn_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]),
        float(cfg["tau_vpn_ad_s"]),
        float(cfg["g_vpn_ad"]),
        float(cfg["kc_syn_scale"]),
        float(cfg["dn4_own_mix"]),
        np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]),
        float(cfg["g_vis_dn_ns"]),
        np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        float(cfg["tau_syn_ms"]),
        float(cfg["g_mbon_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]),
        float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_m2m_ns"]),
        float(cfg["g_m20_base_ns"]),
        float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]),
        float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]),
        float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]),
        float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]),
        float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]),
        float(cfg["g_mbon35L_to_dn1_ns"]),
        float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]),
        float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]),
        float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]),
        float(cfg["g_lal_to_dn3_ns"]),
        float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]),
        float(cfg["g_bg_inh_ns"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(VNC_PREMOTOR_PARAMS["x_on"]),
        float(VNC_PREMOTOR_PARAMS["x_off"]),
        int(VNC_PREMOTOR_PARAMS["min_release_ms"]),
    )
    downs_1d = [downs_m[k, : n_down[k]].copy() for k in range(4)]
    ups_1d = [ups_m[k, : n_up[k]].copy() for k in range(4)]
    return dn_sp, downs_1d, ups_1d


# ---------------------------------------------------------------------------
# 6 Strict Open-Loop Biomechanical Gates
# ---------------------------------------------------------------------------

def run_open_loop_gates(cfg: dict | None = None):
    """Run all 6 open-loop 3D MuJoCo biomechanical verification gates."""
    p = dict(EMBODIED_CFG)
    if cfg is not None:
        p.update(cfg)

    # Gate 1: Rest stability (1 s simulation, 0 DN input -> 0 false presses, ~10 Hz tonic MN_ext)
    r_rest = simulate_embodied_legs(np.zeros((1000, 4), dtype=np.float64), mode="tethered", cfg=cfg)
    rest_presses = sum(len(d) for d in r_rest["downs"])
    ext_hz_rest = [c / 1.0 for c in r_rest["spikes"]["mn_ext"]]
    g1_rest = bool(
        rest_presses == 0
        and max(r_rest["peak_contact_n"]) == 0.0
        and max(r_rest["peak_key_norm"]) < 0.05
        and all(8.0 <= hz <= 12.0 for hz in ext_hz_rest)
    )

    # Gate 2 & 3: Single DN spike -> 18-40 ms physical actuation latency, 20-65 ms natural hold, 0 bounce double-taps
    dn_one = np.zeros((1000, 4), dtype=np.float64)
    dn_one[499, 0] = 1.0  # t = 500 ms on L1 / key_J
    r_one = simulate_embodied_legs(dn_one, mode="tethered", cfg=cfg, record_1ms=True)
    d_one = r_one["downs"][0]
    u_one = r_one["ups"][0]
    lat_poll_ms = int(d_one[0] - 500) if len(d_one) else -1
    lat_1ms = int(r_one["first_actuation_1ms"][0] - 500) if r_one["first_actuation_1ms"][0] > 0 else -1
    contact_lat_ms = int(r_one["first_contact_ms"][0] - 500) if r_one["first_contact_ms"][0] > 0 else -1
    hold_one_ms = int(u_one[0] - d_one[0]) if len(d_one) else -1
    other_presses = sum(len(r_one["downs"][k]) for k in (1, 2, 3))
    # Verify zero rebound re-crossings of actuation threshold after release
    post_rel_max = float(r_one["key_1ms"][int(u_one[0]):, 0].max()) if len(u_one) else 1.0

    # Also verify FeCO ablation prolongs hold in real 3D MuJoCo (closed-loop proprioception check!)
    r_one_nofeco = simulate_embodied_legs(dn_one, mode="tethered", cfg=cfg, ablate_feco=True)
    hold_nofeco_ms = int(r_one_nofeco["ups"][0][0] - r_one_nofeco["downs"][0][0]) if len(r_one_nofeco["downs"][0]) else -1

    g2_latency = bool(
        len(d_one) == 1
        and other_presses == 0
        and 18 <= lat_1ms <= 40
        and 18 <= lat_poll_ms <= 40
        and 10 <= contact_lat_ms < lat_1ms
    )
    g3_rebound = bool(
        len(d_one) == 1
        and len(u_one) == 1
        and 20 <= hold_one_ms <= 65
        and post_rel_max < float(p["key_actuation_norm"])
        and hold_one_ms < hold_nofeco_ms
    )

    # Gate 4: Sustained 500 ms 50 Hz DN burst -> 1 continuous key hold (0 chatter)
    dn_burst = np.zeros((1500, 4), dtype=np.float64)
    dn_burst[300:800:20, 0] = 1.0
    r_burst = simulate_embodied_legs(dn_burst, mode="tethered", cfg=cfg)
    hold_burst_ms = int(r_burst["ups"][0][0] - r_burst["downs"][0][0]) if len(r_burst["downs"][0]) else -1
    g4_sustained = bool(
        len(r_burst["downs"][0]) == 1
        and len(r_burst["ups"][0]) == 1
        and hold_burst_ms >= 480
    )

    # Gate 5: Tempo stress test — Physical Fly Limit (5, 10, 12, 14, 15, 16, 18, 20 Hz)
    tempo_freqs = (5, 10, 12, 14, 15, 16, 18, 20)
    tempo_rows = {}
    for hz in tempo_freqs:
        isi = int(round(1000.0 / hz))
        n_pulses = 10
        dur_ms = 300 + n_pulses * isi + 300
        dn_t = np.zeros((dur_ms, 4), dtype=np.float64)
        pulse_ts = [300 + i * isi for i in range(n_pulses)]
        for pt in pulse_ts:
            dn_t[pt - 1, 0] = 1.0
        rt = simulate_embodied_legs(dn_t, mode="tethered", cfg=cfg)
        ds = rt["downs"][0]
        us = rt["ups"][0]
        holds_t = [int(u - d) for d, u in zip(ds, us)]
        gaps_t = [int(ds[i + 1] - us[i]) for i in range(len(ds) - 1)]
        tempo_rows[f"{hz}Hz"] = dict(
            freq_hz=hz,
            isi_ms=isi,
            target_taps=n_pulses,
            separated_taps=int(len(ds)),
            separation_rate=round(len(ds) / n_pulses, 3),
            mean_hold_ms=round(float(np.mean(holds_t)), 1) if holds_t else 0.0,
            min_release_gap_ms=int(min(gaps_t)) if gaps_t else -1,
            peak_contact_n=round(rt["peak_contact_n"][0], 3),
        )
    # Empirical physical ceiling = highest tested frequency with 10/10 clean separation
    clean_freqs = [hz for hz in tempo_freqs if tempo_rows[f"{hz}Hz"]["separated_taps"] == 10]
    physical_ceiling_hz = max(clean_freqs) if clean_freqs else 0
    g5_tempo = bool(
        tempo_rows["5Hz"]["separated_taps"] == 10
        and tempo_rows["10Hz"]["separated_taps"] == 10
        and tempo_rows["20Hz"]["separated_taps"] < 10
    )

    # Gate 6: Tethered vs Compliant 2-key chords & 4-key quad physics
    chord_patterns = (
        ("single_L1", [0]),
        ("chord_L1_L2_ipsi", [0, 1]),
        ("chord_L1_R1_front", [0, 2]),
        ("chord_L1_R2_diag", [0, 3]),
        ("quad_4key", [0, 1, 2, 3]),
    )
    chord_results = {}
    for label, cols in chord_patterns:
        dn_c = np.zeros((1000, 4), dtype=np.float64)
        for c in cols:
            dn_c[499, c] = 1.0
        chord_results[label] = {}
        for mname in ("tethered", "compliant"):
            rc = simulate_embodied_legs(dn_c, mode=mname, cfg=cfg)
            lats = [int(rc["downs"][c][0] - 500) if len(rc["downs"][c]) else -1 for c in cols]
            holds_c = [int(rc["ups"][c][0] - rc["downs"][c][0]) if len(rc["downs"][c]) else -1 for c in cols]
            cfs = [round(rc["peak_contact_n"][c], 3) for c in cols]
            cfs_uN = [round(rc["peak_contact_real_uN"][c], 1) for c in cols]
            chord_results[label][mname] = dict(
                all_actuated=all(len(rc["downs"][c]) == 1 for c in cols),
                latencies_ms=lats,
                holds_ms=holds_c,
                peak_contact_n=cfs,
                mean_peak_contact_n=round(float(np.mean(cfs)), 3),
                peak_contact_real_uN=cfs_uN,
                max_abs_pitch_deg=round(rc["max_abs_pitch_deg"], 3),
                max_abs_roll_deg=round(rc["max_abs_roll_deg"], 3),
            )

    teth_ipsi = chord_results["chord_L1_L2_ipsi"]["tethered"]
    comp_ipsi = chord_results["chord_L1_L2_ipsi"]["compliant"]
    teth_front = chord_results["chord_L1_R1_front"]["tethered"]
    comp_front = chord_results["chord_L1_R1_front"]["compliant"]
    teth_quad = chord_results["quad_4key"]["tethered"]
    comp_quad = chord_results["quad_4key"]["compliant"]

    g6_chords = bool(
        all(chord_results[lbl][m]["all_actuated"] for lbl, _ in chord_patterns for m in ("tethered", "compliant"))
        and teth_ipsi["max_abs_roll_deg"] == 0.0
        and teth_quad["max_abs_pitch_deg"] == 0.0
        and comp_ipsi["max_abs_roll_deg"] > 1.5
        and comp_front["max_abs_pitch_deg"] > 1.5
        and comp_quad["max_abs_pitch_deg"] > 1.5
        and comp_ipsi["mean_peak_contact_n"] < teth_ipsi["mean_peak_contact_n"]
        and comp_front["mean_peak_contact_n"] < teth_front["mean_peak_contact_n"]
        and comp_quad["peak_contact_n"][0] < teth_quad["peak_contact_n"][0]
        and comp_quad["peak_contact_n"][1] > comp_quad["peak_contact_n"][0]
    )

    gates = dict(
        gate1_rest_stability=g1_rest,
        gate2_dn_to_keycap_latency=g2_latency,
        gate3_single_twitch_rebound=g3_rebound,
        gate4_sustained_hold_no_chatter=g4_sustained,
        gate5_tempo_physical_limit=g5_tempo,
        gate6_tethered_vs_compliant_chords=g6_chords,
    )
    measurements = dict(
        rest=dict(
            presses=rest_presses,
            max_key_norm=round(max(r_rest["peak_key_norm"]), 5),
            max_contact_n=round(max(r_rest["peak_contact_n"]), 5),
            mn_ext_tonic_hz=[round(x, 2) for x in ext_hz_rest],
        ),
        single_twitch=dict(
            presses=int(len(d_one)),
            contact_onset_latency_ms=contact_lat_ms,
            actuation_latency_1ms=lat_1ms,
            actuation_latency_poll_ms=lat_poll_ms,
            layer3_1d_vnc_latency_ms=20,
            added_physical_inertia_delay_ms=lat_1ms - 20,
            natural_hold_ms=hold_one_ms,
            feco_ablated_hold_ms=hold_nofeco_ms,
            post_release_max_key_norm=round(post_rel_max, 5),
            peak_key_norm=round(r_one["peak_key_norm"][0], 4),
            peak_contact_n=round(r_one["peak_contact_n"][0], 3),
            peak_contact_real_uN=round(r_one["peak_contact_real_uN"][0], 1),
        ),
        sustained_500ms_50hz=dict(
            presses=int(len(r_burst["downs"][0])),
            natural_hold_ms=hold_burst_ms,
            peak_key_norm=round(r_burst["peak_key_norm"][0], 4),
            peak_contact_n=round(r_burst["peak_contact_n"][0], 3),
        ),
        tempo_stress_test=dict(
            physical_ceiling_hz=physical_ceiling_hz,
            frequencies=tempo_rows,
        ),
        tethered_vs_compliant=chord_results,
    )
    return dict(all_passed=all(gates.values()), gates=gates, measurements=measurements)


# ---------------------------------------------------------------------------
# Layer 3 (1D VNC) vs. Layer 2 (3D Articulated MuJoCo Fly Legs) Benchmark
# ---------------------------------------------------------------------------

def _score_with_physics(seed, phase, downs, targets, phys=None, rotate=False):
    row = score_four_keys(seed, phase, downs, targets, rotate=rotate)
    if phys is not None:
        row["peak_contact_n"] = round(float(max(phys["peak_contact_n"])), 3)
        row["mean_contact_active_n"] = round(
            float(np.mean([x for x in phys["mean_contact_active_n"] if x > 0.0]))
            if any(x > 0.0 for x in phys["mean_contact_active_n"])
            else 0.0,
            3,
        )
        row["peak_contact_real_uN"] = round(float(max(phys["peak_contact_real_uN"])), 1)
        row["mean_contact_active_real_uN"] = round(row["mean_contact_active_n"] * MODEL_N_TO_REAL_UN, 1)
        row["max_abs_pitch_deg"] = round(float(phys["max_abs_pitch_deg"]), 3)
        row["max_abs_roll_deg"] = round(float(phys["max_abs_roll_deg"]), 3)
        row["mean_hold_ms"] = round(
            float(np.mean([h for h in phys["mean_hold_ms"] if h > 0.0]))
            if any(h > 0.0 for h in phys["mean_hold_ms"])
            else 0.0,
            1,
        )
    return row


def _aggregate_benchmark(per_seed: dict, seeds):
    agg = {}
    layer_phases = (
        ("layer3_1d_vnc", ("singles", "chords", "song")),
        ("layer2_mujoco_tethered", ("singles", "chords", "song")),
        ("layer2_mujoco_compliant", ("song",)),
    )
    for layer, phases in layer_phases:
        agg[layer] = {}
        for phase in phases:
            agg[layer][phase] = {}
            for arm in ("initial", "trained", "rotated", "visual_off"):
                rows = [per_seed[str(s)][layer][phase][arm] for s in seeds]
                ch_tot = int(sum(r["chords"] for r in rows))
                ch_fg = int(sum(r["chord_all_fg_count"] for r in rows))
                ch_ex = int(sum(r["chord_exact_count"] for r in rows))
                meds = [r["median_abs_ms"] for r in rows if r["median_abs_ms"] is not None]
                entry = dict(
                    lazer_acc=round(float(np.mean([r["lazer_acc"] for r in rows])), 6),
                    exact_keys=round(float(np.mean([r["exact_keys"] for r in rows])), 6),
                    first_great_per_note=round(float(np.mean([r["first_great_per_note"] for r in rows])), 6),
                    all_first_great=round(float(np.mean([r["all_first_great"] for r in rows])), 6),
                    utility=round(float(np.mean([r["utility"] for r in rows])), 6),
                    excess_per_note=round(float(np.mean([r["excess_per_note"] for r in rows])), 6),
                    total_downs=round(float(np.mean([r["total_downs"] for r in rows])), 2),
                    median_abs_ms=round(float(np.mean(meds)), 2) if meds else None,
                    chords_total=ch_tot,
                    chord_all_fg_total=ch_fg,
                    chord_exact_total=ch_ex,
                    chord_all_first_great=round(float(ch_fg / ch_tot), 6) if ch_tot else None,
                    chord_exact_keys=round(float(ch_ex / ch_tot), 6) if ch_tot else None,
                )
                if "peak_contact_n" in rows[0]:
                    entry["peak_contact_n"] = round(float(np.mean([r["peak_contact_n"] for r in rows])), 3)
                    entry["mean_contact_active_n"] = round(float(np.mean([r["mean_contact_active_n"] for r in rows])), 3)
                    entry["peak_contact_real_uN"] = round(float(np.mean([r["peak_contact_real_uN"] for r in rows])), 1)
                    entry["max_abs_pitch_deg"] = round(float(np.mean([r["max_abs_pitch_deg"] for r in rows])), 3)
                    entry["max_abs_roll_deg"] = round(float(np.mean([r["max_abs_roll_deg"] for r in rows])), 3)
                    entry["mean_hold_ms"] = round(float(np.mean([r["mean_hold_ms"] for r in rows])), 1)
                agg[layer][phase][arm] = entry
    return agg


def run_apples_to_apples_benchmark(seeds=LANE_SEEDS, cfg: dict | None = None):
    """Evaluate exact trained COBA-2C DN spike trains through 1D VNC vs 3D MuJoCo legs.

    Zero retraining: trains each seed once using the exact protocol of
    `synapses/bio_fly_6seed_coba.py` (`singles_train` -> `practice`), extracts the exact
    1 ms DN spike trains (verified bit-identical against `run_coba_bilateral_episode`),
    and feeds them through Layer 3 (1D VNC) vs Layer 2 (3D MuJoCo tethered & compliant).
    """
    # Pre-compile MjModels & Numba kernels before parallel workers launch
    get_fly_model("tethered", cfg=cfg)
    get_fly_model("compliant", cfg=cfg)
    simulate_embodied_legs(np.zeros((20, 4), dtype=np.float64), mode="tethered", cfg=cfg)

    per_seed = {}
    bit_identical_checks = {}
    seed7201_song_dn = None
    seed7201_song_targets = None

    for seed in seeds:
        print(f"[Seed {seed}] Training exact COBA-2C + Spiking VPN brain (singles_train -> practice)...", flush=True)
        kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
        kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
        kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

        tr = run_coba_bilateral_episode(
            kl_st, kr_st, d4_st, t_st, rng_seed=seed * 100 + 1, training=True, cfg=DEFAULT_COBA_BRAIN_CFG
        )
        pr = run_coba_bilateral_episode(
            kl_pr, kr_pr, d4_pr, t_pr, rng_seed=seed * 100 + 30, training=True,
            init_state=tr["state"], cfg=DEFAULT_COBA_BRAIN_CFG,
        )

        # Verify bit-identical DN spike extraction on trained song against run_coba_bilateral_episode!
        ref_song = run_coba_bilateral_episode(
            kl_sg, kr_sg, d4_sg, t_sg, rng_seed=seed * 100 + 40, training=False,
            init_state=pr["state"], cfg=DEFAULT_COBA_BRAIN_CFG,
        )

        phase_jobs = [
            ("singles", kl_si, kr_si, d4_si, t_si, 10, tr["state"], ("tethered",)),
            ("chords", kl_ch, kr_ch, d4_ch, t_ch, 20, tr["state"], ("tethered",)),
            ("song", kl_sg, kr_sg, d4_sg, t_sg, 40, pr["state"], ("tethered", "compliant")),
        ]

        # Extract all exact 1 ms DN spike trains for this seed
        extracted = {}
        sim_tasks = []
        for phase, kl_e, kr_e, d4_e, t_e, p_off, tr_state, modes in phase_jobs:
            for arm in ("initial", "trained", "visual_off"):
                st_in = None if arm == "initial" else tr_state
                dn_sp, d1d, u1d = extract_coba_dn_spikes(
                    kl_e, kr_e, d4_e,
                    rng_seed=seed * 100 + p_off,
                    init_state=st_in,
                    cfg=DEFAULT_COBA_BRAIN_CFG,
                    visual_off=(arm == "visual_off"),
                )
                if phase == "song" and arm == "trained":
                    exact_match = all(
                        np.array_equal(d1d[k], ref_song["downs"][k]) and np.array_equal(u1d[k], ref_song["ups"][k])
                        for k in range(4)
                    )
                    assert exact_match, f"DN extractor mismatch vs run_coba_bilateral_episode on seed {seed} song!"
                    bit_identical_checks[str(seed)] = True
                    if seed == 7201:
                        seed7201_song_dn = dn_sp.copy()
                        seed7201_song_targets = t_e

                extracted[(phase, arm)] = (dn_sp, d1d, u1d, t_e)
                for mname in modes:
                    sim_tasks.append((phase, arm, mname, dn_sp))

        # Run MuJoCo 3D physics across threads (mj_step + Numba release GIL!)
        print(f"[Seed {seed}] Running {len(sim_tasks)} 3D MuJoCo embodied episodes...", flush=True)
        phys_results = {}

        def _run_one(task):
            ph, am, mn, dsp = task
            return (ph, am, mn), simulate_embodied_legs(dsp, mode=mn, cfg=cfg)

        with ThreadPoolExecutor(max_workers=min(6, len(sim_tasks))) as pool:
            for key_t, res_m in pool.map(_run_one, sim_tasks):
                phys_results[key_t] = res_m

        seed_rec = dict(
            layer3_1d_vnc={},
            layer2_mujoco_tethered={},
            layer2_mujoco_compliant={},
        )
        for phase, _, _, _, t_e, _, _, modes in phase_jobs:
            seed_rec["layer3_1d_vnc"][phase] = {}
            seed_rec["layer2_mujoco_tethered"][phase] = {}
            if "compliant" in modes:
                seed_rec["layer2_mujoco_compliant"][phase] = {}

            for arm in ("initial", "trained", "visual_off"):
                _, d1d, _, _ = extracted[(phase, arm)]
                seed_rec["layer3_1d_vnc"][phase][arm] = _score_with_physics(seed, phase, d1d, t_e)
                if arm == "trained":
                    seed_rec["layer3_1d_vnc"][phase]["rotated"] = _score_with_physics(
                        seed, phase, d1d, t_e, rotate=True
                    )

                for mname in modes:
                    layer_key = f"layer2_mujoco_{mname}"
                    rm = phys_results[(phase, arm, mname)]
                    seed_rec[layer_key][phase][arm] = _score_with_physics(seed, phase, rm["downs"], t_e, phys=rm)
                    if arm == "trained":
                        seed_rec[layer_key][phase]["rotated"] = _score_with_physics(
                            seed, phase, rm["downs"], t_e, phys=rm, rotate=True
                        )

        per_seed[str(seed)] = seed_rec
        s3 = seed_rec["layer3_1d_vnc"]["song"]["trained"]
        s2t = seed_rec["layer2_mujoco_tethered"]["song"]["trained"]
        s2c = seed_rec["layer2_mujoco_compliant"]["song"]["trained"]
        print(
            f"[Seed {seed}] Song trained | "
            f"L3 1D VNC: {s3['lazer_acc']*100:.2f}%/{s3['exact_keys']*100:.2f}% (med {s3['median_abs_ms']:.1f}ms) | "
            f"L2 Tethered: {s2t['lazer_acc']*100:.2f}%/{s2t['exact_keys']*100:.2f}% (med {s2t['median_abs_ms']:.1f}ms, {s2t['peak_contact_n']:.1f}N) | "
            f"L2 Compliant: {s2c['lazer_acc']*100:.2f}%/{s2c['exact_keys']*100:.2f}% (med {s2c['median_abs_ms']:.1f}ms, tilt {s2c['max_abs_pitch_deg']:.2f}/{s2c['max_abs_roll_deg']:.2f} deg)",
            flush=True,
        )

    means = _aggregate_benchmark(per_seed, seeds)
    return dict(
        seeds=list(seeds),
        bit_identical_dn_checks=bit_identical_checks,
        per_seed=per_seed,
        means=means,
    ), seed7201_song_dn, seed7201_song_targets


# ---------------------------------------------------------------------------
# 3D Documentary Video Renderer (MuJoCo Offscreen + 4-Lane Highway + Telemetry)
# ---------------------------------------------------------------------------

def render_embodied_video(
    out_path: Path,
    seed: int,
    dn_spikes_1ms: np.ndarray,
    targets_per_key,
    *,
    mode: str = "compliant",
    start_ms: int = 1500,
    sim_duration_ms: int = 14000,
    fps: int = 28,
    step_ms_per_frame: int = 20,
    cfg: dict | None = None,
):
    """Render 1280x720 H.264 documentary MP4 of 3D MuJoCo fly legs pressing keycaps.

    Composites:
      - Left (700x520): Live MuJoCo offscreen 3D camera of the articulated *Drosophila*
        stomping the 4 colored micro-travel keycaps (with live glow when physically pressed).
      - Top-Right (520x300): Live scrolling 4-lane osu!mania note highway synchronized to
        real MuJoCo keycap actuations + live osu!lazer OD9 hit judgments.
      - Bottom-Right (520x255): Live tarsus Campaniform Sensilla contact force (N) &
        physical keycap travel (%) + compliant thorax pitch/roll traces!
    """
    import imageio_ffmpeg as ffmpeg_io
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    end_ms = min(len(dn_spikes_1ms), start_ms + sim_duration_ms)

    # Run full simulation up to end_ms recording 1 ms traces + qpos snapshots at video stride
    sim_res = simulate_embodied_legs(
        dn_spikes_1ms[:end_ms],
        mode=mode,
        cfg=cfg,
        record_1ms=True,
        record_qpos_stride=step_ms_per_frame,
    )
    key_1ms = sim_res["key_1ms"]
    cf_1ms = sim_res["cf_1ms"]
    tilt_1ms = sim_res["tilt_1ms"]
    qpos_snaps = sim_res["qpos_snaps"]

    # Score full song up to end_ms to overlay live OD9 judgments per key
    judg_by_key = []
    for k in range(4):
        tk = targets_per_key[k][targets_per_key[k] <= end_ms]
        j = replay_score(sim_res["downs"][k], tk, np.empty(0, dtype=np.int64), 2, 0)
        judg_by_key.append(j)

    timeline, _ = events(seed, "song")
    # Notes as (time_ms, screen_lane, key_k)
    notes = []
    for fr, lanes in timeline:
        t_ms = int((fr + 1) * 5)
        if start_ms - 1000 <= t_ms <= end_ms + 1200:
            for ln in lanes:
                notes.append((t_ms, int(ln), int(KEYS[ln])))

    # Prepare MuJoCo offscreen renderer (dedicated model copy so geom_rgba highlight is isolated)
    xml = build_fly_mjcf_xml(mode=mode, cfg=cfg)
    rmodel = mujoco.MjModel.from_xml_string(xml)
    rdata = mujoco.MjData(rmodel)
    key_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"keycap_geom_{k}") for k in KEY_NAMES]
    tip_geom_ids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_GEOM, f"tarsus_tip_{l}") for l in LEG_NAMES]
    rest_rgba = [np.array([float(v) for v in spec[5].split()], dtype=np.float32) for spec in LEG_SPECS]
    act_rgba = [np.array([float(v) for v in spec[6].split()], dtype=np.float32) for spec in LEG_SPECS]

    view_w, view_h = 700, 520
    renderer = mujoco.Renderer(rmodel, height=view_h, width=view_w)
    cam_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_CAMERA, "hero_cam")

    # Fonts (graceful fallback on Windows)
    def _load_font(size, bold=False):
        candidates = (
            ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
            if bold
            else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
        )
        for fp in candidates:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(15, bold=False)
    f_hdr = _load_font(14, bold=True)
    f_sm = _load_font(12, bold=False)
    f_key = _load_font(18, bold=True)

    BG = (11, 16, 26)
    PANEL = (18, 25, 38)
    BORDER = (38, 52, 74)
    TEXT = (236, 242, 250)
    DIM = (140, 158, 184)
    MINT = (46, 230, 184)
    KEY_RGB = [
        (46, 230, 184),   # k=0 L1 / J / DNp42_L
        (56, 166, 250),   # k=1 L2 / D / DNg13_L
        (250, 194, 56),   # k=2 R1 / K / DNa03_R
        (245, 92, 133),   # k=3 R2 / F / DNa02_R
    ]

    # Pre-draw static canvas header & borders
    W, H = 1280, 720
    base = Image.new("RGB", (W, H), BG)
    bd = ImageDraw.Draw(base)
    bd.text((28, 16), "RHYTHM SWARM  /  LAYER 2: PHYSICAL FLY LIMIT  (3D MUJOCO ARTICULATED LEGS)", fill=MINT, font=f_hdr)
    bd.text(
        (28, 38),
        f"Seed {seed} Unseen Song · Trained COBA-2C Brain -> Spiking VNC -> 3D Drosophila ({mode.title()} Rig)",
        fill=TEXT,
        font=f_title,
    )
    bd.text(
        (28, 68),
        f"Playback: {step_ms_per_frame * fps / 1000.0:.2f}x slow-mo ({fps} fps) · NeuroMechFly v2 proportions · Closed-loop MuJoCo FeCO & keycap contacts",
        fill=DIM,
        font=f_sub,
    )
    # Panel frames
    bd.rounded_rectangle((24, 96, 24 + view_w + 8, 96 + view_h + 8), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((748, 96, 1256, 404), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.rounded_rectangle((748, 418, 1256, 686), radius=10, fill=PANEL, outline=BORDER, width=2)
    bd.text((764, 106), "4-LANE NOTE HIGHWAY  (LIVE PHYSICAL KEYCAP ACTUATIONS)", fill=DIM, font=f_hdr)
    bd.text((764, 428), "REAL MUJOCO SENSORS: KEYCAP TRAVEL & TARSUS CONTACT FORCE", fill=DIM, font=f_hdr)
    bd.text(
        (28, 636),
        "Legend (Leg -> Key / FlyWire v783 DN):   L1 -> J (DNp42_L)   |   L2 -> D (DNg13_L)   |   R1 -> K (DNa03_R)   |   R2 -> F (DNa02_R)",
        fill=DIM,
        font=f_sm,
    )
    bd.text(
        (28, 662),
        "Press events come strictly from physical MuJoCo keycap slide joints crossing 45% actuation / 25% release thresholds (zero shortcuts).",
        fill=DIM,
        font=f_sm,
    )

    frame_steps = list(range(start_ms, end_ms, step_ms_per_frame))
    writer = ffmpeg_io.write_frames(
        str(out_path),
        (W, H),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=1,
    )
    writer.send(None)
    n_written = 0
    try:
        for step in frame_steps:
            snap_idx = step // step_ms_per_frame
            rdata.qpos[:] = qpos_snaps[snap_idx]
            mujoco.mj_forward(rmodel, rdata)

            # Highlight physically pressed keycaps & tarsus tips in 3D scene
            for k in range(4):
                is_down = key_1ms[step, k] >= KEY_ACTUATION_NORM
                rmodel.geom_rgba[key_geom_ids[k]] = act_rgba[k] if is_down else rest_rgba[k]
                rmodel.geom_rgba[tip_geom_ids[k]] = act_rgba[k] if is_down else rest_rgba[k]

            renderer.update_scene(rdata, camera=cam_id)
            rgb_3d = renderer.render()

            im = base.copy()
            im.paste(Image.fromarray(rgb_3d), (28, 100))
            d = ImageDraw.Draw(im)

            t_now = step + 1
            # Timestamp & live compliant thorax tilt badge overlaid in 3D viewport corner
            d.rounded_rectangle((38, 110, 326, 154), radius=6, fill=(10, 15, 24))
            d.text((48, 115), f"t = {t_now / 1000.0:5.2f} s   |   {mode.upper()} THORAX", fill=TEXT, font=f_hdr)
            d.text(
                (48, 134),
                f"Pitch: {tilt_1ms[step, 0]:+5.2f} deg   Roll: {tilt_1ms[step, 1]:+5.2f} deg",
                fill=MINT,
                font=f_sm,
            )

            # ---- Top-Right: Scrolling 4-lane Note Highway (screen lanes 0..3 -> key KEYS[ln]) ----
            hw_x0, hw_y0, hw_w, hw_h = 768, 132, 468, 256
            judge_y = hw_y0 + 194
            horizon_ms = 900.0  # lookahead window above judgment line
            lane_w = hw_w // 4

            for ln in range(4):
                k = KEYS[ln]
                lx0 = hw_x0 + ln * lane_w + 4
                lx1 = hw_x0 + (ln + 1) * lane_w - 4
                d.rectangle((lx0, hw_y0, lx1, judge_y + 4), fill=(12, 18, 28), outline=(28, 38, 56))
                # Physical keycap pad at bottom of lane
                kn_val = max(0.0, min(1.0, float(key_1ms[step, k])))
                pressed_now = kn_val >= KEY_ACTUATION_NORM
                col = KEY_RGB[k]
                pad_fill = col if pressed_now else (24, 34, 50)
                pad_txt = (10, 14, 22) if pressed_now else col
                d.rounded_rectangle((lx0, judge_y + 8, lx1, hw_y0 + hw_h), radius=6, fill=pad_fill, outline=col, width=2)
                d.text((lx0 + 10, judge_y + 13), f"{LEG_NAMES[k]}:{KEY_NAMES[k]}", fill=pad_txt, font=f_key)
                d.text((lx0 + 10, judge_y + 35), f"{int(kn_val * 100):3d}%", fill=pad_txt, font=f_sm)

                # Latest OD9 judgment badge in this lane
                jk = judg_by_key[k]
                if len(jk):
                    ji = int(jk[:, 0].searchsorted(t_now, side="right"))
                    if ji > 0 and (t_now - int(jk[ji - 1, 0])) <= 450:
                        rc = int(jk[ji - 1, 1])
                        jcol = MINT if rc <= 1 else ((250, 194, 56) if rc < 5 else (245, 92, 133))
                        d.text((lx0 + 16, judge_y - 24), NAMES[rc], fill=jcol, font=f_hdr)

            # Judgment line
            d.line([(hw_x0, judge_y), (hw_x0 + hw_w, judge_y)], fill=(235, 245, 255), width=3)

            # Draw visible falling notes
            for nt_ms, ln, k in notes:
                dt_n = nt_ms - t_now
                if -120 <= dt_n <= horizon_ms:
                    frac = 1.0 - (dt_n / horizon_ms)
                    ny = int(hw_y0 + frac * (judge_y - hw_y0))
                    if hw_y0 + 6 <= ny <= judge_y + 2:
                        lx0 = hw_x0 + ln * lane_w + 12
                        lx1 = hw_x0 + (ln + 1) * lane_w - 12
                        d.rounded_rectangle((lx0, ny - 8, lx1, ny + 8), radius=4, fill=KEY_RGB[k], outline=(255, 255, 255))

            # ---- Bottom-Right: Live Keycap Travel (%) & Tarsus Contact Force (N) Strips ----
            win_ms = 1200
            w0 = max(0, step - win_ms)
            xs_step = 4  # plot every 4 ms for smooth 300-point curve
            plot_x0, plot_x1 = 824, 1236
            plot_w = plot_x1 - plot_x0
            for k in range(4):
                sy0 = 456 + k * 56
                sy1 = sy0 + 48
                d.rounded_rectangle((762, sy0, 1244, sy1), radius=6, fill=(12, 18, 28), outline=(28, 38, 56))
                d.text((770, sy0 + 7), f"{LEG_NAMES[k]} ({KEY_NAMES[k]})", fill=KEY_RGB[k], font=f_hdr)
                d.text((770, sy0 + 25), f"{cf_1ms[step, k]:4.1f} N", fill=DIM, font=f_sm)

                # 45% actuation threshold line
                y_th = int(sy1 - 4 - KEY_ACTUATION_NORM * (sy1 - sy0 - 8))
                d.line([(plot_x0, y_th), (plot_x1, y_th)], fill=(90, 62, 72), width=1)

                seg_k = key_1ms[w0 : step + 1 : xs_step, k]
                seg_f = cf_1ms[w0 : step + 1 : xs_step, k]
                n_pts = len(seg_k)
                if n_pts > 1:
                    pts_k = []
                    pts_f = []
                    denom = max(1, (win_ms // xs_step))
                    x_off = denom - (n_pts - 1)
                    for i in range(n_pts):
                        px = int(plot_x0 + ((x_off + i) / denom) * plot_w)
                        vk = max(0.0, min(1.05, float(seg_k[i])))
                        vf = max(0.0, min(1.0, float(seg_f[i]) / 16.0))
                        pts_k.append((px, int(sy1 - 4 - (vk / 1.05) * (sy1 - sy0 - 8))))
                        pts_f.append((px, int(sy1 - 4 - vf * (sy1 - sy0 - 8))))
                    d.line(pts_f, fill=(100, 118, 145), width=1)
                    d.line(pts_k, fill=KEY_RGB[k], width=2)

            writer.send(np.asarray(im))
            n_written += 1
    finally:
        writer.close()
        renderer.close()

    # Verify video frames decode cleanly via ffmpeg
    reader = ffmpeg_io.read_frames(str(out_path))
    meta = next(reader)
    decoded = sum(1 for _ in reader)
    assert decoded == n_written, f"Decoded {decoded} frames != written {n_written}"

    size_bytes = out_path.stat().st_size
    return dict(
        file=out_path.name,
        mode=mode,
        seed=int(seed),
        start_ms=int(start_ms),
        end_ms=int(end_ms),
        frames=int(n_written),
        fps=int(fps),
        step_ms_per_frame=int(step_ms_per_frame),
        playback_rate=round(step_ms_per_frame * fps / 1000.0, 3),
        size_bytes=int(size_bytes),
        size_mb=round(size_bytes / (1024 * 1024), 3),
        decoded_frames_verified=int(decoded),
        resolution=list(meta.get("size", [W, H])),
        sha256=sha(out_path),
    )


# ---------------------------------------------------------------------------
# README Report & Study Runner
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    g = summary["open_loop_gates"]
    gm = g["measurements"]
    bm = summary["benchmark"]["means"]
    vid = summary["video"]

    lines = [
        "# Layer 2: Embodied 3D *Drosophila* Leg Biomechanics in MuJoCo (`embodied-leg-001`)",
        "",
        f"[Results](summary.json) · [Manifest](study.json) · [3D Documentary Video]({vid['file']}) · [Implementation](../../synapses/embodied_fly_leg.py) · [Tests](../../tests/test_embodied_fly_leg.py)",
        "",
        "Closes the **Physical Fly Limit (Layer 2)** gap by replacing the 1D scalar micro-switch in Layer 3 with a real **MuJoCo 4.2.0 3D articulated 4-leg (+ 2 rear stabilizing legs) *Drosophila melanogaster* biomechanical rig** physically stomping **4 spring-damper micro-travel keycaps**, driven directly by our exact spiking VNC premotor / size-principle / antagonist extensor circuit (`synapses/vnc_premotor_circuit.py`) and tested apples-to-apples on the exact trained `COBA-2C + Spiking VPN` DN spike trains (`synapses/bio_fly_6seed_coba.py`, **zero retraining**).",
        "",
        "## Anatomical Model & Transparent Dimensional Scaling",
        "",
        "- **Segment Proportions (NeuroMechFly v1: Lobato-Rios et al. 2022, *Nature Methods* 19:620; NeuroMechFly v2: Wang-Chen et al. 2024, *Nature Methods* 21:2353–2362):**",
        "  - Coxa `0.35 mm` (`0.035 m`), Trochanter-Femur `0.70 mm` (`0.070 m`), Tibia `0.65 mm` (`0.065 m`), Tarsus `0.55 mm` (`0.055 m`).",
        "  - **Geometric length scaling (`100×`):** `1 mm` real *Drosophila* = `0.10 m` in MuJoCo with physiological cuticle density (`1000 kg/m³`) so segment masses (`~10–40 g`) and inertias sit squarely in MuJoCo's well-conditioned solver regime with zero micro-mass jitter.",
        "  - **Unscaled biological time (`1×`):** `dt = 1 ms` matches real cervical conduction (`5 ms`), NMJ (`5 ms`), muscle twitch (`tau_f = 20 ms`), and OD9 polling (`5 ms` / `200 Hz`) so all actuation latencies, natural hold durations, angular velocities, and tempo limits are **100% scale-invariant in real biological time**. Force equivalence to real *Drosophila* fast tibial flexion (~`350 µN`, Azevedo et al. 2020) is reported alongside raw model Newtons (`1.0 model N ≈ 25.0 µN`).",
        "- **4 Articulated Playing Legs + 2 Rear Stabilizers (`L3, R3`):**",
        "  - `L1` (front-left) → `key_J` / `DNp42_L` · `L2` (mid-left) → `key_D` / `DNg13_L` · `R1` (front-right) → `key_K` / `DNa03_R` · `R2` (mid-right) → `key_F` / `DNa02_R`.",
        "  - 3 real articulated hinge joints per playing leg (`coxa_pitch`, `femur_tibia`, `tibia_tarsus`) + 4 spring-damper sliding keycaps (`1.0` travel unit = `0.010 m` / `0.10 mm` real; actuation at `0.45`, release hysteresis at `0.25`; real 3D sphere-box contact).",
        "  - Two mounting modes: **`tethered`** (rigid dorsal electrophysiology pin) and **`compliant`** (2-DoF spring-damper pitch/roll thorax suspension).",
        "- **Closed-Loop Real MuJoCo Sensors:** Real `femur_tibia` `jointpos`/`jointvel` sensors drive the causal `3 ms` FeCO proprioceptive afferents fed back into the spiking VNC (`MN_ext` braking + `IN_inh` disinhibition); real `<touch>` sensors on each tarsus tip record Campaniform Sensilla normal contact load; press/release events come **strictly** from physical MuJoCo keycap slide travel (zero software shortcuts).",
        "",
        f"## Open-Loop 3D Biomechanical Gates (`{sum(g['gates'].values())}/{len(g['gates'])} PASS`)",
        "",
        "| Gate | Result | Key Measurements |",
        "|---|---|---|",
        f"| **1. Rest Stability** | {'PASS' if g['gates']['gate1_rest_stability'] else 'FAIL'} | `0` false presses over `1000 ms`; max contact `{gm['rest']['max_contact_n']:.4f} N`; tonic `MN_ext` `{gm['rest']['mn_ext_tonic_hz'][0]:.1f} Hz` holding tarsi cleanly off keycaps |",
        f"| **2. DN → Physical Keycap Latency** | {'PASS' if g['gates']['gate2_dn_to_keycap_latency'] else 'FAIL'} | Tarsus impact `{gm['single_twitch']['contact_onset_latency_ms']} ms` → physical keycap actuation **`{gm['single_twitch']['actuation_latency_1ms']} ms`** (`{gm['single_twitch']['actuation_latency_poll_ms']} ms` on 5 ms poll; **`+{gm['single_twitch']['added_physical_inertia_delay_ms']} ms`** physical inertia/travel above Layer 3 1D VNC's `20 ms`) |",
        f"| **3. Single-Twitch Release & Rebound** | {'PASS' if g['gates']['gate3_single_twitch_rebound'] else 'FAIL'} | **`{gm['single_twitch']['natural_hold_ms']} ms`** natural hold (`1` press, `1` release, `0` bounce double-taps; post-release max travel `{gm['single_twitch']['post_release_max_key_norm']:.3f}`); ablating real MuJoCo FeCO prolongs hold to `{gm['single_twitch']['feco_ablated_hold_ms']} ms` |",
        f"| **4. Sustained 500 ms 50 Hz Hold** | {'PASS' if g['gates']['gate4_sustained_hold_no_chatter'] else 'FAIL'} | **`{gm['sustained_500ms_50hz']['presses']}`** continuous key hold (`{gm['sustained_500ms_50hz']['natural_hold_ms']} ms`, `0` chatter, peak contact `{gm['sustained_500ms_50hz']['peak_contact_n']:.2f} N`) |",
        f"| **5. Tempo Stress Test (Physical Limit)** | {'PASS' if g['gates']['gate5_tempo_physical_limit'] else 'FAIL'} | Clean 10/10 ceiling **`{gm['tempo_stress_test']['physical_ceiling_hz']} Hz`**: `5 Hz` (`{gm['tempo_stress_test']['frequencies']['5Hz']['separated_taps']}/10`), `10 Hz` (`{gm['tempo_stress_test']['frequencies']['10Hz']['separated_taps']}/10`), `15 Hz` (`{gm['tempo_stress_test']['frequencies']['15Hz']['separated_taps']}/10`), `20 Hz` (`{gm['tempo_stress_test']['frequencies']['20Hz']['separated_taps']}/10` fused) |",
        f"| **6. Tethered vs. Compliant Chords/Quads** | {'PASS' if g['gates']['gate6_tethered_vs_compliant_chords'] else 'FAIL'} | Tethered tilt `0.00°`; Compliant `L1+L2` roll **`{gm['tethered_vs_compliant']['chord_L1_L2_ipsi']['compliant']['max_abs_roll_deg']:.2f}°`**, `L1+R1` pitch **`{gm['tethered_vs_compliant']['chord_L1_R1_front']['compliant']['max_abs_pitch_deg']:.2f}°`**, 4-key quad pitch **`{gm['tethered_vs_compliant']['quad_4key']['compliant']['max_abs_pitch_deg']:.2f}°`** with front-to-mid recoil load transfer (`{gm['tethered_vs_compliant']['quad_4key']['compliant']['peak_contact_n'][0]:.2f}` vs `{gm['tethered_vs_compliant']['quad_4key']['compliant']['peak_contact_n'][1]:.2f} N`) |",
        "",
        "### Gate 5 · Empirical Single-Leg Tempo Stress Curve (Physical Fly Limit)",
        "",
        "| Rate (`Hz`) | ISI (`ms`) | Separated Taps | Mean Hold (`ms`) | Min Release Gap (`ms`) | Peak Contact (`N`) | Regime |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for hz_key in ("5Hz", "10Hz", "12Hz", "14Hz", "15Hz", "16Hz", "18Hz", "20Hz"):
        tr = gm["tempo_stress_test"]["frequencies"][hz_key]
        regime = "Clean separated taps" if tr["separated_taps"] == 10 else ("Partial fusion" if tr["separated_taps"] >= 5 else "Tetanic fusion (Physical Limit)")
        lines.append(
            f"| `{tr['freq_hz']}` | `{tr['isi_ms']}` | **{tr['separated_taps']}/{tr['target_taps']}** | "
            f"{tr['mean_hold_ms']:.1f} | {tr['min_release_gap_ms']} | {tr['peak_contact_n']:.2f} | {regime} |"
        )

    lines.extend([
        "",
        "### Gate 6 · Tethered vs. Compliant Multi-Leg Chord & Quad Physics",
        "",
        "| Pattern | Mode | Actuated | Latency (`ms`) | Mean Peak Contact (`N` / real `µN`) | Max Thorax Pitch (`°`) | Max Thorax Roll (`°`) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for lbl in ("single_L1", "chord_L1_L2_ipsi", "chord_L1_R1_front", "chord_L1_R2_diag", "quad_4key"):
        for mn in ("tethered", "compliant"):
            cr = gm["tethered_vs_compliant"][lbl][mn]
            lat_s = "/".join(str(x) for x in cr["latencies_ms"])
            lines.append(
                f"| `{lbl}` | `{mn}` | {'YES' if cr['all_actuated'] else 'NO'} | {lat_s} | "
                f"{cr['mean_peak_contact_n']:.2f} N ({cr['mean_peak_contact_n']*MODEL_N_TO_REAL_UN:.0f} µN) | "
                f"{cr['max_abs_pitch_deg']:.2f}° | {cr['max_abs_roll_deg']:.2f}° |"
            )

    lines.extend([
        "",
        "## Apples-to-Apples Benchmark: Layer 3 (1D VNC) vs. Layer 2 (3D Articulated MuJoCo Fly Legs)",
        "",
        "Identical trained `COBA-2C + Spiking VPN` 1 ms DN spike trains across unseen seeds **`7201, 7202, 7203`** (zero retraining, verified bit-identical to `run_coba_bilateral_episode`):",
        "",
        "| Task | Arm | Layer / Rig | osu!lazer Acc | Exact Keys | First Great+ | Utility | Med `|dt|` (`ms`) | Peak Contact (`N`) | Max Tilt P/R (`°`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for phase, layers in (
        ("singles", ("layer3_1d_vnc", "layer2_mujoco_tethered")),
        ("chords", ("layer3_1d_vnc", "layer2_mujoco_tethered")),
        ("song", ("layer3_1d_vnc", "layer2_mujoco_tethered", "layer2_mujoco_compliant")),
    ):
        for arm in ("initial", "trained", "rotated", "visual_off"):
            for layer in layers:
                r = bm[layer][phase][arm]
                ex = r["chord_exact_keys"] if (phase == "chords" and r["chord_exact_keys"] is not None) else r["exact_keys"]
                med_s = f"{r['median_abs_ms']:.1f}" if r["median_abs_ms"] is not None else "—"
                cf_s = f"{r['peak_contact_n']:.2f}" if "peak_contact_n" in r else "—"
                tilt_s = (
                    f"{r['max_abs_pitch_deg']:.2f}/{r['max_abs_roll_deg']:.2f}"
                    if "max_abs_pitch_deg" in r
                    else "—"
                )
                l_label = {
                    "layer3_1d_vnc": "Layer 3 · 1D VNC",
                    "layer2_mujoco_tethered": "Layer 2 · 3D MuJoCo Tethered",
                    "layer2_mujoco_compliant": "Layer 2 · 3D MuJoCo Compliant",
                }[layer]
                lines.append(
                    f"| `{phase}` | `{arm}` | {l_label} | **{r['lazer_acc']*100:.2f}%** | "
                    f"**{ex*100:.2f}%** | {r['first_great_per_note']*100:.2f}% | "
                    f"{r['utility']:+.3f} | {med_s} | {cf_s} | {tilt_s} |"
                )

    lines.extend([
        "",
        "## 3D Documentary Video",
        "",
        f"- **File:** [{vid['file']}]({vid['file']}) (`{vid['resolution'][0]}×{vid['resolution'][1]}`, `{vid['fps']} fps`, `{vid['frames']}` frames verified via ffmpeg decode, `{vid['size_mb']:.2f} MB`, `{vid['playback_rate']:.2f}×` slow-motion of Seed `{vid['seed']}` unseen song on the **`{vid['mode']}`** 3D *Drosophila* rig).",
        "- Composites the offscreen MuJoCo 3D view (articulated legs, red-eyed *Drosophila* body, colored micro-travel keycaps lighting up on physical press) with the live scrolling 4-lane note highway, OD9 judgments, and real-time keycap travel / Campaniform Sensilla contact-force traces.",
        "",
        "## Replay & Verification",
        "",
        "```powershell",
        "python -m synapses.embodied_fly_leg --verify",
        "pytest tests/test_embodied_fly_leg.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, seeds=LANE_SEEDS, verify: bool = False):
    """Run full Layer 2 embodied study (or fast deterministic `--verify` check)."""
    gates_res = run_open_loop_gates()
    assert gates_res["all_passed"], f"Open-loop gates failed: {gates_res['gates']}"
    print(f"Open-loop 3D biomechanical gates: {sum(gates_res['gates'].values())}/{len(gates_res['gates'])} PASS", flush=True)

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived["open_loop_gates"] == gates_res, "Open-loop gates mismatch vs archived summary.json"
        # Verify Seed 7201 song apples-to-apples (1D VNC + 3D MuJoCo tethered + compliant) matches archived exactly
        kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(7201, "singles_train")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(7201, "practice")
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(7201, "song")
        tr = run_coba_bilateral_episode(
            kl_st, kr_st, d4_st, t_st, rng_seed=7201 * 100 + 1, training=True, cfg=DEFAULT_COBA_BRAIN_CFG
        )
        pr = run_coba_bilateral_episode(
            kl_pr, kr_pr, d4_pr, t_pr, rng_seed=7201 * 100 + 30, training=True,
            init_state=tr["state"], cfg=DEFAULT_COBA_BRAIN_CFG,
        )
        dn_sp, d1d, _ = extract_coba_dn_spikes(
            kl_sg, kr_sg, d4_sg, rng_seed=7201 * 100 + 40, init_state=pr["state"], cfg=DEFAULT_COBA_BRAIN_CFG
        )
        for mname in ("tethered", "compliant"):
            rm = simulate_embodied_legs(dn_sp, mode=mname)
            sc = _score_with_physics(7201, "song", rm["downs"], t_sg, phys=rm)
            ref = archived["benchmark"]["per_seed"]["7201"][f"layer2_mujoco_{mname}"]["song"]["trained"]
            assert sc == ref, f"Seed 7201 {mname} song mismatch vs archived summary.json"
        vid_path = out / archived["video"]["file"]
        assert vid_path.exists() and sha(vid_path) == archived["video"]["sha256"], "Video digest mismatch"
        print("VERIFICATION PASSED: 6/6 open-loop gates, Seed 7201 tethered & compliant song, and video SHA-256 verified!", flush=True)
        return archived

    out.mkdir(parents=True, exist_ok=True)
    bench_res, dn_7201_song, targets_7201_song = run_apples_to_apples_benchmark(seeds=seeds)

    print("Rendering 3D MuJoCo documentary video (results/embodied-leg-001/embodied_7201.mp4)...", flush=True)
    vid_meta = render_embodied_video(
        out / "embodied_7201.mp4",
        seed=7201,
        dn_spikes_1ms=dn_7201_song,
        targets_per_key=targets_7201_song,
        mode="compliant",
        start_ms=1500,
        sim_duration_ms=14000,
        fps=28,
        step_ms_per_frame=20,
    )
    print(
        f"Rendered {vid_meta['file']}: {vid_meta['frames']} frames ({vid_meta['size_mb']:.2f} MB), "
        f"verified {vid_meta['decoded_frames_verified']} decoded frames.",
        flush=True,
    )

    summary = dict(
        study="embodied-leg-001",
        mujoco_version=mujoco.__version__,
        anatomy=FLY_ANATOMY,
        embodied_cfg=EMBODIED_CFG,
        open_loop_gates=gates_res,
        benchmark=bench_res,
        video=vid_meta,
    )
    write(
        out / "study.json",
        dict(
            name="embodied-leg-001",
            layer="Layer 2: Physical Fly Limit (3D Articulated MuJoCo Fly Legs)",
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            mujoco_version=mujoco.__version__,
            seeds=list(seeds),
            dn_order=list(DN_ORDER),
            leg_to_key={spec[0]: dict(key=spec[1], dn=spec[2]) for spec in LEG_SPECS},
            anatomy=FLY_ANATOMY,
            embodied_cfg=EMBODIED_CFG,
            vnc_premotor_params=VNC_PREMOTOR_PARAMS,
            video=vid_meta,
        ),
    )
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    run_study(verify=verify_flag)

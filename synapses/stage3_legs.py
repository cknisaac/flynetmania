"""Opt-in six-leg muscle mechanics. One step advances one biological millisecond.

The caller supplies MN spikes, never key commands. Geometry and keycaps are
reused from the established rig with calibrated degree joint limits, crisp
joint stops, solid key-housing/switch-plate collision protection, distributed
slow/fast motor recruitment, and flexion-coded FeCO + CS mechanosensory readouts.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .embodied_fly_leg import build_fly_mjcf_xml, KEY_ACTUATION_NORM, KEY_RELEASE_NORM, KEY_TRAVEL_M

LEG_NAMES = ("L1", "L2", "R1", "R2", "L3", "R3")
KEY_NAMES = ("J", "D", "K", "F")
NMJ_DELAY_MS = 5


def _muscle_model() -> mujoco.MjModel:
    root = ET.fromstring(build_fly_mjcf_xml(mode="compliant"))
    # MJCF uses degrees (<compiler angle="degree"/>). Convert BOTH leg hinges
    # and compliant thorax suspension cleanly to calibrated degree stops with
    # matched cuticle passive stiffness/damping so bursts never catapult legs
    # or tunnel beneath keycaps.
    for joint in root.iter("joint"):
        name = joint.get("name", "")
        if name in ("thorax_pitch", "thorax_roll"):
            joint.set("range", "-10.0 10.0")
            joint.set("stiffness", "12.0000")
            joint.set("damping", "0.6000")
            joint.set("solreflimit", "0.002 1.0")
            joint.set("solimplimit", "0.96 0.995 0.0005")
        elif name.startswith(("coxa_pitch_", "femur_tibia_", "tibia_tarsus_")):
            limits = np.fromstring(joint.attrib["range"], sep=" ")
            joint.set("range", " ".join(map(str, np.degrees(limits))))
            is_rear = name.endswith(("L3", "R3"))
            if name.startswith("coxa_pitch_"):
                joint.set("stiffness", "0.8000" if is_rear else "1.3500")
                joint.set("damping", "0.0400" if is_rear else "0.0550")
                joint.set("springref", "-0.6" if is_rear else "-2.0")
            elif name.startswith("femur_tibia_"):
                joint.set("stiffness", "0.6000" if is_rear else "1.1500")
                joint.set("damping", "0.0350" if is_rear else "0.0480")
                joint.set("springref", "-0.6" if is_rear else "-2.0")
            elif name.startswith("tibia_tarsus_"):
                joint.set("stiffness", "0.3500" if is_rear else "0.6500")
                joint.set("damping", "0.0150" if is_rear else "0.0250")
            joint.set("solreflimit", "0.002 1.0")
            joint.set("solimplimit", "0.96 0.995 0.0005")
    actuators = root.find("actuator")
    if actuators is None:
        raise RuntimeError("Missing actuator section")
    actuators.clear()
    # Coupled moment arms at coxa and knee approximate the depressor/flexor
    # synergy with bounded sarcomere torque ceilings. Rear limbs share the
    # exact same independent actuation interface.
    for leg in LEG_NAMES:
        ET.SubElement(
            actuators, "motor", name=f"act_coxa_{leg}", joint=f"coxa_pitch_{leg}",
            gear="1", ctrllimited="true", ctrlrange="-2.4 3.6",
        )
        ET.SubElement(
            actuators, "motor", name=f"act_ft_{leg}", joint=f"femur_tibia_{leg}",
            gear="1", ctrllimited="true", ctrlrange="-0.85 1.25",
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SixLegs:
    """Six legs, four physical key switches and causal proprioceptive readouts.

    ``spikes[leg, direction, unit]`` contains spike counts for flexor/extensor
    and slow/fast motor units.

    Proprioceptive & load readouts (all exact 0.0 at motionless rest):
      - ``feco_claw``: rectified knee flexion angle (rad >= 0).
      - ``feco_hook``: rectified knee flexion angular velocity (rad/s >= 0).
      - ``feco_club``: rectified knee angular acceleration (|dqdot|/ms >= 0).
      - ``cs_load``: tarsus-tip normal contact force on keycaps (model N >= 0).

    Backward-compatible flexor length ``stretch`` and ``velocity`` are also
    maintained. ``keys`` is polled every 5 ms with physical keycap hysteresis.
    """

    def __init__(self):
        self.model = _muscle_model()
        self.data = mujoco.MjData(self.model)
        self._coxa = np.array(
            [self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"coxa_pitch_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        self._knee = np.array(
            [self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"femur_tibia_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        self._knee_v = np.array(
            [self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"femur_tibia_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        limits = self.model.jnt_range[[self.model.joint(f"femur_tibia_{leg}").id for leg in LEG_NAMES]]
        self._upper = limits[:, 1].copy()
        self._span = (self._upper - limits[:, 0]).copy()
        self._key = np.array(
            [self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"key_slide_{k}")] for k in KEY_NAMES],
            dtype=np.int64,
        )
        self._load_adr = np.array(
            [self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, f"s_load_{l}")] for l in LEG_NAMES[:4]],
            dtype=np.int64,
        )
        self._ctrl = np.array(
            [[self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_coxa_{l}"),
              self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_ft_{l}")] for l in LEG_NAMES],
            dtype=np.int64,
        )
        self._ctrl_coxa = self._ctrl[:, 0]
        self._ctrl_ft = self._ctrl[:, 1]
        # Precomputed muscle kinetic constants (slow vs fast units)
        self._ca_decay = np.exp(-1.0 / np.array([20.0, 11.0], dtype=np.float64))
        self._a_rise = 1.0 - np.exp(-1.0 / np.array([15.0, 6.0], dtype=np.float64))
        self._a_fall = 1.0 - np.exp(-1.0 / np.array([15.0, 6.5], dtype=np.float64))
        # Distributed slow vs fast force recruitment (42% slow / 58% fast;
        # no single stray MN spike can close a keycap on its own).
        self._unit_weights = np.array([0.42, 0.58], dtype=np.float64)
        # Physiological NMJ Ca2+ influx per spike (flexor 0.35, extensor 0.28 so
        # resting ~10 Hz tonic Ti_ext produces smooth postural tone without jitter;
        # cooperative troponin-C burst facilitation boosts genuine high-rate ext bursts).
        self._ca_gain = np.array([[0.35, 0.35], [0.28, 0.28]], dtype=np.float64)
        self._signs = np.array([1.0, -1.0], dtype=np.float64)
        self.reset()

    def _id(self, kind, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, kind, name)
        if idx < 0:
            raise ValueError(f"Missing MuJoCo object {name}")
        return idx

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Initialize legs at their slightly elevated neutral hover pose (-2.0 deg playing,
        # -0.6 deg rear) so tarsus tips clear keycaps at t=0 with exact 0.0 contact load & FeCO.
        hover_play = np.radians(-2.0)
        hover_rear = np.radians(-0.6)
        self.data.qpos[self._coxa[:4]] = hover_play
        self.data.qpos[self._knee[:4]] = hover_play
        self.data.qpos[self._coxa[4:]] = hover_rear
        self.data.qpos[self._knee[4:]] = hover_rear
        mujoco.mj_forward(self.model, self.data)
        self.activation = np.zeros((6, 2, 2), dtype=np.float64)
        self.calcium = np.zeros((6, 2, 2), dtype=np.float64)
        self._delay = np.zeros((NMJ_DELAY_MS, 6, 2, 2), dtype=np.float64)
        self.keys = np.zeros(4, dtype=bool)
        self.travel = np.zeros(4, dtype=np.float64)
        self.stretch = np.zeros(6, dtype=np.float64)
        self.velocity = np.zeros(6, dtype=np.float64)
        self.feco_claw = np.zeros(6, dtype=np.float64)
        self.feco_hook = np.zeros(6, dtype=np.float64)
        self.feco_club = np.zeros(6, dtype=np.float64)
        self.cs_load = np.zeros(6, dtype=np.float64)
        self._prev_qdot = np.zeros(6, dtype=np.float64)
        self.t_ms = 0
        self._sense()

    def _sense(self):
        q = self.data.qpos[self._knee]
        qdot = self.data.qvel[self._knee_v]
        # Backward-compatible normalized flexor length & shortening rate
        self.stretch[:] = np.clip((self._upper - q) / self._span, 0.0, 1.0)
        self.velocity[:] = -qdot / self._span
        # Flexion-coded FeCO (claw position, hook velocity, club acceleration) + CS contact load
        self.feco_claw[:] = np.maximum(0.0, q)
        self.feco_hook[:] = np.maximum(0.0, qdot)
        self.feco_club[:] = np.abs(qdot - self._prev_qdot)
        self._prev_qdot[:] = qdot
        self.cs_load[:4] = self.data.sensordata[self._load_adr]
        self.cs_load[4:] = 0.0
        self.travel[:] = self.data.qpos[self._key] / KEY_TRAVEL_M

    def step(self, spikes):
        counts = np.asarray(spikes, dtype=np.float64)
        if counts.shape != (6, 2, 2) or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("spikes must be finite nonnegative counts of shape (6, 2, 2)")
        slot = self.t_ms % NMJ_DELAY_MS
        incoming = self._delay[slot].copy()
        self._delay[slot] = counts
        # Bounded excitation and distinct slow/fast activation kinetics.
        self.calcium *= self._ca_decay
        self.calcium += (1.0 - self.calcium) * (1.0 - np.exp(-self._ca_gain * incoming))
        ca3 = self.calcium * self.calcium * self.calcium
        excitation = ca3 / (0.45**3 + ca3)
        alpha = np.where(excitation > self.activation, self._a_rise, self._a_fall)
        self.activation += (excitation - self.activation) * alpha
        q = self.data.qpos[self._knee]
        qdot = self.data.qvel[self._knee_v]
        # Simplified Hill force-length and force-velocity factors. Positive
        # angular velocity shortens flexors and lengthens extensors.
        length = 1.0 - q[:, None] * self._signs[None, :]
        f_length = np.exp(-((length - 1.0) / 0.65) ** 2)
        shortening = qdot[:, None] * self._signs[None, :]
        f_velocity = np.clip(1.0 - shortening / 35.0, 0.25, 1.5)
        force = (self.activation * self._unit_weights).sum(axis=2) * f_length * f_velocity
        # Cooperative burst facilitation on extensor above single-spike anti-phase tonic ceiling
        # (exact 0.0 boost at ~10 Hz rest tone where mean ca <= 0.16; crisp <=35 ms LN snap-release).
        ext_ca_excess = np.maximum(0.0, self.calcium[:, 1, :].mean(axis=1) - 0.20)
        ext_burst = 1.0 + 7.0 * (ext_ca_excess * ext_ca_excess) / (0.012 + ext_ca_excess * ext_ca_excess)
        torque = 2.35 * (force[:, 0] - force[:, 1] * ext_burst)
        self.data.ctrl[self._ctrl_coxa] = 2.95 * torque
        self.data.ctrl[self._ctrl_ft] = 1.00 * torque
        mujoco.mj_step(self.model, self.data)
        self.t_ms += 1
        self._sense()
        if self.t_ms % 5 == 0:
            self.keys[self.travel >= KEY_ACTUATION_NORM] = True
            self.keys[self.travel <= KEY_RELEASE_NORM] = False
        return self.keys.copy()

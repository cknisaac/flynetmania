"""Opt-in six-leg muscle mechanics. One step advances one biological millisecond.

The caller supplies MN spikes, never key commands. Geometry and keycaps are
reused from the established rig. See research/STAGE3_LEGS.md for assumptions.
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
    # MJCF uses degrees for body yaw. Convert only leg hinge limits,
    # which are specified in radians by the mechanical feedback model.
    for joint in root.iter("joint"):
        if joint.get("name", "").startswith(("coxa_pitch_", "femur_tibia_", "tibia_tarsus_")):
            limits = np.fromstring(joint.attrib["range"], sep=" ")
            joint.set("range", " ".join(map(str, np.degrees(limits))))
    actuators = root.find("actuator")
    if actuators is None:
        raise RuntimeError("Missing actuator section")
    actuators.clear()
    # Coupled moment arms at coxa and knee approximate the depressor/flexor
    # synergy. Rear limbs have exactly the same independent actuation interface.
    for leg in LEG_NAMES:
        for name, joint in (("coxa", "coxa_pitch"), ("ft", "femur_tibia")):
            ET.SubElement(actuators, "motor", name=f"act_{name}_{leg}",
                          joint=f"{joint}_{leg}", gear="1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SixLegs:
    """Six legs, four physical key switches and causal proprioceptive readouts.

    ``spikes[leg, direction, unit]`` contains spike counts for flexor/extensor
    and slow/fast motor units. ``stretch`` is normalized flexor length inferred
    from the knee hinge, and ``velocity`` is its rate per second. ``keys`` is
    polled every 5 ms, with physical keycap hysteresis.
    """

    def __init__(self):
        self.model = _muscle_model()
        self.data = mujoco.MjData(self.model)
        self._knee = np.array([self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"femur_tibia_{l}")] for l in LEG_NAMES])
        self._knee_v = np.array([self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"femur_tibia_{l}")] for l in LEG_NAMES])
        limits = self.model.jnt_range[[self.model.joint(f"femur_tibia_{leg}").id for leg in LEG_NAMES]]
        self._upper = limits[:, 1]
        self._span = self._upper - limits[:, 0]
        self._key = np.array([self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, f"key_slide_{k}")] for k in KEY_NAMES])
        self._ctrl = np.array([[self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_coxa_{l}"),
                                self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_ft_{l}")] for l in LEG_NAMES])
        self.reset()

    def _id(self, kind, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, kind, name)
        if idx < 0:
            raise ValueError(f"Missing MuJoCo object {name}")
        return idx

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.activation = np.zeros((6, 2, 2), dtype=np.float64)
        self.calcium = np.zeros((6, 2, 2), dtype=np.float64)
        self._delay = np.zeros((NMJ_DELAY_MS, 6, 2, 2), dtype=np.float64)
        self.keys = np.zeros(4, dtype=bool)
        self.travel = np.zeros(4, dtype=np.float64)
        self.stretch = np.zeros(6, dtype=np.float64)
        self.velocity = np.zeros(6, dtype=np.float64)
        self.t_ms = 0
        self._sense()

    def _sense(self):
        # Joint flexion shortens the flexor; clip to the hinge range.
        self.stretch[:] = np.clip((self._upper - self.data.qpos[self._knee]) / self._span, 0, 1)
        self.velocity[:] = -self.data.qvel[self._knee_v] / self._span
        self.travel[:] = self.data.qpos[self._key] / KEY_TRAVEL_M

    def step(self, spikes):
        counts = np.asarray(spikes, dtype=np.float64)
        if counts.shape != (6, 2, 2) or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("spikes must be finite nonnegative counts of shape (6, 2, 2)")
        slot = self.t_ms % NMJ_DELAY_MS
        incoming = self._delay[slot].copy()
        self._delay[slot] = counts
        # Bounded excitation and distinct slow/fast activation kinetics.
        # Spike-triggered calcium persists between MN spikes, allowing
        # physiological-rate trains to summate into muscle activation.
        self.calcium *= np.exp(-1.0 / np.array([22.0, 12.0]))
        self.calcium += (1.0 - self.calcium) * (1.0 - np.exp(-0.35 * incoming))
        excitation = self.calcium**3 / (0.45**3 + self.calcium**3)
        tau_ms = np.where(excitation > self.activation, [18.0, 7.0], [30.0, 12.0])
        self.activation += (excitation - self.activation) * (1 - np.exp(-1.0 / tau_ms))
        q = self.data.qpos[self._knee]
        qdot = self.data.qvel[self._knee_v]
        signs = np.array([1.0, -1.0])
        # Simplified Hill force-length and force-velocity factors. Positive
        # angular velocity shortens flexors and lengthens extensors.
        length = 1.0 - q[:, None] * signs[None, :]
        f_length = np.exp(-((length - 1.0) / 0.65) ** 2)
        shortening = qdot[:, None] * signs[None, :]
        f_velocity = np.clip(1.0 - shortening / 35.0, 0.25, 1.5)
        force = (self.activation * np.array([0.16, 0.68])).sum(axis=2) * f_length * f_velocity
        torque = 3.0 * (force[:, 0] - force[:, 1])
        self.data.ctrl[self._ctrl[:, 0]] = 3.5 * torque
        self.data.ctrl[self._ctrl[:, 1]] = torque
        mujoco.mj_step(self.model, self.data)
        self.t_ms += 1
        self._sense()
        if self.t_ms % 5 == 0:
            self.keys[self.travel >= KEY_ACTUATION_NORM] = True
            self.keys[self.travel <= KEY_RELEASE_NORM] = False
        return self.keys.copy()

"""Opt-in Wave 2 brain to a millisecond Stage 3 motor interface.

No chart or judge is accepted here. Inputs and checkpoints have the same
meaning as in the Wave 2 brain. The motor owns all physical delays.
"""
from __future__ import annotations

import numpy as np
import torch


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _binary(value, shape, name):
    a = _numpy(value)
    if a.shape != shape or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must contain binary spikes with shape {shape}")
    return a.astype(bool, copy=False)


class Stage3Bridge:
    """Connect a Wave 2 brain and an injected 1 ms motor.

    ``motor.step(dn, posture=...)`` receives J/D/K/F playing spikes and
    eight hold/extensor spikes, and returns four physical key states. After
    each step ``motor.ascending`` maps MANC body IDs to that tick's spikes.
    ``fafb_to_manc`` indexes ``an_body_ids`` in Wave 2's AN input order.
    The existing cross-connectome map may repeat MANC channels.
    """

    def __init__(self, brain, motor, an_body_ids, fafb_to_manc):
        self.brain, self.motor = brain, motor
        ids = np.asarray(an_body_ids, dtype=np.int64).reshape(-1)
        mapping = np.asarray(fafb_to_manc, dtype=np.int64).reshape(-1)
        if not len(ids) or len(set(ids.tolist())) != len(ids) or np.any(ids <= 0):
            raise ValueError("MANC ascending body IDs must be positive and unique")
        if len(mapping) != brain.n_an or np.any(mapping < 0) or np.any(mapping >= len(ids)):
            raise ValueError("Invalid Wave 2 to MANC ascending map")
        self.an_body_ids = ids.copy()
        self.fafb_to_manc = mapping.copy()
        self._next_an = np.zeros((5, brain.n_an), dtype=bool)
        self._keys = np.zeros(4, dtype=bool)
        self._downs_1ms = [[] for _ in range(4)]
        self._ups_1ms = [[] for _ in range(4)]
        self.time_ms = 0

    @classmethod
    def from_wave2(cls, cns, motor):
        """Reuse the Wave 2 brain and its audited neck-tract mapping."""
        conn = cns.manc_conn
        start = int(conn["an_start"])
        stop = int(conn["n_nodes"])
        return cls(cns.brain, motor, conn["node_manc_ids"][start:stop], cns.neck_tract_map)

    def reset(self, *, rng_seed=None, reset_weights=True, reset_membrane=True):
        self.brain.reset(rng_seed=rng_seed, reset_weights=reset_weights,
                         reset_membrane=reset_membrane)
        self.motor.reset()
        self._next_an.fill(False)
        self._keys.fill(False)
        self._downs_1ms = [[] for _ in range(4)]
        self._ups_1ms = [[] for _ in range(4)]
        self.time_ms = 0

    def get_plastic_state(self):
        return self.brain.get_plastic_state()

    def set_plastic_state(self, state):
        self.brain.set_plastic_state(state)

    def step_5ms(self, vis_frame, *, audio_5ms=None, world_senses_5ms=None,
                 optic_tonic4=None, reward_us_5ms=None, learn=False):
        """Advance one causal brain frame and five physical motor ticks.

        Reward is supplied by the external judge. The brain receives only
        completed ascending spikes, and each motor tick receives only its
        corresponding descending spikes. Key transitions use millisecond time.
        """
        tonic = np.zeros(4, np.float32) if optic_tonic4 is None else np.asarray(
            optic_tonic4, dtype=np.float32).reshape(4)
        self.brain.buf_posture_tonic.copy_(torch.as_tensor(tonic, device=self.brain.device))
        dn = _binary(self.brain.step_5ms(
            vis_frame, audio_5ms=audio_5ms, world_senses_5ms=world_senses_5ms,
            an_spikes_5ms=self._next_an.copy(), reward_us_5ms=reward_us_5ms,
            learn=learn), (5, 4), "playing DN output")
        posture = _binary(self.brain.buf_native_posture, (5, 8), "posture DN output")
        keys = np.empty((5, 4), dtype=bool)
        for i in range(5):
            key = _binary(self.motor.step(dn[i].copy(), posture=posture[i].copy()),
                          (4,), "motor key output")
            self.time_ms += 1
            keys[i] = key
            for k in range(4):
                if key[k] and not self._keys[k]:
                    self._downs_1ms[k].append(self.time_ms)
                elif self._keys[k] and not key[k]:
                    self._ups_1ms[k].append(self.time_ms)
            self._keys[:] = key
            spikes = self.motor.ascending
            manc = np.array([bool(spikes.get(int(body_id), False))
                             for body_id in self.an_body_ids], dtype=bool)
            self._next_an[i] = manc[self.fafb_to_manc]
        return dict(dn_spikes_5x4=dn.copy(), posture_spikes_5x8=posture.copy(),
                    key_down_5x4=keys, next_an_5x131=self._next_an.copy())

    def key_events(self):
        """Return copies of observed transitions, including any open hold."""
        return ([np.asarray(x, dtype=np.int64) for x in self._downs_1ms],
                [np.asarray(x, dtype=np.int64) for x in self._ups_1ms])

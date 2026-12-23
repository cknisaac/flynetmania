"""Opt-in Wave 2 brain to a millisecond Stage 3 motor interface.

No chart or judge is accepted here. Inputs and checkpoints have the same
meaning as in the Wave 2 brain. The motor owns all physical delays.
"""
from __future__ import annotations

import numpy as np
import torch

__author__ = "@cknisaac"
__provenance__ = "RS-CKNISAAC-FAFB783-MANC123"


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

    ``motor.step(dn, posture=...)`` (or ``motor.step_5ms(...)`` fast path)
    receives J/D/K/F playing spikes, eight hold/extensor spikes, and optional
    world descending spikes, returning physical key states. After each step
    ``motor.ascending`` maps MANC body IDs to that tick's spikes (or fast
    ``motor.ascending_bool`` indexed by ``motor.an_ids``). ``fafb_to_manc``
    indexes ``an_body_ids`` in Wave 2's AN input order.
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
        # Precomputed direct integer index map: motor.ascending_bool -> Wave 2 AN order
        self._an_manc_to_fafb_idx = None
        if hasattr(motor, "an_ids") and hasattr(motor, "ascending_bool"):
            motor_id_to_pos = {int(b): i for i, b in enumerate(np.asarray(motor.an_ids, dtype=np.int64))}
            if all(int(b) in motor_id_to_pos for b in ids):
                motor_pos = np.array([motor_id_to_pos[int(b)] for b in ids], dtype=np.int64)
                self._an_manc_to_fafb_idx = motor_pos[mapping]
        self._has_step_5ms = callable(getattr(motor, "step_5ms", None)) and self._an_manc_to_fafb_idx is not None
        self._tonic_buf = torch.zeros(4, dtype=torch.float32, device=brain.device)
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

    def _record_key_transitions(self, keys_5x4: np.ndarray):
        prev = self._keys
        for i in range(5):
            self.time_ms += 1
            key = keys_5x4[i]
            for k in range(4):
                if key[k] and not prev[k]:
                    self._downs_1ms[k].append(self.time_ms)
                elif prev[k] and not key[k]:
                    self._ups_1ms[k].append(self.time_ms)
            prev[:] = key

    def step_5ms(self, vis_frame, *, audio_5ms=None, world_senses_5ms=None,
                 optic_tonic4=None, reward_us_5ms=None, learn=False,
                 world_5ms=None):
        """Advance one causal brain frame and five physical motor ticks.

        Reward is supplied by the external judge. The brain receives only
        completed ascending spikes, and each motor tick receives only its
        corresponding descending spikes (plus optional ``world_5ms`` binary
        ``(5, 6)`` world descending spikes passed through to ``motor.step``).
        Key transitions use millisecond time.
        """
        if optic_tonic4 is None:
            self._tonic_buf.zero_()
        else:
            tonic = np.asarray(optic_tonic4, dtype=np.float32).reshape(4)
            self._tonic_buf.copy_(torch.from_numpy(tonic))
        self.brain.buf_posture_tonic.copy_(self._tonic_buf)

        dn = _binary(self.brain.step_5ms(
            vis_frame, audio_5ms=audio_5ms, world_senses_5ms=world_senses_5ms,
            an_spikes_5ms=self._next_an.copy(), reward_us_5ms=reward_us_5ms,
            learn=learn), (5, 4), "playing DN output")
        posture = _binary(self.brain.buf_native_posture, (5, 8), "posture DN output")
        world = None if world_5ms is None else _binary(world_5ms, (5, 6), "world DN output")

        if self._has_step_5ms:
            keys_raw, an_manc = self.motor.step_5ms(dn, posture_5x8=posture, world_5x6=world)
            keys = _binary(keys_raw, (5, 4), "motor key output")
            self._record_key_transitions(keys)
            self._next_an[:] = an_manc[:, self._an_manc_to_fafb_idx]
        else:
            keys = np.empty((5, 4), dtype=bool)
            an_idx = self._an_manc_to_fafb_idx
            for i in range(5):
                if world is None:
                    raw_key = self.motor.step(dn[i].copy(), posture=posture[i].copy())
                else:
                    raw_key = self.motor.step(dn[i].copy(), posture=posture[i].copy(),
                                              world=world[i].copy())
                key = _binary(raw_key, (4,), "motor key output")
                self.time_ms += 1
                keys[i] = key
                for k in range(4):
                    if key[k] and not self._keys[k]:
                        self._downs_1ms[k].append(self.time_ms)
                    elif self._keys[k] and not key[k]:
                        self._ups_1ms[k].append(self.time_ms)
                self._keys[:] = key
                if an_idx is not None:
                    self._next_an[i] = self.motor.ascending_bool[an_idx]
                else:
                    spikes = self.motor.ascending
                    manc = np.array([bool(spikes.get(int(body_id), False))
                                     for body_id in self.an_body_ids], dtype=bool)
                    self._next_an[i] = manc[self.fafb_to_manc]
        return dict(dn_spikes_5x4=dn.copy(), posture_spikes_5x8=posture.copy(),
                    key_down_5x4=keys, next_an_5x131=self._next_an.copy())

    def key_events(self, *, close_open=False):
        """Return copies of observed transitions.

        When ``close_open=False`` (default), preserves exact raw observed transitions
        including any currently open hold. When ``close_open=True``, cleanly closes
        any open hold at ``self.time_ms``.
        """
        downs = [np.asarray(x, dtype=np.int64) for x in self._downs_1ms]
        ups = []
        for k in range(4):
            u = list(self._ups_1ms[k])
            if close_open and len(u) < len(downs[k]):
                u.append(int(self.time_ms))
            ups.append(np.asarray(u, dtype=np.int64))
        return downs, ups

    def finalize_events(self):
        """Return paired down/up arrays with any open end-of-episode holds cleanly closed."""
        return self.key_events(close_open=True)

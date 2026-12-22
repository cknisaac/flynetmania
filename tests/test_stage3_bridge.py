from pathlib import Path
import numpy as np
import pytest
import torch

from synapses.stage3_baseline import fixture
from synapses.stage3_bridge import Stage3Bridge
from synapses.wave2_replay import render_compact_movie, save_replay


class Brain:
    n_an = 4
    device = torch.device("cpu")

    def __init__(self):
        self.buf_posture_tonic = torch.zeros(4, device=self.device)
        self.buf_native_posture = torch.zeros(5, 8, device=self.device)
        self.inputs = []
        self.weight = 1

    def reset(self, **kwargs):
        self.inputs.clear()
        if kwargs["reset_weights"]:
            self.weight = 1

    def step_5ms(self, visual, **kwargs):
        self.inputs.append((visual, kwargs))
        self.buf_native_posture.zero_()
        self.buf_native_posture[2, 7] = 1
        dn = np.zeros((5, 4), dtype=bool)
        dn[1, 0] = True
        return dn

    def get_plastic_state(self):
        return {"w": self.weight}

    def set_plastic_state(self, state):
        self.weight = state["w"]


class Motor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = []
        self.worlds = []
        self.ascending = {}

    def step(self, dn, *, posture, world=None):
        self.calls.append((dn.copy(), posture.copy()))
        self.worlds.append(None if world is None else world.copy())
        t = (len(self.calls) - 1) % 5
        self.ascending = {101: t == 1, 102: t == 3}
        return np.array([t in (1, 2), t == 4, False, False])


class FastMotor(Motor):
    """Motor exposing an_ids, ascending_bool, and step_5ms() fast path."""
    an_ids = np.array([101, 102], dtype=np.int64)

    def reset(self):
        super().reset()
        self.ascending_bool = np.zeros(2, dtype=bool)

    def step_5ms(self, dn_5x4, *, posture_5x8=None, world_5x6=None):
        keys = np.empty((5, 4), dtype=bool)
        ans = np.empty((5, 2), dtype=bool)
        for i in range(5):
            keys[i] = self.step(
                dn_5x4[i],
                posture=posture_5x8[i],
                world=None if world_5x6 is None else world_5x6[i],
            )
            self.ascending_bool[:] = [self.ascending[101], self.ascending[102]]
            ans[i] = self.ascending_bool
        return keys, ans


def test_causal_mapping_order_and_physical_events():
    brain, motor = Brain(), Motor()
    bridge = Stage3Bridge(brain, motor, [101, 102], [1, 0, 1, 0])
    first = bridge.step_5ms("pixels", optic_tonic4=[1, 2, 3, 4], learn=True,
                            reward_us_5ms=0.5)
    assert not brain.inputs[0][1]["an_spikes_5ms"].any()
    assert brain.inputs[0][1]["learn"] and brain.inputs[0][1]["reward_us_5ms"] == 0.5
    np.testing.assert_array_equal(brain.buf_posture_tonic.numpy(), [1, 2, 3, 4])
    assert motor.calls[1][0][0] and not motor.calls[0][0].any()
    assert motor.calls[2][1][7] and not motor.calls[1][1].any()
    expected = np.zeros((5, 4), dtype=bool)
    expected[1, [1, 3]] = True
    expected[3, [0, 2]] = True
    np.testing.assert_array_equal(first["next_an_5x131"], expected)
    bridge.step_5ms("next")
    np.testing.assert_array_equal(brain.inputs[1][1]["an_spikes_5ms"], expected)
    downs, ups = bridge.key_events()
    assert downs[0].tolist() == [2, 7] and ups[0].tolist() == [4, 9]
    assert downs[1].tolist() == [5, 10] and ups[1].tolist() == [6]


def test_fast_an_index_map_and_step_5ms_matches_dict_path():
    b1, m1 = Brain(), Motor()
    b2, m2 = Brain(), FastMotor()
    br1 = Stage3Bridge(b1, m1, [101, 102], [1, 0, 1, 0])
    br2 = Stage3Bridge(b2, m2, [101, 102], [1, 0, 1, 0])
    assert br2._has_step_5ms
    for step in range(3):
        o1 = br1.step_5ms(f"f{step}", optic_tonic4=[0.1, 0.2, 0.3, 0.4])
        o2 = br2.step_5ms(f"f{step}", optic_tonic4=[0.1, 0.2, 0.3, 0.4])
        for k in o1:
            np.testing.assert_array_equal(o1[k], o2[k])
    assert br1.key_events()[0][0].tolist() == br2.key_events()[0][0].tolist()
    assert br1.key_events()[1][1].tolist() == br2.key_events()[1][1].tolist()


def test_world_5ms_passthrough():
    brain, motor = Brain(), FastMotor()
    bridge = Stage3Bridge(brain, motor, [101, 102], [1, 0, 1, 0])
    w = np.zeros((5, 6), dtype=bool)
    w[0, 2] = True
    w[4, 5] = True
    bridge.step_5ms("pixels", world_5ms=w)
    for i in range(5):
        np.testing.assert_array_equal(motor.worlds[i], w[i])
    with pytest.raises(ValueError, match="world DN output"):
        bridge.step_5ms("pixels", world_5ms=np.zeros((5, 4)))


def test_finalize_events_closes_open_hold_for_save_replay(tmp_path: Path):
    brain, motor = Brain(), Motor()
    bridge = Stage3Bridge(brain, motor, [101, 102], [1, 0, 1, 0])
    chart = fixture()
    _, ids, lead = render_compact_movie(chart)
    for _ in range(len(ids)):
        bridge.step_5ms("pixels")
    # Key 1 is held open on tick 5 of every frame -> raw key_events has len(downs) == len(ups) + 1
    d_raw, u_raw = bridge.key_events()
    assert len(d_raw[1]) == len(u_raw[1]) + 1
    d_fin, u_fin = bridge.finalize_events()
    assert all(len(d) == len(u) for d, u in zip(d_fin, u_fin))
    assert u_fin[1][-1] == bridge.time_ms
    # save_replay() must succeed cleanly on finalize_events()
    score = save_replay(tmp_path / "rep", chart, lead, len(ids), d_fin, u_fin, dict(stage="test"))
    assert "combined_lazer_acc" in score


def test_reset_and_checkpoint_delegation():
    bridge = Stage3Bridge(Brain(), Motor(), [101, 102], [1, 0, 1, 0])
    bridge.set_plastic_state({"w": 7})
    bridge.step_5ms(None)
    bridge.reset(reset_weights=False)
    assert bridge.get_plastic_state() == {"w": 7}
    assert bridge.time_ms == 0 and not any(len(x) for x in bridge.key_events()[0])
    bridge.step_5ms(None)
    assert not bridge.brain.inputs[0][1]["an_spikes_5ms"].any()


@pytest.mark.parametrize("ids,mapping", [([1, 1], [0]*4), ([0, 2], [0]*4),
                                         ([1, 2], [0]*3), ([1, 2], [0, 0, 0, 2])])
def test_invalid_mapping_rejected(ids, mapping):
    with pytest.raises(ValueError):
        Stage3Bridge(Brain(), Motor(), ids, mapping)


def test_nonbinary_motor_output_rejected():
    motor = Motor()
    motor.step = lambda dn, posture: [0, 0, 0, 0.5]
    bridge = Stage3Bridge(Brain(), motor, [101, 102], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="motor key output"):
        bridge.step_5ms(None)

import numpy as np
import pytest
import torch

from synapses.stage3_bridge import Stage3Bridge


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
        self.ascending = {}

    def step(self, dn, *, posture):
        self.calls.append((dn.copy(), posture.copy()))
        t = (len(self.calls) - 1) % 5
        self.ascending = {101: t == 1, 102: t == 3}
        return np.array([t in (1, 2), t == 4, False, False])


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

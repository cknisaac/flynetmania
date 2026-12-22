import pytest
import torch

from synapses.wave2_learning import Wave2Plasticity, Wave2Brain


def test_global_da_and_audio_are_causal_and_positive():
    model = Wave2Plasticity([0, 1], [0, 1], [0], [1])
    original = model.kc_w.clone()
    for _ in range(100):
        model.step([2, 0], [2], [0.5])
    assert model.kc_w[0] < original[0]
    assert model.kc_w[1] == original[1]
    assert model.aud_w[0] < original[0]
    assert torch.all(model.kc_w >= 0)
    assert model.kc_machrb_drive()[0] > 0
    assert model.kc_machrb_drive()[1] == 0


def test_compartment_da_and_state_roundtrip():
    model = Wave2Plasticity([0, 1], [0, 1], [], [], mode="compartment_da")
    for _ in range(100):
        model.step([2, 2], [], [0.5, 0.0, 0, 0, 0, 0, 0, 0])
    assert model.kc_w[0] < model.kc_w[1]
    clone = Wave2Plasticity([0, 1], [0, 1], [], [], mode="compartment_da")
    clone.load_state_dict(model.state_dict())
    model.step([1, 0], [], [0.2, 0.1, 0, 0, 0, 0, 0, 0])
    clone.step([1, 0], [], [0.2, 0.1, 0, 0, 0, 0, 0, 0])
    assert torch.equal(model.kc_w, clone.kc_w)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        Wave2Plasticity([0], [], [], [])
    with pytest.raises(ValueError):
        Wave2Plasticity([], [], [], [], mode="unknown")
    assert issubclass(Wave2Brain, torch.nn.Module) is False


@pytest.mark.parametrize("mode", ["global_da", "compartment_da"])
def test_opponent_dopamine_routing(mode):
    model = Wave2Plasticity([0, 0], [0, 0], [], [], mode=mode, kc_pol=[-1, 1])
    initial = model.kc_w.clone()
    for _ in range(100):
        model.step([2], [], [0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0])
    assert model.kc_w[0] < initial[0]  # PAM depresses avoid MBONs
    assert model.kc_w[1] > initial[1]  # PAM potentiates approach MBONs
    before_ppl = model.kc_w[1].clone()
    for _ in range(300):
        model.step([2], [], [0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5])
    assert model.kc_w[1] < before_ppl  # PPL1 depresses approach MBONs


def test_native_calcium_is_used_for_learning():
    model = Wave2Plasticity([0], [0], [], [])
    model.step([2], [], [0.5], kc_calcium=torch.tensor([0.0]))
    assert model.kc_ca[0] == 0
    assert model.kc_cam[0] == 0

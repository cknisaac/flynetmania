import numpy as np
import pytest
import torch

from synapses.wave2_eligibility import Wave2EligiblePlasticity


@pytest.mark.parametrize("mode", ["global_da", "compartment_da"])
def test_omission_and_false_press_have_distinct_effects(mode):
    def run(press):
        p = Wave2EligiblePlasticity([0, 0], [0, 0], [], [], mode=mode,
                                    kc_pol=[1, -1], baseline_da=0.0)
        initial = p.kc_w.clone()
        for t in range(400):
            pulse = 0.1 if t % 40 < 8 else 0.0
            da = torch.tensor([0., 0., 0., 0., pulse, pulse, pulse, pulse])
            p.step([1], [], da, kc_calcium=[2.0],
                   dn_spikes=[press if t % 8 == 0 else 0, 0, 0, 0])
        return p.kc_w - initial

    omitted, false_press = run(0), run(1)
    # PPL1 on a wait and on a press has opposite effects.
    assert omitted[0] > 0 and false_press[0] < 0
    assert omitted[1] < 0 and false_press[1] > 0


def test_trace_reset_and_global_channel_free():
    p = Wave2EligiblePlasticity([0], [0], [], [], kc_pol=[1])
    q = Wave2EligiblePlasticity([0], [0], [], [], kc_pol=[1])
    da = np.array([0., 0., 0., 0., 0.5, 0.5, 0.5, 0.5])
    p.step([1], [], da, kc_calcium=[2.0], dn_spikes=[1, 0, 0, 0])
    q.step([1], [], da, kc_calcium=[2.0], dn_spikes=[0, 0, 1, 0])
    torch.testing.assert_close(p.kc_w, q.kc_w)
    p.reset_eligibility_()
    assert not torch.any(p.motor_trace)
    assert not torch.any(p.kc_eligibility)

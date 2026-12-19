"""Check shared random numbers, sensory isolation and replay integrity."""
import numpy as np
import pytest
import torch
from synapses.sensory_ladder import requests, SHIFT, brain


def test_four_paired_arms():
    a = np.zeros((500, 2), dtype=bool)
    a[0, 1] = a[-1, 0] = True
    w = np.ones((500, 3), dtype=bool)
    p = requests(a, w)
    assert not p[:, :, 0].any()
    assert not p[:, 2:, :3].any()
    np.testing.assert_array_equal(p[:, :2, 1], a)
    np.testing.assert_array_equal(p[:, :2, 3], a)
    np.testing.assert_array_equal(p[:, 2:, 3], w)
    assert p[:, :, 2].sum() == 1
    assert p[SHIFT, 1, 2]


def simulate(indices, requests, noise=0):
    # Dense zero connectivity avoids sparse backend dependencies in this tiny test.
    n = 12
    cmap = dict(dn_idxs=[0, 1, 2, 3], landmarks={"MBON20_L": 4, "LAL018_R": 5},
                kl_map=[], kr_map=[], vl_map=[], vr_map=[], left_mbon_idxs=[],
                right_mbon_idxs=[], all_kc_mask=np.zeros(n, dtype=bool))
    weights = torch.zeros(n, n, device="cpu")
    return brain.run_whole_brain_batched(
        weights, weights, cmap, n_frames=10, bg_hz_list=[noise]*2,
        vis_inputs_per_arm=[None, None], rng_seed=411,
        shared_noise=True, sensory_spikes=(np.asarray(indices), requests))


def test_shared_noise_and_refractory():
    impulses = np.zeros((50, 1, 2), dtype=bool)
    paired = simulate([6], impulses, 100)
    assert paired["spike_counts"][6:].sum() > 0
    np.testing.assert_array_equal(*paired["spike_counts"].T)
    impulses[:3, 0, 1] = True
    driven = simulate([6], impulses)
    assert driven["spike_counts"][6].tolist() == [0, 1]
    assert not driven["dn_spikes"].any()


@pytest.mark.parametrize("indices", [[0], [-1], [12], [6, 6]])
def test_block_direct_motor_or_bad_indices(indices):
    with pytest.raises(ValueError, match="Invalid sensory"):
        simulate(indices, np.zeros((50, len(indices), 2), dtype=bool))

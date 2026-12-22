"""Local-data qualification of the opt-in full MANC cord.

No network downloads or GPU work occur unless explicitly requested.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.stage3_cord import Cord, anatomy, load_graph
from synapses.stage3_data import CENSUS, ROOT


@pytest.fixture(scope="module")
def cpu_cord():
    if not CENSUS.is_file() or not (ROOT / "graph.npz").is_file():
        pytest.skip("Local Stage 3 MANC export is unavailable")
    if not Path("results/manc-vnc-001/manc_v12_leg_connectome.npz").is_file():
        pytest.skip("Local Wave 2 MANC subset is unavailable")
    return Cord("cpu")


@pytest.fixture
def cord(cpu_cord):
    cpu_cord.reset()
    yield cpu_cord
    cpu_cord.feedback = True
    cpu_cord.reset()


def test_full_graph_and_anatomical_channels(cord):
    nodes, edges = load_graph()
    by_id, units, (sn, legs) = anatomy(nodes)
    assert len(nodes) == 23665 and len(edges) == 3105275
    assert edges[:, 2].sum() == 28734247
    assert len(by_id) == len(nodes)
    assert cord.graph.shape == (2 * len(nodes), len(nodes))
    assert torch.isfinite(cord.graph.values()).all()
    assert (cord.graph.values() >= 0).all()
    assert units.shape == (24, len(nodes))
    assert np.all(units.sum(axis=1) > 0)
    assert np.all(units.sum(axis=0) <= 1)
    assert len(sn) == len(legs) and set(legs) == set(range(6))
    assert len(cord.an_ids) == len(set(map(int, cord.an_ids))) == 121
    assert all(int(i) in by_id for i in cord.an_ids)
    assert cord.silent_edges >= 0


def test_descending_neck_delay_and_reset(cord):
    cord.feedback = False
    pulse = np.array([1, 0, 0, 0])
    cord.step(pulse)
    assert not torch.count_nonzero(cord.ge)
    for _ in range(4):
        cord.step(np.zeros(4))
        assert not torch.count_nonzero(cord.ge)
    cord.step(np.zeros(4))
    assert torch.count_nonzero(cord.ge) > 0
    cord.reset()
    assert not torch.count_nonzero(cord.ge)
    assert not torch.count_nonzero(cord.spikes)
    assert torch.all(cord.voltage == -55)
    assert not cord.ascending and not cord.counts.any()
    assert not np.any(cord.legs.activation) and cord.legs.t_ms == 0
    assert not np.any(np.asarray(cord.delay))


def test_proprioception_uses_previous_mechanical_step(cord, monkeypatch):
    cord.phase[:] = 0
    cord.legs.stretch[:] = 0

    def move(_):
        cord.legs.stretch[:] = 1
        return np.zeros(4, dtype=bool)

    monkeypatch.setattr(cord.legs, "step", move)
    cord.step(np.zeros(4))
    assert not np.any(cord.phase)
    cord.step(np.zeros(4))
    np.testing.assert_allclose(cord.phase, 0.04)
    expected = cord.spikes[cord.an].cpu().numpy().astype(bool)
    assert list(cord.ascending) == list(cord.an_ids)
    np.testing.assert_array_equal(list(cord.ascending.values()), expected)


def test_rest_and_isolated_keys(cord):
    for _ in range(100):
        assert not cord.step(np.zeros(4)).any()
    assert not torch.count_nonzero(cord.spikes)
    for k in range(4):
        cord.reset()
        keys = []
        for t in range(300):
            dn = np.zeros(4)
            dn[k] = 20 <= t < 120 and t % 20 == 0
            keys.append(cord.step(dn))
        keys = np.asarray(keys)
        assert keys[:, k].any(), f"No physical actuation for channel {k}"
        assert not np.delete(keys, k, axis=1).any(), f"Cross-key actuation for channel {k}"
        assert not keys[-1].any(), f"Key {k} did not release"


@pytest.mark.skipif(os.environ.get("STAGE3_GPU") != "1", reason="GPU parity is opt-in")
def test_gpu_cpu_parity(cord):
    assert torch.cuda.is_available(), "STAGE3_GPU=1 requires CUDA"
    gpu = Cord("cuda")
    for t in range(25):
        dn = np.array([t in (0, 10), t == 5, False, False])
        np.testing.assert_array_equal(cord.step(dn), gpu.step(dn))
        torch.testing.assert_close(cord.voltage, gpu.voltage.cpu(), atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(cord.spikes, gpu.spikes.cpu(), atol=0, rtol=0)
        assert cord.ascending == gpu.ascending


def test_shared_dna02_spike_is_merged_once(cord):
    cord.feedback = False
    assert cord.inputs[3] == cord.inputs[-1]
    # Compare native conduction alone, excluding the modeled premotor branch.
    pathway = cord.pathway
    cord.pathway = torch.zeros_like(pathway)
    try:
        responses = []
        for playing, odor in [(1, 0), (0, 1), (1, 1)]:
            cord.reset()
            cord.step([0, 0, 0, playing], world=[0, 0, 0, 0, 0, odor])
            for _ in range(5):
                cord.step(np.zeros(4))
            responses.append(cord.ge.clone())
        assert responses[0].max() > 0
        for response in responses[1:]:
            torch.testing.assert_close(response, responses[0])
    finally:
        cord.pathway = pathway

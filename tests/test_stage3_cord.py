"""Local-data qualification of the opt-in full 23,665-cell MANC cord.

No network downloads or GPU work occur unless explicitly requested.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from synapses.stage3_cord import Cord, SENS_DELAY_MS, anatomy, load_graph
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
    # Multi-MN fast flexor cohort (distributed across Ti_flex + Ti_pt_dep, never a single fragile MN)
    for leg_i in range(6):
        assert units[4 * leg_i + 1].sum() >= 2
    assert len(sn) == len(legs) and set(legs) == set(range(6))
    assert set(cord.sn_sub.tolist()) == {0, 1, 2, 3}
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
    # Non-Ti_ext cells reset to -55 mV; Ti_ext MNs reset to anti-phase (-60 / -46 mV)
    assert torch.all(cord.voltage[~cord.ext_mn_mask] == -55.0)
    ext_v = set(cord.voltage[cord.ext_mn_mask].tolist())
    assert ext_v == {-60.0, -46.0}
    assert not cord.ascending and not cord.counts.any()
    assert not np.any(cord.legs.activation) and cord.legs.t_ms == 0
    assert not np.any(np.asarray(cord.delay))


def test_proprioception_uses_previous_mechanical_step_with_5ms_delay(cord, monkeypatch):
    # At motionless rest, FeCO/CS produces 0 spikes
    for _ in range(100):
        cord.step(np.zeros(4))
        assert cord.last_sn_spikes == 0

    cord.reset()
    cord.phase[:] = 0.0
    step_num = [0]

    def move(_):
        step_num[0] += 1
        # Inject strong flexion & contact on step 1 only
        if step_num[0] == 1:
            cord.legs.feco_claw[:] = 0.25
            cord.legs.feco_hook[:] = 8.0
            cord.legs.feco_club[:] = 2.0
            cord.legs.cs_load[:4] = 4.0
        else:
            cord.legs.feco_claw[:] = 0.0
            cord.legs.feco_hook[:] = 0.0
            cord.legs.feco_club[:] = 0.0
            cord.legs.cs_load[:] = 0.0
        return np.zeros(4, dtype=bool)

    monkeypatch.setattr(cord.legs, "step", move)
    # Steps 1..SENS_DELAY_MS must see 0 phase advance from the step-1 movement (strict 5 ms causal delay)
    for _ in range(SENS_DELAY_MS):
        cord.step(np.zeros(4))
        assert not np.any(cord.phase)
    # Step SENS_DELAY_MS + 1 receives the step-1 sensory reading!
    cord.step(np.zeros(4))
    assert np.any(cord.phase > 0.0)
    expected = cord.spikes[cord.an].cpu().numpy().astype(bool)
    assert list(cord.ascending) == list(cord.an_ids)
    np.testing.assert_array_equal(list(cord.ascending.values()), expected)


def test_rest_isolated_keys_and_ln_release(cord):
    # 1 s motionless rest: 0 key presses, 0 flexor spikes, 0 FeCO/CS spikes, ~8-12 Hz tonic Ti_ext
    for _ in range(1000):
        assert not cord.step(np.zeros(4)).any()
        assert cord.last_sn_spikes == 0
    assert cord.counts[:, 0, :].sum() == 0
    ext_hz = cord.counts[:, 1, :].sum(axis=1) / 2.0
    assert np.all((ext_hz >= 8.0) & (ext_hz <= 12.0)), f"Unexpected tonic Ti_ext Hz: {ext_hz}"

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

    # Verify LN hold + extensor release burst releases cleanly in <= 40 ms with 0 cross-presses
    for k in range(4):
        cord.reset()
        for _ in range(80):
            cord.step(np.zeros(4))
        kh = np.zeros((450, 4), dtype=bool)
        for t in range(450):
            dn = np.zeros(4)
            post = np.zeros(8)
            if t == 10:
                dn[k] = 1
            if 20 <= t < 260 and t % 15 == 0:
                post[k] = 1
            if 260 <= t < 290 and t % 5 == 0:
                post[4 + k] = 1
            kh[t] = cord.step(dn, posture=post)
        assert kh[50:260, k].all(), f"LN hold dropped on leg {k}"
        assert not np.delete(kh, k, axis=1).any(), f"Cross-leg press during LN on leg {k}"
        ups = np.flatnonzero(~kh[260:, k])
        assert len(ups) > 0 and int(ups[0]) <= 40, f"Slow LN release on leg {k}: {ups[:1]}"


def test_no_cross_leg_premotor_leak_on_ext_burst(cord):
    """Extensor bursts on leg k must never recruit flexors or press keys on other legs."""
    for k in range(4):
        cord.reset()
        for t in range(150):
            post = np.zeros(8)
            if 10 <= t < 50 and t % 5 == 0:
                post[4 + k] = 1
            keys = cord.step(np.zeros(4), posture=post)
            assert not keys.any(), f"Extensor burst on leg {k} caused key press at t={t}"
        other_flex = np.delete(cord.counts[:4, 0, :], k, axis=0).sum()
        assert other_flex == 0, f"Extensor burst on leg {k} leaked {other_flex} flexor spikes to other legs"


def test_step_5ms_and_csr_parity(cord):
    cord.reset()
    cord_csr = Cord("cpu")
    cord_csr._is_cpu = False  # Force PyTorch sparse CSR matvec path
    dn_seq = np.zeros((25, 4), dtype=np.float32)
    dn_seq[0, 0] = 1
    dn_seq[5, 1] = 1
    dn_seq[10, 0] = 1
    dn_seq[12, 3] = 1
    for f in range(5):
        k5, an5 = cord.step_5ms(dn_seq[5 * f : 5 * (f + 1)])
        for i in range(5):
            k1 = cord_csr.step(dn_seq[5 * f + i])
            np.testing.assert_array_equal(k5[i], k1)
            np.testing.assert_array_equal(an5[i], cord_csr.ascending_bool)
    torch.testing.assert_close(cord.voltage, cord_csr.voltage, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(cord.spikes, cord_csr.spikes, atol=0, rtol=0)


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
    pw_w = cord._pw_weights
    cord._pw_weights = [torch.empty(0, device=cord.device) for _ in range(12)]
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
        cord._pw_weights = pw_w


def test_r5_sustained_37hz_hold_1s_all_keys_and_release(cord):
    """R5: 1.0 s sustained 37 Hz DN_hold maintains actuation on all 4 keys and releases in <= 40 ms."""
    pre_ms = 10
    dur_ms = 1000
    post_ms = 150
    total_ms = pre_ms + dur_ms + post_ms
    bar_end = pre_ms + dur_ms

    for k in range(4):
        cord.reset()
        for _ in range(80):
            assert not cord.step(np.zeros(4)).any(), f"Rest key press before hold on key {k}"
        kh = np.zeros((total_ms, 4), dtype=bool)
        phase = 0.0
        for t in range(total_ms):
            dn = np.zeros(4, dtype=np.float32)
            post = np.zeros(8, dtype=np.float32)
            if t == 0:
                dn[k] = 1.0
            if pre_ms <= t < bar_end:
                phase += 37.0 * 0.001
                if phase >= 1.0:
                    phase -= 1.0
                    post[k] = 1.0
            if bar_end <= t < bar_end + 30 and (t - bar_end) % 5 == 0:
                post[4 + k] = 1.0
            kh[t] = cord.step(dn, posture=post)

        col = kh[:, k]
        downs = np.flatnonzero(col[1:] & ~col[:-1]) + 1
        assert len(downs) == 1, f"Mid-hold drop/re-press on key {k}: downs={downs.tolist()}"
        assert kh[50:bar_end, k].all(), f"Early drop before bar_end on key {k}"
        assert not np.delete(kh, k, axis=1).any(), f"Cross-key press during hold on key {k}"
        ups = np.flatnonzero(~kh[bar_end:, k])
        assert len(ups) > 0 and int(ups[0]) <= 40, f"Slow LN release on key {k}: {ups[:1]}"

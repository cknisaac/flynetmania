"""Run serially on the native GPU, never alongside another fly study."""
import os
import numpy as np
import pytest
import torch

from synapses.wave2_gates import gates
from synapses.wave2_study import create_fly


@pytest.mark.skipif(not torch.cuda.is_available() or not os.getenv("VISUAL_KC_CACHE"),
                    reason="Requires CUDA and local whole-fly assets")
def test_native_motor_gates_and_weight_restore():
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        cns, w = create_fly("compartment_da", "motor", True)
        report = gates(cns, w)
        assert report["passed"]
        assert report["learn_graph_parity"]["passed"]
        assert report["learn_graph_parity"]["n_buffers_checked"] >= 28
        assert report["learn_graph_parity"]["all_buffers_max_abs_diff"] <= 1e-5
        assert report["learn_graph_parity"]["kc_w_max_diff"] <= 1e-5
        assert report["learn_graph_parity"]["aud_w_max_diff"] <= 1e-5
        b = cns.brain
        cns.reset(rng_seed=131)
        baseline = b.get_plastic_state()
        assert b._learn_graph is not None
        # Isolated molecular fixture, independent of charts and behavior.
        b.ca_kc.fill_(2)
        b.buf_aud_sp_5ms.fill_(1)
        if hasattr(b, "_aud_active_gpu"):
            b._aud_active_gpu.fill_(1.0)
        b.buf_dn_out.zero_()
        b.c_da[:4].zero_()
        b.c_da[4:].fill_(0.5)
        for _ in range(120):
            b._learn_graph.replay()
        after = b.get_plastic_state()
        for group, meta in (("kc", b.kc_meta), ("aud", b.aud_meta)):
            key = group + "_w"
            assert np.any(baseline[key] != after[key])
            assert np.all(after[key] >= 0)
            actual = b.w_both_gpu.values()[meta["csr_pos"]]
            assert torch.any(actual != meta["orig_w"])
        b.set_plastic_state(baseline)
        for key, value in b.get_plastic_state().items():
            np.testing.assert_array_equal(value, baseline[key])
        for meta in (b.kc_meta, b.aud_meta):
            torch.testing.assert_close(b.w_both_gpu.values()[meta["csr_pos"]], meta["orig_w"])
    finally:
        torch.use_deterministic_algorithms(previous)

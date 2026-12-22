import numpy as np
import pytest
import torch

from synapses.complete_cns_shaping_training import load_shaping_assets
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
    # Dead unused kc_machrb buffer removed from Wave2Plasticity
    assert not hasattr(model, "kc_machrb")
    assert not hasattr(model, "kc_machrb_drive")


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


def test_occ_occludes_ac1_only_not_cam_or_dop1r2_ltp():
    model = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[1.0])
    # Pre-load occ = 1.0 (e.g. backward DA before KC spike), then drive KC Ca2+ + PAM (Dop1R2 LTP).
    model.kc_occ.fill_(1.0)
    w0 = float(model.kc_w[0])
    for _ in range(40):
        model.step([1], [], [0.4, 0, 0, 0, 0, 0, 0, 0], kc_calcium=[2.0])
    # Ca2+/CaM must NOT be suppressed by occ, and Dop1R2 LTP must still potentiate w!
    assert float(model.kc_cam[0]) > 0.70
    assert float(model.kc_w[0]) > w0


def test_dpm_5ht_consolidation_no_cgmp_adaptive_da_base_and_homeostasis():
    # 1. DPM 5-HT drives faster w -> w_slow consolidation and contributes to multipliers().
    m_hi = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0], kc_tau_cons=[5.0])
    m_lo = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0], kc_tau_cons=[5.0])
    m_hi.kc_w.fill_(0.20)
    m_lo.kc_w.fill_(0.20)
    for _ in range(200):  # 1.0 s
        m_hi.step([0], [], [0.0] * 8, dpm_5ht=[0.6, 0.6])
        m_lo.step([0], [], [0.0] * 8, dpm_5ht=[0.0, 0.0])
    # With high 5-HT, w_slow moves much closer to w=0.20 than with 0 5-HT.
    assert float(m_hi.kc_w_slow[0]) < float(m_lo.kc_w_slow[0]) - 0.02
    assert float(m_hi.multipliers()[0][0]) < float(m_lo.multipliers()[0][0])

    # 2. NO/cGMP rises on suprabaseline DA and promotes slow forgetting of modified weights.
    m_no = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0], k_homeo=0.0, k_anchor=0.0)
    m_nono = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0], k_no=0.0, k_no_forget=0.0, k_homeo=0.0, k_anchor=0.0)
    m_no.kc_w.fill_(0.20)
    m_nono.kc_w.fill_(0.20)
    for _ in range(400):  # 2.0 s of suprabaseline DA without KC spikes
        m_no.step([0], [], [0.3, 0, 0, 0, 0, 0, 0, 0])
        m_nono.step([0], [], [0.3, 0, 0, 0, 0, 0, 0, 0])
    assert float(m_no.cgmp[0]) > 0.05
    assert float(m_no.kc_w[0]) > float(m_nono.kc_w[0]) + 1e-4

    # 3. Adaptive da_base EMA tracks real tonic DA rather than remaining frozen at baseline_da=0.0.
    assert float(m_no.da_base[0]) > 0.02

    # 4. Gentle homeostatic bounds prevent permanent collapse < 0.01 under sustained extreme LTD.
    m_hom = Wave2Plasticity([0], [0], [], [], mode="compartment_da", kc_pol=[-1.0])
    for _ in range(1500):
        m_hom.step([2], [], [0.5, 0, 0, 0, 0, 0, 0, 0], kc_calcium=[2.5])
    assert float(m_hom.kc_w[0]) >= 0.01
    assert 0.0 <= float(m_hom.kc_w[0]) <= m_hom.w_max


def test_aud_learn_false_exact_zero_drift():
    model = Wave2Plasticity([0], [0], [0], [0], mode="compartment_da", kc_pol=[-1.0], aud_pol=[-1.0], aud_learn=False)
    w0 = model.aud_w.clone()
    ws0 = model.aud_w_slow.clone()
    for _ in range(100):
        model.step([2], [2], [0.5, 0, 0, 0, 0, 0, 0, 0])
    assert torch.equal(model.aud_w, w0)
    assert torch.equal(model.aud_w_slow, ws0)
    assert model.kc_w[0] < model.w_init


def test_wave2_brain_real_machrb_ek_ca_suppression_and_aud_learn_zero_drift():
    an, _, ton = load_shaping_assets()
    dev = torch.device("cpu")
    br = Wave2Brain(an, ppl1_gk_ton=ton, bg_hz=2.0, rng_seed=8100, da_mode="compartment_da",
                    aud_learn=False, use_cuda_graph=False, device=dev)
    br_ko = Wave2Brain(an, ppl1_gk_ton=ton, bg_hz=2.0, rng_seed=8100, da_mode="compartment_da",
                       aud_learn=False, use_cuda_graph=False, device=dev)
    br_ko.mb_w.zero_()
    br_ko.machrb_ca_supp = 0.0

    vis_in = np.zeros(br.n_vis, dtype=np.float32)
    for g in an["kc_423_idxs"]:
        if int(g) in br.vis_idx_to_pos:
            vis_in[br.vis_idx_to_pos[int(g)]] = 0.165

    br.reset(rng_seed=8100)
    br_ko.reset(rng_seed=8100)
    aud_w0 = br.wave2.aud_w.clone()
    aud_ws0 = br.wave2.aud_w_slow.clone()
    ca_intact, ca_ko = [], []
    fake_aud = np.ones((5, br.n_jo), dtype=bool)
    for f in range(60):
        br.step_5ms(vis_in, audio_5ms=fake_aud, reward_us_5ms=np.array([0.8, 0.8, 0.8, 0.8], np.float32), learn=True)
        br_ko.step_5ms(vis_in, audio_5ms=None, reward_us_5ms=np.array([0.8, 0.8, 0.8, 0.8], np.float32), learn=False)
        if f >= 20:
            ca_intact.append(float(br.ca_kc.mean()))
            ca_ko.append(float(br_ko.ca_kc.mean()))

    supp_pct = 100.0 * (1.0 - float(np.mean(ca_intact)) / max(float(np.mean(ca_ko)), 1e-9))
    assert float(br.gk_machrb.mean()) > 0.0
    assert supp_pct > 3.0, f"Expected real E_K=-80mV mAChR-B Ca2+ suppression > 3%, got {supp_pct:.2f}%"
    # aud_learn=False keeps aud_w bit-exact unchanged even when audio spikes are supplied
    assert torch.equal(br.wave2.aud_w, aud_w0)
    assert torch.equal(br.wave2.aud_w_slow, aud_ws0)
    # KC weights learned normally
    assert float((br.wave2.kc_w - br.wave2.w_init).abs().max()) > 1e-4


@pytest.mark.parametrize("mode", ["compartment_da", "global_da"])
def test_r1_da_base_capped_and_phasic_learning_survives_micromolar_spillover(mode):
    """R1: da_base stays in physiological low-nM regime and phasic learning stays active at ~3 uM spillover."""
    m = Wave2Plasticity(
        [0, 0], [0, 0], [], [], mode=mode, w_max=1.5, kc_pol=[1.0, -1.0],
        baseline_da=0.015, kc_tau_cons=[15.0, 15.0],
    )
    w0 = m.kc_w.clone()
    # 20 s of dense 8 Hz phasic PAM bursts (+0.20 uM) riding on 2.8 uM micromolar spillover.
    for tk in range(4000):
        phase = tk % 25
        c_pam = 2.80 + (0.20 * (phase / 6.0) if phase < 6 else 0.20 * max(0.0, 1.0 - (phase - 6) / 14.0))
        da = [c_pam, c_pam, c_pam, c_pam, 0.015, 0.015, 0.015, 0.015]
        kc_sp = [2.0] if phase < 5 else [0.0]
        m.step(kc_sp, [], da, dpm_5ht=[0.2, 0.2])
    assert float(m.da_base.max()) <= m.da_base_max + 1e-6
    assert float(m.kc_w[0]) > float(w0[0]) + 0.05   # approach potentiates cleanly despite 2.8 uM spillover
    assert float(m.kc_w[1]) < float(w0[1]) - 0.10   # avoid depresses cleanly without NO/cGMP reversal
    assert float(m.kc_w_slow[0]) > float(w0[0]) + 0.01
    assert float(m.kc_w_slow[1]) < float(w0[1]) - 0.02


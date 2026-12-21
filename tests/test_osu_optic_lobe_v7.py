"""Tests for Phase 7 Step 1: Pixels-Only *Drosophila* Optic Lobe v7 (`osu_optic_lobe_v7`)."""
from __future__ import annotations

import numpy as np
import torch

from synapses.osu_mania_fly_arena import (
    FRAME_SIZE,
    LANE_TO_KEY,
    OsuChart,
    OsuNote,
    TimingPoint,
    make_synthetic_4k_chart,
    parse_osu_4k,
    scroll_speed_geometry,
)
from synapses.osu_optic_lobe_v7 import (
    OPTIC_V7_DEFAULT_CFG,
    OPTIC_V7_DIR,
    all_optic_v7_targets,
    build_multistrip_boxeye_projections,
    compute_optic_v7_streams,
    estimate_vs_speed_causal,
    extract_chart_multistrip_v7,
    extract_multistrip_from_chart,
    get_boxeye,
    load_cached_optic_v7_stream,
    verify_multistrip_zero_gates,
)
from synapses.osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    speed_tag,
)
from synapses.osu_user_pool_trainer import POOL_DIR, UNSEEN_MAP_PATH, USER_POOL_MAPS


def test_multistrip_projections_lane_mapping_and_zero_gates():
    """Verify 4-strip BoxEye projections, LANE_TO_KEY indexing, and <1e-6 blank/uniform/ramp gates."""
    eye, yx, dev = get_boxeye()
    projs = build_multistrip_boxeye_projections(yx)
    assert len(projs) == 4
    for p in projs:
        assert p.shape == (721, 4)
        assert p.dtype == np.float32
        assert np.isfinite(p).all()
        # Each column is zero-sum (center weights sum to +1, surround weights sum to -1)
        assert np.allclose(p.sum(axis=0), 0.0, atol=1e-6)

    gate_rep = verify_multistrip_zero_gates(eye, projs, tol=1e-6)
    assert gate_rep["passed"] is True
    for k, v in gate_rep.items():
        if k != "passed":
            assert float(v) < 1e-6

    # Ramp-steady uniform screen (0.2 -> 0.9 across 40 frames) -> <1e-6 in all strips -> exact 0.0 output
    p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)
    ramp_vals = np.linspace(0.2, 0.9, 40, dtype=np.float32)[:, None, None]
    ramp_frames = np.broadcast_to(ramp_vals, (40, FRAME_SIZE, FRAME_SIZE)).copy()
    with torch.no_grad():
        e_ramp = eye(torch.as_tensor(ramp_frames, device=dev)[None])[0, :, 0]
        raw_ramp = torch.einsum("tr,rsk->tsk", e_ramp, p_stack).cpu().numpy()
    assert float(np.max(np.abs(raw_ramp))) < 1e-6
    ramp_clamped = np.maximum(raw_ramp, 0.0).astype(np.float32)
    z_dn4 = np.zeros((40, 4), dtype=np.float32)
    res_ramp = compute_optic_v7_streams(
        z_dn4, ramp_clamped[:, 0], ramp_clamped[:, 1], ramp_clamped[:, 2], ramp_clamped[:, 3]
    )
    assert np.array_equal(res_ramp["dn4_eff"], z_dn4)
    assert np.array_equal(res_ramp["tonic4_signed"], z_dn4)

    # Verify LANE_TO_KEY mapping: a single tap in each screen lane lights ONLY its mapped key
    for lane in range(4):
        expected_key = LANE_TO_KEY[lane]
        chart = OsuChart(
            title=f"lane_{lane}",
            artist="test",
            creator="test",
            version="4K",
            circle_size=4.0,
            overall_difficulty=9.0,
            timing_points=(TimingPoint(0.0, 500.0, 4, True),),
            notes=(OsuNote(lane=lane, key=expected_key, start_ms=1200.0, end_ms=1200.0, is_ln=False),),
            duration_ms=2500,
        )
        ms = extract_multistrip_from_chart(chart, scroll_speed=28.0, boxeye=eye)
        for s_name in ("s_hit", "s_pre", "s_mid", "s_hi"):
            per_key_max = ms[s_name].max(axis=0)
            assert per_key_max[expected_key] > 0.35
            for other_k in range(4):
                if other_k != expected_key:
                    assert per_key_max[other_k] == 0.0


def test_optic_v7_strict_causality_and_blank_steady_gates():
    """Verify exact blank zero, steady attenuation, simultaneous step immunity, and strict causality."""
    z = np.zeros((100, 4), dtype=np.float32)
    res_blank = compute_optic_v7_streams(z, z, z, z, z)
    assert res_blank["dn4_eff"].dtype == np.float32
    assert res_blank["tonic4_signed"].dtype == np.float32
    assert np.array_equal(res_blank["dn4_eff"], z)
    assert np.array_equal(res_blank["tonic4_signed"], z)
    assert np.allclose(res_blank["v_vs"], OPTIC_V7_DEFAULT_CFG["vs_v_init_px_ms"], atol=1e-6)

    # Empty T=0 edge case
    z0 = np.zeros((0, 4), dtype=np.float32)
    res_empty = compute_optic_v7_streams(z0, z0, z0, z0, z0)
    assert res_empty["dn4_eff"].shape == (0, 4)
    assert res_empty["tonic4_signed"].shape == (0, 4)
    assert res_empty["v_vs"].shape == (0,)

    # Artificial steady non-zero s_hit -> mi1 decays to 0 and tonic4_signed stays 0
    s_steady_hit = np.full((200, 4), 0.35, dtype=np.float32)
    s_zero = np.zeros((200, 4), dtype=np.float32)
    res_st = compute_optic_v7_streams(s_zero, s_steady_hit, s_zero, s_zero, s_zero)
    assert float(np.max(np.abs(res_st["mi1_comp"][120:]))) < 1e-5
    assert np.array_equal(res_st["tonic4_signed"], s_zero)

    # Artificial simultaneous step on s_hi and s_mid -> dt_travel == 0 < dt_min -> VS unchanged
    s_step = np.full((100, 4), 0.40, dtype=np.float32)
    v_step = estimate_vs_speed_causal(s_step, s_step)
    assert np.allclose(v_step, OPTIC_V7_DEFAULT_CFG["vs_v_init_px_ms"], atol=1e-6)

    # Strict causality: [:M] prefix is bit-identical to prefix slice of full stream
    rng = np.random.default_rng(7007)
    T = 120
    dn4_r = rng.standard_normal((T, 4)).astype(np.float32)
    sh_r = rng.random((T, 4)).astype(np.float32) * 0.7
    sp_r = rng.random((T, 4)).astype(np.float32) * 0.7
    sm_r = rng.random((T, 4)).astype(np.float32) * 0.7
    shi_r = rng.random((T, 4)).astype(np.float32) * 0.7
    full = compute_optic_v7_streams(dn4_r, sh_r, sp_r, sm_r, shi_r)
    half = compute_optic_v7_streams(dn4_r[:60], sh_r[:60], sp_r[:60], sm_r[:60], shi_r[:60])
    for key in ("dn4_eff", "tonic4_signed", "v_vs", "mi1_comp", "lc10_hold"):
        assert np.array_equal(full[key][:60], half[key]), f"Causality violation on {key}"


def test_extract_multistrip_from_chart_live_helper():
    """Verify live helper extract_multistrip_from_chart on a synthetic mixed 4K chart."""
    ch = make_synthetic_4k_chart(seed=42, mode="mixed", duration_s=10.0)
    ms = extract_multistrip_from_chart(ch, scroll_speed=25.0)
    n = ms["frames"]
    assert n > 0
    for key in ("s_hit", "s_pre", "s_mid", "s_hi"):
        arr = ms[key]
        assert arr.shape == (n, 4)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert float(arr.min()) >= 0.0
    z_dn4 = np.zeros((n, 4), dtype=np.float32)
    out = compute_optic_v7_streams(z_dn4, ms["s_hit"], ms["s_pre"], ms["s_mid"], ms["s_hi"])
    v_true = scroll_speed_geometry(25.0)[1]
    assert abs(float(np.median(out["v_vs"][n // 4 :])) - v_true) < 0.03


def test_all_38_optic_v7_caches_vs_speed_tap_ln_and_jacks():
    """Verify all 38 cached .npz files, VS speed accuracy, Mi1 alignment, Tap/LN sep, & jack valleys."""
    targets = all_optic_v7_targets()
    assert len(targets) == 38

    slug_to_path = {slug: POOL_DIR / fname for slug, fname, _ in USER_POOL_MAPS}
    slug_to_path["unseen_human_pick"] = UNSEEN_MAP_PATH
    charts = {p: parse_osu_4k(p) for p in set(slug_to_path.values())}

    for slug, osu_path, spd in targets:
        ch = charts[osu_path]
        cached = load_cached_optic_v7_stream(ch, slug, spd, cache_dir=OPTIC_V7_DIR, verify_sha=True)
        n = cached["frames"]
        for key in ("s_hit", "s_pre", "s_mid", "s_hi"):
            arr = cached[key]
            assert arr.shape == (n, 4) and arr.dtype == np.float32
            assert np.isfinite(arr).all() and float(arr.min()) >= 0.0

    # 1. T4/T5 -> VS speed estimation on 05_fd_another and unseen_human_pick
    for slug, speeds in (("05_fd_another", ANCHOR_SPEEDS), ("unseen_human_pick", UNSEEN_SPEED_LADDER)):
        ch = charts[slug_to_path[slug]]
        peak_dts = []
        for spd in speeds:
            c = load_cached_optic_v7_stream(ch, slug, spd, verify_sha=False)
            n = c["frames"]
            out = compute_optic_v7_streams(
                np.zeros((n, 4), dtype=np.float32), c["s_hit"], c["s_pre"], c["s_mid"], c["s_hi"]
            )
            v_true = scroll_speed_geometry(spd)[1]
            v_med = float(np.median(out["v_vs"][n // 4 :]))
            assert abs(v_med - v_true) <= 0.025, f"{slug} S={spd}: v_med={v_med:.4f} vs {v_true:.4f}"

            if slug == "unseen_human_pick":
                mi1 = out["mi1_comp"]
                dts = []
                for k in range(4):
                    ln_iv = c["ln_intervals_per_key"][k]
                    for t in c["targets_per_key"][k]:
                        if len(ln_iv) and np.any((ln_iv[:, 0] <= t) & (t <= ln_iv[:, 1])):
                            continue
                        f0 = int(t // 5)
                        if f0 >= 15 and f0 + 5 < n:
                            dts.append((int(np.argmax(mi1[f0 - 15 : f0 + 5, k])) - 15) * 5.0)
                peak_dts.append(float(np.mean(dts)))
        if slug == "unseen_human_pick":
            assert float(np.std(peak_dts)) <= 2.5, f"Mi1 peak_dts={peak_dts}"

    # 2. Tap vs LN separation & L2 OFF snap on 04_cc_omega, 06_cc_insane, & 07_planet_shaper
    for slug in ("04_cc_omega", "06_cc_insane", "07_planet_shaper"):
        ch = charts[slug_to_path[slug]]
        fp_rates = []
        for spd in ANCHOR_SPEEDS:
            c = load_cached_optic_v7_stream(ch, slug, spd, verify_sha=False)
            n = c["frames"]
            out = compute_optic_v7_streams(
                np.zeros((n, 4), dtype=np.float32), c["s_hit"], c["s_pre"], c["s_mid"], c["s_hi"]
            )
            ton = out["tonic4_signed"]

            tap_fp = 0
            tap_tot = 0
            iso_fp = 0
            iso_tot = 0
            ln_det = 0
            ln_tot = 0
            tail_dts = []
            snap_mins = []

            for k in range(4):
                ln_iv = c["ln_intervals_per_key"][k]
                for t in c["targets_per_key"][k]:
                    if len(ln_iv) and np.any((ln_iv[:, 0] <= t) & (t <= ln_iv[:, 1])):
                        continue
                    f0 = int(t // 5)
                    if f0 >= 8 and f0 + 10 < n:
                        tap_tot += 1
                        is_fp = bool(np.any(ton[f0 - 8 : f0 + 10, k] > 0.27))
                        if is_fp:
                            tap_fp += 1
                        adj_ln = len(ln_iv) and np.any((t >= ln_iv[:, 0] - 110) & (t <= ln_iv[:, 1] + 110))
                        if not adj_ln:
                            iso_tot += 1
                            if is_fp:
                                iso_fp += 1
                for ts, te in ln_iv:
                    fs, fe = int(ts // 5), int(te // 5)
                    if fe + 8 >= n:
                        continue
                    ln_tot += 1
                    seg = ton[max(0, fs - 4) : fe + 4, k] > 0.27
                    if np.any(seg):
                        ln_det += 1
                        last_on = max(0, fs - 4) + int(np.where(seg)[0][-1])
                        tail_dts.append((last_on + 1) * 5.0 - float(te))
                        snap_mins.append(float(ton[last_on + 1 : min(n, last_on + 6), k].min()))

            fp_rate = tap_fp / max(tap_tot, 1)
            iso_rate = iso_fp / max(iso_tot, 1)
            fp_rates.append(fp_rate)
            det_rate = ln_det / max(ln_tot, 1)
            assert iso_rate < 0.01, f"{slug} S={spd}: iso tap_fp={iso_fp}/{iso_tot} ({iso_rate:.3%})"
            assert det_rate > 0.95, f"{slug} S={spd}: ln_det={ln_det}/{ln_tot} ({det_rate:.3%})"
            mean_tail = float(np.mean(tail_dts))
            assert -35.0 <= mean_tail <= -10.0, f"{slug} S={spd}: mean_tail={mean_tail:.1f}ms"
            assert float(np.median(snap_mins)) < -0.20, f"{slug} S={spd}: weak L2 OFF snap"
        assert float(np.mean(fp_rates)) < 0.02, f"{slug}: mean tap_fp={np.mean(fp_rates):.3%}"

    # 3. 90-120 ms jack s_hit valley on 07_planet_shaper
    ch_ps = charts[slug_to_path["07_planet_shaper"]]
    for spd in ANCHOR_SPEEDS:
        c = load_cached_optic_v7_stream(ch_ps, "07_planet_shaper", spd, verify_sha=False)
        s_hit = c["s_hit"]
        lead = int(c["lead_in_ms"])
        valleys = []
        for k in range(4):
            kn = sorted([n_obj for n_obj in ch_ps.notes if n_obj.key == k and not n_obj.is_ln], key=lambda x: x.start_ms)
            for idx in range(len(kn) - 1):
                dt = kn[idx + 1].start_ms - kn[idx].start_ms
                if 85.0 <= dt <= 125.0:
                    f1 = int(round((kn[idx].start_ms + lead) / 5.0))
                    f2 = int(round((kn[idx + 1].start_ms + lead) / 5.0))
                    if f2 < len(s_hit):
                        valleys.append(float(s_hit[f1 : f2 + 1, k].min()))
        med_val = float(np.median(valleys))
        if spd >= 25.0:
            assert med_val < 0.05, f"07_planet_shaper S={spd}: jack valley median={med_val:.4f}"
        else:
            assert med_val < 0.28, f"07_planet_shaper S={spd}: jack valley median={med_val:.4f}"


def test_boxeye_cpu_device_and_fractional_scroll_speed_cache(tmp_path):
    """Verify P0-6 get_boxeye(device='cpu') on CUDA hosts & P1-5 fractional scroll_speed cache tolerance."""
    eye_cpu, yx_cpu, dev_cpu = get_boxeye(device="cpu")
    assert dev_cpu.type == "cpu"
    assert eye_cpu.receptor_centers.device.type == "cpu"
    assert eye_cpu.min_frame_size.device.type == "cpu"
    assert eye_cpu.conv.weight.device.type == "cpu"
    gate = verify_multistrip_zero_gates(boxeye=eye_cpu, tol=1e-6)
    assert gate["passed"] is True

    ch = make_synthetic_4k_chart(seed=99, mode="mixed", duration_s=3.0)
    spd = 33.3
    res1 = extract_chart_multistrip_v7(
        ch, scroll_speed=spd, cache_dir=tmp_path, slug="frac_test", boxeye=eye_cpu
    )
    assert res1["cached"] is False
    loaded = load_cached_optic_v7_stream(ch, "frac_test", spd, cache_dir=tmp_path, verify_sha=True)
    assert loaded["cached"] is True
    assert np.array_equal(loaded["s_hit"], res1["s_hit"])

    # Also verify backward compatibility with legacy float32-saved scroll_speed=33.3 caches
    npz_path = tmp_path / f"{speed_tag('frac_legacy', spd)}.npz"
    np.savez_compressed(
        npz_path,
        s_hit=res1["s_hit"],
        s_pre=res1["s_pre"],
        s_mid=res1["s_mid"],
        s_hi=res1["s_hi"],
        chart_sha=np.asarray(res1["chart_sha"]),
        scroll_speed=np.float32(spd),
        frames=np.int64(res1["frames"]),
        lead_in_ms=np.int64(res1["lead_in_ms"]),
    )
    loaded_legacy = load_cached_optic_v7_stream(
        ch, "frac_legacy", spd, cache_dir=tmp_path, verify_sha=True
    )
    assert loaded_legacy["cached"] is True

import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from synapses.osu_mania_fly_arena import JUDGMENT_NAMES, OsuChart, OsuNote, render_osu_4k_movie, score_osu_4k
from synapses import stage3_train, wave2_gates, wave2_report, wave2_study
from synapses.wave2_replay import _timeline, load_replay, render_compact_movie, save_replay


def test_replay_roundtrip(tmp_path):
    notes = (OsuNote(0, 2, 1000, 1000, False), OsuNote(1, 0, 1500, 1800, True))
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2200)
    bank, ids, _, _, lead = render_osu_4k_movie(chart, 28)
    compact, compact_ids, compact_lead = render_compact_movie(chart)
    assert compact_lead == lead
    np.testing.assert_array_equal(compact_ids, ids)
    sample = np.unique(np.linspace(0, len(ids) - 1, 16, dtype=int))
    np.testing.assert_array_equal(compact[compact_ids[sample]], bank[ids[sample]])
    downs = [np.array([1500.0]), np.array([]), np.array([1000.0]), np.array([])]
    ups = [np.array([1800.0]), np.array([]), np.array([1040.0]), np.array([])]
    score = save_replay(tmp_path, chart, lead, len(ids), downs, ups, {"stage": "test"})
    assert score["misses"] == 0
    rb, ri, rd, ru = load_replay(tmp_path)
    np.testing.assert_array_equal(bank[ids[:5]], rb[ri[:5]])
    np.testing.assert_array_equal(rd[0], downs[0])
    with pytest.raises(FileExistsError):
        save_replay(tmp_path, chart, lead, len(ids), downs, ups, {})


def test_timeline_matches_scorer_with_jacks_and_missed_hold():
    notes = (OsuNote(0, 2, 1000, 1000, False),
             OsuNote(0, 2, 1080, 1080, False),
             OsuNote(1, 0, 1500, 1800, True))
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2200)
    downs = [[], [], [1060.0], []]
    ups = [[], [], [1100.0], []]
    rows = _timeline(chart, downs, ups, 0)
    counts = [0] * 6
    for row in rows:
        counts[JUDGMENT_NAMES.index(row["judgment"])] += 1
        if row["is_ln"]:
            counts[JUDGMENT_NAMES.index(row["tail_judgment"])] += 1
    assert counts == score_osu_4k(chart, downs, ups)["judgment_counts"]


def test_config_guard_rejects_mismatches_and_supports_override(tmp_path, monkeypatch):
    base_cfg = {
        "gk": [1.55, 3.85, 4.1, 3.35],
        "plateau": 0.115,
        "adaptation": 0.65,
        "fast": True,
        "visual_gain": [0.1, 0.16, 0.26, 0.17],
        "brain_type": "MotorEligibleBrain",
        "mode": "compartment_da",
        "da_mode": "compartment_da",
        "body": "compliant",
        "fast_off_decay": True,
        "aud_learn": True,
        "profile": "mb_necessity",
        "hold_ref_ms": 3.0,
    }
    source_info = {"passed": True, "config": base_cfg}
    assert wave2_study.validate_source_config(source_info, base_cfg) is False

    for key, bad_val in (
        ("hold_ref_ms", 4.0),
        ("da_mode", "global_da"),
        ("aud_learn", False),
        ("profile", "motor"),
    ):
        altered = dict(base_cfg, **{key: bad_val})
        with pytest.raises(ValueError, match="must match"):
            wave2_study.validate_source_config(source_info, altered)
        assert wave2_study.validate_source_config(
            source_info, altered, allow_config_mismatch=True
        ) is True

    with pytest.raises(ValueError, match="did not pass"):
        wave2_study.validate_source_config({"passed": False, "config": base_cfg}, base_cfg, allow_config_mismatch=True)

    # Verify study() applies hold_ref BEFORE checking against source_config.
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "gates.json").write_text(json.dumps(source_info))
    np.savez_compressed(src_dir / "trained.npz", kc_w=np.ones(4, np.float32), aud_w=np.ones(2, np.float32))

    def fake_create_fly(mode, profile, fast, *, aud_learn=True):
        brain = SimpleNamespace(
            t_ref_vec=torch.full((8, 1), 3.0),
            native_posture_i=np.arange(8),
            da_mode=mode,
        )
        cns = SimpleNamespace(
            brain=brain,
            config=dict(base_cfg, mode=mode, da_mode=mode, profile=profile, aud_learn=aud_learn),
        )
        return cns, None

    gate_calls = []
    recorded_episodes = []

    def fake_gates(cns, w):
        gate_calls.append(dict(cns.config))
        return {"passed": True, "config": dict(cns.config)}

    def fake_episode(cns, w, root, step, stage, slug, seed, weights=None, *, config_mismatch=False):
        recorded_episodes.append((step, stage, slug, seed, config_mismatch))
        return weights, {"stage": stage, "slug": slug, "seed": seed, "config_mismatch": config_mismatch}

    monkeypatch.setattr(wave2_study, "create_fly", fake_create_fly)
    monkeypatch.setattr(wave2_study, "gates", fake_gates)
    monkeypatch.setattr(wave2_study, "episode", fake_episode)

    with pytest.raises(ValueError, match="must match"):
        wave2_study.study(
            tmp_path / "eval_fail", "compartment_da", 1, False,
            profile="mb_necessity", fast=True, source=src_dir, hold_ref=4.0,
        )
    assert gate_calls == []

    eval_ok = tmp_path / "eval_override"
    wave2_study.study(
        eval_ok, "compartment_da", 1, False,
        profile="mb_necessity", fast=True, source=src_dir, hold_ref=4.0,
        allow_config_mismatch=True, controls=True,
        seeds=[8100, 8101], slugs=["04_cc_omega", "hall"],
    )
    gates_out = json.loads((eval_ok / "gates.json").read_text())
    assert gates_out["config_mismatch"] is True
    assert gates_out["config"]["hold_ref_ms"] == 4.0
    # Controls (naive, mb_ablated) run on both 04_cc_omega AND boss map hall across both seeds!
    boss_stages = [(st, sd, cm) for _, st, sl, sd, cm in recorded_episodes if sl == "hall"]
    assert boss_stages == [
        ("naive", 8100, True), ("trained", 8100, True), ("mb_ablated", 8100, True),
        ("naive", 8101, True), ("trained", 8101, True), ("mb_ablated", 8101, True),
    ]


def test_cli_parsers_and_mb_necessity_and_aud_learn_signature(monkeypatch):
    w2_args = wave2_study.build_parser().parse_args([
        "test_run", "--da-mode", "global_da", "--profile", "mb_necessity",
        "--no-aud-learn", "--seeds", "8100,8101,8102", "--allow-config-mismatch",
        "--slugs", "04_cc_omega,hall", "--source", "runs/src", "--controls",
    ])
    assert w2_args.da_mode == "global_da"
    assert w2_args.profile == "mb_necessity"
    assert w2_args.no_aud_learn is True
    assert w2_args.seeds == [8100, 8101, 8102]
    assert w2_args.slugs == ["04_cc_omega", "hall"]
    assert w2_args.allow_config_mismatch is True

    # Legacy --mode flag still works.
    legacy = wave2_study.build_parser().parse_args(["test_run", "--mode", "global_da"])
    assert legacy.da_mode == "global_da"

    s3_args = stage3_train.build_parser().parse_args([
        "stage3-train-test", "--da-mode", "global_da", "--profile", "mb_necessity",
        "--no-aud-learn", "--seeds", "8100,8101,8102",
    ])
    assert s3_args.da_mode == "global_da"
    assert s3_args.profile == "mb_necessity"
    assert s3_args.no_aud_learn is True
    assert s3_args.seeds == [8100, 8101, 8102]

    s3_defaults = stage3_train.build_parser().parse_args(["stage3-train-def"])
    assert s3_defaults.da_mode == "compartment_da"
    assert s3_defaults.profile == "motor"
    assert s3_defaults.no_aud_learn is False
    assert s3_defaults.seeds == [8100]
    assert s3_defaults.baseline_dir == stage3_train.DEFAULT_BASELINE_DIR
    assert s3_defaults.no_baseline is False

    s3_no_base = stage3_train.build_parser().parse_args([
        "stage3-train-nobase", "--no-baseline", "--baseline-dir", "runs/custom-base",
    ])
    assert s3_no_base.no_baseline is True
    assert str(s3_no_base.baseline_dir).replace("\\", "/") == "runs/custom-base"

    # Verify build() passes aud_learn only if brain_type.__init__ accepts it.
    class BrainNoAud:
        def __init__(self, da_mode="global_da", mbon_plateau_gain=0.1,
                     deterministic_fast_path=False, fast_off_decay=False):
            self.da_mode = da_mode
            self.dg_ahp_vec = np.zeros((10, 1), dtype=np.float32)
            self._native_posture_idxs = np.array([0, 1])

    class BrainWithAud(BrainNoAud):
        def __init__(self, da_mode="global_da", mbon_plateau_gain=0.1,
                     deterministic_fast_path=False, fast_off_decay=False, aud_learn=True):
            super().__init__(da_mode, mbon_plateau_gain, deterministic_fast_path, fast_off_decay)
            self.aud_learn = aud_learn

    captured = {}

    class FakeCNS:
        def __init__(self, *, brain_anatomy, manc_conn, ppl1_gk_ton, brain_class, brain_params, native_posture, device):
            self.brain = brain_class()
            self.mujoco_mode = "compliant"
            captured["brain"] = self.brain

    fake_anatomy = {
        "cmap": {"dn_idxs": np.array([2, 3, 4, 5]), "all_dn_idxs": np.arange(10)},
    }
    monkeypatch.setattr(wave2_gates.pb, "load_shaping_assets", lambda: (fake_anatomy, None, None))
    monkeypatch.setattr(wave2_gates.pb, "load_manc_v12_connectome", lambda path: {})
    monkeypatch.setattr(wave2_gates.pb, "PureBioCompleteFlyCNS", FakeCNS)
    monkeypatch.setattr(wave2_gates.torch, "use_deterministic_algorithms", lambda flag: None)

    cns_no_aud, _ = wave2_gates.build("global_da", brain_type=BrainNoAud, aud_learn=False)
    assert cns_no_aud.config["aud_learn"] is False
    assert cns_no_aud.config["da_mode"] == "global_da"
    assert not hasattr(captured["brain"], "aud_learn")

    cns_with_aud, _ = wave2_gates.build("global_da", brain_type=BrainWithAud, aud_learn=False)
    assert captured["brain"].aud_learn is False

    # Verify mb_necessity visual_gain is strictly lower than motor and rebalanced.
    import synapses.wave2_motor_learning as wml
    monkeypatch.setattr(wml, "MotorEligibleBrain", BrainWithAud)
    cns_motor, _ = wave2_study.create_fly("global_da", "motor", True, aud_learn=True)
    cns_mb, _ = wave2_study.create_fly("global_da", "mb_necessity", True, aud_learn=False)
    vg_motor = np.asarray(cns_motor.config["visual_gain"])
    vg_mb = np.asarray(cns_mb.config["visual_gain"])
    assert np.all(vg_mb < vg_motor)
    assert vg_mb[2] / vg_mb[0] > vg_motor[2] / vg_motor[0]
    assert cns_mb.config["profile"] == "mb_necessity"
    assert cns_mb.config["aud_learn"] is False


def test_stage3_open_hold_closing_prevents_save_replay_crash(tmp_path):
    notes = (OsuNote(0, 2, 1000, 1000, False), OsuNote(1, 0, 1500, 1800, True))
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2200)
    _, ids, lead = render_compact_movie(chart)

    # Mock fly WITHOUT finalize_events() returning an open hold on key 0.
    class LegacyBridge:
        def key_events(self):
            return (
                [np.array([1500], dtype=np.int64), np.array([], dtype=np.int64),
                 np.array([1000], dtype=np.int64), np.array([], dtype=np.int64)],
                [np.array([], dtype=np.int64), np.array([], dtype=np.int64),
                 np.array([1040], dtype=np.int64), np.array([], dtype=np.int64)],
            )

    downs, ups = stage3_train.finalize_key_events(LegacyBridge(), len(ids))
    assert len(downs[0]) == len(ups[0]) == 1
    assert ups[0][0] == len(ids) * 5
    score = save_replay(tmp_path / "closed", chart, lead, len(ids), downs, ups, {"stage": "test"})
    metrics = wave2_study.summarize_replay_metrics(chart, downs, ups, lead, score)
    assert sum(metrics["per_key_misses"]) == score["misses"]
    assert "exact_keys" in metrics and "excess" in metrics and "std_dt_ms" in metrics

    # Mock fly WITH finalize_events() is preferred cleanly.
    class ModernBridge:
        def finalize_events(self):
            return (
                [np.array([1500], dtype=np.int64), np.array([], dtype=np.int64),
                 np.array([1000], dtype=np.int64), np.array([], dtype=np.int64)],
                [np.array([1800], dtype=np.int64), np.array([], dtype=np.int64),
                 np.array([1040], dtype=np.int64), np.array([], dtype=np.int64)],
            )

        def key_events(self):
            raise AssertionError("Should prefer finalize_events()")

    d2, u2 = stage3_train.finalize_key_events(ModernBridge(), len(ids))
    assert u2[0][0] == 1800


def test_wave2_report_surfaces_exact_keys_excess_and_timing(tmp_path):
    notes = (
        OsuNote(0, 2, 1000, 1000, False),
        OsuNote(1, 0, 1500, 1500, False),
        OsuNote(2, 1, 1900, 1900, False),
    )
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 2300)
    _, ids, lead = render_compact_movie(chart)
    n = len(ids)
    # 2 extra false presses on key 0 while hitting all 3 notes accurately -> high OD9 acc, low exact_keys!
    downs = [
        np.array([1500.0, 1520.0, 1900.0]),
        np.array([1900.0]),
        np.array([1005.0]),
        np.array([]),
    ]
    ups = [
        np.array([1510.0, 1530.0, 1910.0]),
        np.array([1910.0]),
        np.array([1020.0]),
        np.array([]),
    ]
    ep_dir = tmp_path / "000-naive-fixture"
    ep_dir.mkdir()
    np.savez_compressed(ep_dir / "initial.npz", kc_w=np.ones(4, np.float32), aud_w=np.ones(2, np.float32))
    np.savez_compressed(ep_dir / "checkpoint.npz", kc_w=np.ones(4, np.float32), aud_w=np.ones(2, np.float32))
    (ep_dir / "feedback.json").write_text("[]")
    rec_meta = {
        "step": 0, "stage": "naive", "slug": "fixture", "seed": 8100,
        "n_frames": n, "downs": [len(d) for d in downs],
        "changed": {"kc_w": 0, "aud_w": 0},
    }
    sc = save_replay(ep_dir, chart, lead, n, downs, ups, rec_meta)
    rec_meta.update(acc=sc["combined_lazer_acc"], misses=sc["misses"], judgments=sc["judgment_counts"])
    (tmp_path / "scores.jsonl").write_text(json.dumps(rec_meta) + "\n")

    records = wave2_report.audit(tmp_path)
    assert len(records) == 1
    r = records[0]
    assert r["acc"] > 0.99
    assert r["misses"] == 0
    assert r["exact_keys"] == pytest.approx(2.0 / 3.0)
    assert r["excess_presses"] == 2
    assert r["excess_per_note"] == pytest.approx(2.0 / 3.0)
    assert r["mean_dt_ms"] is not None
    assert r["std_dt_ms"] is not None
    assert r["per_key_misses"] == [0, 0, 0, 0]

    md = wave2_report.format_summary_report(records)
    for col in ("exact_keys", "excess_presses", "excess_per_note", "mean_dt", "std_dt", "per_key_misses"):
        assert col in md
    assert "66.67%" in md

    # Multi-seed summary renders aggregate table too.
    r2 = dict(r, step=1, seed=8101)
    md_multi = wave2_report.format_summary_report([r, r2])
    assert "Multi-Seed Aggregate" in md_multi
    assert "excess_presses (mean)" in md_multi


def test_learn_graph_parity_evaluator():
    sp = torch.tensor([[1], [2]], dtype=torch.int32)
    v = torch.tensor([[-52.0], [-50.0]], dtype=torch.float32)
    motor = np.ones((40, 3, 5, 4), dtype=np.int8)
    base = {"kc_w": np.array([0.5, 0.5], np.float32), "aud_w": np.array([0.5], np.float32)}
    sg = {"kc_w": np.array([0.6, 0.5], np.float32), "aud_w": np.array([0.55], np.float32)}
    se = {"kc_w": np.array([0.6 + 1e-7, 0.5], np.float32), "aud_w": np.array([0.55], np.float32)}

    ok = wave2_gates.evaluate_learn_graph_parity(sp, v, motor, sg, sp, v, motor, se, base, has_graphs=True)
    assert ok["passed"] is True
    assert ok["dn_exact"] and ok["sp_exact"] and ok["kc_updated"] == 1
    assert ok["n_buffers_checked"] == 2
    assert 0.0 < ok["all_buffers_max_abs_diff"] <= 1e-6

    # Discrepancy in any plastic buffer (e.g., kc_w_slow or da_base) must fail parity.
    base_full = dict(base, kc_w_slow=np.array([0.5, 0.5], np.float32), da_base=np.array([0.015], np.float32))
    sg_full = dict(sg, kc_w_slow=np.array([0.51, 0.5], np.float32), da_base=np.array([0.02], np.float32))
    se_full = dict(se, kc_w_slow=np.array([0.51, 0.5], np.float32), da_base=np.array([0.02], np.float32))
    ok_full = wave2_gates.evaluate_learn_graph_parity(
        sp, v, motor, sg_full, sp, v, motor, se_full, base_full, has_graphs=True,
    )
    assert ok_full["passed"] is True
    assert ok_full["n_buffers_checked"] == 4

    se_bad_slow = dict(se_full, kc_w_slow=np.array([0.55, 0.5], np.float32))
    fail_slow = wave2_gates.evaluate_learn_graph_parity(
        sp, v, motor, sg_full, sp, v, motor, se_bad_slow, base_full, has_graphs=True,
    )
    assert fail_slow["passed"] is False
    assert fail_slow["worst_buffer"] == "kc_w_slow"

    bad_kc = {"kc_w": np.array([0.61, 0.5], np.float32), "aud_w": np.array([0.55], np.float32)}
    fail = wave2_gates.evaluate_learn_graph_parity(sp, v, motor, sg, sp, v, motor, bad_kc, base, has_graphs=True)
    assert fail["passed"] is False

    no_update = wave2_gates.evaluate_learn_graph_parity(sp, v, motor, base, sp, v, motor, base, base, has_graphs=True)
    assert no_update["passed"] is False


def test_checkpoint_preserves_w_slow_and_legacy_source_fallback(tmp_path):
    state = {
        "kc_w": np.array([0.5, 0.6], np.float32),
        "kc_w_slow": np.array([0.5, 0.52], np.float32),
        "aud_w": np.array([0.4], np.float32),
        "aud_w_slow": np.array([0.41], np.float32),
        "da_base": np.array([0.02], np.float32),
        "cgmp": np.array([0.01], np.float32),
    }

    class FakeBrain:
        def get_plastic_state(self):
            return {k: v.copy() for k, v in state.items()}

    returned = wave2_study.checkpoint(tmp_path, FakeBrain(), "checkpoint")
    assert set(returned.keys()) == {"kc_w", "kc_w_slow", "aud_w", "aud_w_slow"}
    for key, arr in returned.items():
        np.testing.assert_array_equal(arr, state[key])

    with np.load(tmp_path / "checkpoint.npz", allow_pickle=False) as z:
        assert set(z.files) == set(state.keys())

    # Modern 4-key trained.npz loads all 4 keys; legacy 2-key omits w_slow for fallback.
    modern_npz = tmp_path / "modern.npz"
    np.savez_compressed(modern_npz, **returned)
    loaded_modern = wave2_study.load_weight_state(modern_npz)
    assert set(loaded_modern.keys()) == {"kc_w", "kc_w_slow", "aud_w", "aud_w_slow"}
    np.testing.assert_array_equal(loaded_modern["kc_w_slow"], state["kc_w_slow"])

    legacy_npz = tmp_path / "legacy.npz"
    np.savez_compressed(legacy_npz, kc_w=state["kc_w"], aud_w=state["aud_w"])
    loaded_legacy = wave2_study.load_weight_state(legacy_npz)
    assert set(loaded_legacy.keys()) == {"kc_w", "aud_w"}


def test_wave2_report_audit_multiseed_and_w_slow_continuity(tmp_path):
    notes = (OsuNote(0, 2, 1000, 1000, False),)
    chart = OsuChart("test", "test", "test", "test", 4, 9, (), notes, 1500)
    _, ids, lead = render_compact_movie(chart)
    n = len(ids)
    downs = [np.array([]), np.array([]), np.array([1000.0]), np.array([])]
    ups = [np.array([]), np.array([]), np.array([1040.0]), np.array([])]

    w0 = np.array([0.5, 0.5], np.float32)
    w1 = np.array([0.6, 0.5], np.float32)
    w2 = np.array([0.65, 0.55], np.float32)
    ws0 = np.array([0.5, 0.5], np.float32)
    ws1 = np.array([0.52, 0.5], np.float32)
    ws2 = np.array([0.54, 0.51], np.float32)
    a0 = np.array([0.5], np.float32)
    a1 = np.array([0.55], np.float32)
    as0 = np.array([0.5], np.float32)
    as1 = np.array([0.51], np.float32)

    def build_study(root_dir, seq):
        root_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for step, stage, slug, seed, wi, wf, wsi, wsf, ai, af, asi, asf in seq:
            fld = root_dir / f"{step:03d}-{stage}-{slug}"
            fld.mkdir()
            np.savez_compressed(fld / "initial.npz", kc_w=wi, kc_w_slow=wsi, aud_w=ai, aud_w_slow=asi)
            np.savez_compressed(fld / "checkpoint.npz", kc_w=wf, kc_w_slow=wsf, aud_w=af, aud_w_slow=asf)
            (fld / "feedback.json").write_text("[]")
            rec = {
                "step": step, "stage": stage, "slug": slug, "seed": seed,
                "n_frames": n, "downs": [len(d) for d in downs],
                "changed": {
                    "kc_w": int(np.count_nonzero(wf != wi)),
                    "kc_w_slow": int(np.count_nonzero(wsf != wsi)),
                    "aud_w": int(np.count_nonzero(af != ai)),
                    "aud_w_slow": int(np.count_nonzero(asf != asi)),
                },
            }
            sc = save_replay(fld, chart, lead, n, downs, ups, rec)
            rec.update(acc=sc["combined_lazer_acc"], misses=sc["misses"], judgments=sc["judgment_counts"])
            lines.append(json.dumps(rec))
        (root_dir / "scores.jsonl").write_text("\n".join(lines) + "\n")

    ok_dir = tmp_path / "ok_multiseed"
    build_study(ok_dir, [
        (0, "naive", "04_cc_omega", 8100, w0, w0, ws0, ws0, a0, a0, as0, as0),
        (1, "train", "04_cc_omega", 8101, w0, w1, ws0, ws1, a0, a1, as0, as1),
        (2, "train", "05_fd_another", 8102, w1, w2, ws1, ws2, a1, a1, as1, as1),
        (3, "trained", "04_cc_omega", 8100, w2, w2, ws2, ws2, a1, a1, as1, as1),
        (4, "naive", "04_cc_omega", 8101, w0, w0, ws0, ws0, a0, a0, as0, as0),
        (5, "trained", "04_cc_omega", 8101, w2, w2, ws2, ws2, a1, a1, as1, as1),
        (6, "mb_ablated", "04_cc_omega", 8101, w2, w2, ws2, ws2, a1, a1, as1, as1),
    ])
    recs = wave2_report.audit(ok_dir)
    assert len(recs) == 7
    assert "kc_w_slow" in recs[-1]["weights"] and "aud_w_slow" in recs[-1]["weights"]

    # Discontinuity in kc_w_slow between train and trained must fail audit().
    bad_wslow_dir = tmp_path / "bad_wslow"
    build_study(bad_wslow_dir, [
        (0, "naive", "04_cc_omega", 8100, w0, w0, ws0, ws0, a0, a0, as0, as0),
        (1, "train", "04_cc_omega", 8101, w0, w1, ws0, ws1, a0, a1, as0, as1),
        (2, "trained", "04_cc_omega", 8100, w1, w1, w1, w1, a1, a1, as1, as1),
    ])
    with pytest.raises(ValueError, match="Discontinuous kc_w_slow"):
        wave2_report.audit(bad_wslow_dir)

    # Naive episode with non-initial weights must fail audit().
    bad_naive_dir = tmp_path / "bad_naive"
    build_study(bad_naive_dir, [
        (0, "naive", "04_cc_omega", 8100, w0, w0, ws0, ws0, a0, a0, as0, as0),
        (1, "train", "04_cc_omega", 8101, w0, w1, ws0, ws1, a0, a1, as0, as1),
        (2, "naive", "04_cc_omega", 8101, w1, w1, ws1, ws1, a1, a1, as1, as1),
    ])
    with pytest.raises(ValueError, match="Inconsistent naive kc_w"):
        wave2_report.audit(bad_naive_dir)

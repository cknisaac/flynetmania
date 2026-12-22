"""Whole-fly checks on the same native controller used for training."""
from functools import partial
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from . import pure_bio_complete_fly as pb
from .wave2_learning import Wave2Brain
from .wave2_streams import prepare_wave2_inputs


def build(mode="compartment_da", gk=(1.55, 4.1, 4.4, 3.35), plateau=0.115,
          *, adaptation=0.45, fast=False, brain_type=Wave2Brain,
          visual_gain=pb.PINNACLE_G_DN_VEC, fast_off_decay=False,
          aud_learn=True):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(not fast)
    anatomy, w, ton = pb.load_shaping_assets()
    conn = pb.load_manc_v12_connectome(pb.MANC_CONNECTOME_NPZ)
    brain_kwargs = dict(
        da_mode=mode,
        mbon_plateau_gain=plateau,
        deterministic_fast_path=fast,
        fast_off_decay=fast_off_decay,
    )
    if "aud_learn" in inspect.signature(brain_type.__init__).parameters:
        brain_kwargs["aud_learn"] = bool(aud_learn)
    cns = pb.PureBioCompleteFlyCNS(
        brain_anatomy=anatomy, manc_conn=conn, ppl1_gk_ton=ton,
        brain_class=partial(brain_type, **brain_kwargs),
        brain_params=dict(pb.PURE_BIO_139K_PARAMS, gk_dn_posture=gk),
        native_posture=True, device=torch.device("cuda"))
    if "aud_learn" not in brain_kwargs:
        if hasattr(cns.brain, "aud_learn"):
            cns.brain.aud_learn = bool(aud_learn)
        if hasattr(cns.brain, "wave2") and hasattr(cns.brain.wave2, "aud_learn"):
            cns.brain.wave2.aud_learn = bool(aud_learn)
    # Apply the same modest increase in adaptation to every background DN.
    motor = np.r_[anatomy["cmap"]["dn_idxs"], cns.brain._native_posture_idxs]
    other = np.setdiff1d(anatomy["cmap"]["all_dn_idxs"], motor)
    cns.brain.dg_ahp_vec[other, 0] = adaptation
    cns.brain.visual_gain = visual_gain
    cns.config = dict(gk=gk, plateau=plateau, adaptation=adaptation, fast=fast, visual_gain=visual_gain,
                      brain_type=brain_type.__name__, mode=mode, da_mode=mode, body=cns.mujoco_mode,
                      fast_off_decay=fast_off_decay, aud_learn=bool(aud_learn))
    return cns, w


def world(cns, ms, seed):
    a = cns.brain_anatomy
    return pb.generate_level1_world_spikes(a["csr_data"], a["pops"], ms, seed)["world_spikes"]


def metrics(cns):
    m = cns.get_metrics()
    br, body = m["brain_summary"], m["body_metrics"]
    idx = cns.brain_anatomy["cmap"]["all_dn_idxs"]
    return dict(downs=list(map(len, body["downs"])), runaway=m["n_dns_gt_50hz"],
                hot=np.asarray(idx)[br["rates_hz"][idx] > 50].tolist(),
                peak=float(m["all_dn_max_hz"]),
                dn_hz=br["rates_hz"][cns.brain_anatomy["cmap"]["dn_idxs"]].tolist(),
                apl=br["apl_spikes"], dpm=br["dpm_spikes"],
                nmj=body["nmj_audit"]["n_in_at_nmj"], neck=body["neck_delay_ms"],
                posture=m["cervical_dn_spikes"])


def hold_probe(cns, k):
    # Test fixture only. Excite one playing DN, then deliver a bar and OFF pulse.
    cns.reset(rng_seed=8100)
    b = cns.brain
    pulse = np.zeros((5, b.n_vis), np.float32)
    pulse[0, b.vis_idx_to_pos[int(cns.brain_anatomy["cmap"]["dn_idxs"][k])]] = 40
    post = 0
    for t in range(0, 700, 5):
        tonic = np.zeros(4, np.float32)
        if 75 <= t < 450:
            tonic[k] = 0.46
        elif 450 <= t < 510:
            tonic[k] = -0.45 * np.exp(-(t-450)/22)
        out = cns.step_5ms(pulse if t == 50 else None, optic_tonic4=tonic)
        if t >= 450:
            post += int(out["dn_hold_5x4"][:, k].sum())
    d, u = cns.body.finalize_events()
    return dict(key=k, downs=d[k].tolist(), ups=u[k].tolist(), post_hold=post,
                cross=sum(len(v) for i,v in enumerate(d) if i != k),
                release=int(u[k][0])-450 if len(u[k]) else None,
                posture=cns.get_metrics()["cervical_dn_spikes"])


def _build_parity_us_schedule(n_frames: int) -> np.ndarray:
    """Deterministic PAM (+) and PPL1 (-) US pulses to exercise learn=True."""
    us = np.zeros((n_frames, 4), dtype=np.float32)
    if n_frames > 8:
        us[4:9, :] = np.array([1.0, 0.8, 1.0, 0.8], dtype=np.float32)
    if n_frames > 22:
        us[18:23, :] = np.array([-1.0, -1.0, -0.8, -0.8], dtype=np.float32)
    return us


def evaluate_learn_graph_parity(
    sp_g, v_g, motor_g, state_g,
    sp_e, v_e, motor_e, state_e,
    baseline, *, has_graphs: bool = True, tol: float = 1e-5,
) -> dict:
    """Compare CUDA-graph vs eager execution under learn=True across all plastic buffers."""
    dn_exact = bool(np.array_equal(motor_g, motor_e))
    sp_exact = bool(torch.equal(sp_g, sp_e))
    max_v_diff_mv = float((v_g - v_e).abs().max())
    keys = sorted(set(state_g.keys()) | set(state_e.keys()))
    missing_keys = sorted(set(state_g.keys()) ^ set(state_e.keys()))
    per_buffer_max_diff = {}
    for key in keys:
        if key in state_g and key in state_e:
            per_buffer_max_diff[key] = float(np.max(np.abs(state_g[key] - state_e[key])))
        else:
            per_buffer_max_diff[key] = float("inf")
    all_buffers_max_abs_diff = max(per_buffer_max_diff.values(), default=0.0)
    worst_buffer = max(per_buffer_max_diff, key=per_buffer_max_diff.get) if per_buffer_max_diff else None
    kc_w_max_diff = per_buffer_max_diff.get("kc_w", float("inf"))
    aud_w_max_diff = per_buffer_max_diff.get("aud_w", float("inf"))
    kc_updated = int(np.count_nonzero(state_g["kc_w"] != baseline["kc_w"]))
    aud_updated = int(np.count_nonzero(state_g["aud_w"] != baseline["aud_w"]))
    passed = bool(
        has_graphs
        and not missing_keys
        and dn_exact
        and sp_exact
        and all_buffers_max_abs_diff <= tol
        and kc_updated > 0
    )
    return dict(
        dn_exact=dn_exact,
        sp_exact=sp_exact,
        max_v_diff_mv=max_v_diff_mv,
        kc_w_max_diff=kc_w_max_diff,
        aud_w_max_diff=aud_w_max_diff,
        kc_max_abs_diff=kc_w_max_diff,
        aud_max_abs_diff=aud_w_max_diff,
        all_buffers_max_abs_diff=all_buffers_max_abs_diff,
        worst_buffer=worst_buffer,
        n_buffers_checked=len(per_buffer_max_diff),
        per_buffer_max_diff=per_buffer_max_diff,
        kc_updated=kc_updated,
        aud_updated=aud_updated,
        passed=passed,
    )


def gates(cns, w):
    b = cns.brain
    inp = prepare_wave2_inputs(cns, w, "04_cc_omega", 8100, 3000)
    a = torch.from_numpy(inp["audio_spikes"]).cuda()
    s = torch.from_numpy(world(cns, 15000, 13100)).cuda()
    report = dict(neurons=cns.n_total_neurons, config=cns.config,
                  direct_optic_to_vnc_bypass=cns.body.direct_optic_to_vnc_bypass,
                  dale=b.check_kc_mbon_dales_law(),
                  fast=b.check_native_fast_mbon_dn_intact(), audio_edges=b.aud_meta["n"])
    print(report, flush=True)
    graph = b._graph
    learn_graph = b._learn_graph
    def parity(active_graph):
        b._graph = active_graph
        cns.reset(rng_seed=8100)
        start = int(inp["vis_gpu"].amax(dim=1).argmax().item())
        rows = []
        for f in range(min(start, 2960), min(start, 2960)+40):
            sl = slice(5*f,5*f+5)
            out = cns.step_5ms(inp["vis_gpu"][f], audio_5ms=a[sl], world_senses_5ms=s[sl],
                               optic_tonic4=inp["tonic4_signed"][f])
            rows.append(np.stack([out[key] for key in ("dn_spikes_5x4","dn_hold_5x4","dn_ext_5x4")]))
        return b.sp_cnt.clone(), b.v.clone(), np.stack(rows)
    try:
        x, y = parity(graph), parity(None)
        report["voltage_error_mv"] = float((x[1]-y[1]).abs().max())
        report["parity"] = dict(counts=torch.equal(x[0],y[0]), voltage=torch.equal(x[1],y[1]),
                                motor=np.array_equal(x[2],y[2]))
    finally:
        b._graph = graph

    def learn_parity(active_graph, active_learn_graph):
        b._graph = active_graph
        b._learn_graph = active_learn_graph
        cns.reset(rng_seed=8100)
        start = min(int(inp["vis_gpu"].amax(dim=1).argmax().item()), max(0, inp["n_frames"] - 40))
        n_steps = min(40, inp["n_frames"] - start)
        us_sched = _build_parity_us_schedule(n_steps)
        rows = []
        for idx in range(n_steps):
            f = start + idx
            sl = slice(5 * f, 5 * f + 5)
            us_row = us_sched[idx] if np.any(us_sched[idx]) else None
            out = cns.step_5ms(
                inp["vis_gpu"][f], audio_5ms=a[sl], world_senses_5ms=s[sl],
                optic_tonic4=inp["tonic4_signed"][f], reward_us_5ms=us_row, learn=True,
            )
            rows.append(np.stack([out[key] for key in ("dn_spikes_5x4", "dn_hold_5x4", "dn_ext_5x4")]))
        return b.sp_cnt.clone(), b.v.clone(), np.stack(rows), b.get_plastic_state()

    try:
        cns.reset(rng_seed=8100)
        baseline = b.get_plastic_state()
        lx = learn_parity(graph, learn_graph)
        ly = learn_parity(None, None)
        report["learn_graph_parity"] = evaluate_learn_graph_parity(
            *lx, *ly, baseline, has_graphs=(graph is not None and learn_graph is not None)
        )
    finally:
        b._graph = graph
        b._learn_graph = learn_graph
        cns.reset(rng_seed=8100)

    for live in (False, True):
        cns.reset(rng_seed=8100)
        for f in range(1000):
            sl = slice(5000+5*f,5005+5*f)
            cns.step_5ms(None, audio_5ms=a[sl] if live else None,
                         world_senses_5ms=s[sl] if live else None)
        report["live" if live else "dark"] = metrics(cns)
    print(report, flush=True)
    report["hold"] = [hold_probe(cns,k) for k in range(4)]
    report["passed"] = bool(
        graph is not None and learn_graph is not None
        and report["neurons"] == 140923 and report["audio_edges"] == 11
        and not report["direct_optic_to_vnc_bypass"] and report["dale"]["n_kc_mbon_edges"] == 1399
        and report["dale"]["dales_law_valid"] and report["fast"]["native_fast_mbon_edges_intact"]
        and all(report["parity"].values())
        and report["learn_graph_parity"]["passed"]
        and all(sum(m["downs"]) == m["runaway"] == m["apl"] == m["dpm"] == m["nmj"] == 0
                and m["neck"] == 5 for m in (report["live"], report["dark"]))
        and all(h["post_hold"] == h["cross"] == 0 and len(h["downs"]) == 1
                and h["downs"][0] < 100 and h["release"] in (30,35,40) for h in report["hold"]))
    return report


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1])
    result = gates(*build())
    print(result["hold"], result["passed"])
    with path.open("x") as f:
        json.dump(result, f, indent=2)

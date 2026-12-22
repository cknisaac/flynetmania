"""Whole-fly checks on the same native controller used for training."""
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from . import pure_bio_complete_fly as pb
from .wave2_learning import Wave2Brain
from .wave2_streams import prepare_wave2_inputs


def build(mode="compartment_da", gk=(1.55, 4.1, 4.4, 3.35), plateau=0.115,
          *, adaptation=0.45, fast=False, brain_type=Wave2Brain,
          visual_gain=pb.PINNACLE_G_DN_VEC, fast_off_decay=False):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(not fast)
    anatomy, w, ton = pb.load_shaping_assets()
    conn = pb.load_manc_v12_connectome(pb.MANC_CONNECTOME_NPZ)
    cns = pb.PureBioCompleteFlyCNS(
        brain_anatomy=anatomy, manc_conn=conn, ppl1_gk_ton=ton,
        brain_class=partial(brain_type, da_mode=mode, mbon_plateau_gain=plateau,
                            deterministic_fast_path=fast, fast_off_decay=fast_off_decay),
        brain_params=dict(pb.PURE_BIO_139K_PARAMS, gk_dn_posture=gk),
        native_posture=True, device=torch.device("cuda"))
    # Apply the same modest increase in adaptation to every background DN.
    motor = np.r_[anatomy["cmap"]["dn_idxs"], cns.brain._native_posture_idxs]
    other = np.setdiff1d(anatomy["cmap"]["all_dn_idxs"], motor)
    cns.brain.dg_ahp_vec[other, 0] = adaptation
    cns.brain.visual_gain = visual_gain
    cns.config = dict(gk=gk, plateau=plateau, adaptation=adaptation, fast=fast, visual_gain=visual_gain,
                      brain_type=brain_type.__name__, mode=mode, body=cns.mujoco_mode,
                      fast_off_decay=fast_off_decay)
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
        graph is not None and report["neurons"] == 140923 and report["audio_edges"] == 11
        and not report["direct_optic_to_vnc_bypass"] and report["dale"]["n_kc_mbon_edges"] == 1399
        and report["dale"]["dales_law_valid"] and report["fast"]["native_fast_mbon_edges_intact"]
        and all(report["parity"].values())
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

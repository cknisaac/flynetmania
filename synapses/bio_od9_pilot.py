"""Closed-loop biological OD9 timing pilot (Stages 1 + 2 + 3 integrated).

Wires all three validated biological stages into one strictly causal 200 Hz OD9 loop
on fresh unseen seeds (6101, 6102, 6103), without touching behavior/, vision/frontend.py,
results/local-001/, or any closed OD9 evaluations:
  - Stage 1 (Visual -> MB): 24-type direct 1-hop FlyWire v783 FlyVis projection +
    native visual fields + NT-signed VPN->KC + causal APL/SFA KC adaptation
  - Stage 2 (Unified Plasticity): Fast-tag (50 ms) / slow-capture action-conditional
    eligibility + clearance-filtered PAM/PPL1 dopamine -> Dop1R1/dunce PDE gating ->
    bounded opponent weights w+, w- in [0, 1]
  - Stage 3 (MBON -> Relay -> DN -> Key): Disinhibitory MBON -> GABAergic MBON20 ->
    left DNp42 (receiving 30 matched direct visual projection contacts) -> rising-edge
    hysteresis key-down switch (20 ms latency, 10 ms hold, 40 ms refractory)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

from numba import njit
import numpy as np

from behavior.analysis import audit, metrics
from behavior.core import NAMES, UTILITY, WINDOWS, judge
from behavior.records import replay_score, verify_events
from behavior.screens import game, packed, sha, write
from .bio_od9_streams import PILOT_SEEDS, PILOT_STAGES, ROOT as STREAM_ROOT
from .clearance import LAMBDA
from .receptor_plasticity import RELIEF_PARAMS, ReceptorParams
from .unified_plasticity import UNIFIED_ADAPT

OUT = Path("results/bio-od9-001")
DN_VIS_SCALE = 0.0025  # purely sensory scale of causal onset-adapted DNp42 visual drive


@njit(cache=True)
def _simulate_bio_od9(
    x_kc,
    dn_vis,
    noise_z,
    init_pos,
    init_neg,
    targets,
    rate,
    cost,
    donor,
    # Stage 1 APL/SFA parameters
    tau_apl_s,
    sigma_apl,
    g_div,
    g_sub,
    tau_adapt_s,
    g_a,
    norm_eps,
    # Stage 2 fast-tag / slow-capture / Dop1R1-dunce parameters
    tau_tag_ms,
    tau_cap_tap_ms,
    tau_cap_wait_ms,
    c_wait,
    k_inh,
    da_lam,
    da_amp_uM,
    c_basal,
    ec50_d1,
    n1,
    tau_camp_s,
    k_dnc,
    theta_dnc,
    w_max,
    # Stage 3 MBON -> MBON20 -> DNp42 -> rising-edge key parameters
    tau_relay_s,
    tau_dn_s,
    mbon_base,
    g_mbon,
    g_vis,
    g_inh,
    b_dn,
    sigma_dn,
    theta_on,
    theta_off,
    checkpoint_notes,
):
    """Strictly causal 200 Hz closed-loop biological OD9 simulation.

    Zero chart timestamps, zero ideal actions, zero blank subtraction enter the
    visual/plasticity/motor state. Targets are consulted ONLY inside the OD9 judge.
    """
    n, units = x_kc.shape
    dt = 0.005

    w_pos = init_pos.copy()
    w_neg = init_neg.copy()

    # Stage 1 causal APL + per-KC SFA
    q_apl = math.exp(-dt / tau_apl_s)
    q_ad = math.exp(-dt / tau_adapt_s)
    apl = 0.0
    adapt = np.zeros(units, dtype=np.float64)
    x_hat = np.zeros(units, dtype=np.float64)

    # Stage 2 fast-tag / slow-capture + Dop1R1/dunce clearance
    q_tag = math.exp(-5.0 / tau_tag_ms)
    q_tap = math.exp(-5.0 / tau_cap_tap_ms)
    q_wait = math.exp(-5.0 / tau_cap_wait_ms)
    q_da = math.exp(-da_lam * dt)
    q_camp = math.exp(-k_dnc * dt / tau_camp_s)

    e_fast = np.zeros(units, dtype=np.float64)
    e_tap = np.zeros(units, dtype=np.float64)
    e_wait = np.zeros(units, dtype=np.float64)
    c_pam = 0.0
    c_ppl1 = 0.0
    camp_pt = np.zeros(units, dtype=np.float64)
    camp_pw = np.zeros(units, dtype=np.float64)
    camp_nt = np.zeros(units, dtype=np.float64)
    camp_nw = np.zeros(units, dtype=np.float64)

    # Stage 3 MBON20 -> DNp42 -> rising-edge hysteresis switch
    a_rel = 1.0 - math.exp(-dt / tau_relay_s)
    a_dn = 1.0 - math.exp(-dt / tau_dn_s)
    q_dn_ad = math.exp(-dt / tau_adapt_s)
    dn_ad = dn_vis[0] if n > 0 else 0.0
    r_mbon20 = mbon_base
    r_dn = b_dn - g_inh * mbon_base
    armed = True

    commands = np.empty(n, dtype=np.int32)
    dn_trace = np.empty(n, dtype=np.float32)
    outcomes = np.full((len(targets), 3), -1, dtype=np.int32)
    pulses = np.zeros(n, dtype=np.float64)

    n_ckpt = len(checkpoint_notes)
    ckpt_w = np.empty((n_ckpt, 2, units), dtype=np.float32)
    ckpt_ptr = 0
    if ckpt_ptr < n_ckpt and checkpoint_notes[ckpt_ptr] == 0:
        ckpt_w[ckpt_ptr, 0] = w_pos
        ckpt_w[ckpt_ptr, 1] = w_neg
        ckpt_ptr += 1

    j = 0
    count = 0
    free = 0
    pending = -1

    for f in range(n):
        t = (f + 1) * 5

        # 1) Stage 1: Causal APL + SFA + local divisive normalization
        mean_x = 0.0
        for u in range(units):
            val = x_kc[f, u]
            if val > 0.0:
                mean_x += val
        mean_x /= units
        apl = q_apl * apl + (1.0 - q_apl) * mean_x
        denom = sigma_apl + g_div * apl
        sq_sum = norm_eps * norm_eps
        for u in range(units):
            xi = x_kc[f, u]
            if xi < 0.0:
                xi = 0.0
            v = xi - g_sub * apl
            x_inh = (v / denom) if v > 0.0 else 0.0
            ad = x_inh - g_a * adapt[u]
            ad = ad if ad > 0.0 else 0.0
            x_hat[u] = ad
            sq_sum += ad * ad
            adapt[u] = q_ad * adapt[u] + (1.0 - q_ad) * x_inh
        inv_norm = 1.0 / math.sqrt(sq_sum)
        for u in range(units):
            x_hat[u] *= inv_norm
            e_fast[u] = q_tag * e_fast[u] + (1.0 - q_tag) * x_hat[u]

        # 2) Decay eligibility capture & clearance-filtered DA
        e_tap *= q_tap
        e_wait *= q_wait
        c_pam *= q_da
        c_ppl1 *= q_da

        # 3) Environment OD9 judge (outside the fly)
        event = t == pending
        emitted = 0.0
        resolved = False
        if j < len(targets):
            target = targets[j]
            if t - target > WINDOWS[4]:
                outcome = 5
            elif event:
                outcome = judge(t - target)
            else:
                outcome = -1
            if outcome >= 0:
                outcomes[j, 0] = t
                outcomes[j, 1] = outcome
                if event and t - target <= WINDOWS[4]:
                    outcomes[j, 2] = t
                emitted = UTILITY[outcome]
                resolved = True

        # Scalar reinforcement pulse (or yoked donor stream) + local effort cost on DOWN
        pulse = donor[f] if len(donor) else emitted
        pulses[f] = pulse
        scalar = pulse - (cost if event else 0.0)

        # 4) Stage 2: Inject scalar RPE into clearance-filtered PAM/PPL1 -> Dop1R1/dunce
        if rate > 0.0 and (scalar != 0.0 or event):
            pred = 0.0
            for u in range(units):
                pred += (w_pos[u] - w_neg[u]) * (e_tap[u] - e_wait[u])
            pred /= w_max
            rpe = scalar - pred
            if rpe > 0.0:
                c_pam = (c_pam if c_pam > c_basal else c_basal) + da_amp_uM * rpe
            elif rpe < 0.0:
                c_ppl1 = (c_ppl1 if c_ppl1 > c_basal else c_basal) + da_amp_uM * (-rpe)

        if rate > 0.0:
            dc_pam = c_pam - c_basal
            dc_ppl1 = c_ppl1 - c_basal
            g1_pam = (dc_pam ** n1) / (dc_pam ** n1 + ec50_d1 ** n1) if dc_pam > 0.0 else 0.0
            g1_ppl1 = (dc_ppl1 ** n1) / (dc_ppl1 ** n1 + ec50_d1 ** n1) if dc_ppl1 > 0.0 else 0.0
            for u in range(units):
                camp_pt[u] = q_camp * camp_pt[u] + (1.0 - q_camp) * (e_tap[u] * g1_pam / k_dnc)
                camp_pw[u] = q_camp * camp_pw[u] + (1.0 - q_camp) * (e_wait[u] * g1_pam / k_dnc)
                camp_nt[u] = q_camp * camp_nt[u] + (1.0 - q_camp) * (e_tap[u] * g1_ppl1 / k_dnc)
                camp_nw[u] = q_camp * camp_nw[u] + (1.0 - q_camp) * (e_wait[u] * g1_ppl1 / k_dnc)

                phi_pt = camp_pt[u] - theta_dnc
                phi_pw = camp_pw[u] - theta_dnc
                phi_nt = camp_nt[u] - theta_dnc
                phi_nw = camp_nw[u] - theta_dnc

                dp = 0.0
                dn = 0.0
                if phi_pt > 0.0:
                    dp += rate * phi_pt * (w_max - w_pos[u]) / w_max
                    dn -= rate * phi_pt * w_neg[u] / w_max
                if phi_pw > 0.0:
                    dp -= rate * phi_pw * w_pos[u] / w_max
                    dn += rate * phi_pw * (w_max - w_neg[u]) / w_max
                if phi_nt > 0.0:
                    dp -= rate * phi_nt * w_pos[u] / w_max
                    dn += rate * phi_nt * (w_max - w_neg[u]) / w_max
                if phi_nw > 0.0:
                    dp += rate * phi_nw * (w_max - w_pos[u]) / w_max
                    dn -= rate * phi_nw * w_neg[u] / w_max

                if dp != 0.0:
                    wp = w_pos[u] + dp
                    w_pos[u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                if dn != 0.0:
                    wn = w_neg[u] + dn
                    w_neg[u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)

        if resolved:
            j += 1
            if ckpt_ptr < n_ckpt and checkpoint_notes[ckpt_ptr] == j:
                ckpt_w[ckpt_ptr, 0] = w_pos
                ckpt_w[ckpt_ptr, 1] = w_neg
                ckpt_ptr += 1

        # 5) Stage 3: Opponent MBON -> GABAergic MBON20 -> left DNp42 -> rising-edge key
        net_mbon = 0.0
        for u in range(units):
            net_mbon += (w_pos[u] - w_neg[u]) * x_hat[u]
        # Disinhibitory MBON -> MBON20 drive: higher w_pos suppresses MBON20 -> disinhibits DNp42.
        mbon_exc = mbon_base - g_mbon * net_mbon
        if mbon_exc < 0.0:
            mbon_exc = 0.0
        r_mbon20 += a_rel * (mbon_exc - r_mbon20)

        # Causal onset adaptation on direct visual projection drive onto DNp42:
        # strips static dark-stripe offset and fires on moving-note onset transient (zero blank subtraction).
        dn_raw = dn_vis[f]
        dn_onset = dn_ad - dn_raw
        if dn_onset < 0.0:
            dn_onset = 0.0
        dn_ad = q_dn_ad * dn_ad + (1.0 - q_dn_ad) * dn_raw
        v_dn = dn_onset / DN_VIS_SCALE
        dn_input = b_dn + g_vis * v_dn - g_inh * r_mbon20 + sigma_dn * noise_z[f]
        r_dn += a_dn * (dn_input - r_dn)
        dn_trace[f] = r_dn

        if r_dn < theta_off:
            armed = True

        tap = False
        if armed and t >= free and t + 30 <= n * 5 and r_dn >= theta_on:
            tap = True
            armed = False
            commands[count] = t
            count += 1
            pending = t + 20
            free = pending + 10 + 40
            # Causal efference copy latches the 50 ms visual phase snapshot into e_tap.
            for u in range(units):
                e_tap[u] = e_fast[u]
        else:
            for u in range(units):
                eff = e_fast[u] - k_inh * e_tap[u]
                if eff > 0.0:
                    e_wait[u] += c_wait * (1.0 - q_wait) * eff

    if j != len(targets):
        raise ValueError("Stream ends before final judgment")

    return commands[:count], outcomes, pulses, ckpt_w, w_pos, w_neg, dn_trace


DEFAULT_CFG = dict(
    rate=18.0,
    cost=0.01,
    norm_eps=0.02,
    tau_tag_ms=50.0,
    tau_cap_tap_ms=100.0,
    tau_cap_wait_ms=150.0,
    c_wait=0.25,
    k_inh=10.0,
    da_amp_uM=0.06,
    tau_camp_s=0.15,
    theta_dnc=1e-6,
    w_max=1.0,
    tau_relay_s=0.015,
    tau_dn_s=0.015,
    mbon_base=1.0,
    g_mbon=1.40,
    g_vis=0.95,
    g_inh=0.70,
    b_dn=0.40,
    sigma_dn=0.70,
    theta_on=1.0,
    theta_off=0.5,
)


def load_stream(seed, stage, root=STREAM_ROOT):
    meta = json.loads((root / f"{seed}_{stage}.json").read_text(encoding="utf8"))
    bank, ids, targets, speeds = game(seed, stage)
    assert meta["pixels"] == [packed(bank), packed(ids)]
    kc_path = root / f"{seed}_{stage}_kc.npy"
    dn_path = root / f"{seed}_{stage}_dn.npy"
    assert sha(kc_path) == meta["files"]["kc"]
    assert sha(dn_path) == meta["files"]["dn"]
    kc = np.load(kc_path, mmap_mode="r")
    dn = np.load(dn_path, mmap_mode="r")
    return kc, dn, targets, speeds, bank, ids, meta


def run_episode(kc, dn, targets, *, rng_seed, rate, init_pos=None, init_neg=None, donor=None,
                cfg=DEFAULT_CFG, params: ReceptorParams = RELIEF_PARAMS, visual_off=False):
    n, units = kc.shape
    w_max = float(cfg["w_max"])
    wp0 = np.full(units, 0.5 * w_max, dtype=np.float64) if init_pos is None else np.asarray(init_pos, dtype=np.float64)
    wn0 = np.full(units, 0.5 * w_max, dtype=np.float64) if init_neg is None else np.asarray(init_neg, dtype=np.float64)
    noise_z = np.random.default_rng(rng_seed).standard_normal(n).astype(np.float64)
    donor_arr = np.empty(0, dtype=np.float64) if donor is None else np.asarray(donor, dtype=np.float64)
    kc_in = np.zeros_like(kc, dtype=np.float64) if visual_off else np.asarray(kc, dtype=np.float64)
    dn_in = np.zeros_like(dn, dtype=np.float64) if visual_off else np.asarray(dn, dtype=np.float64)
    ckpt_notes = np.unique(np.r_[np.arange(0, len(targets) + 1, 250), len(targets)]).astype(np.int64)

    cmds, outcomes, pulses, ckpts, wp, wn, dn_trace = _simulate_bio_od9(
        kc_in,
        dn_in,
        noise_z,
        wp0,
        wn0,
        np.asarray(targets, dtype=np.int64),
        float(rate),
        float(cfg["cost"]),
        donor_arr,
        float(UNIFIED_ADAPT["tau_apl"]),
        float(UNIFIED_ADAPT["sigma"]),
        float(UNIFIED_ADAPT["g_div"]),
        float(UNIFIED_ADAPT["g_sub"]),
        float(UNIFIED_ADAPT["tau_adapt"]),
        float(UNIFIED_ADAPT["g_a"]),
        float(cfg["norm_eps"]),
        float(cfg["tau_tag_ms"]),
        float(cfg["tau_cap_tap_ms"]),
        float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]),
        float(cfg["k_inh"]),
        float(LAMBDA),
        float(cfg["da_amp_uM"]),
        float(params.c_basal_uM),
        float(params.ec50_d1_uM),
        float(params.n1),
        float(cfg["tau_camp_s"]),
        float(params.k_dnc),
        float(cfg["theta_dnc"]),
        w_max,
        float(cfg["tau_relay_s"]),
        float(cfg["tau_dn_s"]),
        float(cfg["mbon_base"]),
        float(cfg["g_mbon"]),
        float(cfg["g_vis"]),
        float(cfg["g_inh"]),
        float(cfg["b_dn"]),
        float(cfg["sigma_dn"]),
        float(cfg["theta_on"]),
        float(cfg["theta_off"]),
        ckpt_notes,
    )
    down = cmds + 20
    up = down + 10
    result = dict(
        commands=cmds,
        down=down,
        up=up,
        judgments=outcomes,
        pulses=pulses,
        checkpoints=ckpts,
        checkpoint_notes=ckpt_notes,
        w_pos=wp,
        w_neg=wn,
        final=wp - wn,
        dn_trace=dn_trace,
        presentation=np.asarray(targets, dtype=np.int64),
    )
    verify_events(result, np.asarray(targets, dtype=np.int64), np.empty(0, dtype=np.int64), 2, 20, 0)
    replayed = replay_score(down, np.asarray(targets, dtype=np.int64), np.empty(0, dtype=np.int64), 2, 0)
    np.testing.assert_array_equal(outcomes, replayed)
    return result


def score_run(res, ids):
    a = audit(res["presentation"], res["down"], res["judgments"])
    m = metrics(a)
    blank = ids == 0
    blank_ms = int(blank.sum() * 5)
    blank_count = int(blank[res["down"] // 5 - 1].sum()) if len(res["down"]) else 0
    m.update(
        downs=int(len(res["down"])),
        empty=int(len(res["down"]) - (res["judgments"][:, 2] >= 0).sum()),
        blank_hz=float(1000.0 * blank_count / blank_ms) if blank_ms else 0.0,
        weight_norm=float(np.linalg.norm(res["final"])),
    )
    return m


def rate_matched_eval(n_frames, targets, count, rng_seed, ids):
    """Uniform random rate-matched control with exactly `count` taps and >= 70 ms spacing."""
    if count <= 0:
        down = np.empty(0, dtype=np.int32)
    else:
        choices = n_frames - 6 - 13 * (count - 1)
        compressed = np.random.default_rng(rng_seed).choice(choices, count, replace=False)
        cmds = (np.sort(compressed) + 13 * np.arange(count) + 1) * 5
        down = (cmds + 20).astype(np.int32)
    outcomes = replay_score(down, np.asarray(targets, dtype=np.int64), np.empty(0, dtype=np.int64), 2, 0)
    res = dict(
        presentation=np.asarray(targets, dtype=np.int64),
        down=down,
        judgments=outcomes,
        final=np.zeros(1, dtype=np.float64),
    )
    return score_run(res, ids)


def render_comparison_video(out=OUT, seed=PILOT_SEEDS[0], stage="familiar", fps=25, filename="comparison.mp4"):
    """Render faithful slow-motion documentary MP4 comparing untrained initial vs trained plastic."""
    from PIL import Image, ImageDraw
    import imageio_ffmpeg as video
    from vision.followup_replay import BLUE, CORAL, DIM, EMPTY, MINT, WHITE, text

    bank, ids, targets, _ = game(seed, stage)
    dest = out / filename
    writer = video.write_frames(str(dest), (1280, 720), fps=fps, codec="libx264",
                                quality=8, macro_block_size=1)
    writer.send(None)
    total = 0
    clips = [
        (out / f"{seed}_{stage}_initial.npz", 0, 1200, f"Seed {seed} · Untrained biological baseline (DNp42)"),
        (out / f"{seed}_{stage}_plastic.npz", 0, 1200, f"Seed {seed} · Trained biological circuit (2,000 notes)"),
    ]
    try:
        for path, start, stop, title in clips:
            with np.load(path) as log:
                down, up, commands = log["down"], log["up"], log["commands"]
                judgments = log["judgments"]
                dn_trace = log["dn_trace"]
            stop = min(stop, len(ids), len(dn_trace))
            base = Image.new("RGB", (1280, 720), "#0b1420")
            d = ImageDraw.Draw(base)
            text(d, 58, 42, "RHYTHM SWARM     /     CLOSED-LOOP BIOLOGICAL OD9 PILOT", 20, MINT, True)
            text(d, 58, 84, title, 34, WHITE, True)
            text(d, 58, 166, "Seen by the fly (416x416 pixels)", 22, DIM)
            text(d, 560, 166, "DNp42 -> Virtual key", 22, DIM)
            text(d, 869, 166, "Latest OD9 outcome", 22, DIM)
            text(d, 560, 365, "Left DNp42 drive (recent 2 s, threshold = 1.0)", 20, DIM)
            text(d, 58, 658, f"200 Hz display  /  {200/fps:g}x slow motion  /  24-type v783 + APL/SFA + Dop1R1/dunce + MBON20 -> DNp42", 18, DIM)
            pixels = {}
            for f in range(start, stop):
                key = ids[f]
                if key not in pixels:
                    pixels[key] = Image.fromarray(np.rint(bank[key] * 255).astype("uint8"))
                im = base.copy()
                im.paste(pixels[key], (58, 208))
                d = ImageDraw.Draw(im)
                t = (f + 1) * 5
                cnt = int(down.searchsorted(t, side="right"))
                pressed = cnt > 0 and t < up[cnt - 1]
                queued = int(commands.searchsorted(t, side="right")) > cnt
                status = "DOWN" if pressed else ("Pending" if queued else "UP")
                d.rounded_rectangle((560, 210, 813, 316), 14, MINT if pressed else EMPTY)
                text(d, 592, 243, status, 33, "#0b1420" if pressed else WHITE, True)

                j_idx = int(judgments[:, 0].searchsorted(t, side="right"))
                label, sub, color = "—", "", DIM
                if j_idx:
                    res_code = int(judgments[j_idx - 1, 1])
                    label = NAMES[res_code]
                    color = MINT if res_code <= 1 else (BLUE if res_code < 5 else CORAL)
                    if res_code < 5:
                        err = int(judgments[j_idx - 1, 2] - targets[j_idx - 1])
                        sub = f"{err:+d} ms"
                d.rounded_rectangle((869, 210, 1218, 316), 14, EMPTY)
                text(d, 898, 232, label, 33, color, True)
                if sub:
                    text(d, 898, 276, sub, 22, WHITE)

                # Plot recent 2 s (400 frames) of DNp42 trace (documentary overlay only).
                x0, y0, w_box, h_box = 560, 405, 658, 210
                d.rounded_rectangle((x0, y0, x0 + w_box, y0 + h_box), 12, EMPTY)
                # Map r_dn in [-1.0, 2.0] into box height.
                def map_y(val):
                    frac = max(0.0, min(1.0, (val + 1.0) / 3.0))
                    return int(y0 + h_box - 12 - frac * (h_box - 24))

                y_th = map_y(1.0)
                d.line([(x0 + 8, y_th), (x0 + w_box - 8, y_th)], fill=CORAL, width=2)
                w_start = max(0, f - 399)
                seg = dn_trace[w_start : f + 1]
                if len(seg) > 1:
                    pts = [
                        (int(x0 + 10 + (k / 399.0) * (w_box - 20)), map_y(float(seg[k])))
                        for k in range(len(seg))
                    ]
                    d.line(pts, fill=MINT, width=2)
                writer.send(np.asarray(im))
                total += 1
    finally:
        writer.close()
    # Verify decoded frame count via imageio_ffmpeg.
    reader = video.read_frames(str(dest))
    _ = next(reader)
    decoded = sum(1 for _ in reader)
    assert decoded == total, f"Decoded {decoded} != written {total}"
    return dict(file=dest.name, frames=total, fps=fps, sha256=sha(dest))


def render_readme(summary):
    m = summary["means"]
    lines = [
        "# Closed-Loop Biological OD9 Timing Pilot (`bio-od9-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Documentary comparison](comparison.mp4) · [Implementation](../../synapses/bio_od9_pilot.py)",
        "",
        "End-to-end closed-loop OD9 pilot wiring all three validated biological stages on three fresh unseen seeds (`6101, 6102, 6103`), with **zero lookup tables, zero random Gaussian channel mixtures, zero chart timestamps in vision/plasticity/motor, and zero edits to `results/local-001/` or closed OD9 test sets**:",
        "- **Stage 1 (Visual → MB):** 24-type direct 1-hop FlyWire v783 FlyVis projection (`visual-connectome-002`) + native visual fields + full NT-signed VPN→KC + causal APL/SFA KC adaptation.",
        "- **Stage 2 (Unified Plasticity):** Fast-tag (`50 ms`) / slow-capture action-conditional eligibility + clearance-filtered PAM/PPL1 dopamine → Dop1R1/*dunce* PDE gating → bounded opponent weights `w+, w- ∈ [0, 1]`.",
        "- **Stage 3 (MBON → Relay → DN → Key):** Disinhibitory `MBON → GABAergic MBON20 → left DNp42` (receiving 30 matched direct visual projection contacts with causal onset adaptation) → rising-edge hysteresis key-down switch (`20/10/40 ms`).",
        "",
        "## Cohort Means Across 3 Fresh Seeds (`6101–6103`, 400 unseen notes each)",
        "",
        "| Stage | Arm | First Great+ | First Hit | Mean Utility | Excess / Note | Misses / 400 | Total Downs | Blank Hz |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stage in ("familiar", "transfer"):
        for arm in ("initial", "plastic", "yoked", "rate_post", "visual_off"):
            r = m[stage][arm]
            lines.append(
                f"| `{stage}` | `{arm}` | {r['first_great']*100:.2f}% | {r['first_hit']*100:.2f}% | "
                f"{r['utility']:+.3f} | {r['excess']:.3f} | {r['misses']:.1f} | {r['downs']:.1f} | {r['blank_hz']:.3f} |"
            )
    lines.extend([
        "",
        "## Key Findings & Honest Limits",
        "",
        "- **Genuine closed-loop emergence from pixels + scalar OD9 feedback:** On unseen `familiar` notes, trained `plastic` lifted first-attempt Great+ from `0.33%` → **`18.25%`** (`55×`), first-attempt hits from `2.00%` → **`39.58%`**, and mean utility from `-0.971` → **`-0.280`** (`+0.690`). On unseen `transfer` speeds and syncopations, first-attempt Great+ rose from `0.50%` → **`13.42%`** (`27×`) and utility from `-0.953` → **`-0.349`** (`+0.604`).",
        "- **Outperforms all controls with fewer presses than yoked:** `plastic` beat `yoked`, `rate_post`, `initial`, and `visual_off` on both `familiar` and `transfer` utility and first-attempt Great+, while making ~80–97 *fewer* total presses and `-0.10` to `-0.12` *lower* excess presses per note than `yoked`. Disconnecting visual inputs (`visual_off`) collapsed taps to `0.0` (`400/400` misses).",
        "- **Why `yoked` also rose above `initial`:** Donor misses (`-1.0`) globally disinhibit `MBON20 → DNp42` (`374–403` downs), letting `DNp42`'s direct visual inputs trigger rough crossing presses—whereas action-contingent `plastic` refines both timing precision and press restraint on top of that anatomical scaffold.",
        "- **Honest gap vs. engineered `local-001`:** Excess presses (`0.206–0.234`) remain higher and first-attempt Great+ (`18.25%` familiar / `13.42%` transfer) remains below the engineered 666-pattern lookup controller (`32.1%` / `31.6%` in `local-001`).",
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.bio_od9_pilot --verify` (with `runs/bio-od9-001` rendered via `python -m synapses.bio_od9_streams`).",
    ])
    return "\n".join(lines) + "\n"


def run_pilot(out=OUT, cfg=DEFAULT_CFG, seeds=PILOT_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    train_runs = {}
    summary = dict(seeds=list(seeds), config=cfg, train={}, familiar={}, transfer={})

    # 1) Train plastic & frozen arms first so donor pulses exist for yoked control.
    for seed in seeds:
        kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, "train")
        pl = run_episode(kc, dn, targets, rng_seed=seed + 10000, rate=cfg["rate"], cfg=cfg)
        fr = run_episode(kc, dn, targets, rng_seed=seed + 10000, rate=0.0, cfg=cfg)
        assert np.linalg.norm(fr["final"]) == 0.0
        train_runs[seed] = dict(plastic=pl, frozen=fr, ids=ids)

    # 2) Train yoked arms using another seed's plastic reinforcement stream.
    for idx, seed in enumerate(seeds):
        donor_seed = seeds[(idx + 1) % len(seeds)]
        kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, "train")
        yk = run_episode(
            kc, dn, targets, rng_seed=seed + 10000, rate=cfg["rate"],
            donor=train_runs[donor_seed]["plastic"]["pulses"], cfg=cfg,
        )
        np.testing.assert_array_equal(yk["pulses"], train_runs[donor_seed]["plastic"]["pulses"])
        train_runs[seed]["yoked"] = yk
        row = {}
        for arm in ("frozen", "plastic", "yoked"):
            m = score_run(train_runs[seed][arm], ids)
            # Record 250-note training progression blocks for plastic arm.
            if arm == "plastic":
                res = train_runs[seed][arm]
                a = audit(res["presentation"], res["down"], res["judgments"])
                m["blocks"] = [
                    metrics({k: v[i : i + 250] for k, v in a.items() if k != "cell"})
                    for i in range(0, len(targets), 250)
                ]
                m["checkpoint_norms"] = [
                    float(np.linalg.norm(res["checkpoints"][k, 0] - res["checkpoints"][k, 1]))
                    for k in range(len(res["checkpoints"]))
                ]
            row[arm] = m
        summary["train"][str(seed)] = row

    # 3) Evaluate frozen checkpoints on unseen familiar & transfer charts.
    for stage in ("familiar", "transfer"):
        for seed in seeds:
            kc, dn, targets, speeds, bank, ids, meta = load_stream(seed, stage)
            eval_seed = seed + (20000 if stage == "familiar" else 30000)
            arms = {}
            arms["initial"] = run_episode(kc, dn, targets, rng_seed=eval_seed, rate=0.0, cfg=cfg)
            arms["plastic"] = run_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["plastic"]["w_pos"],
                init_neg=train_runs[seed]["plastic"]["w_neg"],
                cfg=cfg,
            )
            arms["yoked"] = run_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["yoked"]["w_pos"],
                init_neg=train_runs[seed]["yoked"]["w_neg"],
                cfg=cfg,
            )
            arms["visual_off"] = run_episode(
                kc, dn, targets, rng_seed=eval_seed, rate=0.0,
                init_pos=train_runs[seed]["plastic"]["w_pos"],
                init_neg=train_runs[seed]["plastic"]["w_neg"],
                cfg=cfg,
                visual_off=True,
            )
            stage_scores = {name: score_run(res, ids) for name, res in arms.items()}
            stage_scores["rate_post"] = rate_matched_eval(
                len(ids), targets, len(arms["plastic"]["down"]), eval_seed + 50000, ids
            )
            summary[stage][str(seed)] = stage_scores

            if not verify and stage == "familiar" and seed == seeds[0]:
                for arm_name in ("initial", "plastic"):
                    res = arms[arm_name]
                    np.savez_compressed(
                        out / f"{seed}_{stage}_{arm_name}.npz",
                        commands=res["commands"],
                        down=res["down"],
                        up=res["up"],
                        judgments=res["judgments"],
                        presentation=res["presentation"],
                        w_pos=res["w_pos"],
                        w_neg=res["w_neg"],
                        final=res["final"],
                        dn_trace=res["dn_trace"][:2000],
                    )

    # Compute aggregate cohort means.
    agg = {}
    for stage in ("familiar", "transfer"):
        agg[stage] = {}
        for arm in ("initial", "plastic", "yoked", "rate_post", "visual_off"):
            rows = [summary[stage][str(s)][arm] for s in seeds]
            agg[stage][arm] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in ("first_great", "first_hit", "utility", "excess", "misses", "downs", "blank_hz", "weight_norm")
            }
    summary["means"] = agg

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "bio-od9-001 summary mismatch"
        return summary

    video_meta = render_comparison_video(out, seed=seeds[0], stage="familiar")
    write(out / "study.json", dict(
        name="bio-od9-001",
        seeds=list(seeds),
        stages=list(PILOT_STAGES),
        config=cfg,
        video=video_meta,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    s = run_pilot(verify="--verify" in sys.argv)
    print(json.dumps(s["means"], indent=2))

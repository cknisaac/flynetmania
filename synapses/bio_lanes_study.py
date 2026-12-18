"""Four-lane full-spiking biological OD9 study (singles, chords, and continuous 32-bar song).

Tests the exact full-spiking biological circuit from bio-od9-003 (24-type direct 1-hop
v783 FlyVis + native fields + NT-signed VPN->KC + 147 spiking LIF KCs <-> GABAergic APL
+ live non-stationary real-fly Huang & Luo resting tonic DA + recurrent MBON->DAN +
spiking LIF MBON20 -> left DNp42 -> key down) across four independent keys (J, D, K, F)
on three fresh unseen seeds (7201, 7202, 7203):
  - All 4 switches receive the EXACT SAME whole-screen visual signal (kc, dn_dnp42).
  - Zero lane-to-key hardwiring, zero 666-pattern lookup tables, zero chart leaks.
  - Evaluates Stage 9 (unseen singles & simultaneous 2-key chords) and Stage 10
    (sequence practice & unseen 32-bar song with 28 chords), including rotated-key
    and visual-off controls.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from behavior.analysis import audit, metrics
from behavior.core import NAMES, UTILITY
from behavior.lanes import KEYS, PHASES, events, movie
from behavior.records import replay_score
from behavior.screens import sha, write
from .bio_lanes_streams import LANE_SEEDS, ROOT as STREAM_ROOT
from .bio_od9_full_spiking import (
    DEFAULT_FULL_SPIKING_CFG,
    run_full_spiking_episode,
)

OUT = Path("results/bio-lanes-001")
# Identical biological mechanism to bio-od9-003; firmer omission PPL1 (0.09) because
# 3 of 4 visible notes belong to other lanes and must be suppressed.
LANE_CFG = dict(DEFAULT_FULL_SPIKING_CFG, omission_drive=0.09, rate=9.0, c_wait=0.14)
LAZER_WEIGHTS = np.array([305, 300, 200, 100, 50, 0], dtype=np.float64)
KEY_LABELS = ("D", "F", "J", "K")  # internal key index 0..3 -> display label (lanes 0..3 are J, D, K, F)
LANE_NAMES = ("J", "D", "K", "F")  # screen left-to-right


def load_lane_stream(seed, phase, root=STREAM_ROOT):
    meta = json.loads((root / f"{seed}_{phase}.json").read_text(encoding="utf8"))
    bank, ids, targets = movie(seed, phase)
    assert meta["pixels"] == bank.digest(ids)
    kc_path = root / f"{seed}_{phase}_kc.npy"
    dn_path = root / f"{seed}_{phase}_dn.npy"
    assert sha(kc_path) == meta["files"]["kc"]
    assert sha(dn_path) == meta["files"]["dn"]
    return np.load(kc_path, mmap_mode="r"), np.load(dn_path, mmap_mode="r"), targets, bank, ids, meta


def score_four_keys(seed, phase, downs_per_key, targets_per_key, *, rotate=False, meta_rates=None):
    """Exact Stage 9/10 four-key audit: per-note metrics, exact-key onsets, and dual-key chords."""
    if rotate:
        # Rotate presses cyclically across the 4 keys without changing press times or volume.
        downs = [downs_per_key[(k - 1) % 4] for k in range(4)]
    else:
        downs = list(downs_per_key)

    per_key_audits = []
    total_judgments = np.zeros(6, dtype=np.int64)
    total_notes = 0
    total_first_great = 0
    total_first_hit = 0
    total_utility = 0.0
    total_excess = 0
    total_downs = 0
    hit_offsets = []

    key_first_great_lookup = [{} for _ in range(4)]
    for k in range(4):
        t = targets_per_key[k]
        d = downs[k]
        j = replay_score(d, t, np.empty(0, dtype=np.int64), 2, 0)
        a = audit(t, d, j)
        m = metrics(a)
        per_key_audits.append(m)
        total_judgments += np.asarray(m["judgment_counts"], dtype=np.int64)
        total_notes += len(t)
        total_first_great += int(a["first_great"].sum())
        total_first_hit += int(a["first_hit"].sum())
        total_utility += float(a["utility"].sum())
        total_excess += int(a["excess"].sum())
        total_downs += len(d)
        hit_offsets.extend(a["offsets"][a["hit"]].tolist())
        for ts, fg in zip(t, a["first_great"]):
            key_first_great_lookup[k][int(ts)] = bool(fg)

    # Onset-level exact-key and all-first-Great+ metrics (including chord-only breakdown).
    timeline, _ = events(seed, phase)
    tol_ms = 60 if phase == "song" else 125
    exact_onsets = 0
    all_fg_onsets = 0
    chord_total = 0
    chord_exact = 0
    chord_all_fg = 0
    for frame, lanes in timeline:
        t_ms = (frame + 1) * 5
        req_keys = {KEYS[ln] for ln in lanes}
        pressed_keys = set()
        for k in range(4):
            dk = downs[k]
            if len(dk) and np.any(np.abs(dk - t_ms) <= tol_ms):
                pressed_keys.add(k)
        is_exact = pressed_keys == req_keys
        is_all_fg = all(key_first_great_lookup[k].get(t_ms, False) for k in req_keys)
        exact_onsets += int(is_exact)
        all_fg_onsets += int(is_all_fg)
        if len(req_keys) >= 2:
            chord_total += 1
            chord_exact += int(is_exact)
            chord_all_fg += int(is_all_fg)

    out = dict(
        notes=int(total_notes),
        onsets=int(len(timeline)),
        chords=int(chord_total),
        lazer_acc=float(np.dot(total_judgments, LAZER_WEIGHTS) / (305.0 * total_notes)),
        first_great_per_note=float(total_first_great / total_notes),
        first_hit_per_note=float(total_first_hit / total_notes),
        utility=float(total_utility / total_notes),
        excess_per_note=float(total_excess / total_notes),
        misses=int(total_judgments[5]),
        total_downs=int(total_downs),
        judgment_counts=total_judgments.tolist(),
        median_abs_ms=float(np.median(np.abs(hit_offsets))) if hit_offsets else None,
        exact_keys=float(exact_onsets / len(timeline)),
        all_first_great=float(all_fg_onsets / len(timeline)),
        chord_exact_keys=float(chord_exact / chord_total) if chord_total else None,
        chord_all_first_great=float(chord_all_fg / chord_total) if chord_total else None,
        chord_all_fg_count=int(chord_all_fg),
        chord_exact_count=int(chord_exact),
    )
    if meta_rates:
        out.update(meta_rates)
    return out


def render_song_video(out, seed, logs, fps=25):
    """Render 4-lane documentary H.264 MP4 of the biological spiking circuit playing the unseen song."""
    from PIL import Image, ImageDraw
    import imageio_ffmpeg as video
    from vision.followup_replay import BLUE, CORAL, DIM, EMPTY, MINT, WHITE, text

    bank, ids, targets = movie(seed, "song")
    dest = out / f"song_{seed}.mp4"
    writer = video.write_frames(str(dest), (1280, 720), fps=fps, codec="libx264",
                                quality=8, macro_block_size=1)
    writer.send(None)
    # 1200 frames of untrained initial + 1800 frames of trained song = 3000 frames (2:00 at 25 fps, 8x slow-mo).
    clips = [
        (logs["initial"], 0, 1000, f"Seed {seed} · Untrained 4-lane spiking circuit (song)"),
        (logs["trained"], 0, 1400, f"Seed {seed} · Trained 4-lane full-spiking circuit (song)"),
    ]
    total = 0
    try:
        for key_logs, start, stop, title in clips:
            stop = min(stop, len(ids))
            base = Image.new("RGB", (1280, 720), "#0b1420")
            d = ImageDraw.Draw(base)
            text(d, 58, 42, "RHYTHM SWARM     /     4-LANE FULL-SPIKING BIOLOGICAL CIRCUIT", 20, MINT, True)
            text(d, 58, 84, title, 32, WHITE, True)
            text(d, 58, 166, "Seen by the fly (4 lanes, 416x416)", 22, DIM)
            text(d, 560, 166, "4 Independent DNp42 -> Virtual Keys (J  D  K  F)", 21, DIM)
            text(d, 560, 345, "Live LIF DNp42 membrane voltages (mV, threshold = -45 mV)", 20, DIM)
            text(d, 58, 658, "200 Hz display / 8x slow-mo / shared whole-screen 24-type v783 + spiking KCs + live real-fly DA + LIF DNp42", 16, DIM)
            pixels = {}
            for f in range(start, stop):
                key_idx = int(ids[f])
                if key_idx not in pixels:
                    pixels[key_idx] = Image.fromarray(np.rint(bank[key_idx] * 255).astype("uint8"))
                im = base.copy()
                im.paste(pixels[key_idx], (58, 208))
                d = ImageDraw.Draw(im)
                t = (f + 1) * 5

                # Draw 4 key pads in screen left-to-right order (lane 0..3 -> key KEYS[lane]).
                for ln in range(4):
                    k = KEYS[ln]
                    kl = key_logs[k]
                    down, up = kl["down"], kl["up"]
                    cnt = int(down.searchsorted(t, side="right"))
                    pressed = cnt > 0 and t < up[cnt - 1]
                    bx = 560 + ln * 168
                    d.rounded_rectangle((bx, 210, bx + 150, 310), 12, MINT if pressed else EMPTY)
                    text(d, bx + 58, 232, LANE_NAMES[ln], 34, "#0b1420" if pressed else WHITE, True)
                    # Show latest judgment on this key
                    judg = kl["judgments"]
                    j_i = int(judg[:, 0].searchsorted(t, side="right"))
                    if j_i:
                        rc = int(judg[j_i - 1, 1])
                        col = MINT if rc <= 1 else (BLUE if rc < 5 else CORAL)
                        text(d, bx + 20, 276, NAMES[rc], 16, "#0b1420" if pressed else col, True)

                    # Draw mini V_m strip for each key's spiking DNp42
                    y0 = 382 + ln * 64
                    d.rounded_rectangle((560, y0, 1218, y0 + 54), 8, EMPTY)
                    text(d, 570, y0 + 16, LANE_NAMES[ln], 16, DIM, True)
                    v_arr = kl["v_dn"]
                    sp_arr = kl["dn_spikes"]
                    w_start = max(0, f - 299)
                    seg = v_arr[w_start : f + 1]
                    sp_seg = sp_arr[w_start : f + 1]

                    def map_y(mv, top=y0):
                        frac = max(0.0, min(1.0, (mv + 65.0) / 30.0))
                        return int(top + 48 - frac * 42)

                    y_th = map_y(-45.0)
                    d.line([(600, y_th), (1210, y_th)], fill=CORAL, width=1)
                    if len(seg) > 1:
                        pts = [(int(602 + (i / 299.0) * 604), map_y(float(seg[i]))) for i in range(len(seg))]
                        d.line(pts, fill=MINT, width=2)
                        for i in range(len(sp_seg)):
                            if sp_seg[i]:
                                px = int(602 + (i / 299.0) * 604)
                                d.line([(px, y_th), (px, y0 + 4)], fill=WHITE, width=2)

                writer.send(np.asarray(im))
                total += 1
    finally:
        writer.close()
    reader = video.read_frames(str(dest))
    _ = next(reader)
    decoded = sum(1 for _ in reader)
    assert decoded == total, f"Decoded {decoded} != written {total}"
    return dict(file=dest.name, frames=total, fps=fps, sha256=sha(dest))


def render_readme(summary):
    m = summary["means"]
    lines = [
        "# Four-Lane Full-Spiking Biological OD9 Study (`bio-lanes-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Documentary song clip](song_7201.mp4) · [Implementation](../../synapses/bio_lanes_study.py)",
        "",
        "Tests the full-spiking biological circuit from [bio-od9-003](../bio-od9-003/README.md) across **4 independent keys (`J, D, K, F`)** on three fresh unseen seeds (`7201, 7202, 7203`), mirroring Stage 9 ([keys-001](../keys-001/README.md)) and Stage 10 ([sequence-001](../sequence-001/README.md)):",
        "- **Shared whole-screen vision:** All 4 actors receive the **exact same whole-screen 24-type v783 FlyVis projection (`147` spiking LIF KCs ↔ GABAergic APL) and `DNp42` direct visual projection drive**—zero lane-to-key hardwiring, zero 666-pattern lookup tables.",
        "- **Private biological credit:** Each key has its own bounded opponent PAM/PPL1 weights (`w+, w- ∈ [0, 1]`), live non-stationary real-fly resting tonic dopamine, recurrent `MBON → DAN` feedback, and spiking LIF `MBON20 → DNp42 → key down`.",
        "",
        "## Cohort Means Across 3 Fresh Seeds (`7201–7203`)",
        "",
        "| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | First Great+ / Note | Mean Utility | Excess / Note | Total Downs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("song", ("initial", "inherited", "trained", "rotated", "visual_off")),
    ):
        for arm in arms:
            r = m[phase][arm]
            ch_str = (
                f"{r['chord_all_first_great']*100:.2f}% ({r['chord_all_fg_total']}/{r['chords_total']})"
                if r["chords_total"] else "—"
            )
            lines.append(
                f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | {r['exact_keys']*100:.2f}% | "
                f"{r['all_first_great']*100:.2f}% | {ch_str} | {r['first_great_per_note']*100:.2f}% | "
                f"{r['utility']:+.3f} | {r['excess_per_note']:.3f} | {r['total_downs']:.1f} |"
            )
    lines.extend([
        "",
        "## Replay & Verification",
        "",
        "Run `python -m synapses.bio_lanes_study --verify` (with `runs/bio-lanes-001` rendered via `python -m synapses.bio_lanes_streams`).",
    ])
    return "\n".join(lines) + "\n"


def run_study(out=OUT, cfg=LANE_CFG, seeds=LANE_SEEDS, verify=False):
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    summary = dict(seeds=list(seeds), keys=list(KEYS), config=cfg, per_seed={})
    video_logs = None

    for seed in seeds:
        srow = {}
        # 1) Stage 9 training: 4,000 single notes across 4 lanes
        kc_st, dn_st, t_st, _, _, _ = load_lane_stream(seed, "singles_train")
        w_singles = []
        for k in range(4):
            res = run_full_spiking_episode(
                kc_st, dn_st, t_st[k], rng_seed=seed * 100 + k, rate=cfg["rate"], cfg=cfg,
            )
            w_singles.append((res["w_pos"], res["w_neg"]))

        # 2) Stage 9 held-out evaluations: unseen singles (400) & simultaneous 2-key chords (200 pairs = 400 notes)
        for phase in ("singles", "chords"):
            p_idx = PHASES.index(phase)
            kc_e, dn_e, t_e, _, _, _ = load_lane_stream(seed, phase)
            srow[phase] = {}
            for arm in ("initial", "trained", "visual_off"):
                downs_k = []
                kc_hzs, m20_hzs, dn_hzs = [], [], []
                for k in range(4):
                    wp, wn = (None, None) if arm == "initial" else w_singles[k]
                    r = run_full_spiking_episode(
                        kc_e, dn_e, t_e[k],
                        rng_seed=seed * 100 + 10 * p_idx + k,
                        rate=0.0, init_pos=wp, init_neg=wn, cfg=cfg,
                        visual_off=(arm == "visual_off"),
                    )
                    downs_k.append(r["down"])
                    kc_hzs.append(r["kc_hz"])
                    m20_hzs.append(r["mbon20_hz"])
                    dn_hzs.append(r["dnp42_hz"])
                rates = dict(
                    kc_hz=float(np.mean(kc_hzs)),
                    mbon20_hz=float(np.mean(m20_hzs)),
                    dnp42_hz=float(np.mean(dn_hzs)),
                )
                srow[phase][arm] = score_four_keys(seed, phase, downs_k, t_e, meta_rates=rates)
                if arm == "trained":
                    srow[phase]["rotated"] = score_four_keys(seed, phase, downs_k, t_e, rotate=True, meta_rates=rates)

        # 3) Stage 10 sequence practice (128 bars = 800 notes including chords/bursts, inheriting singles weights)
        kc_pr, dn_pr, t_pr, _, _, _ = load_lane_stream(seed, "practice")
        w_practiced = []
        for k in range(4):
            res = run_full_spiking_episode(
                kc_pr, dn_pr, t_pr[k],
                rng_seed=seed * 100 + 30 + k,
                rate=cfg["rate"],
                init_pos=w_singles[k][0],
                init_neg=w_singles[k][1],
                cfg=cfg,
            )
            w_practiced.append((res["w_pos"], res["w_neg"]))

        # 4) Stage 10 held-out 32-bar song evaluation (212 taps across 184 onsets, 28 two-note chords)
        kc_sg, dn_sg, t_sg, _, _, _ = load_lane_stream(seed, "song")
        srow["song"] = {}
        song_vid_arms = {}
        for arm in ("initial", "inherited", "trained", "visual_off"):
            downs_k = []
            logs_k = []
            kc_hzs, m20_hzs, dn_hzs = [], [], []
            for k in range(4):
                if arm == "initial":
                    wp, wn = None, None
                elif arm == "inherited":
                    wp, wn = w_singles[k]
                else:
                    wp, wn = w_practiced[k]
                r = run_full_spiking_episode(
                    kc_sg, dn_sg, t_sg[k],
                    rng_seed=seed * 100 + 40 + k,
                    rate=0.0, init_pos=wp, init_neg=wn, cfg=cfg,
                    visual_off=(arm == "visual_off"),
                )
                downs_k.append(r["down"])
                logs_k.append(r)
                kc_hzs.append(r["kc_hz"])
                m20_hzs.append(r["mbon20_hz"])
                dn_hzs.append(r["dnp42_hz"])
            rates = dict(
                kc_hz=float(np.mean(kc_hzs)),
                mbon20_hz=float(np.mean(m20_hzs)),
                dnp42_hz=float(np.mean(dn_hzs)),
            )
            srow["song"][arm] = score_four_keys(seed, "song", downs_k, t_sg, meta_rates=rates)
            if arm == "trained":
                srow["song"]["rotated"] = score_four_keys(seed, "song", downs_k, t_sg, rotate=True, meta_rates=rates)
            if seed == seeds[0] and arm in ("initial", "trained"):
                song_vid_arms[arm] = logs_k
        if seed == seeds[0]:
            video_logs = song_vid_arms

        summary["per_seed"][str(seed)] = srow
        print(
            f"Seed {seed}: singles acc={srow['singles']['trained']['lazer_acc']*100:.1f}% "
            f"(exact={srow['singles']['trained']['exact_keys']*100:.1f}% vs rot={srow['singles']['rotated']['exact_keys']*100:.1f}%) | "
            f"chords dual_fg={srow['chords']['trained']['chord_all_fg_count']}/{srow['chords']['trained']['chords']} "
            f"(exact={srow['chords']['trained']['chord_exact_keys']*100:.1f}%) | "
            f"song acc={srow['song']['trained']['lazer_acc']*100:.1f}% "
            f"(chords_fg={srow['song']['trained']['chord_all_fg_count']}/{srow['song']['trained']['chords']})",
            flush=True,
        )

    # Aggregate cohort means
    agg = {}
    for phase, arms in (
        ("singles", ("initial", "trained", "rotated", "visual_off")),
        ("chords", ("initial", "trained", "rotated", "visual_off")),
        ("song", ("initial", "inherited", "trained", "rotated", "visual_off")),
    ):
        agg[phase] = {}
        for arm in arms:
            rows = [summary["per_seed"][str(s)][phase][arm] for s in seeds]
            ch_tot = int(sum(r["chords"] for r in rows))
            ch_fg_tot = int(sum(r["chord_all_fg_count"] for r in rows))
            ch_ex_tot = int(sum(r["chord_exact_count"] for r in rows))
            agg[phase][arm] = dict(
                lazer_acc=float(np.mean([r["lazer_acc"] for r in rows])),
                exact_keys=float(np.mean([r["exact_keys"] for r in rows])),
                all_first_great=float(np.mean([r["all_first_great"] for r in rows])),
                first_great_per_note=float(np.mean([r["first_great_per_note"] for r in rows])),
                first_hit_per_note=float(np.mean([r["first_hit_per_note"] for r in rows])),
                utility=float(np.mean([r["utility"] for r in rows])),
                excess_per_note=float(np.mean([r["excess_per_note"] for r in rows])),
                total_downs=float(np.mean([r["total_downs"] for r in rows])),
                chords_total=ch_tot,
                chord_all_fg_total=ch_fg_tot,
                chord_exact_total=ch_ex_tot,
                chord_all_first_great=float(ch_fg_tot / ch_tot) if ch_tot else None,
                chord_exact_keys=float(ch_ex_tot / ch_tot) if ch_tot else None,
            )
    summary["means"] = agg

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "bio-lanes-001 summary mismatch"
        return summary

    vid_meta = render_song_video(out, seeds[0], video_logs)
    write(out / "study.json", dict(
        name="bio-lanes-001",
        seeds=list(seeds),
        keys=list(KEYS),
        phases=list(PHASES),
        config=cfg,
        video=vid_meta,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    s = run_study(verify="--verify" in sys.argv)
    print(json.dumps(s["means"], indent=2))

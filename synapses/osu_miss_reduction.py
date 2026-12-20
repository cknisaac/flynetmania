"""Phase 2 Miss-Rate Reduction Campaign on User's 7 Real `.osu` Maps at `S = 28` (`osu-miss-reduction-001`).

100% biologically grounded upgrade over `osu-user-pool-champion-001` (`28.23% / 12.21%`,
`9,773` misses) using `Level5V2CudaSRAM` (`synapses/level5_v2_cuda_sram.py`) across all 7
cached `S = 28.0` `FlyVis + tonic4` streams:
  1. **Step 2A (Un-starve `L1/D/DN0` & `L2/K/DN3`)**: Calibrate `dn4_scales` to match the
     true per-lane optical contrast of `FlyVis` (`[0.00040, 0.0038, 0.0085, 0.00060]`),
     sharpen `dn4_own_mix` (`0.92 -> 0.98`), and raise `g_vis_dn_ns` (`0.58 -> 1.05`) &
     `g_vpn_dn_drive_ns` (`1.35 -> 1.60`) while keeping resting blank & steady-stripe
     inhibition intact.
  2. **Step 2B (Cut `< 220 ms` Fast-Burst Dead-Time)**: Accelerate physiological VPN onset
     adaptation recovery (`tau_vpn_ad_s: 0.10 -> 0.045`, `g_vpn_ad: 1.15 -> 0.90`,
     `dg_vpn_sfa_ns: 0.55 -> 0.30`) and reduce DN AHP (`dg_ahp_dn_ns: 0.65 -> 0.45`,
     keeping `ref_steps = 10` for 19/19 gate compliance).
  3. **Step 2C (Full-Length `LC10 -> DN` Long Note Holds)**: Calibrate `g_lc10_dn_ns`
     (`5.5 -> 12.0`), `g_lc10_vnc_sustain` (`0.035 -> 0.12`), and `tonic_hold_thresh`
     (`0.29 -> 0.24`), strictly gated on `pressed[k] == 1`.
  4. **Step 2D (Parallel GPU Biological Training Sweep & Full Audit)**: Trains 8 spaced
     biological schedules simultaneously via `Level5V2CudaSRAM` (`chunk_frames=1000`,
     `max_chunk_replay_s < 0.5 s`), verifies `19/19` biophysical gates + `champion_tonic_gate`
     + CPU-GPU parity, evaluates all 7 maps, evaluates untouched `unseen_human_pick.osu`
     strictly ONCE at the end, and runs `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replays.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from behavior.screens import sha, write
from .coba_spiking_vpn import E_EXC_MV, E_K_MV
from .level5_spiking_dan_no import DAN_NPZ
from .level5_unified_bio import CONNECTOME_NPZ
from .level5_v2_accuracy_push import CHAMPION_V2_CFG
from .level5_v2_cuda_sram import Level5V2CudaSRAM
from .level5_v2_fast_engine import prepare_fast_connectomes, run_v2_fast_cpu
from .level5_v2_spaced_training import (
    load_trained_weights_npz,
    rest_consolidation_step,
    save_trained_weights_npz,
)
from .level5_v2_unified import CX_CONNECTOME_NPZ, load_v2_connectomes, verify_all_v2_gates
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import (
    CONNECTOME_NPZ as MANC_CONNECTOME_NPZ,
    MANC_VNC_PARAMS,
    compute_selective_ensemble_readout,
    load_manc_v12_connectome,
)
from .osu_mania_fly_arena import (
    KEY_LABELS,
    LANE_NAMES,
    LANE_TO_KEY,
    OD9_UTILITY_6,
    OD9_WINDOWS,
    OD9_WINDOWS_5,
    OsuChart,
    parse_osu_4k,
    score_osu_4k,
    scroll_speed_geometry,
    synthesize_chart_audio_1ms,
)
from .osu_user_pool_champion import (
    LN_FOCUS_SLUGS,
    MANC_REPLAY_SLUGS,
    REST_STD,
    STAGE1_U6,
    STAGE1_W5,
    STAGE2_U6,
    STAGE2_W5,
    STAGE3_U6,
    STAGE3_W5,
    WEIGHTS_OUT_NPZ as CHAMPION_POOL_WEIGHTS_NPZ,
    build_champion_pool_cfg,
    load_cached_s28_stream,
    load_user_pool_cached,
    verify_champion_tonic_gates,
)
from .osu_user_pool_trainer import (
    MULTISCALE_WEIGHTS_NPZ,
    POOL_DIR,
    SCROLL_SPEED,
    STREAMS_S28_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
)


# ---------------------------------------------------------------------------
# Constants, Locked MISS_REDUCED_CFG & 8-Arm Biological Training Schedules
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/osu-miss-reduction-001")
WEIGHTS_OUT_NPZ = OUT_DIR / "miss_reduced_s28_weights.npz"
BASELINE_SUMMARY_JSON = Path("results/osu-user-pool-champion-001/summary.json")

MISS_REDUCED_PATCH: dict = {
    # Step 2A: Un-starve L1 (k0/D/DN0) & L2 (k3/K/DN3) via FlyVis contrast calibration
    "dn4_scales": [0.00040, 0.0038, 0.0085, 0.00060],
    "dn4_own_mix": 0.98,
    "g_vis_dn_ns": 1.05,
    "g_vpn_dn_drive_ns": 1.60,
    # Step 2B: Cut <220 ms fast-burst dead-time while preserving 19/19 gates
    "g_vpn_ad": 0.90,
    "tau_vpn_ad_s": 0.045,
    "dg_vpn_sfa_ns": 0.30,
    "dg_ahp_dn_ns": 0.45,
    "ref_steps": 10,
    # Step 2C: Full-length LC10 -> DN Long Note holds (gated on pressed[k] == 1)
    "g_lc10_dn_ns": 12.0,
    "g_lc10_vnc_sustain": 0.12,
    "tonic_hold_thresh": 0.24,
}


def build_miss_reduced_cfg(**overrides) -> dict:
    """Build `MISS_REDUCED_CFG` on top of `CHAMPION_V2_CFG` + `tonic4`."""
    cfg = build_champion_pool_cfg(**MISS_REDUCED_PATCH)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


MISS_REDUCED_CFG: dict = build_miss_reduced_cfg()


def _make_pass(
    p_num: int,
    stage: str,
    windows_5: tuple[float, ...],
    utility_6: tuple[float, ...],
    rate: float,
    omission_drive: float,
    miss_drive: float,
    slugs: tuple[str, ...] | None = None,
) -> dict:
    return {
        "pass": p_num,
        "stage": stage,
        "windows_5": windows_5,
        "utility_6": utility_6,
        "rate": float(rate),
        "omission_drive": float(omission_drive),
        "miss_drive": float(miss_drive),
        "slugs": list(slugs) if slugs is not None else None,
        "rest": dict(REST_STD),
    }


HARD_AND_LN_SLUGS: tuple[str, ...] = (
    "03_aiae_hd",
    "04_cc_omega",
    "05_fd_another",
    "06_cc_insane",
    "07_planet_shaper",
)

ARM_SPECS: list[dict] = [
    {
        "name": "missred_6pass_gentle_multi",
        "label": "Miss-Reduced 6-Pass Gentle PPL1 (from multiscale_fly_weights)",
        "init_weights": "multiscale",
        "cfg_overrides": {},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.12),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.22, 0.14),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.24, 0.15),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.26, 0.16),
            _make_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.28, 0.16),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.5, 0.28, 0.16),
        ],
    },
    {
        "name": "missred_6pass_gentle_champ",
        "label": "Miss-Reduced 6-Pass Gentle PPL1 (from champion_pool_s28_weights)",
        "init_weights": "champion_pool",
        "cfg_overrides": {},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.0, 0.20, 0.12),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.22, 0.14),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.24, 0.15),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.26, 0.16),
            _make_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.5, 0.28, 0.16),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.5, 0.28, 0.16),
        ],
    },
    {
        "name": "missred_6pass_lowom_multi",
        "label": "Miss-Reduced 6-Pass Low-Omission Hit-First (from multiscale)",
        "init_weights": "multiscale",
        "cfg_overrides": {"homeo_rate": 0.0014, "ltm_anchor_rate": 0.030},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 10.0, 0.14, 0.10),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.0, 0.16, 0.11),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 6.0, 0.18, 0.12),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.5, 0.20, 0.13),
            _make_pass(5, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.8, 0.22, 0.14),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.6, 0.22, 0.14),
        ],
    },
    {
        "name": "missred_8pass_gentle_multi",
        "label": "Miss-Reduced 8-Pass Progressive Gentle PPL1 (from multiscale)",
        "init_weights": "multiscale",
        "cfg_overrides": {"homeo_rate": 0.0015},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.5, 0.18, 0.10),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.0, 0.19, 0.11),
            _make_pass(3, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.5, 0.20, 0.12),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.0, 0.22, 0.14),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.0, 0.24, 0.15),
            _make_pass(6, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.0, 0.25, 0.15),
            _make_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.26, 0.16),
            _make_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.26, 0.16),
        ],
    },
    {
        "name": "missred_8pass_lowom_multi",
        "label": "Miss-Reduced 8-Pass Low-Omission & Slow-Homeo (from multiscale)",
        "init_weights": "multiscale",
        "cfg_overrides": {"homeo_rate": 0.0012, "ltm_anchor_rate": 0.025},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 10.0, 0.14, 0.08),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.5, 0.15, 0.09),
            _make_pass(3, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.16, 0.10),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.18, 0.11),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.2, 0.20, 0.12),
            _make_pass(6, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.0, 0.21, 0.13),
            _make_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.0, 0.22, 0.14),
            _make_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.22, 0.14),
        ],
    },
    {
        "name": "missred_8pass_hardfocus_multi",
        "label": "Miss-Reduced 8-Pass with Hard/LN Focus Passes (from multiscale)",
        "init_weights": "multiscale",
        "cfg_overrides": {"homeo_rate": 0.0015},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.5, 0.18, 0.10),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.5, 0.20, 0.12),
            _make_pass(3, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.5, 0.22, 0.14),
            _make_pass(4, "stage2_hard_ln_focus", STAGE2_W5, STAGE2_U6, 4.5, 0.22, 0.14, slugs=HARD_AND_LN_SLUGS),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.5, 0.24, 0.15),
            _make_pass(6, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 2.4, 0.25, 0.15),
            _make_pass(7, "stage3_ln_focus", STAGE3_W5, STAGE3_U6, 1.8, 0.25, 0.15, slugs=LN_FOCUS_SLUGS),
            _make_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.2, 0.26, 0.16),
        ],
    },
    {
        "name": "missred_8pass_lowom_champ",
        "label": "Miss-Reduced 8-Pass Low-Omission Progressive (from champion_pool)",
        "init_weights": "champion_pool",
        "cfg_overrides": {"homeo_rate": 0.0013, "ltm_anchor_rate": 0.028},
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.5, 0.15, 0.09),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 7.0, 0.16, 0.10),
            _make_pass(3, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 5.5, 0.18, 0.11),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 4.5, 0.20, 0.12),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.5, 0.21, 0.13),
            _make_pass(6, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.5, 0.22, 0.14),
            _make_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.8, 0.23, 0.14),
            _make_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.0, 0.23, 0.14),
        ],
    },
    {
        "name": "missred_8pass_aud_gentle_multi",
        "label": "Miss-Reduced 8-Pass Mild Audio Boost + Gentle PPL1 (from multiscale)",
        "init_weights": "multiscale",
        "cfg_overrides": {
            "homeo_rate": 0.0014,
            "aud_syn_scale": 0.21,
            "g_aud_mbon_exc_ns": 0.85,
            "g_aud_mbon_inh_ns": 0.85 * (3.73 / 2.80),
        },
        "schedule": [
            _make_pass(1, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 9.5, 0.16, 0.10),
            _make_pass(2, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 8.0, 0.18, 0.11),
            _make_pass(3, "stage1_hit_first", STAGE1_W5, STAGE1_U6, 6.5, 0.19, 0.12),
            _make_pass(4, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 5.0, 0.21, 0.13),
            _make_pass(5, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 3.8, 0.22, 0.14),
            _make_pass(6, "stage2_tighten_timing", STAGE2_W5, STAGE2_U6, 2.8, 0.23, 0.15),
            _make_pass(7, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.8, 0.24, 0.15),
            _make_pass(8, "stage3_od9_polish", STAGE3_W5, STAGE3_U6, 1.1, 0.24, 0.15),
        ],
    },
]


# ---------------------------------------------------------------------------
# 1. Exact Per-Lane, Fast-vs-Slow & Chord Diagnostics
# ---------------------------------------------------------------------------

def compute_lane_and_timing_breakdown(
    chart: OsuChart,
    downs_per_key,
    *,
    lead_in_ms: int = 0,
) -> dict:
    """Compute exact OD9 note-head hit rates by lane L0..L3, singles vs chords, and <220ms vs >=220ms."""
    raw_d = [np.asarray(d, dtype=np.float64) - float(lead_in_ms) for d in downs_per_key]

    onset_groups: dict[int, set[int]] = {}
    notes_by_key: list[list] = [[] for _ in range(4)]
    for note in chart.notes:
        notes_by_key[note.key].append(note)
        onset_groups.setdefault(int(round(note.start_ms)), set()).add(note.key)

    key_stats: dict[int, dict[str, int]] = {
        k: dict(
            notes=0, hits=0, downs=len(raw_d[k]),
            singles=0, single_hits=0,
            chords=0, chord_hits=0,
            fast_lt220=0, fast_hits=0,
            slow_ge220=0, slow_hits=0,
        )
        for k in range(4)
    }

    for k in range(4):
        kn = notes_by_key[k]
        dk = raw_d[k]
        d_ptr = 0
        for ni, note in enumerate(kn):
            t_s = note.start_ms
            while d_ptr < len(dk) and dk[d_ptr] < t_s - OD9_WINDOWS[5]:
                d_ptr += 1

            matched_idx = -1
            if d_ptr < len(dk) and dk[d_ptr] <= t_s + OD9_WINDOWS[4]:
                if ni + 1 < len(kn):
                    t_next = kn[ni + 1].start_ms
                    if (
                        (t_next - t_s) < 250.0
                        and dk[d_ptr] > 0.5 * (t_s + t_next)
                        and abs(dk[d_ptr] - t_next) < abs(dk[d_ptr] - t_s)
                    ):
                        matched_idx = -1
                    else:
                        matched_idx = d_ptr
                        d_ptr += 1
                else:
                    matched_idx = d_ptr
                    d_ptr += 1

            hit = 1 if matched_idx >= 0 else 0
            st = key_stats[k]
            st["notes"] += 1
            st["hits"] += hit

            is_chord = len(onset_groups[int(round(t_s))]) >= 2
            if is_chord:
                st["chords"] += 1
                st["chord_hits"] += hit
            else:
                st["singles"] += 1
                st["single_hits"] += hit

            isi = (t_s - kn[ni - 1].start_ms) if ni > 0 else 1000.0
            if isi < 220.0:
                st["fast_lt220"] += 1
                st["fast_hits"] += hit
            else:
                st["slow_ge220"] += 1
                st["slow_hits"] += hit

    per_lane = {}
    for L in range(4):
        k = LANE_TO_KEY[L]
        st = key_stats[k]
        per_lane[f"L{L}"] = dict(
            lane=L,
            lane_name=LANE_NAMES[L],
            key=k,
            key_label=KEY_LABELS[k],
            notes=st["notes"],
            hits=st["hits"],
            downs=st["downs"],
            hit_rate=round(st["hits"] / max(st["notes"], 1), 6),
        )

    tot_s = sum(key_stats[k]["singles"] for k in range(4))
    hit_s = sum(key_stats[k]["single_hits"] for k in range(4))
    tot_c = sum(key_stats[k]["chords"] for k in range(4))
    hit_c = sum(key_stats[k]["chord_hits"] for k in range(4))
    tot_f = sum(key_stats[k]["fast_lt220"] for k in range(4))
    hit_f = sum(key_stats[k]["fast_hits"] for k in range(4))
    tot_w = sum(key_stats[k]["slow_ge220"] for k in range(4))
    hit_w = sum(key_stats[k]["slow_hits"] for k in range(4))

    return dict(
        per_lane=per_lane,
        singles_notes=tot_s,
        singles_hits=hit_s,
        singles_hit_rate=round(hit_s / max(tot_s, 1), 6) if tot_s > 0 else None,
        chord_notes=tot_c,
        chord_hits=hit_c,
        chord_hit_rate=round(hit_c / max(tot_c, 1), 6) if tot_c > 0 else None,
        fast_lt220_notes=tot_f,
        fast_lt220_hits=hit_f,
        fast_lt220_hit_rate=round(hit_f / max(tot_f, 1), 6) if tot_f > 0 else None,
        slow_ge220_notes=tot_w,
        slow_ge220_hits=hit_w,
        slow_ge220_hit_rate=round(hit_w / max(tot_w, 1), 6) if tot_w > 0 else None,
    )


def _score_episode_full(
    chart: OsuChart,
    res: dict,
    lead_in_ms: int,
    *,
    include_rotated: bool = True,
) -> dict:
    meta = dict(
        brain_wall_s=res["wall_s"],
        kcgd_hz=round(res["kcgd_hz"], 3),
        kcabp_hz=round(res["kcabp_hz"], 3),
        aud_hz=round(res["aud_hz"], 3),
        dn_hz=[round(float(x), 3) for x in res["dn_hz"]],
        v_min_mv=round(res["v_min_mv"], 3),
        v_max_mv=round(res["v_max_mv"], 3),
    )
    sc_tr = score_osu_4k(chart, res["downs"], res["ups"], lead_in_ms=lead_in_ms, meta_rates=meta)
    sc_tr["breakdown"] = compute_lane_and_timing_breakdown(chart, res["downs"], lead_in_ms=lead_in_ms)
    sc_tr["downs_per_note"] = round(sc_tr["total_downs"] / max(len(chart.notes), 1), 5)
    out = dict(trained=sc_tr)
    if include_rotated:
        out["rotated"] = score_osu_4k(
            chart, res["downs"], res["ups"], lead_in_ms=lead_in_ms, rotate=True, meta_rates=meta
        )
    return out


def _mean_metric(rows: list[dict], arm: str, key: str) -> float | None:
    vals = [r[arm][key] for r in rows if r[arm].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _summarize_pool_evals(evals: list[dict]) -> dict:
    j_sum = np.zeros(6, dtype=np.int64)
    lane_notes = np.zeros(4, dtype=np.int64)
    lane_hits = np.zeros(4, dtype=np.int64)
    tot_s = hit_s = tot_c = hit_c = tot_f = hit_f = tot_w = hit_w = 0
    tot_downs = tot_notes = 0

    for r in evals:
        tr = r["trained"]
        j_sum += np.asarray(tr["judgment_counts"], dtype=np.int64)
        tot_downs += int(tr["total_downs"])
        tot_notes += int(tr["notes"])
        bd = tr["breakdown"]
        for L in range(4):
            pl = bd["per_lane"][f"L{L}"]
            lane_notes[L] += int(pl["notes"])
            lane_hits[L] += int(pl["hits"])
        tot_s += int(bd["singles_notes"]); hit_s += int(bd["singles_hits"])
        tot_c += int(bd["chord_notes"]); hit_c += int(bd["chord_hits"])
        tot_f += int(bd["fast_lt220_notes"]); hit_f += int(bd["fast_lt220_hits"])
        tot_w += int(bd["slow_ge220_notes"]); hit_w += int(bd["slow_ge220_hits"])

    tot_judged = max(int(j_sum.sum()), 1)
    return dict(
        combined_lazer_acc=_mean_metric(evals, "trained", "combined_lazer_acc"),
        exact_keys=_mean_metric(evals, "trained", "exact_keys"),
        tap_lazer_acc=_mean_metric(evals, "trained", "tap_lazer_acc"),
        ln_head_acc=_mean_metric(evals, "trained", "ln_head_acc"),
        ln_tail_acc=_mean_metric(evals, "trained", "ln_tail_acc"),
        ln_hold_coverage=_mean_metric(evals, "trained", "ln_hold_coverage"),
        excess_per_note=_mean_metric(evals, "trained", "excess_per_note"),
        downs_per_note=round(tot_downs / max(tot_notes, 1), 5),
        total_downs=int(tot_downs),
        total_notes=int(tot_notes),
        total_misses=int(j_sum[5]),
        miss_rate=round(float(j_sum[5]) / tot_judged, 6),
        judgment_counts=j_sum.tolist(),
        per_lane_hit_rate={
            f"L{L}": round(float(lane_hits[L]) / max(int(lane_notes[L]), 1), 6)
            for L in range(4)
        },
        singles_hit_rate=round(hit_s / max(tot_s, 1), 6),
        chord_hit_rate=round(hit_c / max(tot_c, 1), 6),
        fast_lt220_hit_rate=round(hit_f / max(tot_f, 1), 6),
        slow_ge220_hit_rate=round(hit_w / max(tot_w, 1), 6),
        rotated_lazer_acc=_mean_metric(evals, "rotated", "combined_lazer_acc"),
        rotated_exact_keys=_mean_metric(evals, "rotated", "exact_keys"),
    )


# ---------------------------------------------------------------------------
# 2. Gate Verification, CPU-GPU Parity & MANC 3D Replay
# ---------------------------------------------------------------------------

def verify_miss_reduced_gates_and_parity(
    *,
    conns=None,
    fconn: dict | None = None,
    init_state=None,
    cfg: dict | None = None,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
) -> dict:
    """Verify 19/19 biophysical gates, tonic4 gate, and CUDA SRAM vs fast CPU parity."""
    if conns is None:
        conns = load_v2_connectomes()
    if fconn is None:
        fconn = prepare_fast_connectomes(conns)
    if init_state is None:
        init_state = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=7201)
    if cfg is None:
        cfg = MISS_REDUCED_CFG

    g19 = verify_all_v2_gates(conns, cfg)

    ch_om = parse_osu_4k(pool_dir / "04_cc_omega.osu")
    enc_om = load_cached_s28_stream(ch_om, "04_cc_omega_s28", streams_dir=streams_dir, verify_sha=False)
    ch_ai = parse_osu_4k(pool_dir / "01_aiae_nm.osu")
    enc_ai = load_cached_s28_stream(ch_ai, "01_aiae_nm_s28", streams_dir=streams_dir, verify_sha=False)

    tonic_gate = verify_champion_tonic_gates(
        connectomes=conns,
        fast_conn=fconn,
        init_state=init_state,
        cfg=cfg,
        omega_chart=ch_om,
        omega_enc=enc_om,
    )

    # CUDA SRAM vs fast CPU parity on 01_aiae_nm & 04_cc_omega
    gpu2 = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    eps = []
    cpu_accs = {}
    for slug, ch, enc in (("01_aiae_nm", ch_ai, enc_ai), ("04_cc_omega", ch_om, enc_om)):
        dur_ms = int(enc["frames"]) * 5
        lead = int(enc["lead_in_ms"])
        aud = synthesize_chart_audio_1ms(ch, dur_ms, lead_in_ms=lead, seed=8200).astype(np.float32)
        rc = run_v2_fast_cpu(
            enc["kc_l"], enc["kc_r"], enc["dn4"], enc["targets_per_key"],
            seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
            connectomes=conns, fast_conn=fconn, aud_band=aud,
            tonic4=enc["tonic4"], ln_intervals_per_key=enc["ln_intervals_per_key"], kc_substeps_per_ms=1,
        )
        sc = score_osu_4k(ch, rc["downs"], rc["ups"], lead_in_ms=lead)
        cpu_accs[slug] = float(sc["combined_lazer_acc"])
        eps.append(dict(
            kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=enc["dn4"], tonic4=enc["tonic4"],
            targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
            aud_band=aud, seed=8200, rng_seed=8200, training=False, init_state=init_state, cfg=cfg,
        ))
    rg = gpu2.run_batch(eps)
    parity = {}
    for (slug, ch, enc), r in zip((("01_aiae_nm", ch_ai, enc_ai), ("04_cc_omega", ch_om, enc_om)), rg):
        sg = score_osu_4k(ch, r["downs"], r["ups"], lead_in_ms=int(enc["lead_in_ms"]))
        g_acc = float(sg["combined_lazer_acc"])
        c_acc = cpu_accs[slug]
        parity[slug] = dict(
            cpu_acc=round(c_acc, 6),
            cuda_sram_acc=round(g_acc, 6),
            abs_diff=round(abs(c_acc - g_acc), 6),
        )

    parity_ok = all(v["abs_diff"] < 0.03 for v in parity.values())
    return dict(
        all_19_gates_passed=bool(g19["all_gates_passed"]),
        gates_19=g19["gates"],
        v2_coupled_zero_spontaneous=g19["details"]["v2_coupled_zero_spontaneous"],
        tonic_gate=tonic_gate,
        cuda_vs_cpu_parity=parity,
        parity_ok=parity_ok,
        passed=bool(g19["all_gates_passed"] and tonic_gate["passed"] and parity_ok),
    )


def _worker_manc_3d_replay(task: tuple[str, tuple[np.ndarray, ...], dict, str, str]) -> tuple[str, dict]:
    """Run `MANC v1.2.3` (`1,394` neurons) + 3D MuJoCo replay on one map on CPU."""
    slug, state, cfg, pool_dir_s, streams_dir_s = task
    conns = load_v2_connectomes()
    fconn = prepare_fast_connectomes(conns)
    mconn = load_manc_v12_connectome(MANC_CONNECTOME_NPZ)
    ro_sel, _ = compute_selective_ensemble_readout(mconn, MANC_VNC_PARAMS)

    fname = dict((s, fn) for s, fn, _ in USER_POOL_MAPS)[slug]
    chart = parse_osu_4k(Path(pool_dir_s) / fname)
    enc = load_cached_s28_stream(chart, f"{slug}_s28", streams_dir=Path(streams_dir_s), verify_sha=False)
    r_seed = 8500 + sum(ord(c) for c in slug) % 100

    res_1d = run_v2_fast_cpu(
        enc["kc_l"], enc["kc_r"], enc["dn4"], enc["targets_per_key"],
        seed=r_seed, rng_seed=r_seed, training=False, init_state=state, cfg=cfg,
        connectomes=conns, fast_conn=fconn,
        tonic4=enc["tonic4"], ln_intervals_per_key=enc["ln_intervals_per_key"],
        kc_substeps_per_ms=1, record_dn=True,
    )
    dn_1ms = res_1d["dn_spikes_1ms"]
    n_frames = len(dn_1ms) // 5
    body = MancEmbodiedBody(conn=mconn, mode="tethered", readout_w=ro_sel)
    t0 = time.perf_counter()
    for f in range(n_frames):
        body.step_5ms(dn_1ms[f * 5 : (f + 1) * 5])
    m_wall = round(time.perf_counter() - t0, 3)
    m_res = body.get_metrics()

    lead = int(enc["lead_in_ms"])
    meta = dict(
        brain_wall_s=res_1d["wall_s"],
        manc_wall_s=m_wall,
        ms_per_sim_s=round((m_wall * 1000.0) / max(n_frames * 0.005, 1e-6), 2),
        peak_contact_n=round(float(np.max(m_res["peak_contact_n"])), 3),
        peak_contact_n_per_leg=[round(float(x), 3) for x in m_res["peak_contact_n"]],
        max_abs_pitch_deg=float(m_res["max_abs_pitch_deg"]),
        max_abs_roll_deg=float(m_res["max_abs_roll_deg"]),
    )
    return slug, dict(
        trained=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, meta_rates=meta),
        ref_1d=score_osu_4k(chart, res_1d["downs"], res_1d["ups"], lead_in_ms=lead, meta_rates=meta),
        rotated=score_osu_4k(chart, m_res["downs"], m_res["ups"], lead_in_ms=lead, rotate=True, meta_rates=meta),
    )


# ---------------------------------------------------------------------------
# 3. GPU Batched Evaluation & Parallel 8-Arm Biological Training Study
# ---------------------------------------------------------------------------

def _eval_states_across_pool_gpu(
    pool_items: list[tuple[str, float, OsuChart, dict]],
    states: list,
    cfgs: list[dict],
    eval_aud: dict[str, np.ndarray],
    gpu_cache: dict[int, Level5V2CudaSRAM],
    conns,
    fconn: dict,
    *,
    visual_off: bool = False,
) -> list[list[dict]]:
    """Evaluate `len(states)` brains across all 7 pool maps on `Level5V2CudaSRAM`."""
    B = len(states)
    if B not in gpu_cache:
        gpu_cache[B] = Level5V2CudaSRAM(B, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    gpu = gpu_cache[B]

    per_arm_evals: list[list[dict]] = [[] for _ in range(B)]
    for mi, (slug, _star, chart, enc) in enumerate(pool_items):
        eps = [
            dict(
                kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=enc["dn4"], tonic4=enc["tonic4"],
                targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
                aud_band=None if visual_off else eval_aud[slug],
                seed=8200 + mi, rng_seed=8200 + mi, training=False, visual_off=visual_off,
                init_state=states[b], cfg=cfgs[b],
            )
            for b in range(B)
        ]
        res_b = gpu.run_batch(eps)
        lead = int(enc["lead_in_ms"])
        for b in range(B):
            per_arm_evals[b].append(
                _score_episode_full(chart, res_b[b], lead, include_rotated=not visual_off)
            )
    return per_arm_evals


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "—"


def render_readme(summary: dict) -> str:
    gate = summary["biophysical_gates"]
    base_mean = summary["baseline_champion_mean"]
    pre_mean = summary["pool_pre_mean"]
    post_mean = summary["pool_post_mean"]
    unseen = summary["unseen_control"]
    manc = summary["manc_3d_replays"]

    j_base = base_mean["judgment_counts"]
    j_post = post_mean["judgment_counts"]

    lines = [
        "# Phase 2 Miss-Rate Reduction (`osu-miss-reduction-001`, `S = 28`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Miss-Reduced Weights](miss_reduced_s28_weights.npz) · [Implementation](../../synapses/osu_miss_reduction.py) · [Tests](../../tests/test_osu_miss_reduction.py)",
        "",
        f"100% biologically grounded miss-rate reduction campaign on the user's 7 real 4K `.osu` maps (`1.76★` to `6.03★`, `{summary['total_notes']:,}` notes: `{summary['total_taps']:,}` taps / `{summary['total_lns']:,}` LNs, `{summary['total_judged']:,}` total judgments) at `S = {summary['scroll_speed']:.0f}` (`approach_ms = {summary['approach_ms']:.2f} ms`) using `Level5V2CudaSRAM` (`chunk_frames=1000`, `max_chunk_replay_s = {summary['max_chunk_replay_s']:.4f} s`). Zero backprop, zero lookahead, zero unseen leakage.",
        "",
        "## 1. Biophysical Integrity & `19/19` Gate Verification (`MISS_REDUCED_CFG`)",
        "",
        f"- **`verify_all_v2_gates(MISS_REDUCED_CFG)`**: **{'19/19 PASS' if gate['all_19_gates_passed'] else 'FAIL'}** (`v2_coupled_zero_spontaneous`: 1D blank=`{gate['v2_coupled_zero_spontaneous']['blank_1d_5s_downs']}`, 3D blank=`{gate['v2_coupled_zero_spontaneous']['blank_3d_5s_downs']}`, steady stripe=`{gate['v2_coupled_zero_spontaneous']['stripe_1d_steady_ge05s_downs']}`, `V in {gate['v2_coupled_zero_spontaneous']['v_bounds_mv']} mV`).",
        f"- **Tonic4 Gate**: `passed = {gate['tonic_gate']['passed']}`, `04_cc_omega` hold coverage `{gate['tonic_gate']['omega_no_tonic']['ln_hold_coverage']*100:.1f}%` -> **`{gate['tonic_gate']['omega_with_tonic']['ln_hold_coverage']*100:.1f}%`**.",
        f"- **CUDA SRAM vs Fast CPU Parity**: `01_aiae_nm` `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['01_aiae_nm']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['01_aiae_nm']['abs_diff']*100:.2f}%`); `04_cc_omega` `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cuda_sram_acc']*100:.2f}%` vs `{gate['cuda_vs_cpu_parity']['04_cc_omega']['cpu_acc']*100:.2f}%` (`|diff|={gate['cuda_vs_cpu_parity']['04_cc_omega']['abs_diff']*100:.2f}%`).",
        "",
        "### `MISS_REDUCED_CFG` Deltas vs `CHAMPION_V2_CFG + tonic4`",
        "",
        "| Parameter | Baseline (`champion-001`) | `MISS_REDUCED_CFG` | Biological Role |",
        "|---|---|---|---|",
        "| `dn4_scales` | `[0.0035, 0.0045, 0.0060, 0.0045]` | `[0.00040, 0.0038, 0.0085, 0.00060]` | Match `FlyVis` per-lane contrast (`L1/D` & `L2/K` un-starved) |",
        "| `dn4_own_mix` / `g_vis_dn_ns` / `g_vpn_dn_drive_ns` | `0.92 / 0.58 / 1.35` | `0.98 / 1.05 / 1.60` | Sharp retinotopic onset drive overcoming `M20` & `LAL/PS` inhibition |",
        "| `g_vpn_ad` / `tau_vpn_ad_s` / `dg_vpn_sfa_ns` | `1.15 / 0.10 / 0.55` | `0.90 / 0.045 / 0.30` | Faster `<220 ms` visual onset recovery with 0 steady-stripe drift |",
        "| `dg_ahp_dn_ns` / `ref_steps` | `0.65 / 10` | `0.45 / 10` | Faster DN burst recovery while preserving `19/19` COBA-2C gates |",
        "| `g_lc10_dn_ns` / `g_lc10_vnc_sustain` / `tonic_hold_thresh` | `5.5 / 0.035 / 0.29` | `12.0 / 0.12 / 0.24` | Full-length `LC10 -> DN` LN holds (strictly gated on `pressed==1`) |",
        "",
        "## 2. Before vs. After 7-Map Pool Scoreboard (`osu-user-pool-champion-001` vs `osu-miss-reduction-001`)",
        "",
        "| Metric | Baseline `champion-001` | Pre-Practice (`MISS_REDUCED_CFG`) | **Winner (`miss-reduction-001`)** | Delta vs Baseline |",
        "|---|---:|---:|---:|---:|",
        f"| **Total Misses (`of {summary['total_judged']:,}`)** | `{base_mean['total_misses']:,}` (`{base_mean['miss_rate']*100:.2f}%`) | `{pre_mean['total_misses']:,}` (`{pre_mean['miss_rate']*100:.2f}%`) | **`{post_mean['total_misses']:,}` (`{post_mean['miss_rate']*100:.2f}%`)** | **`{post_mean['total_misses'] - base_mean['total_misses']:+,}` (`{(post_mean['miss_rate'] - base_mean['miss_rate'])*100:+.2f}%`)** |",
        f"| **7-Map Mean Lazer Acc** | `{base_mean['combined_lazer_acc']*100:.2f}%` | `{pre_mean['combined_lazer_acc']*100:.2f}%` | **`{post_mean['combined_lazer_acc']*100:.2f}%`** | **`{(post_mean['combined_lazer_acc'] - base_mean['combined_lazer_acc'])*100:+.2f}%`** |",
        f"| **Exact Keys** | `{base_mean['exact_keys']*100:.2f}%` | `{pre_mean['exact_keys']*100:.2f}%` | **`{post_mean['exact_keys']*100:.2f}%`** | **`{(post_mean['exact_keys'] - base_mean['exact_keys'])*100:+.2f}%`** |",
        f"| **Tap Lazer Acc** | `{base_mean['tap_lazer_acc']*100:.2f}%` | `{pre_mean['tap_lazer_acc']*100:.2f}%` | **`{post_mean['tap_lazer_acc']*100:.2f}%`** | **`{(post_mean['tap_lazer_acc'] - base_mean['tap_lazer_acc'])*100:+.2f}%`** |",
        f"| **LN Hold Coverage** | `{base_mean['ln_hold_coverage']*100:.2f}%` | `{pre_mean['ln_hold_coverage']*100:.2f}%` | **`{post_mean['ln_hold_coverage']*100:.2f}%`** | **`{(post_mean['ln_hold_coverage'] - base_mean['ln_hold_coverage'])*100:+.2f}%`** |",
        f"| **LN Head / Tail Acc** | `{base_mean['ln_head_acc']*100:.2f}% / {base_mean['ln_tail_acc']*100:.2f}%` | `{pre_mean['ln_head_acc']*100:.2f}% / {pre_mean['ln_tail_acc']*100:.2f}%` | **`{post_mean['ln_head_acc']*100:.2f}% / {post_mean['ln_tail_acc']*100:.2f}%`** | `{(post_mean['ln_head_acc'] - base_mean['ln_head_acc'])*100:+.2f}% / {(post_mean['ln_tail_acc'] - base_mean['ln_tail_acc'])*100:+.2f}%` |",
        f"| **Fast `<220ms` / Slow `>=220ms` Hit** | `{base_mean['fast_lt220_hit_rate']*100:.2f}% / {base_mean['slow_ge220_hit_rate']*100:.2f}%` | `{pre_mean['fast_lt220_hit_rate']*100:.2f}% / {pre_mean['slow_ge220_hit_rate']*100:.2f}%` | **`{post_mean['fast_lt220_hit_rate']*100:.2f}% / {post_mean['slow_ge220_hit_rate']*100:.2f}%`** | `{(post_mean['fast_lt220_hit_rate'] - base_mean['fast_lt220_hit_rate'])*100:+.2f}% / {(post_mean['slow_ge220_hit_rate'] - base_mean['slow_ge220_hit_rate'])*100:+.2f}%` |",
        f"| **Singles / Chord-Notes Hit** | `{base_mean['singles_hit_rate']*100:.2f}% / {base_mean['chord_hit_rate']*100:.2f}%` | `{pre_mean['singles_hit_rate']*100:.2f}% / {pre_mean['chord_hit_rate']*100:.2f}%` | **`{post_mean['singles_hit_rate']*100:.2f}% / {post_mean['chord_hit_rate']*100:.2f}%`** | `{(post_mean['singles_hit_rate'] - base_mean['singles_hit_rate'])*100:+.2f}% / {(post_mean['chord_hit_rate'] - base_mean['chord_hit_rate'])*100:+.2f}%` |",
        f"| **Excess/Note (`total_downs/notes`)** | `{base_mean['excess_per_note']:.2f}` (`{base_mean['downs_per_note']:.2f}`) | `{pre_mean['excess_per_note']:.2f}` (`{pre_mean['downs_per_note']:.2f}`) | **`{post_mean['excess_per_note']:.2f}` (`{post_mean['downs_per_note']:.2f}`)** | `{post_mean['excess_per_note'] - base_mean['excess_per_note']:+.2f}` |",
        f"| **Rotated Acc / Exact** | `{base_mean['rotated_lazer_acc']*100:.2f}% / {base_mean['rotated_exact_keys']*100:.2f}%` | `{pre_mean['rotated_lazer_acc']*100:.2f}% / {pre_mean['rotated_exact_keys']*100:.2f}%` | **`{post_mean['rotated_lazer_acc']*100:.2f}% / {post_mean['rotated_exact_keys']*100:.2f}%`** | margin `{(post_mean['combined_lazer_acc'] - post_mean['rotated_lazer_acc'])*100:+.2f}%` |",
        "",
        "### Per-Lane Hit Rate Recovery (`L0..L3`) & Judgment Totals `[300+, 300, 200, 100, 50, Miss]`",
        "",
        f"- **Baseline `[300+, 300, 200, 100, 50, Miss]`**: `{j_base}`",
        f"- **Winner `[300+, 300, 200, 100, 50, Miss]`**: **`{j_post}`**",
        "",
        "| Lane (`Key`, `DN`) | Baseline Hit Rate | Pre-Practice | **Winner Hit Rate** | Delta |",
        "|---|---:|---:|---:|---:|",
        f"| `L0` (`J`, `DNa03_R`) | `{base_mean['per_lane_hit_rate']['L0']*100:.2f}%` | `{pre_mean['per_lane_hit_rate']['L0']*100:.2f}%` | **`{post_mean['per_lane_hit_rate']['L0']*100:.2f}%`** | `{(post_mean['per_lane_hit_rate']['L0'] - base_mean['per_lane_hit_rate']['L0'])*100:+.2f}%` |",
        f"| `L1` (`D`, `DNp42_L`) | `{base_mean['per_lane_hit_rate']['L1']*100:.2f}%` | `{pre_mean['per_lane_hit_rate']['L1']*100:.2f}%` | **`{post_mean['per_lane_hit_rate']['L1']*100:.2f}%`** | `{(post_mean['per_lane_hit_rate']['L1'] - base_mean['per_lane_hit_rate']['L1'])*100:+.2f}%` |",
        f"| `L2` (`K`, `DNa02_R`) | `{base_mean['per_lane_hit_rate']['L2']*100:.2f}%` | `{pre_mean['per_lane_hit_rate']['L2']*100:.2f}%` | **`{post_mean['per_lane_hit_rate']['L2']*100:.2f}%`** | `{(post_mean['per_lane_hit_rate']['L2'] - base_mean['per_lane_hit_rate']['L2'])*100:+.2f}%` |",
        f"| `L3` (`F`, `DNg13_L`) | `{base_mean['per_lane_hit_rate']['L3']*100:.2f}%` | `{pre_mean['per_lane_hit_rate']['L3']*100:.2f}%` | **`{post_mean['per_lane_hit_rate']['L3']*100:.2f}%`** | `{(post_mean['per_lane_hit_rate']['L3'] - base_mean['per_lane_hit_rate']['L3'])*100:+.2f}%` |",
        "",
        "## 3. Parallel 8-Arm Biological Training Sweep (`Level5V2CudaSRAM`)",
        "",
        "| Arm | Init | Passes | **7-Map Acc / Exact** | Tap | LN Cov | Misses (`Rate`) | `dn/n` | Rotated Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in summary["arm_sweep"]:
        pm = arm["pool_post_mean"]
        win_tag = " **[WINNER]**" if arm["name"] == summary["winning_arm"] else ""
        lines.append(
            f"| `{arm['name']}`{win_tag} | `{arm['init_weights']}` | {arm['n_passes']} ({arm['n_episodes']}) | "
            f"**{pm['combined_lazer_acc']*100:.2f}% / {pm['exact_keys']*100:.2f}%** | "
            f"{_fmt_pct(pm['tap_lazer_acc'])} | {_fmt_pct(pm['ln_hold_coverage'])} | "
            f"{pm['total_misses']:,} ({pm['miss_rate']*100:.2f}%) | {pm['downs_per_note']:.2f} | "
            f"{pm['rotated_lazer_acc']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Per-Map Breakdown (`01_aiae_nm` .. `07_planet_shaper`)",
        "",
        "| Map (`Stars`) | Base Acc / Miss | **Winner Acc / Exact** | Winner Misses | `L0 / L1 / L2 / L3` Hit % | `<220ms` / `>=220ms` | LN Cov | `dn/n` | Rotated | `visual_off` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["maps"]:
        b_tr = row["baseline"]["trained"]
        p_tr = row["post"]["trained"]
        p_rot = row["post"]["rotated"]
        p_vo = row["post"]["visual_off"]
        bd = p_tr["breakdown"]
        lstr = "/".join(f"{bd['per_lane'][f'L{L}']['hit_rate']*100:.0f}" for L in range(4))
        lines.append(
            f"| `{row['slug']}` (`{row['stars']:.2f}★`) | "
            f"{b_tr['combined_lazer_acc']*100:.2f}% / {b_tr['misses']:,} | "
            f"**{p_tr['combined_lazer_acc']*100:.2f}% / {p_tr['exact_keys']*100:.2f}%** | "
            f"{p_tr['misses']:,} | `{lstr}` | "
            f"{_fmt_pct(bd['fast_lt220_hit_rate'])} / {_fmt_pct(bd['slow_ge220_hit_rate'])} | "
            f"{_fmt_pct(p_tr['ln_hold_coverage'])} | {p_tr['downs_per_note']:.2f} | "
            f"{p_rot['combined_lazer_acc']*100:.2f}% | {p_vo['combined_lazer_acc']*100:.2f}% |"
        )

    u_tr = unseen["post"]["trained"]
    u_rot = unseen["post"]["rotated"]
    u_vo = unseen["post"]["visual_off"]
    lines.extend([
        "",
        "## 5. Held-Out Unseen Transfer (`unseen_human_pick.osu` at `S = 28`, Evaluated ONCE)",
        "",
        f"- **Baseline `champion-001` Unseen**: `34.10% / 13.17%` (`rotated = 22.12% / 5.37%`).",
        f"- **Winner Unseen Transfer**: Acc **`{u_tr['combined_lazer_acc']*100:.2f}%`**, Exact **`{u_tr['exact_keys']*100:.2f}%`**, Tap **`{_fmt_pct(u_tr['tap_lazer_acc'])}`**, LN Cov **`{_fmt_pct(u_tr['ln_hold_coverage'])}`**, Misses **`{u_tr['misses']:,}`** (`dn/n={u_tr['downs_per_note']:.2f}`, Rotated `{u_rot['combined_lazer_acc']*100:.2f}% / {u_rot['exact_keys']*100:.2f}%`, `visual_off` `{u_vo['combined_lazer_acc']*100:.2f}%`).",
        "",
        "## 6. `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo NeuroMechFly v2 Replay",
        "",
        "| Map | `MANC 3D` Acc / Exact | Rotated Acc / Exact | Tap Acc | LN Head / Tail / Cov | Misses | Peak Contact (`N`) | Speed (`ms / sim_s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slug in MANC_REPLAY_SLUGS:
        ev = manc[slug]
        tr = ev["trained"]
        ro = ev["rotated"]
        lines.append(
            f"| `{slug}` | **{tr['combined_lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{ro['combined_lazer_acc']*100:.2f}% / {ro['exact_keys']*100:.2f}% | "
            f"{_fmt_pct(tr['tap_lazer_acc'])} | "
            f"{_fmt_pct(tr['ln_head_acc'])} / {_fmt_pct(tr['ln_tail_acc'])} / {_fmt_pct(tr['ln_hold_coverage'])} | "
            f"{tr['misses']:,} | `{tr['peak_contact_n']:.2f} N` | `{tr['ms_per_sim_s']:.1f}` |"
        )

    lines.extend([
        "",
        "## 7. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.osu_miss_reduction --run-study",
        r".\.venv\Scripts\python.exe -m pytest tests/test_osu_miss_reduction.py -v",
        "```",
        "",
    ])
    return "\n".join(lines)


def _safe_git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "workspace-no-git"


def run_miss_reduction_study(
    *,
    pool_dir: Path = POOL_DIR,
    streams_dir: Path = STREAMS_S28_DIR,
    out_dir: Path = OUT_DIR,
    seed: int = 7201,
) -> dict:
    """Run full Phase 2 biological miss-reduction GPU sweep, gate audit, unseen test & MANC 3D replays."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    conns = load_v2_connectomes()
    bconn, uconn, _, _ = conns
    fconn = prepare_fast_connectomes(conns)

    print("[1/6] Loading cached S=28.0 FlyVis + tonic4 streams (zero GPU re-encode)...", flush=True)
    pool_items = load_user_pool_cached(pool_dir=pool_dir, streams_dir=streams_dir, verify_sha=True)

    st_multi = load_trained_weights_npz(MULTISCALE_WEIGHTS_NPZ, seed=seed)
    st_champ = load_trained_weights_npz(CHAMPION_POOL_WEIGHTS_NPZ, seed=seed)
    init_lookup = {"multiscale": st_multi, "champion_pool": st_champ}

    print("[2/6] Verifying 19/19 biophysical gates, tonic4 gate & CUDA-vs-CPU parity...", flush=True)
    gates_report = verify_miss_reduced_gates_and_parity(
        conns=conns, fconn=fconn, init_state=st_multi, cfg=MISS_REDUCED_CFG,
        pool_dir=pool_dir, streams_dir=streams_dir,
    )
    print(
        f"  19/19 gates={gates_report['all_19_gates_passed']} | "
        f"tonic_gate={gates_report['tonic_gate']['passed']} | "
        f"parity_ok={gates_report['parity_ok']}",
        flush=True,
    )
    if not gates_report["passed"]:
        raise RuntimeError(f"MISS_REDUCED_CFG biophysical gate/parity failure: {gates_report}")

    # Pre-synthesize deterministic train/eval audio once for all 7 pool maps
    train_aud: dict[str, np.ndarray] = {}
    eval_aud: dict[str, np.ndarray] = {}
    for mi, (slug, _star, chart, enc) in enumerate(pool_items):
        dur_ms = int(enc["frames"]) * 5
        lead = int(enc["lead_in_ms"])
        train_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=seed + mi).astype(np.float32)
        eval_aud[slug] = synthesize_chart_audio_1ms(chart, dur_ms, lead_in_ms=lead, seed=8200 + mi).astype(np.float32)

    gpu_cache: dict[int, Level5V2CudaSRAM] = {}

    print("[3/6] Evaluating baseline champion & pre-practice MISS_REDUCED_CFG baselines...", flush=True)
    baseline_summary = json.loads(BASELINE_SUMMARY_JSON.read_text(encoding="utf8"))
    base_champ_cfg = dict(baseline_summary["winning_cfg"])
    base_evals = _eval_states_across_pool_gpu(
        pool_items, [st_champ] * 1, [base_champ_cfg], eval_aud, gpu_cache, conns, fconn
    )[0]
    # Note: we evaluate all 7 maps with B=1? No, better batch 2 states (st_champ@base_cfg vs st_multi@MISS_REDUCED_CFG)!
    pre_evals = _eval_states_across_pool_gpu(
        pool_items, [st_multi], [MISS_REDUCED_CFG], eval_aud, gpu_cache, conns, fconn
    )[0]
    base_mean = _summarize_pool_evals(base_evals)
    pre_mean = _summarize_pool_evals(pre_evals)
    print(
        f"  Baseline champion (GPU): acc={base_mean['combined_lazer_acc']*100:.2f}% misses={base_mean['total_misses']:,} "
        f"L=[{base_mean['per_lane_hit_rate']['L0']*100:.1f},{base_mean['per_lane_hit_rate']['L1']*100:.1f},"
        f"{base_mean['per_lane_hit_rate']['L2']*100:.1f},{base_mean['per_lane_hit_rate']['L3']*100:.1f}]",
        flush=True,
    )
    print(
        f"  Pre-practice MISS_REDUCED: acc={pre_mean['combined_lazer_acc']*100:.2f}% misses={pre_mean['total_misses']:,} "
        f"L=[{pre_mean['per_lane_hit_rate']['L0']*100:.1f},{pre_mean['per_lane_hit_rate']['L1']*100:.1f},"
        f"{pre_mean['per_lane_hit_rate']['L2']*100:.1f},{pre_mean['per_lane_hit_rate']['L3']*100:.1f}]",
        flush=True,
    )

    print(f"[4/6] Running parallel {len(ARM_SPECS)}-arm GPU biological training sweep...", flush=True)
    t_sweep0 = time.perf_counter()
    n_arms = len(ARM_SPECS)
    arm_states = [init_lookup[a["init_weights"]] for a in ARM_SPECS]
    arm_cfgs = [build_miss_reduced_cfg(**a["cfg_overrides"]) for a in ARM_SPECS]
    arm_logs: list[list[dict]] = [[] for _ in range(n_arms)]
    arm_steps = [0 for _ in range(n_arms)]
    max_passes = max(len(a["schedule"]) for a in ARM_SPECS)
    max_chunk_replay_s = 0.0

    for p_idx in range(max_passes):
        tp0 = time.perf_counter()
        for mi, (slug, star, chart, enc) in enumerate(pool_items):
            active_idx = []
            for b, arm in enumerate(ARM_SPECS):
                if p_idx < len(arm["schedule"]):
                    s_filt = arm["schedule"][p_idx].get("slugs")
                    if s_filt is None or slug in s_filt:
                        active_idx.append(b)
            if not active_idx:
                continue

            B_act = len(active_idx)
            if B_act not in gpu_cache:
                gpu_cache[B_act] = Level5V2CudaSRAM(
                    B_act, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144
                )
            gpu = gpu_cache[B_act]

            eps = []
            cfgs_p = []
            for b in active_idx:
                arm_steps[b] += 1
                ps = ARM_SPECS[b]["schedule"][p_idx]
                cfg_p = dict(
                    arm_cfgs[b],
                    rate=float(ps["rate"]),
                    omission_drive=float(ps["omission_drive"]),
                    miss_drive=float(ps["miss_drive"]),
                )
                cfgs_p.append(cfg_p)
                eps.append(dict(
                    kc_l=enc["kc_l"], kc_r=enc["kc_r"], dn4=enc["dn4"], tonic4=enc["tonic4"],
                    targets_per_key=enc["targets_per_key"], ln_intervals_per_key=enc["ln_intervals_per_key"],
                    aud_band=train_aud[slug], seed=seed + mi,
                    rng_seed=int(seed) * 1000 + arm_steps[b] * 17,
                    training=True, init_state=arm_states[b], cfg=cfg_p,
                    shaping_windows_5=ps["windows_5"], shaping_utility_6=ps["utility_6"],
                ))
            res_b = gpu.run_batch(eps)
            max_chunk_replay_s = max(max_chunk_replay_s, max(float(r["max_chunk_replay_s"]) for r in res_b))
            lead = int(enc["lead_in_ms"])
            for loc_i, b in enumerate(active_idx):
                ps = ARM_SPECS[b]["schedule"][p_idx]
                arm_states[b] = rest_consolidation_step(
                    res_b[loc_i]["state"], bconn, uconn, cfgs_p[loc_i], is_global=False, **ps["rest"]
                )
                sc = score_osu_4k(chart, res_b[loc_i]["downs"], res_b[loc_i]["ups"], lead_in_ms=lead)
                arm_logs[b].append(dict(
                    pass_num=int(ps["pass"]),
                    stage=ps["stage"],
                    slug=slug,
                    stars=star,
                    lazer_acc=round(sc["combined_lazer_acc"], 5),
                    exact_keys=round(sc["exact_keys"], 5),
                    ln_hold_coverage=round(sc["ln_hold_coverage"], 5) if sc["ln_hold_coverage"] is not None else None,
                    misses=int(sc["misses"]),
                    downs_per_note=round(sc["total_downs"] / len(chart.notes), 4),
                    wall_s=float(res_b[loc_i]["wall_s"]),
                ))
        print(f"  Pass {p_idx + 1}/{max_passes} finished in {time.perf_counter() - tp0:.1f}s (max_replay={max_chunk_replay_s:.4f}s)", flush=True)

    sweep_wall_s = round(time.perf_counter() - t_sweep0, 2)

    # Evaluate all 8 arms across all 7 pool maps simultaneously
    post_evals_by_arm = _eval_states_across_pool_gpu(
        pool_items, arm_states, arm_cfgs, eval_aud, gpu_cache, conns, fconn
    )
    arm_summaries = [_summarize_pool_evals(evs) for evs in post_evals_by_arm]

    # Select winner strictly on 7-map pool score with anti-spam guardrail (dn/n <= 2.5 and rotated margin > 5%)
    eligible = [
        b for b, pm in enumerate(arm_summaries)
        if pm["downs_per_note"] <= 2.5 and (pm["combined_lazer_acc"] - pm["rotated_lazer_acc"]) > 0.05
    ]
    if not eligible:
        eligible = list(range(n_arms))
    win_idx = max(
        eligible,
        key=lambda b: (
            round(float(arm_summaries[b]["combined_lazer_acc"]), 6),
            -int(arm_summaries[b]["total_misses"]),
        ),
    )
    winner_spec = ARM_SPECS[win_idx]
    win_state = arm_states[win_idx]
    win_cfg = arm_cfgs[win_idx]
    win_post_evals = post_evals_by_arm[win_idx]
    win_pool_mean = arm_summaries[win_idx]
    weights_path = save_trained_weights_npz(out_dir / "miss_reduced_s28_weights.npz", {seed: win_state})

    print(
        f"  Sweep complete in {sweep_wall_s:.1f}s -> WINNER: {winner_spec['name']} | "
        f"acc={win_pool_mean['combined_lazer_acc']*100:.2f}% ex={win_pool_mean['exact_keys']*100:.2f}% "
        f"cov={win_pool_mean['ln_hold_coverage']*100:.2f}% miss={win_pool_mean['total_misses']:,} "
        f"dn/n={win_pool_mean['downs_per_note']:.2f}",
        flush=True,
    )

    print("[5/6] Running visual_off controls, ONCE-ONLY unseen evaluation & MANC v1.2.3 3D replays...", flush=True)
    vo_evals = _eval_states_across_pool_gpu(
        pool_items, [win_state], [win_cfg], eval_aud, gpu_cache, conns, fconn, visual_off=True
    )[0]

    # Strictly ONCE-ONLY evaluation of unseen_human_pick.osu on locked winner
    unseen_chart = parse_osu_4k(UNSEEN_MAP_PATH)
    unseen_enc = load_cached_s28_stream(unseen_chart, "unseen_human_pick_s28", streams_dir=streams_dir, verify_sha=True)
    u_dur = int(unseen_enc["frames"]) * 5
    u_lead = int(unseen_enc["lead_in_ms"])
    u_aud = synthesize_chart_audio_1ms(unseen_chart, u_dur, lead_in_ms=u_lead, seed=9601).astype(np.float32)

    if 2 not in gpu_cache:
        gpu_cache[2] = Level5V2CudaSRAM(2, connectomes=conns, fast_conn=fconn, chunk_frames=1000, vram_budget_mb=6144)
    u_res_pair = gpu_cache[2].run_batch([
        dict(
            kc_l=unseen_enc["kc_l"], kc_r=unseen_enc["kc_r"], dn4=unseen_enc["dn4"], tonic4=unseen_enc["tonic4"],
            targets_per_key=unseen_enc["targets_per_key"], ln_intervals_per_key=unseen_enc["ln_intervals_per_key"],
            aud_band=u_aud, seed=9601, rng_seed=9601, training=False, visual_off=False,
            init_state=win_state, cfg=win_cfg,
        ),
        dict(
            kc_l=unseen_enc["kc_l"], kc_r=unseen_enc["kc_r"], dn4=unseen_enc["dn4"], tonic4=unseen_enc["tonic4"],
            targets_per_key=unseen_enc["targets_per_key"], ln_intervals_per_key=unseen_enc["ln_intervals_per_key"],
            aud_band=None, seed=9601, rng_seed=9601, training=False, visual_off=True,
            init_state=win_state, cfg=win_cfg,
        ),
    ])
    unseen_post = _score_episode_full(unseen_chart, u_res_pair[0], u_lead, include_rotated=True)
    unseen_post["visual_off"] = _score_episode_full(unseen_chart, u_res_pair[1], u_lead, include_rotated=False)["trained"]

    # MANC v1.2.3 + 3D MuJoCo replays on 01_aiae_nm, 04_cc_omega, 05_fd_another
    manc_tasks = [
        (slug, win_state, win_cfg, str(pool_dir), str(streams_dir))
        for slug in MANC_REPLAY_SLUGS
    ]
    with ProcessPoolExecutor(max_workers=3) as pool_exec:
        manc_replays = dict(pool_exec.map(_worker_manc_3d_replay, manc_tasks))

    print("[6/6] Archiving results/osu-miss-reduction-001/...", flush=True)
    map_rows: list[dict] = []
    for mi, ((slug, star, chart, enc), b_ev, pre_ev, post_ev, vo_ev) in enumerate(
        zip(pool_items, base_evals, pre_evals, win_post_evals, vo_evals)
    ):
        post_full = dict(post_ev, visual_off=vo_ev["trained"])
        n_lns = sum(1 for n in chart.notes if n.is_ln)
        n_taps = len(chart.notes) - n_lns
        map_rows.append(dict(
            slug=slug,
            stars=star,
            title=chart.title,
            version=chart.version,
            bpm=round(chart.bpm, 2),
            duration_s=round(int(enc["frames"]) * 0.005, 2),
            frames=int(enc["frames"]),
            notes=len(chart.notes),
            taps=n_taps,
            lns=n_lns,
            baseline=b_ev,
            pre=pre_ev,
            post=post_full,
        ))

    arm_sweep_public = [
        dict(
            name=ARM_SPECS[b]["name"],
            label=ARM_SPECS[b]["label"],
            init_weights=ARM_SPECS[b]["init_weights"],
            cfg_overrides=ARM_SPECS[b]["cfg_overrides"],
            n_passes=len(ARM_SPECS[b]["schedule"]),
            n_episodes=len(arm_logs[b]),
            pool_post_mean=arm_summaries[b],
        )
        for b in range(n_arms)
    ]

    app_ms, v_px = scroll_speed_geometry(SCROLL_SPEED)
    total_judged = sum(r["post"]["trained"]["notes"] + r["post"]["trained"]["lns"] for r in map_rows)
    summary = dict(
        study="osu-miss-reduction-001",
        scroll_speed=SCROLL_SPEED,
        approach_ms=round(app_ms, 2),
        v_px_per_ms=round(v_px, 5),
        engine="Level5V2CudaSRAM",
        chunk_frames=1000,
        max_chunk_replay_s=round(max_chunk_replay_s, 4),
        kc_substeps_per_ms=1,
        miss_reduced_patch=MISS_REDUCED_PATCH,
        winning_arm=winner_spec["name"],
        winning_init_weights=winner_spec["init_weights"],
        winning_cfg=win_cfg,
        weights_npz=str(weights_path),
        weights_sha256=sha(weights_path),
        weights_bytes=int(weights_path.stat().st_size),
        sweep_wall_s=sweep_wall_s,
        total_wall_s=round(time.perf_counter() - t0, 2),
        total_frames=sum(r["frames"] for r in map_rows),
        total_chart_s=round(sum(r["duration_s"] for r in map_rows), 2),
        total_notes=sum(r["notes"] for r in map_rows),
        total_taps=sum(r["taps"] for r in map_rows),
        total_lns=sum(r["lns"] for r in map_rows),
        total_judged=int(total_judged),
        biophysical_gates=gates_report,
        baseline_champion_reported=baseline_summary["pool_post_mean"],
        baseline_champion_mean=base_mean,
        pool_pre_mean=pre_mean,
        pool_post_mean=win_pool_mean,
        arm_sweep=arm_sweep_public,
        maps=map_rows,
        winning_practice_logs=arm_logs[win_idx],
        unseen_control=dict(post=unseen_post),
        manc_3d_replays=manc_replays,
    )

    write(out_dir / "summary.json", summary)
    write(
        out_dir / "study.json",
        dict(
            name="osu-miss-reduction-001",
            git=_safe_git_rev(),
            scroll_speed=SCROLL_SPEED,
            engine="Level5V2CudaSRAM",
            chunk_frames=1000,
            max_chunk_replay_s=round(max_chunk_replay_s, 4),
            kc_substeps_per_ms=1,
            column_to_key_mapping=dict(
                lane_to_key=list(LANE_TO_KEY),
                lane_names=list(LANE_NAMES),
                key_labels=list(KEY_LABELS),
            ),
            pool_maps=[dict(slug=s, filename=f, stars=st) for s, f, st in USER_POOL_MAPS],
            miss_reduced_patch=MISS_REDUCED_PATCH,
            arm_specs=ARM_SPECS,
            winning_arm=winner_spec["name"],
            winning_cfg=win_cfg,
            connectomes=dict(
                unified_npz=str(CONNECTOME_NPZ),
                dan_npz=str(DAN_NPZ),
                cx_npz=str(CX_CONNECTOME_NPZ),
                manc_npz=str(MANC_CONNECTOME_NPZ),
            ),
            weights_npz=str(weights_path),
            weights_sha256=summary["weights_sha256"],
            wall_s=summary["total_wall_s"],
        ),
    )
    (out_dir / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Miss-Rate Reduction Study on Real `.osu` Pool (CUDA SRAM)")
    parser.add_argument("--run-study", action="store_true", help="Run 8-arm GPU sweep, 19/19 gates, unseen & MANC 3D")
    parser.add_argument("--verify-gates", action="store_true", help="Verify 19/19 biophysical gates, tonic4 & parity")
    args = parser.parse_args(argv)

    if args.verify_gates:
        rep = verify_miss_reduced_gates_and_parity()
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1

    if args.run_study:
        res = run_miss_reduction_study()
        print(
            json.dumps(
                {
                    "study": res["study"],
                    "winning_arm": res["winning_arm"],
                    "total_wall_s": res["total_wall_s"],
                    "sweep_wall_s": res["sweep_wall_s"],
                    "baseline_champion_mean": res["baseline_champion_mean"],
                    "pool_pre_mean": res["pool_pre_mean"],
                    "pool_post_mean": res["pool_post_mean"],
                    "unseen_post": {
                        "acc": res["unseen_control"]["post"]["trained"]["combined_lazer_acc"],
                        "exact": res["unseen_control"]["post"]["trained"]["exact_keys"],
                        "misses": res["unseen_control"]["post"]["trained"]["misses"],
                        "rotated_acc": res["unseen_control"]["post"]["rotated"]["combined_lazer_acc"],
                    },
                    "weights_bytes": res["weights_bytes"],
                },
                indent=2,
            )
        )
        return 0

    parser.error("Specify --run-study or --verify-gates")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

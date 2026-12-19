"""Level 2 Audio-Visual Whole-Fly Benchmark & Genuine Audio-Visual Plasticity (`level2-audiovisual-001`).

Closes the statistical power and learning gaps from `results/sensory-ladder-001`:

  Part A — 6-Seed x 3 Paired Noise Draws (= 18 Paired Replicates) Frozen Level 2 Phase Control:
    - Evaluates Dev (`7201-7203`) + Untouched OOS (`7301-7303`) on unseen 32-bar `song` in the
      full 139,248-neuron FlyWire v783 brain + compliant 3D MuJoCo legs (`B = 4 <= 6` per GPU
      batch, `shared_noise=True`, `2 Hz` endogenous noise) across:
        1. `vision_only` (no audio)
        2. `sync_audio` (strictly causal 120 BPM `jon_audio.build`, zero note leakage)
        3. `shifted_187ms` (187 ms off-grid delayed audio control)
        4. `antiphase_250ms` (250 ms exact half-beat anti-phase audio control)

  Part B — Genuine Audio-Visual Plasticity (Level 5 Clean Circuit + Level 2 139k Transplant):
    - Audits FlyWire FAFB v783 1-hop / 2-hop / 3-hop `JO-A/B -> AMMC -> WED -> MB / DN` paths.
    - Trains plastic `WED/AMMC -> 11 MBON` synapses jointly with `KCg-d -> 11 MBON` during
      128-bar `practice` using ONLY the causal 120 BPM `jon_audio.waveform` backing grid (zero
      note metadata leakage, zero supervised beat labels) under the EXACT same local
      three-factor Dop1R1/Dop1R2 learning rule (`coba_spiking_vpn.py`).
    - Evaluates the audio-visual trained fly vs vision-only trained fly on unseen `song` across
      all 6 seeds (`7201-7203` + `7301-7303`) in both Level 5 and transplanted Level 2 under:
        `av_trained_sync`, `av_trained_shifted_187ms`, `av_trained_antiphase_250ms`, `av_trained_muted`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import warnings

from numba import njit
import numpy as np
from scipy import stats as scipy_stats
from scipy.signal import butter, sosfilt
import torch

from behavior.core import UTILITY, WINDOWS, judge
from behavior.lanes import KEYS, events
from behavior.records import replay_score
from behavior.screens import sha, write
from . import embodied_fly_leg as leg, jon_audio, whole_brain_139k as wb
from .bio_fly_6seed_coba import ALL_SEEDS, load_any_bilateral_stream
from .bio_fly_bilateral import (
    LEFT_MBON_POL,
    LEFT_MBON_TO_DN,
    RIGHT_MBON_POL,
    RIGHT_MBON_TAU_CONS_S,
    RIGHT_MBON_W_SLOW_MIX,
    load_bilateral_connectome,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .clearance import LAMBDA
from .coba_spiking_vpn import (
    COBA_2C_PARAMS,
    DEFAULT_COBA_BRAIN_CFG,
    SPIKING_VPN_PARAMS,
    coba_2c_step_1ms,
    coba_kc_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    run_coba_bilateral_episode,
    spiking_vpn_step_1ms,
)
from .multicomp_mb_chords import GAMMA_TAU_CONS_S, GAMMA_W_SLOW_MIX
from .receptor_plasticity import RELIEF_PARAMS
from .sensory_ladder import SHIFT as SHIFT_187_MS
from .vnc_premotor_circuit import (
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

OUT = Path("results/level2-audiovisual-001")
RUN_DIR = Path("runs/level2-audiovisual-001")
COBA_6SEED_NPZ = RUN_DIR / "coba_states_6seed.npz"
PART_A_CACHE = RUN_DIR / "part_a"
PART_B_CACHE = RUN_DIR / "part_b"

DEV_SEEDS = tuple(LANE_SEEDS)  # (7201, 7202, 7203)
OOS_SEEDS = (7301, 7302, 7303)
SEEDS_6 = DEV_SEEDS + OOS_SEEDS
N_NOISE_DRAWS = 3
ANTIPHASE_250_MS = 250

PART_A_ARMS = ("vision_only", "sync_audio", "shifted_187ms", "antiphase_250ms")
PART_B_AV_ARMS = (
    "av_trained_sync",
    "av_trained_shifted_187ms",
    "av_trained_antiphase_250ms",
    "av_trained_muted",
)

AV_PLASTICITY_PARAMS = dict(
    n_aud_relays=24,
    aud_gains=(0.75, 0.95, 1.15, 1.35),
    g_aud_drive_ns=16.0,
    tau_aud_ad_s=0.06,
    g_aud_ad=1.15,
    dg_aud_sfa_ns=0.55,
    aud_ref_steps=3,
    tau_aud_syn_ms=15.0,
    aud_syn_scale=0.10,
    g_aud_mbon_exc_ns=0.80,
    g_aud_mbon_inh_ns=0.80 * (3.73 / 2.80),
    l2_w_aud_exc_scale=200.0,
    l2_w_aud_inh_scale=200.0 * (3.73 / 2.80) * (18.0 / 52.0),
)


# ---------------------------------------------------------------------------
# 1. Six-Seed COBA State Loader / Trainer
# ---------------------------------------------------------------------------

def load_or_train_coba_states_6seed(
    seeds: tuple[int, ...] = SEEDS_6,
    cache_path: Path = COBA_6SEED_NPZ,
) -> dict[int, dict[str, tuple[np.ndarray, ...]]]:
    """Load or deterministically build all 6 post-singles & post-practice COBA-2C states."""
    if cache_path.exists():
        with np.load(cache_path) as z:
            if all(f"s{s}_tr_0" in z.files and f"s{s}_pr_0" in z.files for s in seeds):
                return {
                    s: dict(
                        tr=tuple(z[f"s{s}_tr_{i}"].copy() for i in range(8)),
                        pr=tuple(z[f"s{s}_pr_{i}"].copy() for i in range(8)),
                    )
                    for s in seeds
                }

    dev_z = np.load(wb.COBA_STATES_NPZ) if wb.COBA_STATES_NPZ.exists() else None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, np.ndarray] = {}
    out: dict[int, dict[str, tuple[np.ndarray, ...]]] = {}
    for s in seeds:
        if dev_z is not None and f"s{s}_tr_0" in dev_z.files and f"s{s}_pr_0" in dev_z.files:
            tr_st = tuple(dev_z[f"s{s}_tr_{i}"].copy() for i in range(8))
            pr_st = tuple(dev_z[f"s{s}_pr_{i}"].copy() for i in range(8))
        else:
            kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(s, "singles_train")
            kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(s, "practice")
            tr = run_coba_bilateral_episode(
                kl_st, kr_st, d4_st, t_st, rng_seed=s * 100 + 1, training=True, cfg=DEFAULT_COBA_BRAIN_CFG
            )
            pr = run_coba_bilateral_episode(
                kl_pr, kr_pr, d4_pr, t_pr, rng_seed=s * 100 + 30, training=True,
                init_state=tr["state"], cfg=DEFAULT_COBA_BRAIN_CFG,
            )
            tr_st = tr["state"]
            pr_st = pr["state"]
        out[s] = dict(tr=tr_st, pr=pr_st)
        for i, arr in enumerate(tr_st):
            save_dict[f"s{s}_tr_{i}"] = arr
        for i, arr in enumerate(pr_st):
            save_dict[f"s{s}_pr_{i}"] = arr
    np.savez(cache_path, **save_dict)
    return out


# ---------------------------------------------------------------------------
# 2. Causal Sensory Packing & Scoring Helpers
# ---------------------------------------------------------------------------

def pack_phase_control_audio(drive: np.ndarray, mode: str) -> np.ndarray:
    """Apply strictly causal delay/muting to a binary or continuous auditory array (T, ...)."""
    arr = np.asarray(drive)
    if mode in ("vision_only", "av_trained_muted", "muted"):
        return np.zeros_like(arr)
    if mode in ("sync_audio", "av_trained_sync", "sync"):
        return arr.copy()
    if mode in ("shifted_187ms", "av_trained_shifted_187ms"):
        out = np.zeros_like(arr)
        if len(arr) > SHIFT_187_MS:
            out[SHIFT_187_MS:] = arr[:-SHIFT_187_MS]
        return out
    if mode in ("antiphase_250ms", "av_trained_antiphase_250ms"):
        out = np.zeros_like(arr)
        if len(arr) > ANTIPHASE_250_MS:
            out[ANTIPHASE_250_MS:] = arr[:-ANTIPHASE_250_MS]
        return out
    raise ValueError(f"Unknown auditory phase-control mode: {mode!r}")


def build_4arm_sensory_requests(drive: np.ndarray, arm_modes: tuple[str, ...]) -> np.ndarray:
    """Pack 4 paired sensory arms `(duration_ms, n_jo, 4)` boolean spike requests."""
    b_drive = np.asarray(drive, dtype=bool)
    n_ms, n_jo = b_drive.shape
    packed = np.zeros((n_ms, n_jo, len(arm_modes)), dtype=bool)
    for idx, mode in enumerate(arm_modes):
        packed[:, :, idx] = pack_phase_control_audio(b_drive, mode)
    return packed


def score_downs_with_hit_offsets(
    seed: int,
    phase: str,
    downs_per_key: list[np.ndarray],
    targets_per_key: list[np.ndarray],
    phys: dict | None = None,
) -> tuple[dict, list[float]]:
    """Score 4-key presses on OD9 and return exact hit absolute errors (for pooled median |dt|)."""
    row = score_four_keys(seed, phase, downs_per_key, targets_per_key)
    row["first_great_count"] = int(round(row["first_great_per_note"] * row["notes"]))
    hit_abs_offsets: list[float] = []
    for k in range(4):
        t = targets_per_key[k]
        d = downs_per_key[k]
        j = replay_score(d, t, np.empty(0, dtype=np.int64), 2, 0)
        mask = j[:, 1] < 5
        if np.any(mask):
            hit_abs_offsets.extend(np.abs(j[mask, 2] - t[mask]).astype(float).tolist())
    if phys is not None:
        row["peak_contact_n"] = round(float(max(phys["peak_contact_n"])), 3)
        row["max_abs_pitch_deg"] = round(float(phys["max_abs_pitch_deg"]), 3)
        row["max_abs_roll_deg"] = round(float(phys["max_abs_roll_deg"]), 3)
    return row, hit_abs_offsets


def aggregate_condition_rows(rows: list[dict], hit_offset_lists: list[list[float]]) -> dict:
    """Aggregate metrics cleanly across replicates/seeds without dropping raw counts."""
    total_notes = int(sum(r["notes"] for r in rows))
    total_onsets = int(sum(r["onsets"] for r in rows))
    total_fg = int(sum(r["first_great_count"] for r in rows))
    total_misses = int(sum(r["misses"] for r in rows))
    pooled_offsets = [v for lst in hit_offset_lists for v in lst]
    rep_medians = [r["median_abs_ms"] for r in rows if r["median_abs_ms"] is not None]
    out = dict(
        n_replicates=int(len(rows)),
        notes_total=total_notes,
        onsets_total=total_onsets,
        first_great_count=total_fg,
        first_great_per_note=float(total_fg / total_notes) if total_notes else 0.0,
        median_abs_ms_pooled=float(np.median(pooled_offsets)) if pooled_offsets else None,
        median_abs_ms_mean_rep=float(np.mean(rep_medians)) if rep_medians else None,
        misses_total=total_misses,
        misses_per_replicate=float(total_misses / len(rows)) if rows else 0.0,
        lazer_acc=float(np.mean([r["lazer_acc"] for r in rows])),
        exact_keys=float(np.mean([r["exact_keys"] for r in rows])),
        utility=float(np.mean([r["utility"] for r in rows])),
        total_downs_mean=float(np.mean([r["total_downs"] for r in rows])),
    )
    return out


def compute_paired_contrast(
    vals_a: np.ndarray | list[float],
    vals_b: np.ndarray | list[float],
    *,
    n_boot: int = 10000,
    boot_seed: int = 20261219,
) -> dict:
    """Compute paired mean/median difference, Wilcoxon signed-rank p-value, and bootstrap 95% CI."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = int(len(diff))
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        w_res = scipy_stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p_val = float(w_res.pvalue)
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
    return dict(
        n=n,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        mean_diff=float(diff.mean()),
        sd_diff=float(diff.std(ddof=1)) if n > 1 else 0.0,
        median_diff=float(np.median(diff)),
        n_pos=int(np.sum(diff > 0.0)),
        n_neg=int(np.sum(diff < 0.0)),
        n_tie=int(np.sum(diff == 0.0)),
        wilcoxon_p=p_val,
        boot_ci95_low=float(ci_lo),
        boot_ci95_high=float(ci_hi),
    )


def build_paired_contrast_suite(
    per_rep_records: list[dict],
    target_arm: str,
    control_arms: tuple[str, ...],
    *,
    seed_ids: tuple[int, ...] = SEEDS_6,
    metrics: tuple[str, ...] = (
        "first_great_per_note",
        "median_abs_ms",
        "lazer_acc",
        "exact_keys",
        "misses",
        "utility",
    ),
) -> dict:
    """Build paired contrasts at both replicate level (n=18) and seed-mean level (n=6)."""
    out = dict(replicate_level={}, seed_mean_level={})
    for ctrl in control_arms:
        c_key = f"{target_arm}_minus_{ctrl}"
        rep_block = {}
        seed_block = {}
        for m_idx, metric in enumerate(metrics):
            va_rep = [r["scores"][target_arm][metric] for r in per_rep_records]
            vb_rep = [r["scores"][ctrl][metric] for r in per_rep_records]
            if all(x is not None for x in va_rep) and all(x is not None for x in vb_rep):
                rep_block[metric] = compute_paired_contrast(va_rep, vb_rep, boot_seed=202600 + m_idx)
            va_seed = []
            vb_seed = []
            for s in seed_ids:
                sub = [r for r in per_rep_records if r["seed"] == s]
                sa = [r["scores"][target_arm][metric] for r in sub if r["scores"][target_arm][metric] is not None]
                sb = [r["scores"][ctrl][metric] for r in sub if r["scores"][ctrl][metric] is not None]
                if sa and sb:
                    va_seed.append(float(np.mean(sa)))
                    vb_seed.append(float(np.mean(sb)))
            if len(va_seed) == len(seed_ids) and len(vb_seed) == len(seed_ids):
                seed_block[metric] = compute_paired_contrast(va_seed, vb_seed, boot_seed=202700 + m_idx)
        out["replicate_level"][c_key] = rep_block
        out["seed_mean_level"][c_key] = seed_block
    return out


# ---------------------------------------------------------------------------
# 3. FlyWire v783 Auditory Anatomical Audit & Relay Selection
# ---------------------------------------------------------------------------

def audit_flywire_auditory_paths(csr_data: dict, cmap: dict) -> dict:
    """Audit real FlyWire FAFB v783 1-hop / 2-hop / 3-hop paths from JO-A/B -> AMMC -> WED -> MB / DN."""
    r2i = cmap["rid_to_idx"]
    ct = csr_data["cell_type"]
    nt = csr_data["nt_sign"]
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]
    desc_id = sc_names.index("descending")

    w_exc, w_inh = wb.split_exc_inh_csr(csr_data)
    w_abs = (w_exc + w_inh).tocsr()  # post x pre unsigned syn_count
    w_pp = w_abs.T.tocsr()           # pre x post
    w_signed = (w_exc - w_inh).tocsr()

    ab, _, jo_ammc, ammc_wed = jon_audio._anatomy(jon_audio.CACHE)
    jo_idx = np.array([r2i[r] for r in ab], dtype=np.int64)
    jo_set = set(jo_idx.tolist())

    kc_mask = cmap["all_kc_mask"]
    kcgd_idx = cmap["all_kcgd_idxs"]
    mbon_all_mask = np.array([str(c).startswith("MBON") for c in ct], dtype=bool)
    mbon_12_idx = np.array(
        [i for _, idxs in cmap["left_mbon_idxs"] + cmap["right_mbon_idxs"] for i in idxs]
        + [cmap["landmarks"]["MBON20_L"]],
        dtype=np.int64,
    )
    dan_mask = np.array([str(c).startswith(("PAM", "PPL1", "PPL2")) for c in ct], dtype=bool)
    dn_all_idx = cmap["all_dn_idxs"]
    dn_4_idx = np.array(cmap["dn_idxs"], dtype=np.int64)
    lal_idx = cmap["landmarks"]["LAL018_R"]

    def _summarize_mask(mask: np.ndarray) -> dict:
        return dict(
            total=int(mask.sum()),
            kc_all=int(mask[kc_mask].sum()),
            kc_gd=int(mask[kcgd_idx].sum()),
            mbon_all=int(mask[mbon_all_mask].sum()),
            mbon_target_12=int(mask[mbon_12_idx].sum()),
            dan=int(mask[dan_mask].sum()),
            dn_all=int(mask[dn_all_idx].sum()),
            dn_target_4=int(mask[dn_4_idx].sum()),
            lal018_r=bool(mask[lal_idx]),
        )

    # Unconstrained whole-brain hops from JO-A/B (CSR threshold >= 5 syns in connections_princeton.csv.gz)
    adj = (w_pp > 0).astype(np.int8)
    h1 = np.asarray(adj[jo_idx].sum(axis=0)).ravel() > 0
    h2 = np.asarray(adj[np.where(h1)[0]].sum(axis=0)).ravel() > 0
    h3 = np.asarray(adj[np.where(h2)[0]].sum(axis=0)).ravel() > 0

    # Neuropil-constrained JO-A/B -> AMMC -> WED -> 3rd-hop targets
    ammc_rids = sorted({b for _, b, _ in jo_ammc})
    wed_rids = sorted({b for _, b, _ in ammc_wed})
    relay_rids = sorted({b for _, b, _ in jo_ammc} & {a for a, _, _ in ammc_wed})
    ammc_idx = np.array([r2i[r] for r in ammc_rids if r in r2i], dtype=np.int64)
    wed_idx = np.array([r2i[r] for r in wed_rids if r in r2i], dtype=np.int64)
    ammc_mask = np.zeros(len(ct), dtype=bool)
    ammc_mask[ammc_idx] = True
    wed_mask = np.zeros(len(ct), dtype=bool)
    wed_mask[wed_idx] = True
    h3_wed_mask = np.asarray(adj[wed_idx].sum(axis=0)).ravel() > 0

    # Detailed WED_2hop -> MBON / KCg-d / Target 4 DNs
    wed_to_mbon = {}
    for _, grp in (("L", cmap["left_mbon_idxs"]), ("R", cmap["right_mbon_idxs"])):
        for mname, midxs in grp:
            exc_s, inh_s, n_pre = 0, 0, 0
            for mi in midxs:
                row = w_signed[mi, wed_idx].toarray().ravel()
                nz = np.flatnonzero(row)
                n_pre += int(len(nz))
                exc_s += int(row[nz][row[nz] > 0].sum())
                inh_s += int(-row[nz][row[nz] < 0].sum())
            if n_pre:
                wed_to_mbon[mname] = dict(n_pre=n_pre, exc_syns=exc_s, inh_syns=inh_s)
    m20_row = w_signed[cmap["landmarks"]["MBON20_L"], wed_idx].toarray().ravel()
    m20_nz = np.flatnonzero(m20_row)
    wed_to_mbon["MBON20_L"] = dict(
        n_pre=int(len(m20_nz)),
        exc_syns=int(m20_row[m20_nz][m20_row[m20_nz] > 0].sum()),
        inh_syns=int(-m20_row[m20_nz][m20_row[m20_nz] < 0].sum()),
    )

    wed_to_dn4 = {}
    for dn_name, rid in wb.TARGET_DNS:
        di = r2i[rid]
        row = w_signed[di, wed_idx].toarray().ravel()
        nz = np.flatnonzero(row)
        wed_to_dn4[dn_name] = dict(
            n_pre=int(len(nz)),
            exc_syns=int(row[nz][row[nz] > 0].sum()),
            inh_syns=int(-row[nz][row[nz] < 0].sum()),
        )

    sub_kc = w_signed[kcgd_idx][:, wed_idx]
    wed_to_kcgd = dict(
        n_kcgd_receiving=int(np.sum(np.asarray(np.abs(sub_kc).sum(axis=1)).ravel() > 0)),
        n_kcgd_total=int(len(kcgd_idx)),
        exc_syns=int(sub_kc.multiply(sub_kc > 0).sum()),
        inh_syns=int(-sub_kc.multiply(sub_kc < 0).sum()),
    )

    # Structurally-ranked non-DN AMMC->WED interneurons (purely from JO-A/B -> AMMC syn_count)
    jo_syn_in: dict[int, int] = {}
    for _, post, syn in jo_ammc:
        if post in r2i:
            pi = r2i[post]
            if pi not in jo_set and sc_id[pi] != desc_id:
                jo_syn_in[pi] = jo_syn_in.get(pi, 0) + int(syn)
    wed_pre_set = {r2i[pre] for pre, _, _ in ammc_wed if pre in r2i}
    relays = [i for i in jo_syn_in if i in wed_pre_set]
    n_aud = int(AV_PLASTICITY_PARAMS["n_aud_relays"])
    exc_relays = sorted([i for i in relays if nt[i] > 0], key=lambda i: (-jo_syn_in[i], int(csr_data["root_ids"][i])))[:n_aud]
    inh_relays = sorted([i for i in relays if nt[i] < 0], key=lambda i: (-jo_syn_in[i], int(csr_data["root_ids"][i])))[:n_aud]

    return dict(
        min_csr_syn_threshold=int(round(float(w_abs.data.min()))),
        n_jo_ab=int(len(jo_idx)),
        unconstrained_hops={
            "1_hop": _summarize_mask(h1),
            "2_hop": _summarize_mask(h2),
            "3_hop": _summarize_mask(h3),
        },
        neuropil_constrained_ammc_wed=dict(
            jo_ammc_edges=int(len(jo_ammc)),
            ammc_1hop=_summarize_mask(ammc_mask),
            ammc_wed_edges=int(len(ammc_wed)),
            ammc_wed_relay_count=int(len(relay_rids)),
            wed_2hop=_summarize_mask(wed_mask),
            wed_to_3rd_hop=_summarize_mask(h3_wed_mask),
            wed_2hop_to_kcgd=wed_to_kcgd,
            wed_2hop_to_target_mbons=wed_to_mbon,
            wed_2hop_to_target_dn4=wed_to_dn4,
        ),
        structural_non_dn_relays=dict(
            n_pool_per_nt=n_aud,
            exc_relay_idxs=exc_relays,
            inh_relay_idxs=inh_relays,
            exc_relay_types=[str(ct[i]) for i in exc_relays[:8]],
            inh_relay_types=[str(ct[i]) for i in inh_relays[:8]],
        ),
    )


# ---------------------------------------------------------------------------
# 4. Part A — 6-Seed x 3 Paired Noise Draws Frozen Level 2 Benchmark
# ---------------------------------------------------------------------------

def run_part_a(
    csr_data: dict,
    cmap: dict,
    w_exc_sp,
    w_inh_gpu: torch.Tensor,
    coba_states: dict,
    device: torch.device,
    *,
    cache_dir: Path = PART_A_CACHE,
    verify_only_subset: bool = False,
) -> dict:
    """Run or load all 18 paired replicates (6 seeds x 3 noise draws) in Level 2 (139k + MuJoCo)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    roots = csr_data["root_ids"]
    leg.get_fly_model("compliant")

    rep_records: list[dict] = []
    rep_offsets: list[dict[str, list[float]]] = []

    for seed in SEEDS_6:
        vis = wb.prepare_causal_visual_inputs(seed, "song", cmap)
        dur_ms = 5 * vis["n_frames"]
        ai, a_drive, _ = jon_audio.build(roots, dur_ms, seed)
        if np.intersect1d(ai, vis["vis_idx"]).size:
            raise ValueError("JO-A/B auditory roots overlap visual channels")
        packed = build_4arm_sensory_requests(a_drive, PART_A_ARMS)

        w_tr_sp, tr_stats = wb.transplant_kc_mbon_weights(w_exc_sp, cmap, coba_states[seed]["pr"])
        w_tr_gpu = None

        for draw_idx in range(N_NOISE_DRAWS):
            rep_path = cache_dir / f"s{seed}_d{draw_idx}.npz"
            rng_seed = seed * 100 + 99 + draw_idx * 1000
            if not rep_path.exists():
                if w_tr_gpu is None:
                    w_tr_gpu = wb._to_gpu_csr(w_tr_sp, device)
                print(f"[Part A] Running Level 2 GPU (B=4) seed={seed} draw={draw_idx} rng={rng_seed}...", flush=True)
                res = wb.run_whole_brain_batched(
                    w_tr_gpu,
                    w_inh_gpu,
                    cmap,
                    n_frames=vis["n_frames"],
                    bg_hz_list=[2.0] * len(PART_A_ARMS),
                    vis_inputs_per_arm=[(vis["vis_mat"], vis["vis_idx"])] * len(PART_A_ARMS),
                    rng_seed=rng_seed,
                    shared_noise=True,
                    sensory_spikes=(ai, packed),
                    device=device,
                )
                np.savez_compressed(
                    rep_path,
                    dn=res["dn_spikes"].astype(np.uint8),
                    dn_counts=res["spike_counts"][cmap["dn_idxs"]],
                    jo_rates_hz=(res["spike_counts"][ai].mean(axis=0) / (dur_ms / 1000.0)).astype(np.float32),
                    v_bounds=np.array([res["v_min_mv"], res["v_max_mv"]], dtype=np.float32),
                    wall_s=np.float32(res["wall_s"]),
                    rng_seed=np.int64(rng_seed),
                )
            elif verify_only_subset and seed == 7201 and draw_idx == 0:
                # Deterministic GPU replay check on Seed 7201 draw 0
                w_tr_gpu = wb._to_gpu_csr(w_tr_sp, device)
                res_v = wb.run_whole_brain_batched(
                    w_tr_gpu,
                    w_inh_gpu,
                    cmap,
                    n_frames=vis["n_frames"],
                    bg_hz_list=[2.0] * len(PART_A_ARMS),
                    vis_inputs_per_arm=[(vis["vis_mat"], vis["vis_idx"])] * len(PART_A_ARMS),
                    rng_seed=rng_seed,
                    shared_noise=True,
                    sensory_spikes=(ai, packed),
                    device=device,
                )
                with np.load(rep_path) as z_chk:
                    assert np.array_equal(res_v["dn_spikes"].astype(np.uint8), z_chk["dn"]), (
                        "Part A GPU replay mismatch on Seed 7201 draw 0"
                    )

            with np.load(rep_path) as z:
                dn_sp = z["dn"]
                v_bounds = [float(z["v_bounds"][0]), float(z["v_bounds"][1])]
                wall_s = float(z["wall_s"])
                jo_hz = [round(float(x), 2) for x in z["jo_rates_hz"]]

            # Compliant 3D MuJoCo legs across the 4 paired arms in parallel threads
            def _sim_arm(b_idx: int):
                return leg.simulate_embodied_legs(dn_sp[:, :, b_idx].astype(np.float64), mode="compliant")

            with ThreadPoolExecutor(max_workers=4) as pool:
                phys_list = list(pool.map(_sim_arm, range(len(PART_A_ARMS))))

            scores_map = {}
            offs_map = {}
            for b_idx, arm in enumerate(PART_A_ARMS):
                sc, offs = score_downs_with_hit_offsets(seed, "song", phys_list[b_idx]["downs"], vis["targets"], phys_list[b_idx])
                scores_map[arm] = sc
                offs_map[arm] = offs

            rep_records.append(
                dict(
                    seed=int(seed),
                    cohort="dev" if seed in DEV_SEEDS else "oos",
                    draw_idx=int(draw_idx),
                    rng_seed=int(rng_seed),
                    v_bounds_mv=v_bounds,
                    gpu_wall_s=round(wall_s, 2),
                    jo_rates_hz=jo_hz,
                    transplanted_edges=int(tr_stats["n_edges_transplanted"]),
                    scores=scores_map,
                )
            )
            rep_offsets.append(offs_map)

        if w_tr_gpu is not None:
            del w_tr_gpu
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _agg_subset(sub_indices: list[int]) -> dict:
        return {
            arm: aggregate_condition_rows(
                [rep_records[i]["scores"][arm] for i in sub_indices],
                [rep_offsets[i][arm] for i in sub_indices],
            )
            for arm in PART_A_ARMS
        }

    all_idx = list(range(len(rep_records)))
    dev_idx = [i for i, r in enumerate(rep_records) if r["seed"] in DEV_SEEDS]
    oos_idx = [i for i, r in enumerate(rep_records) if r["seed"] in OOS_SEEDS]
    per_seed = {
        str(s): _agg_subset([i for i, r in enumerate(rep_records) if r["seed"] == s])
        for s in SEEDS_6
    }

    contrasts = build_paired_contrast_suite(
        rep_records,
        target_arm="sync_audio",
        control_arms=("vision_only", "shifted_187ms", "antiphase_250ms"),
        seed_ids=SEEDS_6,
    )

    return dict(
        n_seeds=len(SEEDS_6),
        n_noise_draws=N_NOISE_DRAWS,
        n_paired_replicates=len(rep_records),
        arms=list(PART_A_ARMS),
        pooled=_agg_subset(all_idx),
        dev_3seed=_agg_subset(dev_idx),
        oos_3seed=_agg_subset(oos_idx),
        per_seed=per_seed,
        paired_contrasts=contrasts,
        replicates=rep_records,
    )


# ---------------------------------------------------------------------------
# 5. Part B — Genuine Audio-Visual Plasticity (Level 5 + Level 2 Transplant)
# ---------------------------------------------------------------------------

def compute_auditory_6band_1ms(audio: np.ndarray) -> np.ndarray:
    """Causal 6-band RMS envelopes at 1 ms resolution matching `jon_audio.transduce`."""
    audio = np.asarray(audio, dtype=np.float64)
    duration_ms = len(audio) // 8
    if duration_ms == 0:
        return np.zeros((0, 6), dtype=np.float64)
    centers = np.linspace(110, 350, 6)
    envelopes = []
    for center in centers:
        sos = butter(2, [center * 0.8, center * 1.2], btype="bandpass", fs=jon_audio.SAMPLE_RATE, output="sos")
        filtered = sosfilt(sos, audio)
        envelopes.append(np.sqrt(np.mean(filtered.reshape(duration_ms, 8) ** 2, axis=1)))
    return np.asarray(envelopes, dtype=np.float64).T


@njit(cache=True)
def _simulate_av_coba_fly(
    kc_l_vis, kc_r_vis, dn4_vis, aud_band_1ms,
    dend_l, bin_l, m2m_signed, dend_r, bin_r,
    bg_exc_sp, bg_inh_sp, tonic_pam, tonic_ppl1,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    aud_gains,
    targets_flat, targets_starts, rate,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs, mbon_coba_coeffs, dn_coba_coeffs,
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_aud_drive_ns, tau_aud_ad_s, g_aud_ad, aud_syn_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, g_vpn_dn_drive_ns, g_vis_dn_ns,
    cost, omission_drive, miss_drive, tau_tag_ms, tau_cap_tap_ms, tau_cap_wait_ms,
    c_wait, k_inh, lam_cl, gamma_uM, da_burst_uM, da_ves_u, tau_ves_rec_s,
    c_basal, ec50_d1, n1, tau_camp_s, k_dnc, theta_dnc, ltm_anchor_rate, homeo_rate,
    g_fb, tau_mbon_s, w_max, tau_cons_l, w_slow_l, tau_cons_r, w_slow_r,
    tau_syn_ms, g_mbon_base_ns, g_kc_mbon_exc_ns, g_kc_mbon_inh_ns, g_m2m_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns,
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
    x_on, x_off, min_rel,
):
    """Exact COBA-2C + Spiking-VPN + VNC/FeCO brain augmented with plastic WED/AMMC -> 11 MBON synapses."""
    n = kc_l_vis.shape[0]
    u_l = kc_l_vis.shape[1]
    u_r = kc_r_vis.shape[1]
    n_aud = len(aud_gains)
    dt = 0.005
    sub = 5

    q_vpn_ad = math.exp(-dt / tau_vpn_ad_s)
    q_aud_ad = math.exp(-0.001 / tau_aud_ad_s)
    q_dn_ad = math.exp(-dt / 0.25)
    q_syn = math.exp(-1.0 / tau_syn_ms)
    q_tag = math.exp(-dt / (tau_tag_ms / 1000.0))
    q_tap = math.exp(-dt / (tau_cap_tap_ms / 1000.0))
    q_wait = math.exp(-dt / (tau_cap_wait_ms / 1000.0))
    q_da = math.exp(-lam_cl * dt)
    q_ves = math.exp(-dt / tau_ves_rec_s)
    q_camp = math.exp(-dt / tau_camp_s)
    q_mbon = math.exp(-dt / tau_mbon_s)
    q_cons_l = np.exp(-dt / tau_cons_l)
    q_cons_r = np.exp(-dt / tau_cons_r)
    w_mid = 0.5 * w_max

    e_l = mbon_coba_coeffs[7]  # CC_E_L
    ad_l = np.zeros(u_l, dtype=np.float64)
    ad_r = np.zeros(u_r, dtype=np.float64)
    vv_l = np.full(u_l, e_l, dtype=np.float64)
    rv_l = np.zeros(u_l, dtype=np.int32)
    sfv_l = np.zeros(u_l, dtype=np.float64)
    sv_l = np.zeros(u_l, dtype=np.float64)
    gin_l = np.zeros(u_l, dtype=np.float64)
    vv_r = np.full(u_r, e_l, dtype=np.float64)
    rv_r = np.zeros(u_r, dtype=np.int32)
    sfv_r = np.zeros(u_r, dtype=np.float64)
    sv_r = np.zeros(u_r, dtype=np.float64)
    gin_r = np.zeros(u_r, dtype=np.float64)

    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)
    aud_sp_tot = 0

    g_v2k = kc_coeffs[15]
    vk_l = np.full(u_l, e_l, dtype=np.float64)
    rk_l = np.zeros(u_l, dtype=np.int32)
    sfk_l = np.zeros(u_l, dtype=np.float64)
    sk_l = np.zeros(u_l, dtype=np.float64)
    gk_exc_l = np.zeros(u_l, dtype=np.float64)
    s_apl_l = 0.0
    vk_r = np.full(u_r, e_l, dtype=np.float64)
    rk_r = np.zeros(u_r, dtype=np.int32)
    sfk_r = np.zeros(u_r, dtype=np.float64)
    sk_r = np.zeros(u_r, dtype=np.float64)
    gk_exc_r = np.zeros(u_r, dtype=np.float64)
    s_apl_r = 0.0

    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)

    vd_mbl = np.full(7, e_l, dtype=np.float64)
    vs_mbl = np.full(7, e_l, dtype=np.float64)
    ahp_mbl = np.zeros(7, dtype=np.float64)
    ref_mbl = np.zeros(7, dtype=np.int32)
    s_mbl = np.zeros(7, dtype=np.float64)
    ge_mbl = np.zeros(7, dtype=np.float64)
    gi_mbl = np.zeros(7, dtype=np.float64)

    vd_mbr = np.full(4, e_l, dtype=np.float64)
    vs_mbr = np.full(4, e_l, dtype=np.float64)
    ahp_mbr = np.zeros(4, dtype=np.float64)
    ref_mbr = np.zeros(4, dtype=np.int32)
    s_mbr = np.zeros(4, dtype=np.float64)
    ge_mbr = np.zeros(4, dtype=np.float64)
    gi_mbr = np.zeros(4, dtype=np.float64)

    vd_m20, vs_m20, ahp_m20, ref_m20, s_m20 = e_l, e_l, 0.0, 0, 0.0
    vd_lal, vs_lal, ahp_lal, ref_lal, s_lal = e_l, e_l, 0.0, 0, 0.0
    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)

    ef_l = np.zeros((7, u_l), dtype=np.float64)
    et_l = np.zeros((7, u_l), dtype=np.float64)
    ew_l = np.zeros((7, u_l), dtype=np.float64)
    cpt_l = np.zeros((7, u_l), dtype=np.float64)
    cpw_l = np.zeros((7, u_l), dtype=np.float64)
    cnt_l = np.zeros((7, u_l), dtype=np.float64)
    cnw_l = np.zeros((7, u_l), dtype=np.float64)

    ef_r = np.zeros((4, u_r), dtype=np.float64)
    et_r = np.zeros((4, u_r), dtype=np.float64)
    ew_r = np.zeros((4, u_r), dtype=np.float64)
    cpt_r = np.zeros((4, u_r), dtype=np.float64)
    cpw_r = np.zeros((4, u_r), dtype=np.float64)
    cnt_r = np.zeros((4, u_r), dtype=np.float64)
    cnw_r = np.zeros((4, u_r), dtype=np.float64)

    aef_l = np.zeros((7, n_aud), dtype=np.float64)
    aet_l = np.zeros((7, n_aud), dtype=np.float64)
    aew_l = np.zeros((7, n_aud), dtype=np.float64)
    acpt_l = np.zeros((7, n_aud), dtype=np.float64)
    acpw_l = np.zeros((7, n_aud), dtype=np.float64)
    acnt_l = np.zeros((7, n_aud), dtype=np.float64)
    acnw_l = np.zeros((7, n_aud), dtype=np.float64)

    aef_r = np.zeros((4, n_aud), dtype=np.float64)
    aet_r = np.zeros((4, n_aud), dtype=np.float64)
    aew_r = np.zeros((4, n_aud), dtype=np.float64)
    acpt_r = np.zeros((4, n_aud), dtype=np.float64)
    acpw_r = np.zeros((4, n_aud), dtype=np.float64)
    acnt_r = np.zeros((4, n_aud), dtype=np.float64)
    acnw_r = np.zeros((4, n_aud), dtype=np.float64)

    r_mp_l = np.zeros(7, dtype=np.float64)
    r_mn_l = np.zeros(7, dtype=np.float64)
    r_mp_r = np.zeros(4, dtype=np.float64)
    r_mn_r = np.zeros(4, dtype=np.float64)

    c_pam = np.full(4, c_basal, dtype=np.float64)
    c_ppl1 = np.full(4, c_basal, dtype=np.float64)
    ves_pam = np.ones(4, dtype=np.float64)
    ves_ppl1 = np.ones(4, dtype=np.float64)

    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 2 + 16
    downs = np.empty((4, max_ev), dtype=np.int64)
    ups = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)
    j_ptr = np.zeros(4, dtype=np.int64)
    emitted_k = np.zeros(4, dtype=np.float64)
    new_down_k = np.zeros(4, dtype=np.int8)
    dn_fired_f = np.zeros(4, dtype=np.int8)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5
        for u in range(u_l):
            x = kc_l_vis[f, u]
            if x < 0.0:
                x = 0.0
            on = x - g_vpn_ad * ad_l[u]
            ad_l[u] = q_vpn_ad * ad_l[u] + (1.0 - q_vpn_ad) * x
            gin_l[u] = g_vpn_drive_ns * on if on > 0.0 else 0.0
        for u in range(u_r):
            x = kc_r_vis[f, u]
            if x < 0.0:
                x = 0.0
            on = x - g_vpn_ad * ad_r[u]
            ad_r[u] = q_vpn_ad * ad_r[u] + (1.0 - q_vpn_ad) * x
            gin_r[u] = g_vpn_drive_ns * on if on > 0.0 else 0.0

        csum = 0.0
        for k in range(4):
            rk = dn4_vis[f, k]
            ok = dn_ad[k] - rk
            if ok < 0.0:
                ok = 0.0
            dn_ad[k] = q_dn_ad * dn_ad[k] + (1.0 - q_dn_ad) * rk
            nk = ok / dn4_scales[k]
            if nk > 2.5:
                nk = 2.5
            dn_on[k] = nk
            csum += nk
        cmean = csum * 0.25
        for k in range(4):
            blend_k = dn4_own_mix * dn_on[k] + (1.0 - dn4_own_mix) * cmean
            base_idx = k * 4
            for pp in range(4):
                g_in_vdn[base_idx + pp] = g_vpn_dn_drive_ns * pool_gain[pp] * blend_k

        for s_i in range(sub):
            spiking_vpn_step_1ms(vv_l, rv_l, sfv_l, sv_l, gin_l, vpn_coeffs)
            for u in range(u_l):
                gk_exc_l[u] = g_v2k * sv_l[u]
            s_apl_l, _, _, _ = coba_kc_step_1ms(vk_l, rk_l, sfk_l, sk_l, s_apl_l, gk_exc_l, kc_coeffs)

            spiking_vpn_step_1ms(vv_r, rv_r, sfv_r, sv_r, gin_r, vpn_coeffs)
            for u in range(u_r):
                gk_exc_r[u] = g_v2k * sv_r[u]
            s_apl_r, _, _, _ = coba_kc_step_1ms(vk_r, rk_r, sfk_r, sk_r, s_apl_r, gk_exc_r, kc_coeffs)

            ms_idx = f * 5 + s_i
            for ua in range(n_aud):
                b_idx = ua % 6
                xa = aud_band_1ms[ms_idx, b_idx]
                ona = xa - g_aud_ad * ad_aud[ua]
                ad_aud[ua] = q_aud_ad * ad_aud[ua] + (1.0 - q_aud_ad) * xa
                gin_aud[ua] = g_aud_drive_ns * aud_gains[ua] * ona if ona > 0.0 else 0.0
            sp_a, _, _ = spiking_vpn_step_1ms(v_aud, r_aud, sf_aud, s_aud, gin_aud, aud_vpn_coeffs)
            aud_sp_tot += sp_a

        for m in range(7):
            mp, mn = 0.0, 0.0
            ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = sk_l[u] * kc_syn_scale
                    ef_l[m, u] = q_tag * ef_l[m, u] + (1.0 - q_tag) * xk
                    et_l[m, u] *= q_tap
                    ew_l[m, u] *= q_wait
                    wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                    wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                    du = dend_l[m, u] * xk
                    mp += wpe * du
                    mn += wne * du
            amp, amn = 0.0, 0.0
            for ua in range(n_aud):
                xa = s_aud[ua] * aud_syn_scale
                aef_l[m, ua] = q_tag * aef_l[m, ua] + (1.0 - q_tag) * xa
                aet_l[m, ua] *= q_tap
                aew_l[m, ua] *= q_wait
                awpe = (1.0 - ws) * awpf_l[m, ua] + ws * awps_l[m, ua]
                awne = (1.0 - ws) * awnf_l[m, ua] + ws * awns_l[m, ua]
                amp += awpe * xa
                amn += awne * xa
            r_mp_l[m] = q_mbon * r_mp_l[m] + (1.0 - q_mbon) * (mp + amp)
            r_mn_l[m] = q_mbon * r_mn_l[m] + (1.0 - q_mbon) * (mn + amn)
            if LEFT_MBON_POL[m] > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for r in range(4):
            mp, mn = 0.0, 0.0
            ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = sk_r[u] * kc_syn_scale
                    ef_r[r, u] = q_tag * ef_r[r, u] + (1.0 - q_tag) * xk
                    et_r[r, u] *= q_tap
                    ew_r[r, u] *= q_wait
                    wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                    wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                    du = dend_r[r, u] * xk
                    mp += wpe * du
                    mn += wne * du
            amp, amn = 0.0, 0.0
            for ua in range(n_aud):
                xa = s_aud[ua] * aud_syn_scale
                aef_r[r, ua] = q_tag * aef_r[r, ua] + (1.0 - q_tag) * xa
                aet_r[r, ua] *= q_tap
                aew_r[r, ua] *= q_wait
                awpe = (1.0 - ws) * awpf_r[r, ua] + ws * awps_r[r, ua]
                awne = (1.0 - ws) * awnf_r[r, ua] + ws * awns_r[r, ua]
                amp += awpe * xa
                amn += awne * xa
            r_mp_r[r] = q_mbon * r_mp_r[r] + (1.0 - q_mbon) * (mp + amp)
            r_mn_r[r] = q_mbon * r_mn_r[r] + (1.0 - q_mbon) * (mn + amn)
            if RIGHT_MBON_POL[r] > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for k in range(4):
            dn_fired_f[k] = 0
        for _ in range(sub):
            spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            sp0, sp1, sp2, sp3, sp4, sp5, sp6 = s_mbl[0], s_mbl[1], s_mbl[2], s_mbl[3], s_mbl[4], s_mbl[5], s_mbl[6]
            for m in range(7):
                s_mbl[m] *= q_syn
                ce, ci = 0.0, 0.0
                for j in range(7):
                    w_jm = m2m_signed[j, m]
                    if w_jm != 0.0:
                        sj = sp0 if j == 0 else (sp1 if j == 1 else (sp2 if j == 2 else (sp3 if j == 3 else (sp4 if j == 4 else (sp5 if j == 5 else sp6)))))
                        if w_jm > 0.0:
                            ce += w_jm * sj
                        else:
                            ci += (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m],
                    ge_mbl[m] + g_m2m_ns * ce, gi_mbl[m] + g_m2m_ns * ci, 0.0, 0.0, mbon_coba_coeffs)
                if sp:
                    s_mbl[m] += 1.0
            for r in range(4):
                s_mbr[r] *= q_syn
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], ge_mbr[r], gi_mbr[r], 0.0, 0.0, mbon_coba_coeffs)
                if sp:
                    s_mbr[r] += 1.0
            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0], g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs)
            if sp:
                s_m20 += 1.0
            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5], g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3], 0.0, 0.0, mbon_coba_coeffs)
            if sp:
                s_lal += 1.0

            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (s_vdn_each[base_idx] + s_vdn_each[base_idx + 1] + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3])
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0]
                elif k == 1:
                    ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1]
                    gi_d = s_bgi[1]
                elif k == 2:
                    ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2]
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3]
                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs)
                if sp:
                    dn_fired_f[k] = 1
                vnc_premotor_step_1ms(vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k], step_ms, float(sp), vnc_coeffs)
            step_ms += 1

        for k in range(4):
            xj = vnc_st[k, 19]
            new_down_k[k] = 0
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
                new_down_k[k] = 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                ups[k, n_up[k]] = t
                n_up[k] += 1
                last_up[k] = t

        for m in range(7):
            kd = LEFT_MBON_TO_DN[m]
            if dn_fired_f[kd] == 1:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        et_l[m, u] = ef_l[m, u]
                for ua in range(n_aud):
                    aet_l[m, ua] = aef_l[m, ua]
            else:
                for u in range(u_l):
                    if bin_l[m, u] > 0.0:
                        eff = ef_l[m, u] - k_inh * et_l[m, u]
                        if eff > 0.0:
                            ew_l[m, u] += c_wait * (1.0 - q_wait) * eff
                for ua in range(n_aud):
                    effa = aef_l[m, ua] - k_inh * aet_l[m, ua]
                    if effa > 0.0:
                        aew_l[m, ua] += c_wait * (1.0 - q_wait) * effa

        for r in range(4):
            if dn_fired_f[r] == 1:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        et_r[r, u] = ef_r[r, u]
                for ua in range(n_aud):
                    aet_r[r, ua] = aef_r[r, ua]
            else:
                for u in range(u_r):
                    if bin_r[r, u] > 0.0:
                        eff = ef_r[r, u] - k_inh * et_r[r, u]
                        if eff > 0.0:
                            ew_r[r, u] += c_wait * (1.0 - q_wait) * eff
                for ua in range(n_aud):
                    effa = aef_r[r, ua] - k_inh * aet_r[r, ua]
                    if effa > 0.0:
                        aew_r[r, ua] += c_wait * (1.0 - q_wait) * effa

        for k in range(4):
            emitted_k[k] = 0.0
            st, en = targets_starts[k], targets_starts[k + 1]
            ev = new_down_k[k] == 1
            if st + j_ptr[k] < en:
                target = targets_flat[st + j_ptr[k]]
                if t - target > WINDOWS[4]:
                    outc = 5
                elif ev:
                    outc = judge(t - target)
                else:
                    outc = -1
                if outc >= 0:
                    emitted_k[k] = UTILITY[outc]
                    j_ptr[k] += 1

        if rate > 0.0:
            for k in range(4):
                c_pam[k] = c_pam[k] * q_da + gamma_uM * tonic_pam[f, k]
                c_ppl1[k] = c_ppl1[k] * q_da + gamma_uM * tonic_ppl1[f, k]
                ves_pam[k] = 1.0 - q_ves * (1.0 - ves_pam[k])
                ves_ppl1[k] = 1.0 - q_ves * (1.0 - ves_ppl1[k])

            fb_k = np.zeros(4, dtype=np.float64)
            fb_cnt = np.zeros(4, dtype=np.float64)
            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                fb_k[kd] += g_fb * (r_mp_l[m] - r_mn_l[m])
                fb_cnt[kd] += 1.0
            for r in range(4):
                fb_k[r] += g_fb * (r_mp_r[r] - r_mn_r[r])
                fb_cnt[r] += 1.0

            for k in range(4):
                fbp = fb_k[k] / fb_cnt[k]
                ev = new_down_k[k] == 1
                ps = emitted_k[k]
                if ps != 0.0:
                    scp = ps if ps > 0.0 else ps * miss_drive
                    ns = scp - (cost if ev else 0.0) - fbp
                    if ns > 0.0:
                        rel = da_burst_uM * ns * ves_pam[k]
                        ves_pam[k] *= 1.0 - da_ves_u
                        c_pam[k] = (c_pam[k] if c_pam[k] > c_basal else c_basal) + rel
                    elif ns < 0.0:
                        rel = da_burst_uM * (-ns) * ves_ppl1[k]
                        ves_ppl1[k] *= 1.0 - da_ves_u
                        c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel
                elif ev:
                    om = omission_drive + (fbp if fbp > 0.0 else 0.0)
                    rel = da_burst_uM * om * ves_ppl1[k]
                    ves_ppl1[k] *= 1.0 - da_ves_u
                    c_ppl1[k] = (c_ppl1[k] if c_ppl1[k] > c_basal else c_basal) + rel

            g1p = np.zeros(4, dtype=np.float64)
            g1n = np.zeros(4, dtype=np.float64)
            for k in range(4):
                dp_c = c_pam[k] - c_basal
                dn_c = c_ppl1[k] - c_basal
                g1p[k] = (dp_c ** n1) / (dp_c ** n1 + ec50_d1 ** n1) if dp_c > 0.0 else 0.0
                g1n[k] = (dn_c ** n1) / (dn_c ** n1 + ec50_d1 ** n1) if dn_c > 0.0 else 0.0

            h_step = homeo_rate * dt
            anc_step = ltm_anchor_rate * dt

            for m in range(7):
                kd = LEFT_MBON_TO_DN[m]
                gp, gn, qc = g1p[kd], g1n[kd], q_cons_l[m]
                for u in range(u_l):
                    if bin_l[m, u] <= 0.0:
                        continue
                    cpt_l[m, u] = q_camp * cpt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gp / k_dnc)
                    cpw_l[m, u] = q_camp * cpw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gp / k_dnc)
                    cnt_l[m, u] = q_camp * cnt_l[m, u] + (1.0 - q_camp) * (et_l[m, u] * gn / k_dnc)
                    cnw_l[m, u] = q_camp * cnw_l[m, u] + (1.0 - q_camp) * (ew_l[m, u] * gn / k_dnc)
                    dp, dn = 0.0, 0.0
                    p1, p2, p3, p4 = cpt_l[m, u] - theta_dnc, cpw_l[m, u] - theta_dnc, cnt_l[m, u] - theta_dnc, cnw_l[m, u] - theta_dnc
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * p1 * wnf_l[m, u] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * wpf_l[m, u] / w_max
                        dn += rate * p2 * (w_max - wnf_l[m, u]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * wpf_l[m, u] / w_max
                        dn += rate * p3 * (w_max - wnf_l[m, u]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - wpf_l[m, u]) / w_max
                        dn -= rate * p4 * wnf_l[m, u] / w_max
                    dp += h_step * (w_mid - wpf_l[m, u]) + anc_step * (wps_l[m, u] - wpf_l[m, u])
                    dn += h_step * (w_mid - wnf_l[m, u]) + anc_step * (wns_l[m, u] - wnf_l[m, u])
                    wp = wpf_l[m, u] + dp
                    wpf_l[m, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_l[m, u] + dn
                    wnf_l[m, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_l[m, u] = qc * wps_l[m, u] + (1.0 - qc) * wpf_l[m, u]
                    wns_l[m, u] = qc * wns_l[m, u] + (1.0 - qc) * wnf_l[m, u]

                for ua in range(n_aud):
                    acpt_l[m, ua] = q_camp * acpt_l[m, ua] + (1.0 - q_camp) * (aet_l[m, ua] * gp / k_dnc)
                    acpw_l[m, ua] = q_camp * acpw_l[m, ua] + (1.0 - q_camp) * (aew_l[m, ua] * gp / k_dnc)
                    acnt_l[m, ua] = q_camp * acnt_l[m, ua] + (1.0 - q_camp) * (aet_l[m, ua] * gn / k_dnc)
                    acnw_l[m, ua] = q_camp * acnw_l[m, ua] + (1.0 - q_camp) * (aew_l[m, ua] * gn / k_dnc)
                    dp, dn = 0.0, 0.0
                    p1, p2, p3, p4 = acpt_l[m, ua] - theta_dnc, acpw_l[m, ua] - theta_dnc, acnt_l[m, ua] - theta_dnc, acnw_l[m, ua] - theta_dnc
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - awpf_l[m, ua]) / w_max
                        dn -= rate * p1 * awnf_l[m, ua] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * awpf_l[m, ua] / w_max
                        dn += rate * p2 * (w_max - awnf_l[m, ua]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * awpf_l[m, ua] / w_max
                        dn += rate * p3 * (w_max - awnf_l[m, ua]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - awpf_l[m, ua]) / w_max
                        dn -= rate * p4 * awnf_l[m, ua] / w_max
                    dp += h_step * (w_mid - awpf_l[m, ua]) + anc_step * (awps_l[m, ua] - awpf_l[m, ua])
                    dn += h_step * (w_mid - awnf_l[m, ua]) + anc_step * (awns_l[m, ua] - awnf_l[m, ua])
                    wp = awpf_l[m, ua] + dp
                    awpf_l[m, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = awnf_l[m, ua] + dn
                    awnf_l[m, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    awps_l[m, ua] = qc * awps_l[m, ua] + (1.0 - qc) * awpf_l[m, ua]
                    awns_l[m, ua] = qc * awns_l[m, ua] + (1.0 - qc) * awnf_l[m, ua]

            for r in range(4):
                gp, gn, qc = g1p[r], g1n[r], q_cons_r[r]
                for u in range(u_r):
                    if bin_r[r, u] <= 0.0:
                        continue
                    cpt_r[r, u] = q_camp * cpt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gp / k_dnc)
                    cpw_r[r, u] = q_camp * cpw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gp / k_dnc)
                    cnt_r[r, u] = q_camp * cnt_r[r, u] + (1.0 - q_camp) * (et_r[r, u] * gn / k_dnc)
                    cnw_r[r, u] = q_camp * cnw_r[r, u] + (1.0 - q_camp) * (ew_r[r, u] * gn / k_dnc)
                    dp, dn = 0.0, 0.0
                    p1, p2, p3, p4 = cpt_r[r, u] - theta_dnc, cpw_r[r, u] - theta_dnc, cnt_r[r, u] - theta_dnc, cnw_r[r, u] - theta_dnc
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * p1 * wnf_r[r, u] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * wpf_r[r, u] / w_max
                        dn += rate * p2 * (w_max - wnf_r[r, u]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * wpf_r[r, u] / w_max
                        dn += rate * p3 * (w_max - wnf_r[r, u]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - wpf_r[r, u]) / w_max
                        dn -= rate * p4 * wnf_r[r, u] / w_max
                    dp += h_step * (w_mid - wpf_r[r, u]) + anc_step * (wps_r[r, u] - wpf_r[r, u])
                    dn += h_step * (w_mid - wnf_r[r, u]) + anc_step * (wns_r[r, u] - wnf_r[r, u])
                    wp = wpf_r[r, u] + dp
                    wpf_r[r, u] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = wnf_r[r, u] + dn
                    wnf_r[r, u] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    wps_r[r, u] = qc * wps_r[r, u] + (1.0 - qc) * wpf_r[r, u]
                    wns_r[r, u] = qc * wns_r[r, u] + (1.0 - qc) * wnf_r[r, u]

                for ua in range(n_aud):
                    acpt_r[r, ua] = q_camp * acpt_r[r, ua] + (1.0 - q_camp) * (aet_r[r, ua] * gp / k_dnc)
                    acpw_r[r, ua] = q_camp * acpw_r[r, ua] + (1.0 - q_camp) * (aew_r[r, ua] * gp / k_dnc)
                    acnt_r[r, ua] = q_camp * acnt_r[r, ua] + (1.0 - q_camp) * (aet_r[r, ua] * gn / k_dnc)
                    acnw_r[r, ua] = q_camp * acnw_r[r, ua] + (1.0 - q_camp) * (aew_r[r, ua] * gn / k_dnc)
                    dp, dn = 0.0, 0.0
                    p1, p2, p3, p4 = acpt_r[r, ua] - theta_dnc, acpw_r[r, ua] - theta_dnc, acnt_r[r, ua] - theta_dnc, acnw_r[r, ua] - theta_dnc
                    if p1 > 0.0:
                        dp += rate * p1 * (w_max - awpf_r[r, ua]) / w_max
                        dn -= rate * p1 * awnf_r[r, ua] / w_max
                    if p2 > 0.0:
                        dp -= rate * p2 * awpf_r[r, ua] / w_max
                        dn += rate * p2 * (w_max - awnf_r[r, ua]) / w_max
                    if p3 > 0.0:
                        dp -= rate * p3 * awpf_r[r, ua] / w_max
                        dn += rate * p3 * (w_max - awnf_r[r, ua]) / w_max
                    if p4 > 0.0:
                        dp += rate * p4 * (w_max - awpf_r[r, ua]) / w_max
                        dn -= rate * p4 * awnf_r[r, ua] / w_max
                    dp += h_step * (w_mid - awpf_r[r, ua]) + anc_step * (awps_r[r, ua] - awpf_r[r, ua])
                    dn += h_step * (w_mid - awnf_r[r, ua]) + anc_step * (awns_r[r, ua] - awnf_r[r, ua])
                    wp = awpf_r[r, ua] + dp
                    awpf_r[r, ua] = w_max if wp > w_max else (0.0 if wp < 0.0 else wp)
                    wn = awnf_r[r, ua] + dn
                    awnf_r[r, ua] = w_max if wn > w_max else (0.0 if wn < 0.0 else wn)
                    awps_r[r, ua] = qc * awps_r[r, ua] + (1.0 - qc) * awpf_r[r, ua]
                    awns_r[r, ua] = qc * awns_r[r, ua] + (1.0 - qc) * awnf_r[r, ua]

    for k in range(4):
        if pressed[k] == 1:
            ups[k, n_up[k]] = n * 5
            n_up[k] += 1
    return (
        downs, ups, n_down, n_up,
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r,
        awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r,
        aud_sp_tot / (n * 0.005 * n_aud),
    )


def run_av_l5_episode(
    seed: int,
    phase: str,
    *,
    rng_seed: int,
    training: bool,
    kc_state: tuple[np.ndarray, ...],
    aud_state: tuple[np.ndarray, ...] | None = None,
    audio_mode: str = "sync",
    av_params: dict = AV_PLASTICITY_PARAMS,
) -> dict:
    """Run one causal audio-visual episode in the clean Level 5 COBA-2C + Spiking-VPN circuit."""
    conn = load_bilateral_connectome()
    cfg = DEFAULT_COBA_BRAIN_CFG
    kl, kr, d4, targets, _, _ = load_any_bilateral_stream(seed, phase)
    n = len(kl)
    dur_ms = n * 5

    pcm = jon_audio.waveform(dur_ms, seed)
    band = compute_auditory_6band_1ms(pcm)
    aud_band = pack_phase_control_audio(band, audio_mode)

    n_aud = int(av_params["n_aud_relays"])
    gains_list = av_params["aud_gains"]
    aud_gains = np.array([gains_list[ua // 6] for ua in range(n_aud)], dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    tonic_pam = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])
    tonic_ppl1 = np.column_stack([sample_real_tonic_da(n, rng) for _ in range(4)])

    t_arrays = [np.asarray(t, dtype=np.int64) for t in targets]
    starts = np.zeros(5, dtype=np.int64)
    for k in range(4):
        starts[k + 1] = starts[k] + len(t_arrays[k])
    t_flat = np.concatenate(t_arrays)

    wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r = [
        np.asarray(a, dtype=np.float64).copy() for a in kc_state
    ]
    if aud_state is None:
        w_mid = 0.5 * float(cfg["w_max"])
        awpf_l = np.full((7, n_aud), w_mid, dtype=np.float64)
        awnf_l, awps_l, awns_l = awpf_l.copy(), awpf_l.copy(), awpf_l.copy()
        awpf_r = np.full((4, n_aud), w_mid, dtype=np.float64)
        awnf_r, awps_r, awns_r = awpf_r.copy(), awpf_r.copy(), awpf_r.copy()
    else:
        awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r = [
            np.asarray(a, dtype=np.float64).copy() for a in aud_state
        ]

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    )
    aud_vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(av_params["dg_aud_sfa_ns"]),
        ref_steps=int(av_params["aud_ref_steps"]),
        tau_syn_ms=float(av_params["tau_aud_syn_ms"]),
    )
    kc_coeffs = pack_coba_kc_coeffs(
        dict(
            SPIKING_VPN_PARAMS,
            g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
            g_apl_max_ns=float(cfg["g_apl_max_ns"]),
            k_apl_sat=float(cfg["k_apl_sat"]),
            dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
        )
    )
    mbon_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"])
    )
    dn_coba_coeffs = pack_coba_2c_coeffs(
        COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"])
    )
    vnc_coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = init_vnc_premotor_state(4)

    res = _simulate_av_coba_fly(
        np.asarray(kl, dtype=np.float64), np.asarray(kr, dtype=np.float64), np.asarray(d4, dtype=np.float64), aud_band,
        conn["dend_l"], conn["bin_l"], conn["m2m_signed"], conn["dend_r"], conn["bin_r"],
        bg_exc, bg_inh, tonic_pam, tonic_ppl1,
        wpf_l, wnf_l, wps_l, wns_l, wpf_r, wnf_r, wps_r, wns_r,
        awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r,
        aud_gains, t_flat, starts, float(cfg["rate"]) if training else 0.0,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs, mbon_coba_coeffs, dn_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(av_params["g_aud_drive_ns"]), float(av_params["tau_aud_ad_s"]), float(av_params["g_aud_ad"]), float(av_params["aud_syn_scale"]),
        float(av_params["g_aud_mbon_exc_ns"]), float(av_params["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64), float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["cost"]), float(cfg["omission_drive"]), float(cfg["miss_drive"]),
        float(cfg["tau_tag_ms"]), float(cfg["tau_cap_tap_ms"]), float(cfg["tau_cap_wait_ms"]),
        float(cfg["c_wait"]), float(cfg["k_inh"]), float(LAMBDA), float(RELIEF_PARAMS.gamma_uM_per_spike),
        float(cfg["da_burst_uM"]), float(cfg["da_ves_u"]), float(cfg["tau_ves_rec_s"]),
        float(RELIEF_PARAMS.c_basal_uM), float(RELIEF_PARAMS.ec50_d1_uM), float(RELIEF_PARAMS.n1),
        float(cfg["tau_camp_s"]), float(RELIEF_PARAMS.k_dnc), float(cfg["theta_dnc"]),
        float(cfg["ltm_anchor_rate"]), float(cfg["homeo_rate"]), float(cfg["g_fb"]), float(cfg["tau_mbon_s"]),
        float(cfg["w_max"]), np.asarray(GAMMA_TAU_CONS_S, dtype=np.float64), np.asarray(GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(RIGHT_MBON_TAU_CONS_S, dtype=np.float64), np.asarray(RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]), float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]), float(cfg["g_m2m_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]), float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]), float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]), float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]), float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]),
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(VNC_PREMOTOR_PARAMS["x_on"]), float(VNC_PREMOTOR_PARAMS["x_off"]), int(VNC_PREMOTOR_PARAMS["min_release_ms"]),
    )
    downs = [res[0][k, : res[2][k]].copy() for k in range(4)]
    ups = [res[1][k, : res[3][k]].copy() for k in range(4)]
    return dict(
        downs=downs,
        ups=ups,
        targets=targets,
        kc_state=res[4:12],
        aud_state=res[12:20],
        aud_hz=float(res[20]),
    )


def transplant_av_weights(
    w_exc_base,
    w_inh_base,
    cmap: dict,
    kc_state: tuple[np.ndarray, ...],
    aud_state: tuple[np.ndarray, ...],
    exc_relays: list[int],
    inh_relays: list[int],
    av_params: dict = AV_PLASTICITY_PARAMS,
):
    """Transplant learned `KCg-d -> 11 MBON` AND `AMMC->WED -> 11 MBON` weights respecting Dale's law."""
    w_exc_tr, kc_stats = wb.transplant_kc_mbon_weights(w_exc_base, cmap, kc_state)
    w_exc_lil = w_exc_tr.tolil()
    w_inh_lil = w_inh_base.tolil()

    n_aud = int(av_params["n_aud_relays"])
    sc_exc = float(av_params["l2_w_aud_exc_scale"])
    sc_inh = float(av_params["l2_w_aud_inh_scale"])
    awpf_l, awnf_l, awps_l, awns_l, awpf_r, awnf_r, awps_r, awns_r = aud_state

    n_aud_exc_edges = 0
    n_aud_inh_edges = 0
    added_exc_syns = 0.0
    added_inh_syns = 0.0

    for grp, pols, w_mix, awpf, awnf, awps, awns in (
        (cmap["left_mbon_idxs"], wb.NATIVE_MBON_POL_L, GAMMA_W_SLOW_MIX, awpf_l, awnf_l, awps_l, awns_l),
        (cmap["right_mbon_idxs"], wb.NATIVE_MBON_POL_R, RIGHT_MBON_W_SLOW_MIX, awpf_r, awnf_r, awps_r, awns_r),
    ):
        for m, (_, midxs) in enumerate(grp):
            ws = float(w_mix[m])
            diff_a = ((1.0 - ws) * awpf[m] + ws * awps[m]) - ((1.0 - ws) * awnf[m] + ws * awns[m])
            for mi in midxs:
                for ua in range(n_aud):
                    eff = float(pols[m]) * float(diff_a[ua])
                    if eff > 0.0:
                        dw = sc_exc * eff
                        w_exc_lil[mi, exc_relays[ua]] = float(w_exc_lil[mi, exc_relays[ua]]) + dw
                        n_aud_exc_edges += 1
                        added_exc_syns += dw
                    elif eff < 0.0:
                        dw = sc_inh * (-eff)
                        w_inh_lil[mi, inh_relays[ua]] = float(w_inh_lil[mi, inh_relays[ua]]) + dw
                        n_aud_inh_edges += 1
                        added_inh_syns += dw

    w_exc_av = w_exc_lil.tocsr()
    w_inh_av = w_inh_lil.tocsr()
    assert np.all(w_exc_av.data >= 0.0) and np.all(w_inh_av.data >= 0.0), "Dale's law violated"
    return w_exc_av, w_inh_av, dict(
        kc_stats=kc_stats,
        n_aud_exc_edges=n_aud_exc_edges,
        n_aud_inh_edges=n_aud_inh_edges,
        added_exc_syns=round(added_exc_syns, 2),
        added_inh_syns=round(added_inh_syns, 2),
    )


def run_part_b(
    csr_data: dict,
    cmap: dict,
    w_exc_sp,
    w_inh_sp,
    coba_states: dict,
    audit_info: dict,
    part_a_res: dict,
    device: torch.device,
    *,
    cache_dir: Path = PART_B_CACHE,
    verify_mode: bool = False,
) -> dict:
    """Run Part B across all 6 seeds in Level 5 (clean circuit) and Level 2 (139k + MuJoCo)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    roots = csr_data["root_ids"]
    exc_relays = audit_info["structural_non_dn_relays"]["exc_relay_idxs"]
    inh_relays = audit_info["structural_non_dn_relays"]["inh_relay_idxs"]

    l5_per_seed: dict[str, dict] = {}
    l5_rows: list[dict] = []
    l5_offsets: list[dict[str, list[float]]] = []

    l2_per_seed: dict[str, dict] = {}
    l2_rows: list[dict] = []
    l2_offsets: list[dict[str, list[float]]] = []

    for seed in SEEDS_6:
        # 1) Level 5 vision-only-trained song baseline (matching bio_fly_6seed_coba)
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")
        r_vis_l5 = run_coba_bilateral_episode(
            kl_sg, kr_sg, d4_sg, t_sg,
            rng_seed=seed * 100 + 40, training=False,
            init_state=coba_states[seed]["pr"], cfg=DEFAULT_COBA_BRAIN_CFG,
        )
        sc_vis_l5, offs_vis_l5 = score_downs_with_hit_offsets(seed, "song", r_vis_l5["downs"], t_sg)

        # 2) Level 5 AV practice (with causal 120 BPM jon_audio, starting from post-singles state)
        av_pr = run_av_l5_episode(
            seed, "practice", rng_seed=seed * 100 + 30, training=True,
            kc_state=coba_states[seed]["tr"], aud_state=None, audio_mode="sync",
        )
        kc_av = av_pr["kc_state"]
        aud_av = av_pr["aud_state"]

        aw_diff_l = 0.75 * (aud_av[0] - aud_av[1]) + 0.25 * (aud_av[2] - aud_av[3])
        aw_diff_r = 0.75 * (aud_av[4] - aud_av[5]) + 0.25 * (aud_av[6] - aud_av[7])

        l5_seed_scores = dict(vision_trained=sc_vis_l5)
        l5_seed_offs = dict(vision_trained=offs_vis_l5)
        for arm in PART_B_AV_ARMS:
            r_arm = run_av_l5_episode(
                seed, "song", rng_seed=seed * 100 + 40, training=False,
                kc_state=kc_av, aud_state=aud_av, audio_mode=arm,
            )
            sc_a, offs_a = score_downs_with_hit_offsets(seed, "song", r_arm["downs"], t_sg)
            sc_a["aud_hz"] = round(r_arm["aud_hz"], 2)
            l5_seed_scores[arm] = sc_a
            l5_seed_offs[arm] = offs_a

        l5_per_seed[str(seed)] = dict(
            seed=int(seed),
            cohort="dev" if seed in DEV_SEEDS else "oos",
            practice_aud_hz=round(av_pr["aud_hz"], 2),
            learned_aud_diff_stats=dict(
                left_mean=round(float(aw_diff_l.mean()), 4),
                left_min=round(float(aw_diff_l.min()), 4),
                left_max=round(float(aw_diff_l.max()), 4),
                right_mean=round(float(aw_diff_r.mean()), 4),
                right_min=round(float(aw_diff_r.min()), 4),
                right_max=round(float(aw_diff_r.max()), 4),
            ),
            scores=l5_seed_scores,
        )
        l5_rows.append(l5_per_seed[str(seed)])
        l5_offsets.append(l5_seed_offs)

        # 3) Level 2 Transplant (139,248-neuron whole brain + compliant 3D MuJoCo legs, B=4 <= 6)
        vis_l2 = wb.prepare_causal_visual_inputs(seed, "song", cmap)
        dur_ms = 5 * vis_l2["n_frames"]
        ai, a_drive, _ = jon_audio.build(roots, dur_ms, seed)
        packed = build_4arm_sensory_requests(a_drive, PART_B_AV_ARMS)
        l2_path = cache_dir / f"s{seed}_l2.npz"
        rng_seed_l2 = seed * 100 + 99  # Matched identically to Part A draw 0!

        w_exc_av, w_inh_av, av_tr_stats = transplant_av_weights(
            w_exc_sp, w_inh_sp, cmap, kc_av, aud_av, exc_relays, inh_relays
        )
        if not l2_path.exists():
            print(f"[Part B] Running Level 2 AV-trained GPU (B=4) seed={seed} rng={rng_seed_l2}...", flush=True)
            res_l2 = wb.run_whole_brain_batched(
                wb._to_gpu_csr(w_exc_av, device),
                wb._to_gpu_csr(w_inh_av, device),
                cmap,
                n_frames=vis_l2["n_frames"],
                bg_hz_list=[2.0] * len(PART_B_AV_ARMS),
                vis_inputs_per_arm=[(vis_l2["vis_mat"], vis_l2["vis_idx"])] * len(PART_B_AV_ARMS),
                rng_seed=rng_seed_l2,
                shared_noise=True,
                sensory_spikes=(ai, packed),
                device=device,
            )
            mbon_idxs = [i for _, idxs in cmap["left_mbon_idxs"] + cmap["right_mbon_idxs"] for i in idxs]
            np.savez_compressed(
                l2_path,
                dn=res_l2["dn_spikes"].astype(np.uint8),
                mbon_rates_hz=(res_l2["spike_counts"][mbon_idxs].mean(axis=0) / (dur_ms / 1000.0)).astype(np.float32),
                exc_relay_hz=(res_l2["spike_counts"][exc_relays].mean(axis=0) / (dur_ms / 1000.0)).astype(np.float32),
                inh_relay_hz=(res_l2["spike_counts"][inh_relays].mean(axis=0) / (dur_ms / 1000.0)).astype(np.float32),
                v_bounds=np.array([res_l2["v_min_mv"], res_l2["v_max_mv"]], dtype=np.float32),
                wall_s=np.float32(res_l2["wall_s"]),
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        with np.load(l2_path) as z_l2:
            dn_l2 = z_l2["dn"]
            mbon_hz = [round(float(x), 2) for x in z_l2["mbon_rates_hz"]]
            exc_rhz = [round(float(x), 2) for x in z_l2["exc_relay_hz"]]
            inh_rhz = [round(float(x), 2) for x in z_l2["inh_relay_hz"]]
            v_bounds_l2 = [float(z_l2["v_bounds"][0]), float(z_l2["v_bounds"][1])]

        def _sim_b(b_idx: int):
            return leg.simulate_embodied_legs(dn_l2[:, :, b_idx].astype(np.float64), mode="compliant")

        with ThreadPoolExecutor(max_workers=4) as pool:
            phys_l2 = list(pool.map(_sim_b, range(len(PART_B_AV_ARMS))))

        # Include matched draw-0 vision_only & frozen_sync_audio from Part A!
        part_a_draw0 = next(r for r in part_a_res["replicates"] if r["seed"] == seed and r["draw_idx"] == 0)
        l2_seed_scores = dict(
            vision_only_frozen=part_a_draw0["scores"]["vision_only"],
            sync_audio_frozen=part_a_draw0["scores"]["sync_audio"],
        )
        # Recover exact draw-0 hit offsets from Part A cache for apples-to-apples pooled median
        with np.load(PART_A_CACHE / f"s{seed}_d0.npz") as z_a0:
            dn_a0 = z_a0["dn"]
        phys_a0_vis = leg.simulate_embodied_legs(dn_a0[:, :, 0].astype(np.float64), mode="compliant")
        phys_a0_sync = leg.simulate_embodied_legs(dn_a0[:, :, 1].astype(np.float64), mode="compliant")
        _, offs_a0_vis = score_downs_with_hit_offsets(seed, "song", phys_a0_vis["downs"], vis_l2["targets"], phys_a0_vis)
        _, offs_a0_sync = score_downs_with_hit_offsets(seed, "song", phys_a0_sync["downs"], vis_l2["targets"], phys_a0_sync)
        l2_seed_offs = dict(vision_only_frozen=offs_a0_vis, sync_audio_frozen=offs_a0_sync)

        for b_idx, arm in enumerate(PART_B_AV_ARMS):
            sc_b, offs_b = score_downs_with_hit_offsets(seed, "song", phys_l2[b_idx]["downs"], vis_l2["targets"], phys_l2[b_idx])
            l2_seed_scores[arm] = sc_b
            l2_seed_offs[arm] = offs_b

        l2_per_seed[str(seed)] = dict(
            seed=int(seed),
            cohort="dev" if seed in DEV_SEEDS else "oos",
            rng_seed=int(rng_seed_l2),
            v_bounds_mv=v_bounds_l2,
            mbon_mean_hz=mbon_hz,
            exc_relay_mean_hz=exc_rhz,
            inh_relay_mean_hz=inh_rhz,
            transplant_stats=av_tr_stats,
            scores=l2_seed_scores,
        )
        l2_rows.append(l2_per_seed[str(seed)])
        l2_offsets.append(l2_seed_offs)

    def _agg_b(rows, offs_list, arms, indices):
        return {
            arm: aggregate_condition_rows([rows[i]["scores"][arm] for i in indices], [offs_list[i][arm] for i in indices])
            for arm in arms
        }

    l5_arms = ("vision_trained",) + PART_B_AV_ARMS
    l2_arms = ("vision_only_frozen", "sync_audio_frozen") + PART_B_AV_ARMS
    all_i = list(range(len(SEEDS_6)))
    dev_i = [i for i, s in enumerate(SEEDS_6) if s in DEV_SEEDS]
    oos_i = [i for i, s in enumerate(SEEDS_6) if s in OOS_SEEDS]

    l5_contrasts = build_paired_contrast_suite(
        l5_rows,
        target_arm="av_trained_sync",
        control_arms=("vision_trained", "av_trained_shifted_187ms", "av_trained_antiphase_250ms", "av_trained_muted"),
        seed_ids=SEEDS_6,
    )["replicate_level"]

    l2_contrasts = build_paired_contrast_suite(
        l2_rows,
        target_arm="av_trained_sync",
        control_arms=("vision_only_frozen", "sync_audio_frozen", "av_trained_shifted_187ms", "av_trained_antiphase_250ms", "av_trained_muted"),
        seed_ids=SEEDS_6,
    )["replicate_level"]

    return dict(
        av_plasticity_params={k: list(v) if isinstance(v, tuple) else v for k, v in AV_PLASTICITY_PARAMS.items()},
        level5=dict(
            arms=list(l5_arms),
            all_6seed=_agg_b(l5_rows, l5_offsets, l5_arms, all_i),
            dev_3seed=_agg_b(l5_rows, l5_offsets, l5_arms, dev_i),
            oos_3seed=_agg_b(l5_rows, l5_offsets, l5_arms, oos_i),
            per_seed=l5_per_seed,
            paired_contrasts=l5_contrasts,
        ),
        level2=dict(
            arms=list(l2_arms),
            all_6seed=_agg_b(l2_rows, l2_offsets, l2_arms, all_i),
            dev_3seed=_agg_b(l2_rows, l2_offsets, l2_arms, dev_i),
            oos_3seed=_agg_b(l2_rows, l2_offsets, l2_arms, oos_i),
            per_seed=l2_per_seed,
            paired_contrasts=l2_contrasts,
        ),
    )


# ---------------------------------------------------------------------------
# 6. Markdown Report & Study Runner
# ---------------------------------------------------------------------------

def _fmt_med(val: float | None) -> str:
    return f"{val:.1f} ms" if val is not None else "—"


def render_readme(summary: dict) -> str:
    pa = summary["part_a_frozen_18rep"]
    pb = summary["part_b_av_plasticity"]
    aud = summary["flywire_auditory_audit"]
    unc = aud["unconstrained_hops"]
    neu = aud["neuropil_constrained_ammc_wed"]

    lines = [
        "# Level 2 Audio-Visual Whole-Fly Phase Control & Plasticity (`level2-audiovisual-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level2_audiovisual.py) · [Tests](../../tests/test_level2_audiovisual.py)",
        "",
        "Closes the statistical-power and plasticity gaps from [sensory-ladder-001](../sensory-ladder-001/README.md) across **6 seeds** (`7201–7203` development + `7301–7303` untouched out-of-sample) using strictly causal `jon_audio` 120 BPM backing percussion (zero chart note leakage, zero supervised beat labels) on the full **`139,248`-neuron FlyWire FAFB v783 whole brain + 3D compliant MuJoCo legs**.",
        "",
        "## Part A · Frozen Level 2 Phase-Control Benchmark (`6 Seeds × 3 Noise Draws = 18 Paired Replicates`)",
        "",
        "All 4 arms share identical per-replicate `2 Hz` whole-brain noise draws (`shared_noise=True`, `B = 4 <= 6` per GPU batch) and frozen vision-trained `KCg-d -> 11 MBON` weights (`coba_states_6seed.npz`), scored on compliant 3D MuJoCo legs on the unseen 32-bar `song` (`18 × 212 = 3,816` scheduled notes, `3,312` onsets):",
        "",
        "| Arm | Pooled `First Great+` (`n=18`) | Dev `7201–7203` FG+ | OOS `7301–7303` FG+ | Med `|dt|` (Pooled / Rep Mean) | `lazer_acc` | `exact_keys` | Misses (Total / Mean) | Mean Utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in pa["arms"]:
        p = pa["pooled"][arm]
        d = pa["dev_3seed"][arm]
        o = pa["oos_3seed"][arm]
        lines.append(
            f"| `{arm}` | **{p['first_great_per_note']*100:.2f}%** (`{p['first_great_count']}/{p['notes_total']}`) | "
            f"{d['first_great_per_note']*100:.2f}% (`{d['first_great_count']}/{d['notes_total']}`) | "
            f"{o['first_great_per_note']*100:.2f}% (`{o['first_great_count']}/{o['notes_total']}`) | "
            f"{_fmt_med(p['median_abs_ms_pooled'])} / {_fmt_med(p['median_abs_ms_mean_rep'])} | "
            f"**{p['lazer_acc']*100:.2f}%** | **{p['exact_keys']*100:.2f}%** | "
            f"{p['misses_total']} ({p['misses_per_replicate']:.1f}) | {p['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "### Part A · Paired Statistics (`sync_audio` vs. Controls, `n = 18` Replicates & `n = 6` Seed Means)",
        "",
        "| Contrast | Metric | Replicate Δ (`n=18`) | Rep 95% Boot CI | Rep Wilcoxon `p` | Seed-Mean Δ (`n=6`) | Seed Wilcoxon `p` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for ctrl in ("vision_only", "shifted_187ms", "antiphase_250ms"):
        c_key = f"sync_audio_minus_{ctrl}"
        for metric in ("first_great_per_note", "median_abs_ms", "lazer_acc", "exact_keys", "misses", "utility"):
            rc = pa["paired_contrasts"]["replicate_level"][c_key][metric]
            sc = pa["paired_contrasts"]["seed_mean_level"][c_key][metric]
            scale = 100.0 if metric in ("first_great_per_note", "lazer_acc", "exact_keys") else 1.0
            unit = "%" if scale == 100.0 else ""
            lines.append(
                f"| `sync - {ctrl}` | `{metric}` | {rc['mean_diff']*scale:+.3f}{unit} | "
                f"[{rc['boot_ci95_low']*scale:+.3f}{unit}, {rc['boot_ci95_high']*scale:+.3f}{unit}] | "
                f"`{rc['wilcoxon_p']:.4g}` | {sc['mean_diff']*scale:+.3f}{unit} | `{sc['wilcoxon_p']:.4g}` |"
            )

    lines.extend([
        "",
        "### Part A · Per-Seed Breakdown (Mean Across 3 Paired Noise Draws per Seed)",
        "",
        "| Seed (Cohort) | `vision_only` FG+ / Acc / Med | `sync_audio` FG+ / Acc / Med | `shifted_187ms` FG+ / Acc / Med | `antiphase_250ms` FG+ / Acc / Med |",
        "|---|---:|---:|---:|---:|",
    ])
    for s in SEEDS_6:
        coh = "Dev" if s in DEV_SEEDS else "OOS"
        ps = pa["per_seed"][str(s)]
        cols = []
        for arm in pa["arms"]:
            r = ps[arm]
            cols.append(f"{r['first_great_per_note']*100:.2f}% / {r['lazer_acc']*100:.2f}% / {_fmt_med(r['median_abs_ms_mean_rep'])}")
        lines.append(f"| `{s}` ({coh}) | {cols[0]} | {cols[1]} | {cols[2]} | {cols[3]} |")

    lines.extend([
        "",
        "## Part B · FlyWire FAFB v783 Auditory-to-MB / DN Anatomical Audit",
        "",
        f"Audited directly on `flywire_v783_csr.npz` (`connections_princeton.csv.gz`, minimum threshold `{aud['min_csr_syn_threshold']}` synapses) from all **`{aud['n_jo_ab']}`** `JO-A/B` mechanosensory roots:",
        "",
        "| Pathway Stage | Total Neurons | KCs (`KCg-d`) | MBONs (`12 Target`) | DANs | DNs (`4 Target`) | `LAL018_R` |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| Unconstrained 1-hop (`JO-A/B -> X`) | {unc['1_hop']['total']:,} | {unc['1_hop']['kc_all']} ({unc['1_hop']['kc_gd']}) | {unc['1_hop']['mbon_all']} ({unc['1_hop']['mbon_target_12']}) | {unc['1_hop']['dan']} | {unc['1_hop']['dn_all']} ({unc['1_hop']['dn_target_4']}) | {unc['1_hop']['lal018_r']} |",
        f"| Unconstrained 2-hop | {unc['2_hop']['total']:,} | {unc['2_hop']['kc_all']} ({unc['2_hop']['kc_gd']}) | {unc['2_hop']['mbon_all']} ({unc['2_hop']['mbon_target_12']}) | {unc['2_hop']['dan']} | {unc['2_hop']['dn_all']} ({unc['2_hop']['dn_target_4']}) | {unc['2_hop']['lal018_r']} |",
        f"| Unconstrained 3-hop | {unc['3_hop']['total']:,} | {unc['3_hop']['kc_all']:,} ({unc['3_hop']['kc_gd']}) | {unc['3_hop']['mbon_all']} ({unc['3_hop']['mbon_target_12']}) | {unc['3_hop']['dan']} | {unc['3_hop']['dn_all']:,} ({unc['3_hop']['dn_target_4']}) | {unc['3_hop']['lal018_r']} |",
        f"| Neuropil `AMMC` 1-hop (`{neu['jo_ammc_edges']:,}` edges) | {neu['ammc_1hop']['total']:,} | {neu['ammc_1hop']['kc_all']} ({neu['ammc_1hop']['kc_gd']}) | {neu['ammc_1hop']['mbon_all']} ({neu['ammc_1hop']['mbon_target_12']}) | {neu['ammc_1hop']['dan']} | {neu['ammc_1hop']['dn_all']} ({neu['ammc_1hop']['dn_target_4']}) | {neu['ammc_1hop']['lal018_r']} |",
        f"| Neuropil `AMMC -> WED` 2-hop (`{neu['ammc_wed_edges']:,}` edges, `{neu['ammc_wed_relay_count']}` relays) | {neu['wed_2hop']['total']:,} | {neu['wed_2hop']['kc_all']} ({neu['wed_2hop']['kc_gd']}) | {neu['wed_2hop']['mbon_all']} ({neu['wed_2hop']['mbon_target_12']}) | {neu['wed_2hop']['dan']} | {neu['wed_2hop']['dn_all']} ({neu['wed_2hop']['dn_target_4']}) | {neu['wed_2hop']['lal018_r']} |",
        f"| Neuropil `WED` 3rd-hop (`WED_2hop -> X`) | {neu['wed_to_3rd_hop']['total']:,} | {neu['wed_to_3rd_hop']['kc_all']} ({neu['wed_to_3rd_hop']['kc_gd']}) | {neu['wed_to_3rd_hop']['mbon_all']} ({neu['wed_to_3rd_hop']['mbon_target_12']}) | {neu['wed_to_3rd_hop']['dan']} | {neu['wed_to_3rd_hop']['dn_all']:,} ({neu['wed_to_3rd_hop']['dn_target_4']}) | {neu['wed_to_3rd_hop']['lal018_r']} |",
        "",
        f"- **Exact `WED_2hop` Direct Contacts:** `{neu['wed_2hop_to_kcgd']['n_kcgd_receiving']}/{neu['wed_2hop_to_kcgd']['n_kcgd_total']}` `KCg-d` neurons (`+{neu['wed_2hop_to_kcgd']['exc_syns']}/-{neu['wed_2hop_to_kcgd']['inh_syns']}` syns); `6` of `11` bilateral MBONs + `MBON20_L` (notably `MBON35_L`: `-289` syns, `MBON32_L`: `-43` syns, `MBON32_R`: `+40` syns, `MBON27_R`: `+5/-15` syns, `MBON11_L`: `-13` syns); all `4` target DNs (`DNp42_L`: `+{neu['wed_2hop_to_target_dn4']['DNp42_L']['exc_syns']}/-{neu['wed_2hop_to_target_dn4']['DNp42_L']['inh_syns']}`, `DNg13_L`: `+{neu['wed_2hop_to_target_dn4']['DNg13_L']['exc_syns']}/-{neu['wed_2hop_to_target_dn4']['DNg13_L']['inh_syns']}`, `DNa03_R`: `+{neu['wed_2hop_to_target_dn4']['DNa03_R']['exc_syns']}/-{neu['wed_2hop_to_target_dn4']['DNa03_R']['inh_syns']}`, `DNa02_R`: `+{neu['wed_2hop_to_target_dn4']['DNa02_R']['exc_syns']}/-{neu['wed_2hop_to_target_dn4']['DNa02_R']['inh_syns']}`).",
        "",
        "## Part B · Audio-Visual Plasticity (`practice` with 120 BPM Beat → Unseen `song`, 6 Seeds)",
        "",
        "### Level 5 Clean Circuit (`295 KCg-d + 24 AMMC/WED Relays -> 11 MBON` via Local Dop1R1/Dop1R2)",
        "",
        "| Condition | 6-Seed `First Great+` | Dev (`7201–7203`) FG+ | OOS (`7301–7303`) FG+ | Med `|dt|` (Pooled / Mean) | `lazer_acc` | `exact_keys` | Misses | Utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in pb["level5"]["arms"]:
        a = pb["level5"]["all_6seed"][arm]
        d = pb["level5"]["dev_3seed"][arm]
        o = pb["level5"]["oos_3seed"][arm]
        lines.append(
            f"| `{arm}` | **{a['first_great_per_note']*100:.2f}%** (`{a['first_great_count']}/{a['notes_total']}`) | "
            f"{d['first_great_per_note']*100:.2f}% | {o['first_great_per_note']*100:.2f}% | "
            f"{_fmt_med(a['median_abs_ms_pooled'])} / {_fmt_med(a['median_abs_ms_mean_rep'])} | "
            f"**{a['lazer_acc']*100:.2f}%** | **{a['exact_keys']*100:.2f}%** | "
            f"{a['misses_total']} ({a['misses_per_replicate']:.1f}) | {a['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "| Level 5 Paired Contrast (`n=6` Seeds) | `First Great+` Δ (95% CI, `p`) | `median |dt|` Δ (`p`) | `lazer_acc` Δ (95% CI, `p`) | `exact_keys` Δ (95% CI, `p`) |",
        "|---|---|---|---|---|",
    ])
    for ctrl in ("vision_trained", "av_trained_shifted_187ms", "av_trained_antiphase_250ms", "av_trained_muted"):
        c = pb["level5"]["paired_contrasts"][f"av_trained_sync_minus_{ctrl}"]
        fg = c["first_great_per_note"]
        md = c["median_abs_ms"]
        ac = c["lazer_acc"]
        ex = c["exact_keys"]
        lines.append(
            f"| `av_sync - {ctrl}` | {fg['mean_diff']*100:+.2f}% ([{fg['boot_ci95_low']*100:+.2f}%, {fg['boot_ci95_high']*100:+.2f}%], `p={fg['wilcoxon_p']:.4g}`) | "
            f"{md['mean_diff']:+.2f} ms (`p={md['wilcoxon_p']:.4g}`) | "
            f"{ac['mean_diff']*100:+.2f}% ([{ac['boot_ci95_low']*100:+.2f}%, {ac['boot_ci95_high']*100:+.2f}%], `p={ac['wilcoxon_p']:.4g}`) | "
            f"{ex['mean_diff']*100:+.2f}% ([{ex['boot_ci95_low']*100:+.2f}%, {ex['boot_ci95_high']*100:+.2f}%], `p={ex['wilcoxon_p']:.4g}`) |"
        )

    lines.extend([
        "",
        "### Level 2 Whole-Brain (`139,248` Neurons + Compliant 3D MuJoCo Legs) Transplant (`n = 6` Seeds)",
        "",
        "| Condition | 6-Seed `First Great+` | Dev (`7201–7203`) FG+ | OOS (`7301–7303`) FG+ | Med `|dt|` (Pooled / Mean) | `lazer_acc` | `exact_keys` | Misses | Utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in pb["level2"]["arms"]:
        a = pb["level2"]["all_6seed"][arm]
        d = pb["level2"]["dev_3seed"][arm]
        o = pb["level2"]["oos_3seed"][arm]
        lines.append(
            f"| `{arm}` | **{a['first_great_per_note']*100:.2f}%** (`{a['first_great_count']}/{a['notes_total']}`) | "
            f"{d['first_great_per_note']*100:.2f}% | {o['first_great_per_note']*100:.2f}% | "
            f"{_fmt_med(a['median_abs_ms_pooled'])} / {_fmt_med(a['median_abs_ms_mean_rep'])} | "
            f"**{a['lazer_acc']*100:.2f}%** | **{a['exact_keys']*100:.2f}%** | "
            f"{a['misses_total']} ({a['misses_per_replicate']:.1f}) | {a['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "| Level 2 Paired Contrast (`n=6` Seeds, Matched Draw 0) | `First Great+` Δ (95% CI, `p`) | `median |dt|` Δ (`p`) | `lazer_acc` Δ (95% CI, `p`) | `exact_keys` Δ (95% CI, `p`) |",
        "|---|---|---|---|---|",
    ])
    for ctrl in ("vision_only_frozen", "sync_audio_frozen", "av_trained_shifted_187ms", "av_trained_antiphase_250ms", "av_trained_muted"):
        c = pb["level2"]["paired_contrasts"][f"av_trained_sync_minus_{ctrl}"]
        fg = c["first_great_per_note"]
        md = c["median_abs_ms"]
        ac = c["lazer_acc"]
        ex = c["exact_keys"]
        lines.append(
            f"| `av_sync - {ctrl}` | {fg['mean_diff']*100:+.2f}% ([{fg['boot_ci95_low']*100:+.2f}%, {fg['boot_ci95_high']*100:+.2f}%], `p={fg['wilcoxon_p']:.4g}`) | "
            f"{md['mean_diff']:+.2f} ms (`p={md['wilcoxon_p']:.4g}`) | "
            f"{ac['mean_diff']*100:+.2f}% ([{ac['boot_ci95_low']*100:+.2f}%, {ac['boot_ci95_high']*100:+.2f}%], `p={ac['wilcoxon_p']:.4g}`) | "
            f"{ex['mean_diff']*100:+.2f}% ([{ex['boot_ci95_low']*100:+.2f}%, {ex['boot_ci95_high']*100:+.2f}%], `p={ex['wilcoxon_p']:.4g}`) |"
        )

    lines.extend([
        "",
        "## Replay & Verification",
        "",
        "```powershell",
        "$env:VISUAL_KC_CACHE=\".cache/visual-002\"",
        r".\.venv\Scripts\python.exe -m synapses.level2_audiovisual --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_level2_audiovisual.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, verify: bool = False) -> dict:
    """Execute or verify the complete Level 2 audio-visual phase-control and plasticity study."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csr_data = wb.load_flywire_v783_csr()
    cmap = wb.build_circuit_index_map(csr_data)
    w_exc_sp, w_inh_sp = wb.split_exc_inh_csr(csr_data)
    w_inh_gpu = wb._to_gpu_csr(w_inh_sp, device)

    coba_states = load_or_train_coba_states_6seed(SEEDS_6)
    audit_info = audit_flywire_auditory_paths(csr_data, cmap)
    part_a_res = run_part_a(
        csr_data, cmap, w_exc_sp, w_inh_gpu, coba_states, device,
        verify_only_subset=verify,
    )
    part_b_res = run_part_b(
        csr_data, cmap, w_exc_sp, w_inh_sp, coba_states, audit_info, part_a_res, device,
        verify_mode=verify,
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived["flywire_auditory_audit"]["unconstrained_hops"] == audit_info["unconstrained_hops"]
        assert archived["flywire_auditory_audit"]["neuropil_constrained_ammc_wed"] == audit_info["neuropil_constrained_ammc_wed"]
        assert archived["part_a_frozen_18rep"]["pooled"] == part_a_res["pooled"]
        assert archived["part_a_frozen_18rep"]["paired_contrasts"] == part_a_res["paired_contrasts"]
        assert archived["part_b_av_plasticity"]["level5"]["all_6seed"] == part_b_res["level5"]["all_6seed"]
        assert archived["part_b_av_plasticity"]["level2"]["all_6seed"] == part_b_res["level2"]["all_6seed"]
        print("VERIFIED: level2-audiovisual-001 audit, 18-replicate Part A, and 6-seed Level 5 + Level 2 Part B match archived summary.json!")
        return archived

    total_wall_s = time.perf_counter() - t0
    summary = dict(
        name="level2-audiovisual-001",
        device=str(torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        torch_version=str(torch.__version__),
        total_wall_s=round(total_wall_s, 1),
        dev_seeds=list(DEV_SEEDS),
        oos_seeds=list(OOS_SEEDS),
        all_seeds=list(SEEDS_6),
        flywire_auditory_audit=audit_info,
        part_a_frozen_18rep=part_a_res,
        part_b_av_plasticity=part_b_res,
    )
    study_manifest = dict(
        name="level2-audiovisual-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dev_seeds=list(DEV_SEEDS),
        oos_seeds=list(OOS_SEEDS),
        n_noise_draws=N_NOISE_DRAWS,
        part_a_arms=list(PART_A_ARMS),
        part_b_arms=list(PART_B_AV_ARMS),
        shift_187ms=SHIFT_187_MS,
        antiphase_250ms=ANTIPHASE_250_MS,
        coba_6seed_npz=str(COBA_6SEED_NPZ),
        coba_6seed_sha256=sha(COBA_6SEED_NPZ),
        av_plasticity_params=part_b_res["av_plasticity_params"],
    )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "study.json", study_manifest)
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    print(f"Completed level2-audiovisual-001 in {total_wall_s:.1f}s -> {out}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run_study(out=args.out, verify=args.verify)

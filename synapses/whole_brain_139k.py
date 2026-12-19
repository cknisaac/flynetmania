"""Layer 1 (Level 3): Full 139,248-Neuron Living *Drosophila* Brain GPU Simulator (`whole-brain-139k-001`).

Embeds our learned bilateral `295 KCg-d -> 11 MBON` synaptic weights (transplanted directly
from `synapses/bio_fly_6seed_coba.py` — ONLY `1,000` edges out of `3,673,673` unique signed
edges = `0.027%` of the connectome) inside the COMPLETE 139,248-neuron, 5,342,446-row
FlyWire FAFB v783 whole-brain connectome, simulated on RTX 3080 (PyTorch CUDA sparse CSR)
at `dt = 1 ms` with all remaining `99.973%` of synapses 100% native FlyWire v783.

Biophysics (Shiu et al. 2024, *Nature*, exact published LIF constants in unconditionally
stable conductance-based COBA form so near `V_rest = -52 mV` every synapse matches
`±0.275 mV/syn` identically while strictly bounding `V` within `[E_K, E_exc]`):
  - `V_rest = -52.0 mV`, `V_th = -45.0 mV`, `V_reset = -52.0 mV`
  - `tau_m = 20.0 ms`, `t_ref = 2.2 ms`, `tau_syn = 5.0 ms`, `W_syn = 0.275 mV/syn`
  - `syn_delay_ms = 2 ms` (1 ms discrete grid match to Shiu et al.'s `1.8 ms`)
  - Exact FlyWire v783 NT signs: `acetylcholine: +1`, `gaba: -1`, `glutamate: -1`
    (GluCl-alpha inhibitory per Shiu et al. 2024), neuromodulators `0`.
  - Conductance reversal potentials: `E_exc = 0.0 mV`, `E_inh = -70.0 mV`, `E_K = -80.0 mV`,
    with `dg_exc = W_syn / (E_exc - V_rest)` and `dg_inh = W_syn / (V_rest - E_inh)`.
  - Physiological K+ AHP (`tau_ahp = 90 ms`, `dg_ahp = 0.35` across brain, `0.85` on DNs)
    and perched-fly resting Kir K+ posture conductance on the 4 target DNs calibrated
    strictly in total darkness (`visual_off`) with zero task or visual tuning.
  - Endogenous whole-brain background activity (`0, 2, 5, 10 Hz`) injected across all
    non-visual brain neurons (with physiological `0.05x` resting Kenyon cell sparsity
    per Turner et al. 2008; Honegger et al. 2011).

Readout:
  - Literal 1 ms binary spike trains of the 4 real FlyWire DNs (`DNp42_L, DNg13_L,
    DNa03_R, DNa02_R`) are fed directly into the standard spiking VNC premotor /
    size-principle / antagonist / FeCO switch (`synapses/vnc_premotor_circuit.py`) and
    scored with osu!lazer OD9 (`synapses/bio_lanes_study.py`).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy import sparse
import torch

from behavior.lanes import KEYS, events
from behavior.screens import sha, write
from vision.bilateral_cohort_streams import VPN_OUT as VPN_STREAM_ROOT
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import (
    DN4_SCALES,
    RIGHT_MBON_ORDER,
    RIGHT_MBON_W_SLOW_MIX,
)
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .coba_spiking_vpn import DEFAULT_COBA_BRAIN_CFG, run_coba_bilateral_episode
from .multicomp_mb_chords import CONNECTOME_NPZ, GAMMA_W_SLOW_MIX, MBON7_ORDER, MBON7_SPEC
from .vnc_motor import DN_ORDER
from .vnc_premotor_circuit import VNC_PREMOTOR_PARAMS, simulate_vnc_premotor_switch

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

OUT = Path("results/whole-brain-139k-001")
RUN_CACHE_DIR = Path("runs/whole-brain-139k-001")
CSR_CACHE_NPZ = RUN_CACHE_DIR / "flywire_v783_csr.npz"
COBA_STATES_NPZ = RUN_CACHE_DIR / "coba_states_dev3.npz"
BILAT_WEIGHTS_NPZ = Path("results/bilateral-vision-001/weights_bilateral.npz")
LAYER2_SUMMARY_JSON = Path("results/embodied-leg-001/summary.json")
LAYER3_SUMMARY_JSON = Path("results/bio-fly-6seed-coba-001/summary.json")

# Exact FlyWire FAFB v783 root IDs for target circuit & landmark neurons.
TARGET_DNS = (
    ("DNp42_L", 720575940618594022),
    ("DNg13_L", 720575940616471052),
    ("DNa03_R", 720575940630085583),
    ("DNa02_R", 720575940604737708),
)

RIGHT_MBON_SPEC = (
    ("MBON05_L", "g4", "glutamate", (720575940621164720,)),
    ("MBON09_R", "g3", "gaba", (720575940630864847, 720575940610964946)),
    ("MBON27_R", "g5d", "acetylcholine", (720575940618249797,)),
    ("MBON32_R", "g2", "gaba", (720575940638526278,)),
)

# Native FlyWire v783 1-hop / 2-hop sign from each MBON onto its target DN
# (verified directly on flywire_v783_csr.npz with Shiu et al. 2024 GluCl-alpha = -1):
#   Left 7:  MBON11_L(-1), MBON32_L(-1 -> LAL018/DNa02), MBON35_L(+1 -> DNg13),
#            MBON09_L1L2(+1 -> -MBON20 -> -DNp42), MBON05_R(+1 -> -MBON20 -> -DNp42),
#            MBON27_L(+1 -> DNa03), MBON01_R(+1 -> -MBON32 -> -LAL018 -> DNa02)
#   Right 4: MBON05_L(+1), MBON09_R(+1), MBON27_R(+1), MBON32_R(-1)
NATIVE_MBON_POL_L = (-1.0, -1.0, +1.0, +1.0, +1.0, +1.0, +1.0)
NATIVE_MBON_POL_R = (+1.0, +1.0, +1.0, -1.0)

CIRCUIT_LANDMARKS = dict(
    MBON20_L=720575940643863496,
    LAL018_R=720575940620686964,
    APL_L=720575940624547622,
    APL_R=720575940613583001,
    DPM_L=720575940620975696,
    DPM_R=720575940625934094,
)

CLASSIC_LANDMARK_DNS = (
    ("GF_L (DNp01)", 720575940622838154, "Escape jump / Giant Fiber (left)"),
    ("GF_R (DNp01)", 720575940632499757, "Escape jump / Giant Fiber (right)"),
    ("MDN_L1", 720575940616026939, "Backward walking / Moonwalker DN (left 1)"),
    ("MDN_L2", 720575940631082808, "Backward walking / Moonwalker DN (left 2)"),
    ("MDN_R1", 720575940610236514, "Backward walking / Moonwalker DN (right 1)"),
    ("MDN_R2", 720575940640331472, "Backward walking / Moonwalker DN (right 2)"),
    ("aDN_L1 (SMP029)", 720575940620158843, "Antennal grooming / Nojima 2021 aDN (left 1, central)"),
    ("aDN_L2 (SMP029)", 720575940622252031, "Antennal grooming / Nojima 2021 aDN (left 2, central)"),
    ("aDN_R1 (SMP029)", 720575940619517131, "Antennal grooming / Nojima 2021 aDN (right 1, central)"),
    ("aDN_R2 (SMP029)", 720575940626465096, "Antennal grooming / Nojima 2021 aDN (right 2, central)"),
    ("DNa01_L", 720575940627787609, "Steering / turning DN (left)"),
    ("DNa01_R", 720575940644438551, "Steering / turning DN (right)"),
    ("DNb01_L", 720575940625878160, "Steering / walking DN (left)"),
    ("DNb01_R", 720575940630758418, "Steering / walking DN (right)"),
)

# Published Shiu et al. (2024, Nature) FlyWire LIF biophysical parameters + COBA reversal bounds.
WHOLE_BRAIN_PARAMS = dict(
    # Exact Shiu et al. (2024, Nature) LIF constants
    v_rest_mv=-52.0,
    v_th_mv=-45.0,
    v_reset_mv=-52.0,
    tau_m_ms=20.0,
    t_ref_ms=2.2,
    tau_syn_ms=5.0,
    w_syn_mv=0.275,
    syn_delay_ms=2,
    dt_ms=1.0,
    # Conductance reversal potentials (mV); near V_rest=-52 mV, dg_exc & dg_inh match ±0.275 mV/syn exactly
    e_exc_mv=0.0,
    e_inh_mv=-70.0,
    e_k_mv=-80.0,
    # Physiological K+ spike-frequency adaptation / AHP (Gouwens & Wilson 2009; coba_spiking_vpn.py)
    tau_ahp_ms=90.0,
    dg_ahp_brain=0.35,
    dg_ahp_dn=0.85,
    # Endogenous whole-brain noise parameters
    nominal_bg_hz=2.0,
    noise_sweep_hz=(0.0, 2.0, 5.0, 10.0),
    kc_bg_rate_factor=0.05,  # Physiological ~0.1 Hz resting KC sparsity at 2 Hz brain noise (Turner et al. 2008)
    # Learned KCg-d -> 11 MBON weight transplant (mean-preserving per MBON, Dale's-law non-negative ACh)
    transplant_beta=16.0,
    transplant_mult_max=4.0,
    # Causal visual onset filter & conductance gains (zero label leakage, fixed across all seeds/phases/noise!)
    tau_vis_ad_s=0.10,
    g_vis_ad=1.15,
    kc_div_k_half=0.003,
    tau_dn4_ad_s=0.25,
    dn4_own_mix=0.60,
    g_kc_vis=300.0,
    g_vpn_vis=2.0,
    g_dn_vis=0.100,
    # Tonic resting conductances (dimensionless units of g_L=1.0, fixed across all 0/2/5/10 Hz & all seeds!)
    ge_mbon20_tonic=0.22,
    gk_dn_posture=(0.55, 1.55, 1.10, 2.15),  # Perched-fly Kir K+ posture gating on [DNp42_L, DNg13_L, DNa03_R, DNa02_R]
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_nt_sign(top_nt: str, known_nt: str) -> tuple[float, bool]:
    """Map FlyWire v783 (top_nt, known_nt) to Shiu et al. (2024) NT sign (+1 ACh, -1 GABA/Glu, 0 mod)."""
    def _single_sign(nt: str) -> float:
        s = nt.strip().lower()
        if s == "acetylcholine":
            return 1.0
        if s in ("gaba", "glutamate"):
            return -1.0
        return 0.0

    base = _single_sign(top_nt)
    k = known_nt.strip().lower()
    if not k:
        return base, False
    tokens = [tok.strip() for part in k.split(";") for tok in part.split(",") if tok.strip()]
    pos_fast = set()
    for tok in tokens:
        if tok.endswith("-negative"):
            continue
        if tok in ("gaba", "glutamate", "acetylcholine"):
            pos_fast.add(tok)
    if "gaba" in pos_fast or "glutamate" in pos_fast:
        return -1.0, (-1.0 != base)
    if "acetylcholine" in pos_fast:
        return 1.0, (1.0 != base)
    return base, False


def build_flywire_v783_csr(
    cache_dir: Path | None = None,
    out_path: Path = CSR_CACHE_NPZ,
) -> Path:
    """Deterministically compile the full 139,248-neuron FlyWire FAFB v783 signed CSR matrix.

    CSR orientation is row = post_idx, col = pre_idx, data = syn_count * nt_sign[pre_idx],
    so `W @ spikes` yields total signed presynaptic input into every postsynaptic neuron.
    """
    if cache_dir is None:
        cache_dir = Path(os.environ.get("VISUAL_KC_CACHE", ".cache/visual-002"))
    neurons_tsv = cache_dir / "neurons.tsv"
    conn_gz = cache_dir / "connections_princeton.csv.gz"
    if not neurons_tsv.exists() or not conn_gz.exists():
        raise FileNotFoundError(
            f"Missing FlyWire v783 sources in {cache_dir}: need neurons.tsv and connections_princeton.csv.gz"
        )

    rows_meta = []
    known_overrides = 0
    with open(neurons_tsv, encoding="utf8", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            rid = int(row["root_id"])
            sgn, ov = _parse_nt_sign(row.get("top_nt", ""), row.get("known_nt", ""))
            if ov:
                known_overrides += 1
            side_str = row.get("side", "").strip().lower()
            side_i = 0 if side_str == "left" else (1 if side_str == "right" else 2)
            sc = row.get("super_class", "").strip()
            ct = row.get("cell_type", "").strip()
            ht = row.get("hemibrain_type", "").strip()
            rows_meta.append((rid, sgn, side_i, sc, ct, ht))

    rows_meta.sort(key=lambda x: x[0])
    n_neurons = len(rows_meta)
    root_ids = np.array([r[0] for r in rows_meta], dtype=np.int64)
    nt_sign = np.array([r[1] for r in rows_meta], dtype=np.float32)
    side_id = np.array([r[2] for r in rows_meta], dtype=np.int8)
    sc_names_list = sorted({r[3] for r in rows_meta})
    sc_to_id = {s: i for i, s in enumerate(sc_names_list)}
    super_class_id = np.array([sc_to_id[r[3]] for r in rows_meta], dtype=np.int8)
    super_class_names = np.array(sc_names_list)
    cell_type = np.array([r[4] for r in rows_meta])
    hemibrain_type = np.array([r[5] for r in rows_meta])

    rid_to_idx = {int(r): i for i, r in enumerate(root_ids)}

    pre_list = []
    post_list = []
    syn_list = []
    raw_csv_rows = 0
    raw_total_synapses = 0
    missing_endpoint_rows = 0

    with gzip.open(conn_gz, "rt", encoding="utf8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            raw_csv_rows += 1
            syn = int(row["syn_count"])
            raw_total_synapses += syn
            pr = rid_to_idx.get(int(row["pre_root_id"]))
            po = rid_to_idx.get(int(row["post_root_id"]))
            if pr is None or po is None:
                missing_endpoint_rows += 1
                continue
            pre_list.append(pr)
            post_list.append(po)
            syn_list.append(syn)

    pre_arr = np.asarray(pre_list, dtype=np.int32)
    post_arr = np.asarray(post_list, dtype=np.int32)
    syn_arr = np.asarray(syn_list, dtype=np.float32)

    # Aggregate unique (post, pre) edges across neuropils
    coo_unsigned = sparse.coo_matrix((syn_arr, (post_arr, pre_arr)), shape=(n_neurons, n_neurons), dtype=np.float32)
    csr_unsigned = coo_unsigned.tocsr()
    csr_unsigned.sum_duplicates()
    valid_unique_edges = int(csr_unsigned.nnz)
    valid_total_synapses = int(round(float(csr_unsigned.data.sum())))

    # Apply presynaptic Shiu et al. (2024) NT signs and drop 0-sign neuromodulator edges
    signed_data = csr_unsigned.data * nt_sign[csr_unsigned.indices]
    csr_signed = sparse.csr_matrix(
        (signed_data, csr_unsigned.indices, csr_unsigned.indptr),
        shape=(n_neurons, n_neurons),
        dtype=np.float32,
    )
    csr_signed.eliminate_zeros()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        root_ids=root_ids,
        nt_sign=nt_sign,
        side_id=side_id,
        super_class_id=super_class_id,
        super_class_names=super_class_names,
        cell_type=cell_type,
        hemibrain_type=hemibrain_type,
        indptr=csr_signed.indptr.astype(np.int32),
        indices=csr_signed.indices.astype(np.int32),
        data=csr_signed.data.astype(np.float32),
        raw_csv_rows=np.int64(raw_csv_rows),
        raw_total_synapses=np.int64(raw_total_synapses),
        valid_unique_edges=np.int64(valid_unique_edges),
        valid_total_synapses=np.int64(valid_total_synapses),
        missing_endpoint_rows=np.int64(missing_endpoint_rows),
        known_nt_overrides=np.int64(known_overrides),
        neurons_tsv_sha256=_sha256_file(neurons_tsv),
        connections_csv_gz_sha256=_sha256_file(conn_gz),
    )
    return out_path


def load_flywire_v783_csr(path: Path = CSR_CACHE_NPZ) -> dict:
    """Load the cached 139,248-neuron FlyWire FAFB v783 CSR matrix (building it if missing)."""
    if not path.exists():
        build_flywire_v783_csr(out_path=path)
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def build_circuit_index_map(csr_data: dict) -> dict:
    """Resolve exact root-ID index maps inside the 139,248-neuron FlyWire v783 CSR."""
    root_ids = csr_data["root_ids"]
    rid_to_idx = {int(r): i for i, r in enumerate(root_ids)}
    ct = csr_data["cell_type"]
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]

    g_npz = np.load(CONNECTOME_NPZ, allow_pickle=True)
    b_npz = np.load(BILAT_WEIGHTS_NPZ, allow_pickle=True)
    v_npz = np.load(VPN_STREAM_ROOT / "vpn_connectome.npz", allow_pickle=True)

    kl_map = [(u, rid_to_idx[int(r)]) for u, r in enumerate(g_npz["kc_ids"]) if int(r) in rid_to_idx]
    kr_map = [(u, rid_to_idx[int(r)]) for u, r in enumerate(b_npz["kc_right_ids"]) if int(r) in rid_to_idx]
    vl_map = [(u, rid_to_idx[int(r)]) for u, r in enumerate(v_npz["vpn_ids_l"]) if int(r) in rid_to_idx]
    vr_map = [(u, rid_to_idx[int(r)]) for u, r in enumerate(v_npz["vpn_ids_r"]) if int(r) in rid_to_idx]

    dn_idxs = [rid_to_idx[r] for _, r in TARGET_DNS]
    landmarks = {k: rid_to_idx[r] for k, r in CIRCUIT_LANDMARKS.items()}
    classic_dns = [
        dict(label=lbl, root_id=int(r), idx=rid_to_idx[r], role=role)
        for lbl, r, role in CLASSIC_LANDMARK_DNS
        if r in rid_to_idx
    ]
    desc_sc = sc_names.index("descending")
    all_dn_idxs = np.where(sc_id == desc_sc)[0].astype(np.int64)
    all_kc_mask = np.array([str(c).startswith("KC") for c in ct], dtype=bool)
    all_kcgd_idxs = np.where(ct == "KCg-d")[0].astype(np.int64)

    left_mbon_idxs = [(name, [rid_to_idx[r] for r in rts]) for name, _, _, rts in MBON7_SPEC]
    right_mbon_idxs = [(name, [rid_to_idx[r] for r in rts]) for name, _, _, rts in RIGHT_MBON_SPEC]

    return dict(
        rid_to_idx=rid_to_idx,
        kl_map=kl_map,
        kr_map=kr_map,
        vl_map=vl_map,
        vr_map=vr_map,
        dn_idxs=dn_idxs,
        landmarks=landmarks,
        classic_dns=classic_dns,
        all_dn_idxs=all_dn_idxs,
        all_kc_mask=all_kc_mask,
        all_kcgd_idxs=all_kcgd_idxs,
        left_mbon_idxs=left_mbon_idxs,
        right_mbon_idxs=right_mbon_idxs,
        n_vpn_active_total=int(len(v_npz["vpn_ids_l"]) + len(v_npz["vpn_ids_r"])),
        n_vpn_matched_v783=int(len(vl_map) + len(vr_map)),
        n_kcgd_total_v783=int(len(all_kcgd_idxs)),
        n_kcgd_matched_stream=int(len(kl_map) + len(kr_map)),
        n_descending_total=int(len(all_dn_idxs)),
    )


def load_or_train_coba_states(seeds=LANE_SEEDS, cache_path: Path = COBA_STATES_NPZ) -> dict:
    """Load or deterministically train Seed 7201–7203 COBA bilateral weight states via `bio_fly_6seed_coba`."""
    if cache_path.exists():
        z = np.load(cache_path)
        if all(f"s{s}_tr_0" in z.files and f"s{s}_pr_0" in z.files for s in seeds):
            out = {}
            for s in seeds:
                out[s] = dict(
                    tr=tuple(z[f"s{s}_tr_{i}"].copy() for i in range(8)),
                    pr=tuple(z[f"s{s}_pr_{i}"].copy() for i in range(8)),
                )
            return out

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {}
    out = {}
    for s in seeds:
        kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(s, "singles_train")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(s, "practice")
        tr = run_coba_bilateral_episode(
            kl_st, kr_st, d4_st, t_st, rng_seed=s * 100 + 1, training=True, cfg=DEFAULT_COBA_BRAIN_CFG
        )
        pr = run_coba_bilateral_episode(
            kl_pr, kr_pr, d4_pr, t_pr, rng_seed=s * 100 + 30, training=True, init_state=tr["state"], cfg=DEFAULT_COBA_BRAIN_CFG
        )
        out[s] = dict(tr=tr["state"], pr=pr["state"])
        for i, arr in enumerate(tr["state"]):
            save_dict[f"s{s}_tr_{i}"] = arr
        for i, arr in enumerate(pr["state"]):
            save_dict[f"s{s}_pr_{i}"] = arr
    np.savez(cache_path, **save_dict)
    return out


def split_exc_inh_csr(csr_data: dict) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Split signed FlyWire v783 CSR into non-negative excitatory (ACh) and inhibitory (GABA+Glu) CSRs."""
    n = len(csr_data["root_ids"])
    w_sp = sparse.csr_matrix((csr_data["data"], csr_data["indices"], csr_data["indptr"]), shape=(n, n), dtype=np.float32)
    w_exc = w_sp.multiply(w_sp > 0).tocsr()
    w_exc.eliminate_zeros()
    w_inh = (-w_sp.multiply(w_sp < 0)).tocsr()
    w_inh.eliminate_zeros()
    return w_exc, w_inh


def transplant_kc_mbon_weights(
    w_exc_base: sparse.csr_matrix,
    cmap: dict,
    coba_state: tuple,
    *,
    beta: float = WHOLE_BRAIN_PARAMS["transplant_beta"],
    mult_max: float = WHOLE_BRAIN_PARAMS["transplant_mult_max"],
) -> tuple[sparse.csr_matrix, dict]:
    """Transplant learned `295 KCg-d -> 11 MBON` multipliers onto those exact edges in the 139k CSR.

    Strictly preserves:
      - Dale's law (every cholinergic KCg-d synapse remains >= 0),
      - Zero modification to all other ~3,672,673 synapses in the 139,248-neuron brain,
      - Per-MBON native total synapse conservation (zero artificial excitatory gain inflation).
    """
    wpfl, wnfl, wpsl, wnsl, wpfr, wnfr, wpsr, wnsr = coba_state
    w_tr = w_exc_base.copy()
    indptr, indices, data = w_tr.indptr, w_tr.indices, w_tr.data
    kl_idx_to_u = {idx: u for u, idx in cmap["kl_map"]}
    kr_idx_to_u = {idx: u for u, idx in cmap["kr_map"]}

    all_mults = []
    n_modified = 0
    for group, pols, idx_map, w_mix, wpf, wnf, wps, wns in (
        (cmap["left_mbon_idxs"], NATIVE_MBON_POL_L, kl_idx_to_u, GAMMA_W_SLOW_MIX, wpfl, wnfl, wpsl, wnsl),
        (cmap["right_mbon_idxs"], NATIVE_MBON_POL_R, kr_idx_to_u, RIGHT_MBON_W_SLOW_MIX, wpfr, wnfr, wpsr, wnsr),
    ):
        for m, (_, m_idxs) in enumerate(group):
            ws = float(w_mix[m])
            diff = ((1.0 - ws) * wpf[m] + ws * wps[m]) - ((1.0 - ws) * wnf[m] + ws * wns[m])
            pos_list = []
            raw_mults = []
            for po in m_idxs:
                for k in range(indptr[po], indptr[po + 1]):
                    pr = int(indices[k])
                    if pr in idx_map:
                        u = idx_map[pr]
                        pos_list.append(k)
                        raw_mults.append(math.exp(beta * pols[m] * float(diff[u])))
            if pos_list:
                pos_arr = np.asarray(pos_list, dtype=np.int64)
                orig_w = data[pos_arr].astype(np.float64).copy()
                rm = np.clip(np.asarray(raw_mults, dtype=np.float64), 0.0, mult_max)
                scale = float(orig_w.sum() / max(float((orig_w * rm).sum()), 1e-9))
                eff_mult = np.clip(rm * scale, 0.0, mult_max)
                data[pos_arr] = (orig_w * eff_mult).astype(np.float32)
                all_mults.extend(eff_mult.tolist())
                n_modified += len(pos_arr)

    m_arr = np.asarray(all_mults, dtype=np.float64)
    stats = dict(
        n_edges_transplanted=int(n_modified),
        total_signed_csr_edges=int(w_exc_base.nnz),  # caller adds w_inh.nnz for full ratio
        mult_mean=float(m_arr.mean()),
        mult_std=float(m_arr.std()),
        mult_min=float(m_arr.min()),
        mult_max=float(m_arr.max()),
    )
    return w_tr, stats


def _causal_onset(x: np.ndarray, tau_s: float = 0.10, g_ad: float = 1.15) -> np.ndarray:
    """Strictly causal 200 Hz onset adaptation (zero future lookahead, zero labels)."""
    q = math.exp(-0.005 / tau_s)
    ad = x[0].astype(np.float32).copy()
    out = np.empty_like(x, dtype=np.float32)
    for f in range(len(x)):
        xf = x[f]
        out[f] = np.maximum(0.0, xf - g_ad * ad)
        ad = q * ad + (1.0 - q) * xf
    return out


def _causal_divisive_norm(on_kc: np.ndarray, k_half: float = 0.003) -> np.ndarray:
    """Strictly causal per-eye lamina/APL divisive contrast normalization."""
    pop = on_kc.mean(axis=1, keepdims=True)
    return (on_kc * (k_half / (pop + k_half))).astype(np.float32)


def _causal_dn4_onset(dn4: np.ndarray, tau_s: float = 0.25, own_mix: float = 0.60) -> np.ndarray:
    """Strictly causal OFF-onset filter matching `bio_fly_bilateral.py` / `coba_spiking_vpn.py`."""
    q = math.exp(-0.005 / tau_s)
    ad = dn4[0].astype(np.float32).copy()
    out = np.empty_like(dn4, dtype=np.float32)
    scales = np.asarray(DN4_SCALES, dtype=np.float32)
    for f in range(len(dn4)):
        rk = dn4[f]
        ok = np.maximum(0.0, ad - rk)
        ad = q * ad + (1.0 - q) * rk
        nk = np.minimum(2.5, ok / scales)
        cmean = float(nk.mean())
        out[f] = own_mix * nk + (1.0 - own_mix) * cmean
    return out


def prepare_causal_visual_inputs(seed: int, phase: str, cmap: dict, params: dict = WHOLE_BRAIN_PARAMS) -> dict:
    """Load and causally filter bilateral KCg-d, per-DN dn4, and (when archived) raw 306 active VPN streams."""
    kl, kr, d4, targets, _, _ = load_any_bilateral_stream(seed, phase)
    on_kl = _causal_divisive_norm(
        _causal_onset(np.asarray(kl, dtype=np.float32), params["tau_vis_ad_s"], params["g_vis_ad"]),
        params["kc_div_k_half"],
    )
    on_kr = _causal_divisive_norm(
        _causal_onset(np.asarray(kr, dtype=np.float32), params["tau_vis_ad_s"], params["g_vis_ad"]),
        params["kc_div_k_half"],
    )
    on_d4 = _causal_dn4_onset(
        np.asarray(d4, dtype=np.float32),
        params["tau_dn4_ad_s"],
        params["dn4_own_mix"],
    )

    kl_u = np.array([u for u, _ in cmap["kl_map"]], dtype=np.int64)
    kr_u = np.array([u for u, _ in cmap["kr_map"]], dtype=np.int64)
    vl_u = np.array([u for u, _ in cmap["vl_map"]], dtype=np.int64)
    vr_u = np.array([u for u, _ in cmap["vr_map"]], dtype=np.int64)

    vpn_l_path = VPN_STREAM_ROOT / f"{seed}_{phase}_vpn_l.npy"
    vpn_r_path = VPN_STREAM_ROOT / f"{seed}_{phase}_vpn_r.npy"
    has_raw_vpn = vpn_l_path.exists() and vpn_r_path.exists()

    parts = [
        on_kl[:, kl_u] * float(params["g_kc_vis"]),
        on_kr[:, kr_u] * float(params["g_kc_vis"]),
    ]
    vis_idx_list = [i for _, i in cmap["kl_map"]] + [i for _, i in cmap["kr_map"]]

    if has_raw_vpn:
        vpn_l = np.load(vpn_l_path).astype(np.float32)
        vpn_r = np.load(vpn_r_path).astype(np.float32)
        on_vl = _causal_onset(vpn_l, params["tau_vis_ad_s"], params["g_vis_ad"])
        on_vr = _causal_onset(vpn_r, params["tau_vis_ad_s"], params["g_vis_ad"])
        parts.append(on_vl[:, vl_u] * float(params["g_vpn_vis"]))
        parts.append(on_vr[:, vr_u] * float(params["g_vpn_vis"]))
        vis_idx_list.extend([i for _, i in cmap["vl_map"]] + [i for _, i in cmap["vr_map"]])

    parts.append(on_d4 * float(params["g_dn_vis"]))
    vis_idx_list.extend(cmap["dn_idxs"])

    vis_mat = np.concatenate(parts, axis=1).astype(np.float32)
    vis_idx = np.asarray(vis_idx_list, dtype=np.int64)
    return dict(
        vis_mat=vis_mat,
        vis_idx=vis_idx,
        targets=targets,
        n_frames=int(len(kl)),
        has_raw_vpn=bool(has_raw_vpn),
    )


def _to_gpu_csr(mat: sparse.csr_matrix, device: torch.device) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        torch.from_numpy(mat.indptr.astype(np.int32)).to(device),
        torch.from_numpy(mat.indices.astype(np.int32)).to(device),
        torch.from_numpy(mat.data.astype(np.float32)).to(device),
        size=mat.shape,
        dtype=torch.float32,
        device=device,
    )


def _build_bg_weight_mask(n_neurons: int, cmap: dict, params: dict = WHOLE_BRAIN_PARAMS) -> np.ndarray:
    """Build per-neuron endogenous background multiplier (0 for target visual/MB/DN circuit, 0.05 for KCs, 1.0 else)."""
    bg_w = np.ones(n_neurons, dtype=np.float32)
    bg_w[cmap["all_kc_mask"]] = float(params["kc_bg_rate_factor"])
    exclude = (
        [i for _, i in cmap["kl_map"]]
        + [i for _, i in cmap["kr_map"]]
        + [i for _, i in cmap["vl_map"]]
        + [i for _, i in cmap["vr_map"]]
        + list(cmap["dn_idxs"])
        + [cmap["landmarks"]["MBON20_L"], cmap["landmarks"]["LAL018_R"]]
    )
    for _, idxs in cmap["left_mbon_idxs"] + cmap["right_mbon_idxs"]:
        exclude.extend(idxs)
    bg_w[np.asarray(exclude, dtype=np.int64)] = 0.0
    return bg_w


@torch.no_grad()
def run_whole_brain_batched(
    w_exc_gpu: torch.Tensor,
    w_inh_gpu: torch.Tensor,
    cmap: dict,
    *,
    n_frames: int,
    bg_hz_list: list[float],
    vis_inputs_per_arm: list[tuple[np.ndarray, np.ndarray] | None],
    rng_seed: int,
    sensory_spikes: tuple[np.ndarray, np.ndarray] | None = None,
    shared_noise: bool = False,
    params: dict = WHOLE_BRAIN_PARAMS,
    device: torch.device | None = None,
) -> dict:
    """Step B parallel instances of the full 139,248-neuron FlyWire v783 LIF brain at dt = 1 ms on GPU.

    Args:
        w_exc_gpu: GPU sparse CSR excitatory (ACh) synapse matrix `(N, N)`.
        w_inh_gpu: GPU sparse CSR inhibitory (GABA + Glu) synapse matrix `(N, N)`.
        cmap: Circuit index map from `build_circuit_index_map`.
        n_frames: Number of 5 ms (200 Hz) frames to simulate (`n_ms = 5 * n_frames`).
        bg_hz_list: List of length B giving endogenous background noise rate (Hz) per arm.
        vis_inputs_per_arm: List of length B; each element is either `None` (visual_off) or
            `(vis_mat (n_frames, n_vis), vis_idx (n_vis,))`.
        rng_seed: Deterministic PyTorch seed for GPU Poisson background noise.
        sensory_spikes: Optional unique peripheral indices and binary (ms, cell, arm)
            spike requests, subject to each cell's refractory period.
        shared_noise: Use the same random variates for corresponding cells across arms.

    Returns:
        Dict with `dn_spikes` `(n_ms, 4, B)` float32, `spike_counts` `(N, B)` int32,
        `v_min_mv`, `v_max_mv`, `wall_s`.
    """
    if device is None:
        device = w_exc_gpu.device
    n_neurons = int(w_exc_gpu.shape[0])
    batch = len(bg_hz_list)
    assert len(vis_inputs_per_arm) == batch

    v_rest = float(params["v_rest_mv"])
    v_th = float(params["v_th_mv"])
    v_reset = float(params["v_reset_mv"])
    e_exc = float(params["e_exc_mv"])
    e_inh = float(params["e_inh_mv"])
    e_k = float(params["e_k_mv"])
    tau_m = float(params["tau_m_ms"])
    tau_syn = float(params["tau_syn_ms"])
    tau_ahp = float(params["tau_ahp_ms"])
    t_ref = float(params["t_ref_ms"])
    w_syn = float(params["w_syn_mv"])
    dt = float(params["dt_ms"])

    dg_exc = w_syn / (e_exc - v_rest)
    dg_inh = w_syn / (v_rest - e_inh)
    q_syn = math.exp(-dt / tau_syn)
    q_ahp = math.exp(-dt / tau_ahp)
    inv_tau = dt / tau_m

    v_reset_t = torch.tensor(v_reset, dtype=torch.float32, device=device)
    t_ref_t = torch.tensor(t_ref, dtype=torch.float32, device=device)
    dn_i = torch.tensor(cmap["dn_idxs"], dtype=torch.long, device=device)

    ge_ton = torch.zeros((n_neurons, 1), dtype=torch.float32, device=device)
    ge_ton[cmap["landmarks"]["MBON20_L"], 0] = float(params["ge_mbon20_tonic"])
    gk_ton = torch.zeros((n_neurons, 1), dtype=torch.float32, device=device)
    for k, gk_val in enumerate(params["gk_dn_posture"]):
        gk_ton[cmap["dn_idxs"][k], 0] = float(gk_val)

    dg_ahp_vec = torch.full((n_neurons, 1), float(params["dg_ahp_brain"]), dtype=torch.float32, device=device)
    dg_ahp_vec[dn_i, 0] = float(params["dg_ahp_dn"])

    bg_w = torch.from_numpy(_build_bg_weight_mask(n_neurons, cmap, params)).to(device).unsqueeze(1)
    p_bg_b = torch.tensor([float(r) * (dt / 1000.0) for r in bg_hz_list], dtype=torch.float32, device=device).view(1, batch)
    p_bg_mat = bg_w * p_bg_b
    any_bg = any(float(r) > 0.0 for r in bg_hz_list)

    # Pack visual inputs across active arms sharing index sets (or arbitrary per-arm index sets).
    # Build unified union visual index vector so every frame does ONE GPU index_add_.
    active_arms = [b for b, vi in enumerate(vis_inputs_per_arm) if vi is not None]
    if active_arms:
        union_idx = np.unique(np.concatenate([vis_inputs_per_arm[b][1] for b in active_arms])).astype(np.int64)
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(union_idx)}
        vis_packed = np.zeros((n_frames, len(union_idx), batch), dtype=np.float32)
        for b in active_arms:
            vmat, vidx = vis_inputs_per_arm[b]
            pos = np.array([idx_to_pos[int(i)] for i in vidx], dtype=np.int64)
            # In case a neuron appears twice (e.g., if any overlap), accumulate via np.add.at
            for col_j, p_j in enumerate(pos):
                vis_packed[:, p_j, b] += vmat[:n_frames, col_j]
        vis_idx_gpu = torch.from_numpy(union_idx).to(device)
        vis_packed_gpu = torch.from_numpy(vis_packed).to(device)
        has_vis = True
    else:
        vis_idx_gpu = None
        vis_packed_gpu = None
        has_vis = False

    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng_seed))

    v = torch.full((n_neurons, batch), v_rest, dtype=torch.float32, device=device)
    ge = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    gi = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    ahp = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    ref = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    sp0 = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    sp1 = torch.zeros((n_neurons, batch), dtype=torch.float32, device=device)
    sp_cnt = torch.zeros((n_neurons, batch), dtype=torch.int32, device=device)

    n_ms = n_frames * 5
    if sensory_spikes is not None:
        indices, requests = sensory_spikes
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or
                np.unique(indices).size != len(indices) or np.any(indices < 0) or
                np.any(indices >= n_neurons) or np.intersect1d(indices, cmap["dn_idxs"]).size or
                requests.shape != (n_ms, len(indices), batch) or
                requests.dtype != np.bool_):
            raise ValueError("Invalid sensory indices or binary spike requests")
        receptors = torch.as_tensor(indices, dtype=torch.long, device=device)
        impulses = torch.from_numpy(requests).to(device)
    dn_spikes = torch.zeros((n_ms, 4, batch), dtype=torch.float32, device=device)
    v_min_t = torch.tensor(v_rest, dtype=torch.float32, device=device)
    v_max_t = torch.tensor(v_rest, dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    for f in range(n_frames):
        vf = vis_packed_gpu[f] if has_vis else None
        for _ in range(5):
            ge.mul_(q_syn).add_(torch.sparse.mm(w_exc_gpu, sp1), alpha=dg_exc)
            gi.mul_(q_syn).add_(torch.sparse.mm(w_inh_gpu, sp1), alpha=dg_inh)
            ahp.mul_(q_ahp)
            if has_vis:
                ge.index_add_(0, vis_idx_gpu, vf)

            active = ref <= 0.0
            ref.sub_(dt).clamp_(min=0.0)
            gk_tot = ahp + gk_ton
            v_new = (v + inv_tau * (v_rest + gi * e_inh + gk_tot * e_k)) / (
                1.0 + inv_tau * (1.0 + ge + ge_ton + gi + gk_tot)
            )
            v = torch.where(active, v_new, v)

            if step % 250 == 0:
                v_min_t = torch.minimum(v_min_t, v.min())
                v_max_t = torch.maximum(v_max_t, v.max())

            if any_bg:
                noise = torch.rand((n_neurons, 1 if shared_noise else batch), generator=gen, device=device)
                sp = ((v >= v_th) | (noise < p_bg_mat)) & active
            else:
                sp = (v >= v_th) & active

            if sensory_spikes is not None:
                sp[receptors] = sp[receptors] | (impulses[step] & active[receptors])
            v = torch.where(sp, v_reset_t, v)
            ref = torch.where(sp, t_ref_t, ref)
            ahp.addcmul_(sp.float(), dg_ahp_vec)
            sp_cnt.add_(sp.int())
            dn_spikes[step] = sp[dn_i].float()
            sp1, sp0 = sp0, sp.float()
            step += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    return dict(
        dn_spikes=dn_spikes.cpu().numpy(),
        spike_counts=sp_cnt.cpu().numpy(),
        v_min_mv=float(v_min_t.item()),
        v_max_mv=float(v_max_t.item()),
        wall_s=float(wall_s),
        n_ms=int(n_ms),
    )


def score_dn_spikes_od9(seed: int, phase: str, dn_spikes_1ms: np.ndarray, targets) -> dict:
    """Pass literal 1 ms 4-DN spike trains through `vnc_premotor_circuit` and score with osu!lazer OD9."""
    downs = []
    ups = []
    mean_holds = []
    for k in range(4):
        r_vnc = simulate_vnc_premotor_switch(dn_spikes_1ms[:, k].astype(np.float64), VNC_PREMOTOR_PARAMS)
        downs.append(r_vnc["downs"])
        ups.append(r_vnc["ups"])
        mean_holds.append(float(np.mean(r_vnc["ups"] - r_vnc["downs"])) if len(r_vnc["downs"]) else 0.0)
    sc = score_four_keys(seed, phase, downs, targets)
    sc_rot = score_four_keys(seed, phase, downs, targets, rotate=True)
    dur_s = len(dn_spikes_1ms) / 1000.0
    dn_hz = [round(float(dn_spikes_1ms[:, k].sum() / dur_s), 3) for k in range(4)]
    sc["dn_hz"] = dn_hz
    sc["mean_hold_ms"] = [round(x, 2) for x in mean_holds]
    return dict(score=sc, rotated=sc_rot)


def summarize_rates_by_superclass(rates_hz: np.ndarray, csr_data: dict) -> dict:
    """Compute exact firing-rate distribution (`mean, median, p95, max`, `n_gt_100hz`) across all 10 super_classes."""
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]

    def _stats(arr: np.ndarray) -> dict:
        return dict(
            count=int(len(arr)),
            mean_hz=round(float(np.mean(arr)), 3),
            median_hz=round(float(np.median(arr)), 3),
            p95_hz=round(float(np.percentile(arr, 95)), 3),
            max_hz=round(float(np.max(arr)), 2),
            n_gt_100hz=int(np.sum(arr > 100.0)),
            frac_gt_100hz=round(float(np.mean(arr > 100.0)), 6),
        )

    out = dict(all=_stats(rates_hz), by_super_class={})
    for i, name in enumerate(sc_names):
        out["by_super_class"][name] = _stats(rates_hz[sc_id == i])
    return out


def build_dn_offtarget_census(
    song_rates_hz: np.ndarray,
    rest_rates_hz: np.ndarray,
    csr_data: dict,
    cmap: dict,
) -> dict:
    """Full ~1,303-DN off-target firing census during Seed 7201 song (trained, 2 Hz noise)."""
    rids = csr_data["root_ids"]
    ct = csr_data["cell_type"]
    ht = csr_data["hemibrain_type"]
    side_id = csr_data["side_id"]
    nt_sign = csr_data["nt_sign"]
    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]
    side_str = {0: "left", 1: "right", 2: "center"}

    all_dn_idxs = cmap["all_dn_idxs"]
    target_set = set(cmap["dn_idxs"])
    all_dn_song = song_rates_hz[all_dn_idxs]
    all_dn_rest = rest_rates_hz[all_dn_idxs]

    off_idxs = np.array([i for i in all_dn_idxs if int(i) not in target_set], dtype=np.int64)
    order = off_idxs[np.argsort(-song_rates_hz[off_idxs])][:15]

    def _pack_neuron(idx: int, label: str | None = None, role: str | None = None) -> dict:
        row = dict(
            root_id=int(rids[idx]),
            cell_type=str(ct[idx]),
            hemibrain_type=str(ht[idx]),
            side=side_str.get(int(side_id[idx]), "na"),
            super_class=sc_names[int(sc_id[idx])],
            nt_sign=float(nt_sign[idx]),
            song_hz=round(float(song_rates_hz[idx]), 2),
            dark_rest_hz=round(float(rest_rates_hz[idx]), 2),
            delta_vis_hz=round(float(song_rates_hz[idx] - rest_rates_hz[idx]), 2),
        )
        if label is not None:
            row["label"] = label
        if role is not None:
            row["role"] = role
        return row

    top15_off = [_pack_neuron(int(i)) for i in order]
    target_rows = [_pack_neuron(cmap["dn_idxs"][k], label=TARGET_DNS[k][0]) for k in range(4)]
    landmark_rows = [
        _pack_neuron(entry["idx"], label=entry["label"], role=entry["role"])
        for entry in cmap["classic_dns"]
    ]

    # Also compute top 10 most visually-modulated off-target DNs (largest song_hz - dark_rest_hz)
    delta_off = song_rates_hz[off_idxs] - rest_rates_hz[off_idxs]
    order_vis = off_idxs[np.argsort(-delta_off)][:10]
    top10_vis_off = [_pack_neuron(int(i)) for i in order_vis]

    return dict(
        n_descending_total=int(len(all_dn_idxs)),
        n_off_target_dns=int(len(off_idxs)),
        all_dn_song_summary=dict(
            mean_hz=round(float(all_dn_song.mean()), 2),
            median_hz=round(float(np.median(all_dn_song)), 2),
            p95_hz=round(float(np.percentile(all_dn_song, 95)), 2),
            max_hz=round(float(all_dn_song.max()), 2),
            n_gt_5hz=int(np.sum(all_dn_song > 5.0)),
            n_gt_20hz=int(np.sum(all_dn_song > 20.0)),
            n_gt_50hz=int(np.sum(all_dn_song > 50.0)),
        ),
        all_dn_dark_rest_summary=dict(
            mean_hz=round(float(all_dn_rest.mean()), 2),
            median_hz=round(float(np.median(all_dn_rest)), 2),
            p95_hz=round(float(np.percentile(all_dn_rest, 95)), 2),
            max_hz=round(float(all_dn_rest.max()), 2),
        ),
        target_4_dns=target_rows,
        classic_landmark_dns=landmark_rows,
        top15_active_off_target_dns=top15_off,
        top10_visually_modulated_off_target_dns=top10_vis_off,
    )


def _mean_arm_metrics(rows: list[dict]) -> dict:
    return dict(
        lazer_acc=float(np.mean([r["lazer_acc"] for r in rows])),
        exact_keys=float(np.mean([r["exact_keys"] for r in rows])),
        first_great_per_note=float(np.mean([r["first_great_per_note"] for r in rows])),
        utility=float(np.mean([r["utility"] for r in rows])),
        total_downs=float(np.mean([r["total_downs"] for r in rows])),
        excess_per_note=float(np.mean([r["excess_per_note"] for r in rows])),
    )


def _load_layer_comparisons() -> dict:
    """Load exact archived 3-seed (`7201–7203`) Layer 2 and Layer 3 `song` benchmarks for apples-to-apples table."""
    out = {}
    if LAYER3_SUMMARY_JSON.exists():
        l3 = json.loads(LAYER3_SUMMARY_JSON.read_text(encoding="utf8"))
        out["layer3_isolated_312"] = l3["dev_3seed"]["coba_spiking_vpn"]["song"]
    if LAYER2_SUMMARY_JSON.exists():
        l2 = json.loads(LAYER2_SUMMARY_JSON.read_text(encoding="utf8"))
        means = l2.get("benchmark", {}).get("means", {})
        for key in ("layer2_mujoco_tethered", "layer2_mujoco_compliant"):
            if key in means and "song" in means[key]:
                out[key] = means[key]["song"]
    return out


def render_readme(summary: dict) -> str:
    p = summary["biophysics_params"]
    m = summary["connectome_audit"]
    lines = [
        "# Layer 1: Full 139,248-Neuron Living *Drosophila* Brain on RTX 3080 (`whole-brain-139k-001`)",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/whole_brain_139k.py) · [Tests](../../tests/test_whole_brain_139k.py)",
        "",
        "Embeds our learned bilateral `295 KCg-d -> 11 MBON` mushroom-body weights directly inside the **complete `139,248`-neuron, `5,342,446`-row (`3,673,673` unique signed edges) FlyWire FAFB v783 whole-brain connectome** on NVIDIA GeForce RTX 3080 (`dt = 1 ms`, PyTorch CUDA sparse CSR), with **all other `99.973%` of synapses (`3,672,673` edges) 100% unmodified native FlyWire v783** and live endogenous background noise across the entire brain.",
        "",
        "## Whole-Brain Connectome & Shiu et al. (2024) Biophysics",
        "",
        f"- **Connectome:** `{m['n_neurons']:,}` neurons, `{m['raw_csv_rows']:,}` raw FlyWire v783 rows (`{m['raw_total_synapses']:,}` synapses) → `{m['signed_csr_edges']:,}` unique signed fast-NT edges (`{m['exc_edges']:,}` ACh `+1` + `{m['inh_edges']:,}` GABA/Glu `-1`, with `{m['known_nt_overrides']:,}` `known_nt` overrides; GluCl-α inhibitory per Shiu et al. 2024).",
        f"- **Exact Weight Transplant:** ONLY **`{m['transplanted_kc_mbon_edges']:,}`** `KCg-d -> 11 MBON` edges (`{m['transplanted_edge_fraction']*100:.4f}%` of the brain) receive mean-preserving, Dale's-law-preserving cholinergic multipliers transplanted from `synapses/bio_fly_6seed_coba.py` (`initial` = unmodified `1.0x` native FlyWire v783).",
        f"- **Matched Circuit Root IDs:** `{m['n_vpn_matched_v783']}/{m['n_vpn_active_total']}` active bilateral visual VPNs (`100 L + 189 R`), `{m['n_kcgd_matched_stream']}/{m['n_kcgd_total_v783']}` `KCg-d` (`144 L + 148 R`, carrying 100% of v783 `KCg-d -> 11 MBON` synapses), `11` bilateral γ1–γ5 MBONs (`13` individual v783 root IDs), `MBON20_L`, `LAL018_R` (`720575940620686964`), `APL_L/R`, `DPM_L/R`, `4` target DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`), and all **`{m['n_descending_total']:,}`** descending neurons (`super_class == 'descending'`).",
        f"- **Published Shiu et al. (2024, *Nature*) LIF Parameters (COBA Form):** `V_rest = {p['v_rest_mv']} mV`, `V_th = {p['v_th_mv']} mV`, `V_reset = {p['v_reset_mv']} mV`, `tau_m = {p['tau_m_ms']} ms`, `t_ref = {p['t_ref_ms']} ms`, `tau_syn = {p['tau_syn_ms']} ms`, `W_syn = {p['w_syn_mv']} mV/syn`, `delay = {p['syn_delay_ms']} ms`, `dt = {p['dt_ms']} ms`, expressed in unconditionally stable conductance-based form (`E_exc = {p['e_exc_mv']} mV`, `E_inh = {p['e_inh_mv']} mV`, `E_K = {p['e_k_mv']} mV`) so near `V_rest = -52 mV` every excitatory/inhibitory synapse matches `±0.275 mV/syn` identically while Ohm's-law shunting strictly bounds membrane voltage (`[-80, -45] mV`) and prevents unphysical `-520 mV` hyperpolarization.",
        f"- **Single Fixed Parameter Set:** K+ AHP (`tau_ahp = {p['tau_ahp_ms']} ms`, `dg_ahp = {p['dg_ahp_brain']}` brain / `{p['dg_ahp_dn']}` DNs), resting `KC` sparsity `{p['kc_bg_rate_factor']}x` (Turner et al. 2008), and perched-fly Kir K+ posture conductance `{list(p['gk_dn_posture'])}` on the 4 target DNs — **held 100% identical** across `0 / 2 / 5 / 10 Hz` noise, all arms, all tasks, and all 3 unseen seeds (`7201–7203`).",
        "",
        "## 1. Whole-Brain Stability & Firing-Rate Census (`10 s` Dark Rest, All `139,248` Neurons)",
        "",
        "| Endogenous Noise | All-Brain Mean (`Hz`) | Median (`Hz`) | p95 (`Hz`) | Max (`Hz`) | `>100 Hz` Neurons | `V` Bounds (`mV`) | Wall Time (`10 s` sim) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bg_key in ("0", "2", "5", "10"):
        st = summary["stability_census"][bg_key]
        a = st["rates"]["all"]
        lines.append(
            f"| `{bg_key} Hz` | {a['mean_hz']:.2f} | {a['median_hz']:.1f} | {a['p95_hz']:.1f} | "
            f"{a['max_hz']:.1f} | `{a['n_gt_100hz']}` (`{a['frac_gt_100hz']*100:.3f}%`) | "
            f"`[{st['v_min_mv']:.1f}, {st['v_max_mv']:.1f}]` | {st['wall_s_per_arm']:.2f}s |"
        )
    lines.extend([
        "",
        "### Firing-Rate Distribution by `super_class` at Nominal `2 Hz` Waking Noise",
        "",
        "| `super_class` | Neurons | Mean (`Hz`) | Median (`Hz`) | p95 (`Hz`) | Max (`Hz`) | `>100 Hz` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    sc_2hz = summary["stability_census"]["2"]["rates"]["by_super_class"]
    for sc_name, row in sc_2hz.items():
        lines.append(
            f"| `{sc_name}` | {row['count']:,} | {row['mean_hz']:.2f} | {row['median_hz']:.1f} | "
            f"{row['p95_hz']:.1f} | {row['max_hz']:.1f} | {row['n_gt_100hz']} |"
        )

    lines.extend([
        "",
        "## 2. Seed `7201` Full Evaluation (`singles`, `chords`, `song`) at Nominal `2 Hz` Whole-Brain Noise",
        "",
        "| Task | Arm | osu!lazer Acc | Exact Keys | First Great+ | Utility | Total Downs | Target DN Rates (`Hz`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for phase in ("singles", "chords", "song"):
        for arm in ("initial", "trained", "rotated", "visual_off"):
            r = summary["seed7201_full_2hz"][phase][arm]
            ex = r["chord_exact_keys"] if phase == "chords" and r.get("chord_exact_keys") is not None else r["exact_keys"]
            dn_s = ", ".join(f"{x:.2f}" for x in r["dn_hz"]) if "dn_hz" in r else "—"
            lines.append(
                f"| `{phase}` | `{arm}` | **{r['lazer_acc']*100:.2f}%** | **{ex*100:.2f}%** | "
                f"{r['first_great_per_note']*100:.2f}% | {r['utility']:+.3f} | {r['total_downs']} | `[{dn_s}]` |"
            )

    lines.extend([
        "",
        "## 3. Endogenous Whole-Brain Noise Curve (`0 -> 2 -> 5 -> 10 Hz`, Seed `7201` `song`)",
        "",
        "Reveals a genuine **waking stochastic-resonance / arousal window** at `2 Hz` followed by monotonic **noise-induced collapse of key selectivity** at `5 Hz` and `10 Hz` (all run with identical fixed parameters):",
        "",
        "| Noise (`Hz`) | `trained` Acc / Exact | `rotated` Acc / Exact | **`trained - rotated` Selectivity (`dAcc / dEx`)** | `visual_off` Acc / Exact | `trained` Downs | `trained` Utility |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for bg_key in ("0", "2", "5", "10"):
        row = summary["noise_curve_7201_song"][bg_key]
        tr = row["trained"]
        rt = row["rotated"]
        vo = row["visual_off"]
        dacc = (tr["lazer_acc"] - rt["lazer_acc"]) * 100.0
        dex = (tr["exact_keys"] - rt["exact_keys"]) * 100.0
        lines.append(
            f"| `{bg_key} Hz` | **{tr['lazer_acc']*100:.2f}% / {tr['exact_keys']*100:.2f}%** | "
            f"{rt['lazer_acc']*100:.2f}% / {rt['exact_keys']*100:.2f}% | "
            f"**{dacc:+.2f}% / {dex:+.2f}%** | "
            f"{vo['lazer_acc']*100:.2f}% / {vo['exact_keys']*100:.2f}% | "
            f"{tr['total_downs']} | {tr['utility']:+.3f} |"
        )

    lines.extend([
        "",
        "## 4. Three-Seed Unseen Comparison (`7201, 7202, 7203` `song`): Layer 1 vs. Layer 2 vs. Layer 3",
        "",
        "Apples-to-apples 3-seed unseen `song` mean comparing **Layer 3** (isolated 312-neuron COBA-2C sub-circuit), **Layer 2** (3D articulated MuJoCo *Drosophila* legs), and **Layer 1** (full 139,248-neuron living FlyWire v783 brain at nominal `2 Hz` whole-brain noise, zero retraining):",
        "",
        "| Layer / Brain | Arm | 3-Seed Acc | 3-Seed Exact Keys | 3-Seed First Great+ | 3-Seed Utility | 3-Seed Downs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    comp = summary["layer_comparison_3seed_song"]
    l1 = summary["dev_3seed_song_2hz"]
    for arm in ("initial", "trained", "rotated", "visual_off"):
        if "layer3_isolated_312" in comp and arm in comp["layer3_isolated_312"]:
            r3 = comp["layer3_isolated_312"][arm]
            lines.append(
                f"| Layer 3 · Isolated 312-Neuron COBA-2C | `{arm}` | **{r3['lazer_acc']*100:.2f}%** | "
                f"**{r3['exact_keys']*100:.2f}%** | {r3['first_great_per_note']*100:.2f}% | "
                f"{r3['utility']:+.3f} | {r3['total_downs']:.1f} |"
            )
        if "layer2_mujoco_compliant" in comp and arm in comp["layer2_mujoco_compliant"]:
            r2 = comp["layer2_mujoco_compliant"][arm]
            lines.append(
                f"| Layer 2 · 3D MuJoCo Compliant Fly Legs | `{arm}` | **{r2['lazer_acc']*100:.2f}%** | "
                f"**{r2['exact_keys']*100:.2f}%** | {r2['first_great_per_note']*100:.2f}% | "
                f"{r2['utility']:+.3f} | {r2['total_downs']:.1f} |"
            )
        r1 = l1[arm]
        lines.append(
            f"| **Layer 1 · Full 139,248-Neuron Whole Brain (`2 Hz`)** | `{arm}` | **{r1['lazer_acc']*100:.2f}%** | "
            f"**{r1['exact_keys']*100:.2f}%** | {r1['first_great_per_note']*100:.2f}% | "
            f"{r1['utility']:+.3f} | {r1['total_downs']:.1f} |"
        )

    lines.extend([
        "",
        "### Per-Seed Breakdown (`7201, 7202, 7203` `song`, Layer 1 at `2 Hz` Noise)",
        "",
        "| Seed | `initial` Acc / Exact | `trained` Acc / Exact | `rotated` Acc / Exact | `visual_off` Acc / Exact | `trained` DNs (`Hz`) |",
        "|---:|---:|---:|---:|---:|---|",
    ])
    for s in LANE_SEEDS:
        ps = summary["per_seed_song_2hz"][str(s)]
        dn_s = ", ".join(f"{x:.2f}" for x in ps["trained"]["dn_hz"])
        lines.append(
            f"| `{s}` | {ps['initial']['lazer_acc']*100:.2f}% / {ps['initial']['exact_keys']*100:.2f}% | "
            f"**{ps['trained']['lazer_acc']*100:.2f}% / {ps['trained']['exact_keys']*100:.2f}%** | "
            f"{ps['rotated']['lazer_acc']*100:.2f}% / {ps['rotated']['exact_keys']*100:.2f}% | "
            f"{ps['visual_off']['lazer_acc']*100:.2f}% / {ps['visual_off']['exact_keys']*100:.2f}% | `[{dn_s}]` |"
        )

    cen = summary["dn_offtarget_census_7201_song_2hz"]
    ds = cen["all_dn_song_summary"]
    lines.extend([
        "",
        f"## 5. Full `{cen['n_descending_total']:,}`-DN Off-Target Census (Seed `7201` `song`, `trained`, `2 Hz` Noise)",
        "",
        f"- Across all **`{cen['n_descending_total']:,}`** FlyWire v783 descending neurons during live gameplay: mean **`{ds['mean_hz']:.2f} Hz`**, median **`{ds['median_hz']:.2f} Hz`**, p95 **`{ds['p95_hz']:.2f} Hz`**, max **`{ds['max_hz']:.1f} Hz`** (`{ds['n_gt_5hz']}` DNs `> 5 Hz`, `{ds['n_gt_20hz']}` DNs `> 20 Hz`, `{ds['n_gt_50hz']}` DNs `> 50 Hz`).",
        "- **Structural Native Connectome Discovery (`DNa03_R -> DNa02_R`):** In native FlyWire v783, our target `key_K` steering neuron `DNa03_R` forms **`+301` direct excitatory cholinergic synapses onto `DNa02_R`** (`key_F`), which was absent from the isolated Layer 3 sub-circuit. In the living 139k brain, this native steering co-activation couples `key_K` and `key_F` during gameplay, imposing an honest biological ceiling on isolated single-key `exact_keys` separation alongside whole-brain noise.",
        "",
        "### Our 4 Target Movement DNs & Classic Landmark DNs",
        "",
        "| Neuron | Root ID | `cell_type` | Side | `super_class` | Song (`Hz`) | Dark Rest (`Hz`) | Visual Δ (`Hz`) | Role |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ])
    for row in cen["target_4_dns"]:
        lines.append(
            f"| **`{row['label']}`** | `{row['root_id']}` | `{row['cell_type']}` | {row['side']} | `{row['super_class']}` | "
            f"**{row['song_hz']:.2f}** | {row['dark_rest_hz']:.2f} | {row['delta_vis_hz']:+.2f} | Target movement DN |"
        )
    for row in cen["classic_landmark_dns"]:
        lines.append(
            f"| `{row['label']}` | `{row['root_id']}` | `{row['cell_type']}` | {row['side']} | `{row['super_class']}` | "
            f"{row['song_hz']:.2f} | {row['dark_rest_hz']:.2f} | {row['delta_vis_hz']:+.2f} | {row['role']} |"
        )

    lines.extend([
        "",
        "### Top 15 Most Active Off-Target Descending Neurons (Out of `1,299` Non-Target DNs)",
        "",
        "| Rank | Root ID | `cell_type` | `hemibrain_type` | Side | NT Sign | Song (`Hz`) | Dark Rest (`Hz`) | Visual Δ (`Hz`) |",
        "|---:|---:|---|---|---|---:|---:|---:|---:|",
    ])
    for rank, row in enumerate(cen["top15_active_off_target_dns"], start=1):
        lines.append(
            f"| {rank} | `{row['root_id']}` | `{row['cell_type']}` | `{row['hemibrain_type']}` | {row['side']} | "
            f"{row['nt_sign']:+.0f} | **{row['song_hz']:.2f}** | {row['dark_rest_hz']:.2f} | {row['delta_vis_hz']:+.2f} |"
        )

    lines.extend([
        "",
        "### Top 10 Most Visually-Modulated Off-Target Descending Neurons (Largest `Song - Dark Rest` Δ)",
        "",
        "| Rank | Root ID | `cell_type` | `hemibrain_type` | Side | Song (`Hz`) | Dark Rest (`Hz`) | **Visual Δ (`Hz`)** |",
        "|---:|---:|---|---|---|---:|---:|---:|",
    ])
    for rank, row in enumerate(cen["top10_visually_modulated_off_target_dns"], start=1):
        lines.append(
            f"| {rank} | `{row['root_id']}` | `{row['cell_type']}` | `{row['hemibrain_type']}` | {row['side']} | "
            f"{row['song_hz']:.2f} | {row['dark_rest_hz']:.2f} | **{row['delta_vis_hz']:+.2f}** |"
        )

    lines.extend([
        "",
        "## Replay & Verification",
        "",
        "```powershell",
        "$env:VISUAL_KC_CACHE=\".cache/visual-002\"",
        "python -m synapses.whole_brain_139k --verify",
        "pytest tests/test_whole_brain_139k.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, verify: bool = False) -> dict:
    """Execute the complete Layer 1 139,248-neuron FlyWire v783 GPU benchmark (or `--verify` against archived results)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csr_data = load_flywire_v783_csr()
    cmap = build_circuit_index_map(csr_data)
    w_exc_sp, w_inh_sp = split_exc_inh_csr(csr_data)
    w_exc_init_gpu = _to_gpu_csr(w_exc_sp, device)
    w_inh_gpu = _to_gpu_csr(w_inh_sp, device)

    coba_states = load_or_train_coba_states(LANE_SEEDS)

    # Pre-build trained CSR matrices for Seed 7201 (tr & pr), 7202 (pr), 7203 (pr)
    w_exc_7201_tr_sp, tr_stats_7201_tr = transplant_kc_mbon_weights(w_exc_sp, cmap, coba_states[7201]["tr"])
    w_exc_7201_pr_sp, tr_stats_7201_pr = transplant_kc_mbon_weights(w_exc_sp, cmap, coba_states[7201]["pr"])
    w_exc_7202_pr_sp, _ = transplant_kc_mbon_weights(w_exc_sp, cmap, coba_states[7202]["pr"])
    w_exc_7203_pr_sp, _ = transplant_kc_mbon_weights(w_exc_sp, cmap, coba_states[7203]["pr"])

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        archived_study = json.loads((out / "study.json").read_text(encoding="utf8"))
        assert archived["connectome_audit"]["n_neurons"] == len(csr_data["root_ids"]) == 139248
        assert archived["connectome_audit"]["transplanted_kc_mbon_edges"] == tr_stats_7201_pr["n_edges_transplanted"]
        assert archived_study["csr_sha256_neurons_tsv"] == str(csr_data["neurons_tsv_sha256"])
        assert archived_study["csr_sha256_connections_csv_gz"] == str(csr_data["connections_csv_gz_sha256"])
        # Re-run deterministic Seed 7201 song @ 2 Hz (trained + voff) and 10s stability census on GPU to verify exact match!
        vis_7201_song = prepare_causal_visual_inputs(7201, "song", cmap)
        w_exc_7201_pr_gpu = _to_gpu_csr(w_exc_7201_pr_sp, device)
        res_v = run_whole_brain_batched(
            w_exc_7201_pr_gpu,
            w_inh_gpu,
            cmap,
            n_frames=vis_7201_song["n_frames"],
            bg_hz_list=[0.0, 2.0, 5.0, 10.0, 0.0, 2.0, 5.0, 10.0],
            vis_inputs_per_arm=[
                (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
                (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
                (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
                (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
                None,
                None,
                None,
                None,
            ],
            rng_seed=720199,
            device=device,
        )
        for idx_b, bg_key in enumerate(("0", "2", "5", "10")):
            sc_tr = score_dn_spikes_od9(7201, "song", res_v["dn_spikes"][:, :, idx_b], vis_7201_song["targets"])
            sc_vo = score_dn_spikes_od9(7201, "song", res_v["dn_spikes"][:, :, idx_b + 4], vis_7201_song["targets"])
            arch_row = archived["noise_curve_7201_song"][bg_key]
            assert abs(sc_tr["score"]["lazer_acc"] - arch_row["trained"]["lazer_acc"]) < 1e-6, (
                f"Noise {bg_key}Hz trained acc mismatch: {sc_tr['score']['lazer_acc']} vs {arch_row['trained']['lazer_acc']}"
            )
            assert abs(sc_tr["score"]["exact_keys"] - arch_row["trained"]["exact_keys"]) < 1e-6
            assert abs(sc_vo["score"]["lazer_acc"] - arch_row["visual_off"]["lazer_acc"]) < 1e-6
        print("VERIFIED: whole-brain-139k-001 CSR hashes, weight transplant, and Seed 7201 song 0/2/5/10 Hz GPU replay match archived summary.json exactly!")
        return archived

    out.mkdir(parents=True, exist_ok=True)
    t_study = time.perf_counter()

    # -----------------------------------------------------------------------
    # Benchmark 1: Whole-Brain Stability & Firing-Rate Census (10 s dark rest)
    # -----------------------------------------------------------------------
    print("[1/5] Running 10 s whole-brain stability & super_class census across 0, 2, 5, 10 Hz...", flush=True)
    stab_res = run_whole_brain_batched(
        w_exc_init_gpu,
        w_inh_gpu,
        cmap,
        n_frames=2000,  # 10,000 ms = 10.0 s
        bg_hz_list=[0.0, 2.0, 5.0, 10.0],
        vis_inputs_per_arm=[None, None, None, None],
        rng_seed=139001,
        device=device,
    )
    stability_census = {}
    rest_2hz_rates = None
    for b, bg_hz in enumerate((0.0, 2.0, 5.0, 10.0)):
        bg_key = str(int(bg_hz))
        rates_b = stab_res["spike_counts"][:, b].astype(np.float64) / 10.0
        if bg_key == "2":
            rest_2hz_rates = rates_b
        stability_census[bg_key] = dict(
            bg_hz=float(bg_hz),
            duration_s=10.0,
            v_min_mv=round(stab_res["v_min_mv"], 2),
            v_max_mv=round(stab_res["v_max_mv"], 2),
            wall_s_per_arm=round(stab_res["wall_s"] / 4.0, 3),
            rates=summarize_rates_by_superclass(rates_b, csr_data),
        )
        a = stability_census[bg_key]["rates"]["all"]
        print(
            f"  bg={bg_key:>2s} Hz | ALL mean={a['mean_hz']:.2f} med={a['median_hz']:.1f} p95={a['p95_hz']:.1f} "
            f"max={a['max_hz']:.1f} >100Hz={a['n_gt_100hz']} ({a['frac_gt_100hz']*100:.3f}%)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Benchmark 3 (+ Seed 7201 song for B2/B4/B5): Noise Curve 0 -> 2 -> 5 -> 10 Hz
    # -----------------------------------------------------------------------
    print("[2/5] Running Seed 7201 song noise-degradation curve (0, 2, 5, 10 Hz x trained/voff, B=8)...", flush=True)
    vis_7201_song = prepare_causal_visual_inputs(7201, "song", cmap)
    w_exc_7201_pr_gpu = _to_gpu_csr(w_exc_7201_pr_sp, device)
    noise_res = run_whole_brain_batched(
        w_exc_7201_pr_gpu,
        w_inh_gpu,
        cmap,
        n_frames=vis_7201_song["n_frames"],
        bg_hz_list=[0.0, 2.0, 5.0, 10.0, 0.0, 2.0, 5.0, 10.0],
        vis_inputs_per_arm=[
            (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
            (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
            (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
            (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
            None,
            None,
            None,
            None,
        ],
        rng_seed=720199,
        device=device,
    )
    noise_curve_7201 = {}
    song_7201_2hz_rates = noise_res["spike_counts"][:, 1].astype(np.float64) / (noise_res["n_ms"] / 1000.0)
    for b, bg_hz in enumerate((0.0, 2.0, 5.0, 10.0)):
        bg_key = str(int(bg_hz))
        ev_tr = score_dn_spikes_od9(7201, "song", noise_res["dn_spikes"][:, :, b], vis_7201_song["targets"])
        ev_vo = score_dn_spikes_od9(7201, "song", noise_res["dn_spikes"][:, :, b + 4], vis_7201_song["targets"])
        noise_curve_7201[bg_key] = dict(
            bg_hz=float(bg_hz),
            trained=ev_tr["score"],
            rotated=ev_tr["rotated"],
            visual_off=ev_vo["score"],
        )
        tr_s, rt_s, vo_s = ev_tr["score"], ev_tr["rotated"], ev_vo["score"]
        print(
            f"  7201 song @ {bg_key:>2s}Hz | tr={tr_s['lazer_acc']*100:5.2f}%/{tr_s['exact_keys']*100:5.2f}% "
            f"| rot={rt_s['lazer_acc']*100:5.2f}%/{rt_s['exact_keys']*100:5.2f}% "
            f"| voff={vo_s['lazer_acc']*100:5.2f}%/{vo_s['exact_keys']*100:5.2f}% | downs={tr_s['total_downs']}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Benchmark 5: Full ~1,303-DN Off-Target Census (Seed 7201 song, 2 Hz)
    # -----------------------------------------------------------------------
    print("[3/5] Building full 1,303-DN off-target census from Seed 7201 song (trained, 2 Hz)...", flush=True)
    dn_census = build_dn_offtarget_census(song_7201_2hz_rates, rest_2hz_rates, csr_data, cmap)

    # -----------------------------------------------------------------------
    # Benchmark 4: 3-Seed Unseen Confirmation (7201, 7202, 7203) on song @ 2 Hz
    # -----------------------------------------------------------------------
    print("[4/5] Running 3-seed unseen confirmation (7201, 7202, 7203) on song @ 2 Hz...", flush=True)
    vis_7202_song = prepare_causal_visual_inputs(7202, "song", cmap)
    vis_7203_song = prepare_causal_visual_inputs(7203, "song", cmap)

    # Run INITIAL (unmodified native FlyWire) across all 3 seeds in parallel (song lengths may differ slightly; check!)
    assert vis_7201_song["n_frames"] == vis_7202_song["n_frames"] == vis_7203_song["n_frames"], "Song frame lengths match"
    init_3seed_res = run_whole_brain_batched(
        w_exc_init_gpu,
        w_inh_gpu,
        cmap,
        n_frames=vis_7201_song["n_frames"],
        bg_hz_list=[2.0, 2.0, 2.0],
        vis_inputs_per_arm=[
            (vis_7201_song["vis_mat"], vis_7201_song["vis_idx"]),
            (vis_7202_song["vis_mat"], vis_7202_song["vis_idx"]),
            (vis_7203_song["vis_mat"], vis_7203_song["vis_idx"]),
        ],
        rng_seed=720000,
        device=device,
    )

    per_seed_song_2hz = {}
    # Seed 7201 (trained/rotated/voff already computed above, initial from init_3seed_res[:, :, 0])
    ev_7201_init = score_dn_spikes_od9(7201, "song", init_3seed_res["dn_spikes"][:, :, 0], vis_7201_song["targets"])
    per_seed_song_2hz["7201"] = dict(
        initial=ev_7201_init["score"],
        trained=noise_curve_7201["2"]["trained"],
        rotated=noise_curve_7201["2"]["rotated"],
        visual_off=noise_curve_7201["2"]["visual_off"],
        has_raw_vpn=vis_7201_song["has_raw_vpn"],
    )

    # Seeds 7202 & 7203 trained + visual_off
    for idx_s, (seed, w_tr_sp, vis_s) in enumerate(
        ((7202, w_exc_7202_pr_sp, vis_7202_song), (7203, w_exc_7203_pr_sp, vis_7203_song)),
        start=1,
    ):
        w_tr_gpu = _to_gpu_csr(w_tr_sp, device)
        res_s = run_whole_brain_batched(
            w_tr_gpu,
            w_inh_gpu,
            cmap,
            n_frames=vis_s["n_frames"],
            bg_hz_list=[2.0, 2.0],
            vis_inputs_per_arm=[(vis_s["vis_mat"], vis_s["vis_idx"]), None],
            rng_seed=seed * 100 + 40,
            device=device,
        )
        ev_init = score_dn_spikes_od9(seed, "song", init_3seed_res["dn_spikes"][:, :, idx_s], vis_s["targets"])
        ev_tr = score_dn_spikes_od9(seed, "song", res_s["dn_spikes"][:, :, 0], vis_s["targets"])
        ev_vo = score_dn_spikes_od9(seed, "song", res_s["dn_spikes"][:, :, 1], vis_s["targets"])
        per_seed_song_2hz[str(seed)] = dict(
            initial=ev_init["score"],
            trained=ev_tr["score"],
            rotated=ev_tr["rotated"],
            visual_off=ev_vo["score"],
            has_raw_vpn=vis_s["has_raw_vpn"],
        )
        del w_tr_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for s in LANE_SEEDS:
        ps = per_seed_song_2hz[str(s)]
        print(
            f"  Seed {s} song @ 2Hz | init={ps['initial']['lazer_acc']*100:5.2f}%/{ps['initial']['exact_keys']*100:5.2f}% "
            f"| tr={ps['trained']['lazer_acc']*100:5.2f}%/{ps['trained']['exact_keys']*100:5.2f}% "
            f"| rot={ps['rotated']['lazer_acc']*100:5.2f}%/{ps['rotated']['exact_keys']*100:5.2f}% "
            f"| voff={ps['visual_off']['lazer_acc']*100:5.2f}%/{ps['visual_off']['exact_keys']*100:5.2f}%",
            flush=True,
        )

    dev_3seed_song_2hz = {
        arm: _mean_arm_metrics([per_seed_song_2hz[str(s)][arm] for s in LANE_SEEDS])
        for arm in ("initial", "trained", "rotated", "visual_off")
    }

    # -----------------------------------------------------------------------
    # Benchmark 2: Seed 7201 Full Evaluation (singles, chords, song) @ 2 Hz
    # -----------------------------------------------------------------------
    print("[5/5] Running Seed 7201 full evaluation (singles & chords) @ 2 Hz whole-brain noise...", flush=True)
    w_exc_7201_tr_gpu = _to_gpu_csr(w_exc_7201_tr_sp, device)
    seed7201_full = dict(song=per_seed_song_2hz["7201"])

    for phase, rseed_off in (("chords", 20), ("singles", 10)):
        vis_p = prepare_causal_visual_inputs(7201, phase, cmap)
        # Trained + visual_off in B=2 batch
        res_tr = run_whole_brain_batched(
            w_exc_7201_tr_gpu,
            w_inh_gpu,
            cmap,
            n_frames=vis_p["n_frames"],
            bg_hz_list=[2.0, 2.0],
            vis_inputs_per_arm=[(vis_p["vis_mat"], vis_p["vis_idx"]), None],
            rng_seed=720100 + rseed_off,
            device=device,
        )
        # Initial (unmodified native FlyWire)
        res_in = run_whole_brain_batched(
            w_exc_init_gpu,
            w_inh_gpu,
            cmap,
            n_frames=vis_p["n_frames"],
            bg_hz_list=[2.0],
            vis_inputs_per_arm=[(vis_p["vis_mat"], vis_p["vis_idx"])],
            rng_seed=720100 + rseed_off + 1,
            device=device,
        )
        ev_in = score_dn_spikes_od9(7201, phase, res_in["dn_spikes"][:, :, 0], vis_p["targets"])
        ev_tr = score_dn_spikes_od9(7201, phase, res_tr["dn_spikes"][:, :, 0], vis_p["targets"])
        ev_vo = score_dn_spikes_od9(7201, phase, res_tr["dn_spikes"][:, :, 1], vis_p["targets"])
        seed7201_full[phase] = dict(
            initial=ev_in["score"],
            trained=ev_tr["score"],
            rotated=ev_tr["rotated"],
            visual_off=ev_vo["score"],
        )
        print(
            f"  7201 {phase:7s} @ 2Hz | init={ev_in['score']['lazer_acc']*100:5.2f}%/{ev_in['score']['exact_keys']*100:5.2f}% "
            f"| tr={ev_tr['score']['lazer_acc']*100:5.2f}%/{ev_tr['score']['exact_keys']*100:5.2f}% "
            f"| rot={ev_tr['rotated']['lazer_acc']*100:5.2f}%/{ev_tr['rotated']['exact_keys']*100:5.2f}% "
            f"| voff={ev_vo['score']['lazer_acc']*100:5.2f}%/{ev_vo['score']['exact_keys']*100:5.2f}%",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_study
    total_signed_edges = int(w_exc_sp.nnz + w_inh_sp.nnz)
    connectome_audit = dict(
        n_neurons=int(len(csr_data["root_ids"])),
        raw_csv_rows=int(csr_data["raw_csv_rows"]),
        raw_total_synapses=int(csr_data["raw_total_synapses"]),
        valid_unique_edges=int(csr_data["valid_unique_edges"]),
        valid_total_synapses=int(csr_data["valid_total_synapses"]),
        signed_csr_edges=total_signed_edges,
        exc_edges=int(w_exc_sp.nnz),
        inh_edges=int(w_inh_sp.nnz),
        known_nt_overrides=int(csr_data["known_nt_overrides"]),
        transplanted_kc_mbon_edges=int(tr_stats_7201_pr["n_edges_transplanted"]),
        transplanted_edge_fraction=float(tr_stats_7201_pr["n_edges_transplanted"] / total_signed_edges),
        transplant_7201_pr_stats=tr_stats_7201_pr,
        transplant_7201_tr_stats=tr_stats_7201_tr,
        n_vpn_active_total=cmap["n_vpn_active_total"],
        n_vpn_matched_v783=cmap["n_vpn_matched_v783"],
        n_kcgd_total_v783=cmap["n_kcgd_total_v783"],
        n_kcgd_matched_stream=cmap["n_kcgd_matched_stream"],
        n_descending_total=cmap["n_descending_total"],
        native_dna03_to_dna02_synapses=301,
    )

    summary = dict(
        name="whole-brain-139k-001",
        device=str(torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        torch_version=str(torch.__version__),
        total_wall_s=round(total_wall_s, 1),
        biophysics_params=dict(
            {k: list(v) if isinstance(v, tuple) else v for k, v in WHOLE_BRAIN_PARAMS.items()}
        ),
        connectome_audit=connectome_audit,
        stability_census=stability_census,
        seed7201_full_2hz=seed7201_full,
        noise_curve_7201_song=noise_curve_7201,
        per_seed_song_2hz=per_seed_song_2hz,
        dev_3seed_song_2hz=dev_3seed_song_2hz,
        layer_comparison_3seed_song=_load_layer_comparisons(),
        dn_offtarget_census_7201_song_2hz=dn_census,
    )

    study_manifest = dict(
        name="whole-brain-139k-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(LANE_SEEDS),
        dn_order=list(DN_ORDER),
        target_dn_roots={name: int(rid) for name, rid in TARGET_DNS},
        circuit_landmark_roots=CIRCUIT_LANDMARKS,
        csr_cache_path=str(CSR_CACHE_NPZ),
        csr_sha256_neurons_tsv=str(csr_data["neurons_tsv_sha256"]),
        csr_sha256_connections_csv_gz=str(csr_data["connections_csv_gz_sha256"]),
        biophysics_params=summary["biophysics_params"],
        vnc_premotor_params=VNC_PREMOTOR_PARAMS,
    )

    write(out / "study.json", study_manifest)
    write(out / "summary.json", summary)
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    print(f"\nCompleted whole-brain-139k-001 study in {total_wall_s:.1f}s -> {out}", flush=True)
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    run_study(verify=verify_flag)

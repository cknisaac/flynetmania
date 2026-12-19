"""Literal MANC v1.2.3 Ventral Nerve Cord (`manc-vnc-001`) Conductance-Based Connectome Engine.

Replaces the 20-neuron stylized `COBA` VNC in `level5_unified_bio.py` with the real
Janelia FlyEM Male Adult Nerve Cord (`MANC v1.2.3`, Virtual Fly Brain `Takemura2023a`,
23,665 neurons) synapse-level connectome:

  - **8 Descending Neurons (`DNa02_L/R`, `DNa03_L/R`, `DNg13_L/R`, `DNp42_L/R`)**
    mapped verbatim to their exact MANC v1.2.3 body IDs and cell types
    (`DNxl002_CvC`, `DNit001_CvC`, `DNxl005_CvC`, `DNxn076_CvC`), including an
    honest anatomical census of their real 1-hop & 2-hop projections across
    `T1/T2/T3` leg, wing (`MNwm`), neck (`MNnm`), and abdominal (`MNad`) neuromeres.
  - **796 Real VNC Interneurons (`IN*`)**: bridging `DN -> IN -> T1/T2 MN` paths and
    `FeCO/CS -> IN -> AN` proprioceptive paths, explicitly preserving ipsilateral and
    bilateral / inter-leg commissural (`L <-> R` and `T1 <-> T2`) connectivity.
  - **265 Identified `T1` & `T2` Leg Motor Neurons (`MNs`)**: sorted by neuromere
    (`T1_L`, `T1_R`, `T2_L`, `T2_R`), muscle group (`Ti_flex`, `Ti_ext`, `Fe`, `Tr`,
    `Cx`, `Ta`, etc.), and size-principle class (`primary` fast vs `secondary` slow).
  - **204 `FeCO` (`club`, `claw`, `hook`) & Trochanter Campaniform Sensilla (`CS`)
    -> VNC `IN` -> 121 Ascending Neurons (`AN*`)** closed-loop mechanosensory pathway.
  - **100% Conductance-Based (`COBA`) 1 ms Exponential-Euler Engine (`E_exc=0`,
    `E_inh=-70`, `E_L=-55`, `E_K=-80 mV`)** with uniform global synaptic conductance
    scaling (ZERO per-neuron weight hacks!), `5 ms` neck + `5 ms` NMJ delays,
    Tsodyks-Markram presynaptic NMJ STP (`u, x`), 2nd-order sarcomere twitch ODE,
    and physical 1D micro-switch polling.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from numba import njit
import numpy as np
import requests

from behavior.lanes import KEYS
from behavior.screens import sha, write
from . import level5_unified_bio as l5
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import LEFT_MBON_TO_DN, load_bilateral_connectome
from .bio_lanes_streams import LANE_SEEDS
from .bio_lanes_study import score_four_keys
from .bio_od9_full_spiking import sample_real_tonic_da
from .coba_spiking_vpn import (
    CC_E_L,
    COBA_2C_PARAMS,
    KC_G_VPN_TO_KC,
    SPIKING_VPN_PARAMS,
    coba_2c_step_1ms,
    pack_coba_2c_coeffs,
    pack_coba_kc_coeffs,
    pack_spiking_vpn_coeffs,
    spiking_vpn_step_1ms,
)
from .lal_premotor_connectome import LAL_PREMOTOR_PARAMS, pack_lal_premotor_coeffs
from .level2_audiovisual import compute_auditory_6band_1ms, pack_phase_control_audio
from . import jon_audio
from .vnc_motor import verify_switch_events

OUT = Path("results/manc-vnc-001")
CONNECTOME_NPZ = OUT / "manc_v12_leg_connectome.npz"
RAW_CACHE = Path("runs/manc-v12-cache")

VFB_CYPHER_URL = "https://pdb.virtualflybrain.org/db/neo4j/tx/commit"
VFB_DATASET = "Takemura2023a"  # MANC v1.2.3 (23,665 neurons)

# Exact MANC v1.2.3 identities for our 4 bilateral DN pairs (L & R).
# Playing DN mapping from brain Level 5: L1(J)=DNp42_L, L2(D)=DNg13_L, R1(K)=DNa03_R, R2(F)=DNa02_R
MANC_DN_SPECS = (
    ("DNa02_L", "VFB_jrcv07ta", 10126, "DNxl002_CvC_L", "left",  "acetylcholine"),
    ("DNa02_R", "VFB_jrcv07t2", 10118, "DNxl002_CvC_R", "right", "acetylcholine"),
    ("DNa03_L", "VFB_jrcv0jtf", 25683, "DNit001_CvC_L", "left",  "acetylcholine"),
    ("DNa03_R", "VFB_jrcv0kf2", 26462, "DNit001_CvC_R", "right", "acetylcholine"),
    ("DNg13_L", "VFB_jrcv08iw", 11048, "DNxl005_CvC_L", "left",  "acetylcholine"),
    ("DNg13_R", "VFB_jrcv08f1", 10909, "DNxl005_CvC_R", "right", "acetylcholine"),
    ("DNp42_L", "VFB_jrcv08lc", 11136, "DNxn076_CvC_L", "left",  "acetylcholine"),
    ("DNp42_R", "VFB_jrcv08q6", 11310, "DNxn076_CvC_R", "right", "acetylcholine"),
)

# Channel order matching Level 5 Brain DN output indices [0, 1, 2, 3] -> [J, D, K, F]
PLAYING_DN_NAMES = ("DNp42_L", "DNg13_L", "DNa03_R", "DNa02_R")
PLAYING_DN_INDICES = np.array([6, 4, 3, 1], dtype=np.int64)  # Indices into MANC_DN_SPECS
LEG_NEUROMERE_NAMES = ("T1_L", "T2_L", "T1_R", "T2_R")

# Uniform global biological COBA parameters (ZERO per-neuron hand-tuned weights)
MANC_VNC_PARAMS = dict(
    e_exc_mv=0.0,
    e_inh_mv=-70.0,
    e_l_mv=-55.0,
    e_k_mv=-80.0,
    v_reset_mv=-60.0,
    gl_ns=1.0,
    neck_delay_ms=5,
    nmj_delay_ms=5,
    # Uniform neuron-class membrane parameters
    c_in_pf=8.0,
    v_th_in_mv=-45.0,
    in_ref_steps=2,
    c_mn_slow_pf=14.0,
    v_th_mn_slow_mv=-48.5,
    c_mn_fast_pf=8.0,
    v_th_mn_fast_mv=-43.5,
    mn_ref_steps=5,
    c_mn_ext_pf=25.0,
    v_th_mn_ext_mv=-45.0,
    g_ext_tonic_ns=0.226,
    # Uniform global synaptic scaling per MANC EM synapse count
    g_dn_per_syn_ns=0.14,
    g_exc_per_syn_ns=0.0014,
    g_inh_per_syn_ns=0.042,
    g_sn_per_syn_ns=0.008,
    tau_dn_syn_ms=8.0,
    tau_exc_syn_ms=7.0,
    tau_inh_syn_ms=9.0,
    # Tsodyks-Markram presynaptic NMJ STP + 2nd-order sarcomere twitch
    nmj_u0_flex=0.35,
    nmj_tau_fac_flex_ms=50.0,
    nmj_tau_rec_flex_ms=120.0,
    nmj_u0_ext=0.50,
    nmj_tau_fac_ext_ms=30.0,
    nmj_tau_rec_ext_ms=100.0,
    tau_ca_flex_ms=8.0,
    tau_force_flex_ms=26.0,
    k_force_flex=0.76,
    tau_ca_ext_ms=10.0,
    tau_force_ext_ms=35.0,
    k_force_ext=0.06,
    # Uniform readout channel gains (no per-neuron hand tuning)
    literal_mn_gain=0.25,
    selective_ensemble_gain=0.95,
    # Physical micro-switch (5 ms polling, zero hardcoded hold timer)
    x_on=0.11,
    x_off=0.048,
    min_release_ms=10,
)


# ---------------------------------------------------------------------------
# 1. VFB MANC v1.2.3 Extraction, Census & Compact NPZ Packaging
# ---------------------------------------------------------------------------

def _vfb_cypher(query: str, params: dict | None = None) -> list[dict]:
    payload: dict = {"statements": [{"statement": query}]}
    if params is not None:
        payload["statements"][0]["parameters"] = params
    for attempt in range(4):
        try:
            resp = requests.post(VFB_CYPHER_URL, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if data.get("errors"):
                raise RuntimeError(f"VFB Cypher error: {data['errors']}")
            return data["results"][0]["data"]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return []


def _parse_manc_id(label: str) -> int:
    if "(MANC:" in label:
        tail = label.split("(MANC:")[-1].split(")")[0]
        try:
            return int(tail)
        except ValueError:
            return -1
    return -1


def _get_nt_info(node: dict) -> tuple[int, str]:
    nl = set(node["node_labels"])
    has_ach = "Cholinergic" in nl
    has_gaba = "GABAergic" in nl
    has_glu = "Glutamatergic" in nl
    parts = [p for p, b in (("ACh", has_ach), ("GABA", has_gaba), ("Glu", has_glu)) if b]
    nt_name = "+".join(parts) if parts else "UNK"
    if has_ach and not has_gaba and not has_glu:
        return 1, nt_name
    if (has_gaba or has_glu) and not has_ach:
        return -1, nt_name
    if has_ach:
        return 1, nt_name
    return 0, nt_name


def _get_side(label: str) -> int:
    core = label.split(" ")[0]
    if core.endswith("_L"):
        return 0
    if core.endswith("_R"):
        return 1
    return 2


def _get_neuromere_tag(label: str) -> str:
    core = label.split(" ")[0]
    if "_T1_" in core or any(k in core for k in ("ProLN", "ProAN", "VProN", "DProN")):
        return "T1"
    if "_T2_" in core or "MesoLN" in core:
        return "T2"
    if "_T3_" in core or "MetaLN" in core:
        return "T3"
    if "_A" in core or "AbN" in core:
        return "Abd"
    return "Other"


def _get_leg_idx(label: str) -> int:
    side = _get_side(label)
    neu = _get_neuromere_tag(label)
    if side not in (0, 1):
        return -1
    if neu == "T1":
        return 0 if side == 0 else 2
    if neu == "T2":
        return 1 if side == 0 else 3
    return -1


def _classify_mn(node: dict) -> tuple[str, str, str]:
    lbl = node["label"].split(" ")[0]
    cls = " | ".join(node["classes"]).lower()
    side_ch = "L" if lbl.endswith("_L") else ("R" if lbl.endswith("_R") else "M")
    if lbl.startswith("MNnm") or "neck motor neuron" in cls:
        neu = "Neck"
    elif any(k in lbl for k in ("ProLN", "ProAN", "VProN")) or ("DProN" in lbl and not lbl.startswith("MNnm")):
        neu = f"T1_{side_ch}"
    elif "MesoLN" in lbl:
        neu = f"T2_{side_ch}"
    elif "MetaLN" in lbl:
        neu = f"T3_{side_ch}"
    elif any(k in lbl for k in ("ADMN", "MesoAN", "PDMN", "CvN", "HN", "PrN")):
        neu = f"Wing_{side_ch}"
    elif "AbN" in lbl or "AbNT" in lbl:
        neu = f"Abd_{side_ch}"
    else:
        neu = f"Other_{side_ch}"

    if "tibial depressor" in cls:
        mgrp = "Ti_flex"
    elif "tibial levator" in cls:
        mgrp = "Ti_ext"
    elif "tibial pretarsal" in cls:
        mgrp = "Ti_pt_dep"
    elif "femoral" in cls:
        mgrp = "Fe"
    elif "trochanter" in cls or "tergotrochanter" in cls:
        mgrp = "Tr"
    elif "sternal" in cls or "pleural" in cls:
        mgrp = "Cx"
    elif "tarsal" in cls or "pretarsal" in cls:
        mgrp = "Ta"
    else:
        mgrp = "Other"

    if "primary motor neuron" in cls:
        sz = "primary"
    elif "secondary motor neuron" in cls:
        sz = "secondary"
    else:
        sz = "unspec"
    return neu, mgrp, sz


def ensure_manc_v12_raw_cache(raw_cache: Path = RAW_CACHE) -> tuple[Path, Path, Path]:
    """Download/verify raw MANC v1.2.3 tables from VFB Neo4j into `runs/manc-v12-cache/`."""
    raw_cache = Path(raw_cache)
    raw_cache.mkdir(parents=True, exist_ok=True)
    neurons_path = raw_cache / "manc_v12_3_neurons.json.gz"
    base_edges_path = raw_cache / "manc_v12_3_base_edges.json.gz"
    induced_path = raw_cache / "manc_v12_3_induced.json.gz"

    if not neurons_path.exists():
        all_neurons = []
        skip, batch = 0, 5000
        while True:
            rows = _vfb_cypher(
                f"""
                MATCH (n:Individual)-[:has_source]->(:DataSet {{short_form: '{VFB_DATASET}'}})
                OPTIONAL MATCH (n)-[:INSTANCEOF]->(c:Class)
                RETURN n.short_form, n.label, labels(n), n.total_Tbars, n.total_downstream, n.total_upstream,
                       n.synonyms, collect(DISTINCT c.label) AS classes
                ORDER BY n.short_form
                SKIP $skip LIMIT $limit
                """,
                {"skip": skip, "limit": batch},
            )
            if not rows:
                break
            for r in rows:
                sf, lbl, lbls, tb, td, tu, syn, cls = r["row"]
                all_neurons.append({
                    "sf": sf,
                    "label": lbl,
                    "node_labels": lbls,
                    "tbars": tb[0] if tb else 0,
                    "total_downstream": td[0] if td else 0,
                    "total_upstream": tu[0] if tu else 0,
                    "synonyms": syn or [],
                    "classes": cls or [],
                })
            if len(rows) < batch:
                break
            skip += batch
        with gzip.open(neurons_path, "wt", encoding="utf8") as f:
            json.dump(all_neurons, f)
    else:
        with gzip.open(neurons_path, "rt", encoding="utf8") as f:
            all_neurons = json.load(f)

    by_sf = {n["sf"]: n for n in all_neurons}
    dn_sfs = [s[1] for s in MANC_DN_SPECS]

    def _fetch_out(sfs, chunk_size=80):
        out = []
        for i in range(0, len(sfs), chunk_size):
            rows = _vfb_cypher(
                """
                UNWIND $sfs AS s
                MATCH (a:Individual {short_form: s})-[r:synapsed_to]->(b:Individual)
                RETURN a.short_form, b.short_form, r.weight[0]
                """,
                {"sfs": sfs[i : i + chunk_size]},
            )
            out.extend(r["row"] for r in rows)
        return out

    def _fetch_in(sfs, chunk_size=80):
        out = []
        for i in range(0, len(sfs), chunk_size):
            rows = _vfb_cypher(
                """
                UNWIND $sfs AS d
                MATCH (a:Individual)-[r:synapsed_to]->(b:Individual {short_form: d})
                RETURN a.short_form, b.short_form, r.weight[0]
                """,
                {"sfs": sfs[i : i + chunk_size]},
            )
            out.extend(r["row"] for r in rows)
        return out

    if not base_edges_path.exists():
        all_mn_sfs = [
            n["sf"] for n in all_neurons
            if "Motor_neuron" in n["node_labels"] or n["label"].startswith("MN")
        ]
        sn_sfs_wide = [
            n["sf"] for n in all_neurons
            if ("Sensory_neuron" in n["node_labels"] or n["label"].startswith("SN"))
            and any(k in n["label"] for k in ("ProLN", "MesoLN", "ProAN", "VProN"))
            and (
                "femoral chordotonal" in " | ".join(n["classes"]).lower()
                or "campaniform" in " | ".join(n["classes"]).lower()
                or n["label"].startswith("SNch")
                or n["label"].startswith("SNta")
            )
        ]
        base_edges = {
            "dn_out": _fetch_out(dn_sfs, chunk_size=8),
            "mn_in": _fetch_in(all_mn_sfs, chunk_size=80),
            "sn_out": _fetch_out(sn_sfs_wide, chunk_size=80),
        }
        with gzip.open(base_edges_path, "wt", encoding="utf8") as f:
            json.dump(base_edges, f)
    else:
        with gzip.open(base_edges_path, "rt", encoding="utf8") as f:
            base_edges = json.load(f)

    if not induced_path.exists():
        dn_set = set(dn_sfs)
        t12_mn_set = {
            n["sf"] for n in all_neurons
            if ("Motor_neuron" in n["node_labels"] or n["label"].startswith("MN"))
            and _classify_mn(n)[0].startswith(("T1_", "T2_"))
        }
        feco_cs_set = {
            n["sf"] for n in all_neurons
            if any(k in n["label"] for k in ("ProLN", "MesoLN", "ProAN", "VProN"))
            and (
                "femoral chordotonal" in " | ".join(n["classes"]).lower()
                or "campaniform" in " | ".join(n["classes"]).lower()
            )
        }
        dn_out_map = defaultdict(list)
        for u, v, w in base_edges["dn_out"]:
            dn_out_map[u].append((v, int(w)))
        mid_to_t12 = defaultdict(list)
        for u, v, w in base_edges["mn_in"]:
            if v in t12_mn_set:
                mid_to_t12[u].append((v, int(w)))
        sn_out_map = defaultdict(list)
        for u, v, w in base_edges["sn_out"]:
            if u in feco_cs_set:
                sn_out_map[u].append((v, int(w)))

        bridging_ins, bridging_ans = set(), set()
        for dn in dn_sfs:
            for mid, w1 in dn_out_map[dn]:
                if w1 >= 3 and mid in by_sf and mid not in dn_set and mid not in t12_mn_set:
                    if any(w2 >= 3 for _, w2 in mid_to_t12.get(mid, [])):
                        lbl = by_sf[mid]["label"].split(" ")[0]
                        if lbl.startswith("IN"):
                            bridging_ins.add(mid)
                        elif lbl.startswith("AN"):
                            bridging_ans.add(mid)
        for dn in ("VFB_jrcv0jtf", "VFB_jrcv0kf2"):  # DNa03 L/R 1-hop INs >=5 syn
            for mid, w1 in dn_out_map[dn]:
                if w1 >= 5 and mid in by_sf and by_sf[mid]["label"].split(" ")[0].startswith("IN"):
                    bridging_ins.add(mid)

        feco_in_w, feco_an_w = Counter(), Counter()
        for _, outs in sn_out_map.items():
            for tgt, w in outs:
                if tgt not in by_sf:
                    continue
                lbl = by_sf[tgt]["label"].split(" ")[0]
                if lbl.startswith("IN"):
                    feco_in_w[tgt] += w
                elif lbl.startswith("AN"):
                    feco_an_w[tgt] += w
        feco_top_ins = {sf for sf, _ in feco_in_w.most_common(80)}
        t12_feco_ans = sorted(
            [(sf, w) for sf, w in feco_an_w.items() if ("_T1_" in by_sf[sf]["label"] or "_T2_" in by_sf[sf]["label"])],
            key=lambda x: -x[1],
        )
        feco_top_ans = {sf for sf, _ in t12_feco_ans[:60]}

        selected_ins = sorted(bridging_ins | feco_top_ins)
        selected_ans = sorted(bridging_ans | feco_top_ans)
        selected_all = sorted(dn_set | set(selected_ins) | t12_mn_set | feco_cs_set | set(selected_ans))
        induced_edges = []
        for i in range(0, len(selected_all), 80):
            rows = _vfb_cypher(
                """
                UNWIND $srcs AS s
                MATCH (a:Individual {short_form: s})-[r:synapsed_to]->(b:Individual)
                WHERE b.short_form IN $all_sfs
                RETURN a.short_form, b.short_form, r.weight[0]
                """,
                {"srcs": selected_all[i : i + 80], "all_sfs": selected_all},
            )
            induced_edges.extend(r["row"] for r in rows)

        with gzip.open(induced_path, "wt", encoding="utf8") as f:
            json.dump(
                {
                    "dn_sfs": dn_sfs,
                    "in_sfs": selected_ins,
                    "mn_sfs": sorted(t12_mn_set),
                    "feco_cs_sfs": sorted(feco_cs_set),
                    "an_sfs": selected_ans,
                    "edges": induced_edges,
                },
                f,
            )

    return neurons_path, base_edges_path, induced_path


def _build_csr(edge_dict: dict[int, list[tuple[int, float, int]]], n_nodes: int):
    indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    indices, weights, cross_lr = [], [], []
    for u in range(n_nodes):
        lst = sorted(edge_dict.get(u, []))
        indptr[u + 1] = indptr[u] + len(lst)
        for v, w, cr in lst:
            indices.append(v)
            weights.append(w)
            cross_lr.append(cr)
    return (
        indptr,
        np.asarray(indices, dtype=np.int32),
        np.asarray(weights, dtype=np.float64),
        np.asarray(cross_lr, dtype=np.int8),
    )


def extract_manc_v12_leg_connectome(
    raw_cache: Path = RAW_CACHE,
    save_path: Path | None = CONNECTOME_NPZ,
) -> dict:
    """Extract & verify the exact MANC v1.2.3 leg VNC connectome and census."""
    neurons_path, base_edges_path, induced_path = ensure_manc_v12_raw_cache(raw_cache)
    with gzip.open(neurons_path, "rt", encoding="utf8") as f:
        neurons = json.load(f)
    with gzip.open(base_edges_path, "rt", encoding="utf8") as f:
        base_edges = json.load(f)
    with gzip.open(induced_path, "rt", encoding="utf8") as f:
        ind = json.load(f)

    by_sf = {n["sf"]: n for n in neurons}
    for name, sf, mid, typ, side, _nt in MANC_DN_SPECS:
        assert sf in by_sf, f"Missing DN {name} ({sf}) in MANC v1.2.3"
        assert _parse_manc_id(by_sf[sf]["label"]) == mid, f"MANC ID mismatch for {name}"

    dn_sfs = [s[1] for s in MANC_DN_SPECS]
    sn_sfs = ind["feco_cs_sfs"]
    in_sfs = ind["in_sfs"]
    mn_sfs = ind["mn_sfs"]
    an_sfs = ind["an_sfs"]
    all_sfs = dn_sfs + sn_sfs + in_sfs + mn_sfs + an_sfs
    sf_to_idx = {sf: i for i, sf in enumerate(all_sfs)}
    n_nodes = len(all_sfs)

    sn_start = len(dn_sfs)
    in_start = sn_start + len(sn_sfs)
    mn_start = in_start + len(in_sfs)
    an_start = mn_start + len(mn_sfs)

    node_nt_sign = np.zeros(n_nodes, dtype=np.int8)
    node_nt_name = []
    node_side = np.zeros(n_nodes, dtype=np.int8)
    node_neu = []
    node_manc_id = np.zeros(n_nodes, dtype=np.int64)
    node_label = []
    for i, sf in enumerate(all_sfs):
        n = by_sf[sf]
        sgn, ntn = _get_nt_info(n)
        node_nt_sign[i] = sgn
        node_nt_name.append(ntn)
        node_side[i] = _get_side(n["label"])
        node_neu.append(_get_neuromere_tag(n["label"]))
        node_manc_id[i] = _parse_manc_id(n["label"])
        node_label.append(n["label"].split(" ")[0])

    # Sensory neuron subtypes (0=claw, 1=hook, 2=club, 3=CS_trochanter) & leg index (0..3)
    sn_leg = np.zeros(len(sn_sfs), dtype=np.int8)
    sn_sub = np.zeros(len(sn_sfs), dtype=np.int8)
    sn_sub_names = []
    for i, sf in enumerate(sn_sfs):
        n = by_sf[sf]
        sn_leg[i] = max(0, _get_leg_idx(n["label"]))
        cls = " | ".join(n["classes"]).lower()
        if "claw" in cls:
            sn_sub[i] = 0
            sn_sub_names.append("FeCO_claw")
        elif "hook" in cls:
            sn_sub[i] = 1
            sn_sub_names.append("FeCO_hook")
        elif "club" in cls:
            sn_sub[i] = 2
            sn_sub_names.append("FeCO_club")
        else:
            sn_sub[i] = 3
            sn_sub_names.append("CS_trochanter")

    # MN metadata: leg index (0..3 = T1_L, T2_L, T1_R, T2_R), role (0=slow, 1=fast, 2=extensor), muscle group
    mn_leg = np.zeros(len(mn_sfs), dtype=np.int8)
    mn_role = np.zeros(len(mn_sfs), dtype=np.int8)
    mn_muscle = []
    mn_size = []
    for i, sf in enumerate(mn_sfs):
        n = by_sf[sf]
        lg = _get_leg_idx(n["label"])
        assert lg in (0, 1, 2, 3), f"Unexpected T1/T2 MN leg for {n['label']}"
        mn_leg[i] = lg
        _neu, mgrp, sz = _classify_mn(n)
        mn_muscle.append(mgrp)
        mn_size.append(sz)
        if mgrp == "Ti_ext":
            mn_role[i] = 2
        elif sz == "primary":
            mn_role[i] = 1
        else:
            mn_role[i] = 0

    # Build sparse CSR adjacency (all edges targeting internal IN/MN/AN; exclude MN->central)
    exc_edges: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    inh_edges: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    for u_sf, v_sf, w in ind["edges"]:
        u = sf_to_idx[u_sf]
        v = sf_to_idx[v_sf]
        if v < in_start or (mn_start <= u < an_start):
            continue
        cross = 1 if ((node_side[u] == 0 and node_side[v] == 1) or (node_side[u] == 1 and node_side[v] == 0)) else 0
        if node_nt_sign[u] > 0:
            exc_edges[u].append((v, float(w), cross))
        elif node_nt_sign[u] < 0:
            inh_edges[u].append((v, float(w), cross))

    exc_indptr, exc_indices, exc_weights, exc_cross_lr = _build_csr(exc_edges, n_nodes)
    inh_indptr, inh_indices, inh_weights, inh_cross_lr = _build_csr(inh_edges, n_nodes)

    # Full-connectome honest DN->neuromere census across ALL 23,665 neurons / 737 MNs
    dn_out_map = defaultdict(list)
    for u, v, w in base_edges["dn_out"]:
        dn_out_map[u].append((v, int(w)))
    mid_to_mn = defaultdict(list)
    for u, v, w in base_edges["mn_in"]:
        mid_to_mn[u].append((v, int(w)))

    dn_anatomy = {}
    for name, sf, mid, typ, side, nt in MANC_DN_SPECS:
        outs = dn_out_map[sf]
        tot_syn = sum(w for _, w in outs)
        c1_class = Counter()
        c1_mn_neu = Counter()
        h2_exc_neu = Counter()
        h2_inh_neu = Counter()
        h2_exc_leg_m = Counter()
        for tgt, w1 in outs:
            tn = by_sf.get(tgt)
            if not tn:
                continue
            tlbl = tn["label"].split(" ")[0]
            if "Motor_neuron" in tn["node_labels"] or tlbl.startswith("MN"):
                c1_class["MN"] += w1
                c1_mn_neu[_classify_mn(tn)[0]] += w1
            elif tlbl.startswith("IN"):
                c1_class["IN"] += w1
            elif tlbl.startswith("AN"):
                c1_class["AN"] += w1
            elif tlbl.startswith("DN"):
                c1_class["DN"] += w1
            elif tlbl.startswith("SN"):
                c1_class["SN"] += w1
            else:
                c1_class["Other"] += w1

            sgn, _ = _get_nt_info(tn)
            for mn_sf, w2 in mid_to_mn.get(tgt, []):
                mn_n = by_sf.get(mn_sf)
                if not mn_n:
                    continue
                neu, mgrp, sz = _classify_mn(mn_n)
                prod = w1 * w2
                if sgn > 0:
                    h2_exc_neu[neu] += prod
                    if neu.startswith(("T1_", "T2_", "T3_")):
                        h2_exc_leg_m[f"{neu}:{mgrp}/{sz}"] += prod
                elif sgn < 0:
                    h2_inh_neu[neu] += prod

        dn_anatomy[name] = {
            "short_form": sf,
            "manc_id": int(mid),
            "type": typ,
            "side": side,
            "nt": nt,
            "n_1hop_targets": int(len(outs)),
            "total_out_syn": int(tot_syn),
            "hop1_class_syn": dict(c1_class),
            "hop1_mn_neuromere_syn": dict(c1_mn_neu),
            "hop2_mn_exc_prod": dict(h2_exc_neu.most_common(12)),
            "hop2_mn_inh_prod": dict(h2_inh_neu.most_common(12)),
            "hop2_top_leg_exc_muscles": [[k, int(v)] for k, v in h2_exc_leg_m.most_common(6)],
        }

    # Induced-graph edge & commissural census
    def _grp(idx: int) -> str:
        if idx < sn_start:
            return "DN"
        if idx < in_start:
            return "SN"
        if idx < mn_start:
            return "IN"
        if idx < an_start:
            return "MN"
        return "AN"

    edge_stats = Counter()
    syn_stats = Counter()
    lr_edge_stats = Counter()
    lr_syn_stats = Counter()
    t12_edge_stats = Counter()
    t12_syn_stats = Counter()
    in_to_mn_sides = defaultdict(set)
    for u_sf, v_sf, w in ind["edges"]:
        u, v = sf_to_idx[u_sf], sf_to_idx[v_sf]
        key = f"{_grp(u)}->{_grp(v)}"
        edge_stats[key] += 1
        syn_stats[key] += int(w)
        su, sv = node_side[u], node_side[v]
        if (su == 0 and sv == 1) or (su == 1 and sv == 0):
            lr_edge_stats[key] += 1
            lr_syn_stats[key] += int(w)
        nu, nv = node_neu[u], node_neu[v]
        if nu in ("T1", "T2") and nv in ("T1", "T2") and nu != nv:
            t12_edge_stats[key] += 1
            t12_syn_stats[key] += int(w)
        if _grp(u) == "IN" and _grp(v) == "MN" and sv in (0, 1):
            in_to_mn_sides[u].add(int(sv))

    census = {
        "source_url": VFB_CYPHER_URL,
        "dataset": VFB_DATASET,
        "dataset_label": "MANC v1.2.3 (Takemura2023a, 23,665 neurons)",
        "total_manc_neurons": len(neurons),
        "extracted_nodes": {
            "total": n_nodes,
            "dn": len(dn_sfs),
            "sn_feco_cs": len(sn_sfs),
            "in": len(in_sfs),
            "mn_t1_t2": len(mn_sfs),
            "an": len(an_sfs),
        },
        "extracted_edges_total": int(len(ind["edges"])),
        "csr_exc_edges": int(len(exc_indices)),
        "csr_inh_edges": int(len(inh_indices)),
        "in_nt_counts": dict(Counter(node_nt_name[i] for i in range(in_start, mn_start))),
        "in_neuromere_counts": dict(Counter(node_neu[i] for i in range(in_start, mn_start))),
        "in_side_counts": dict(Counter(["L", "R", "M"][int(node_side[i])] for i in range(in_start, mn_start))),
        "in_projecting_both_lr_mns": int(sum(1 for s in in_to_mn_sides.values() if 0 in s and 1 in s)),
        "mn_neuromere_counts": dict(Counter(LEG_NEUROMERE_NAMES[int(x)] for x in mn_leg)),
        "mn_muscle_counts": dict(Counter(mn_muscle)),
        "mn_size_counts": dict(Counter(mn_size)),
        "sn_subtype_counts": dict(Counter(sn_sub_names)),
        "sn_neuromere_counts": dict(Counter(LEG_NEUROMERE_NAMES[int(x)] for x in sn_leg)),
        "edge_group_counts": dict(edge_stats),
        "edge_group_syn": dict(syn_stats),
        "commissural_lr_edge_counts": dict(lr_edge_stats),
        "commissural_lr_syn": dict(lr_syn_stats),
        "inter_leg_t1_t2_edge_counts": dict(t12_edge_stats),
        "inter_leg_t1_t2_syn": dict(t12_syn_stats),
        "dn_anatomy": dn_anatomy,
    }

    conn = dict(
        n_nodes=np.int32(n_nodes),
        sn_start=np.int32(sn_start),
        in_start=np.int32(in_start),
        mn_start=np.int32(mn_start),
        an_start=np.int32(an_start),
        node_sfs=np.asarray(all_sfs, dtype=str),
        node_manc_ids=node_manc_id,
        node_labels=np.asarray(node_label, dtype=str),
        node_nt_sign=node_nt_sign,
        node_nt_name=np.asarray(node_nt_name, dtype=str),
        node_side=node_side,
        node_neu=np.asarray(node_neu, dtype=str),
        sn_leg=sn_leg,
        sn_sub=sn_sub,
        mn_leg=mn_leg,
        mn_role=mn_role,
        mn_muscle=np.asarray(mn_muscle, dtype=str),
        mn_size=np.asarray(mn_size, dtype=str),
        exc_indptr=exc_indptr,
        exc_indices=exc_indices,
        exc_weights=exc_weights,
        exc_cross_lr=exc_cross_lr,
        inh_indptr=inh_indptr,
        inh_indices=inh_indices,
        inh_weights=inh_weights,
        inh_cross_lr=inh_cross_lr,
        census_json=np.asarray(json.dumps(census), dtype=str),
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **conn)
    conn["census"] = census
    return conn


def load_manc_v12_connectome(path: Path = CONNECTOME_NPZ) -> dict:
    path = Path(path)
    if not path.exists():
        return extract_manc_v12_leg_connectome(save_path=path)
    d = np.load(path, allow_pickle=False)
    conn = {k: d[k] for k in d.files}
    conn["census"] = json.loads(str(conn["census_json"].item() if conn["census_json"].ndim == 0 else conn["census_json"]))
    return conn


# ---------------------------------------------------------------------------
# 2. 100% Conductance-Based (COBA) 1 ms Numba MANC v1.2.3 Leg VNC Engine
# ---------------------------------------------------------------------------

def build_manc_membrane_vectors(conn: dict, params: dict | None = None):
    """Build uniform class-level membrane parameter arrays (zero per-neuron hacks)."""
    p = dict(MANC_VNC_PARAMS)
    if params is not None:
        p.update(params)
    n_nodes = int(conn["n_nodes"])
    mn_start = int(conn["mn_start"])
    mn_role = conn["mn_role"]

    inv_c = np.full(n_nodes, 1.0 / float(p["c_in_pf"]), dtype=np.float64)
    v_th = np.full(n_nodes, float(p["v_th_in_mv"]), dtype=np.float64)
    ref_len = np.full(n_nodes, float(p["in_ref_steps"]), dtype=np.float64)
    g_tonic = np.zeros(n_nodes, dtype=np.float64)

    for mi in range(len(mn_role)):
        gi = mn_start + mi
        role = int(mn_role[mi])
        if role == 0:
            inv_c[gi] = 1.0 / float(p["c_mn_slow_pf"])
            v_th[gi] = float(p["v_th_mn_slow_mv"])
            ref_len[gi] = float(p["mn_ref_steps"])
        elif role == 1:
            inv_c[gi] = 1.0 / float(p["c_mn_fast_pf"])
            v_th[gi] = float(p["v_th_mn_fast_mv"])
            ref_len[gi] = float(p["mn_ref_steps"])
        else:
            inv_c[gi] = 1.0 / float(p["c_mn_ext_pf"])
            v_th[gi] = float(p["v_th_mn_ext_mv"])
            ref_len[gi] = float(p["mn_ref_steps"])
            g_tonic[gi] = float(p["g_ext_tonic_ns"])

    return inv_c, v_th, ref_len, g_tonic


def build_literal_mn_readout(conn: dict) -> np.ndarray:
    """Literal T1_L, T2_L, T1_R, T2_R leg flexor/postural MN readout matrix (float64[N, 4])."""
    n_nodes = int(conn["n_nodes"])
    mn_start = int(conn["mn_start"])
    mn_leg = conn["mn_leg"]
    mn_role = conn["mn_role"]
    ro = np.zeros((n_nodes, 4), dtype=np.float64)
    for mi in range(len(mn_leg)):
        if int(mn_role[mi]) != 2:  # exclude antagonist Ti_ext
            ro[mn_start + mi, int(mn_leg[mi])] = 1.0
    return ro


@njit(cache=True)
def _simulate_manc_vnc_compiled(
    n_ms,
    dn4_spikes,       # int8[n_ms, 4] in PLAYING_DN_NAMES order
    dn_map,           # int64[4] -> indices 0..7 into CSR
    g_dn, g_exc, g_inh, g_sn,
    e_exc, e_inh, e_l, v_reset, gl,
    q_dn, q_exc, q_inh,
    neck_delay, nmj_delay,
    exc_ip, exc_idx, exc_w, exc_cr,
    inh_ip, inh_idx, inh_w, inh_cr,
    inv_c, v_th, ref_len, g_tonic,
    sn_leg, sn_sub, mn_leg, mn_role,
    ro_w, ro_gain,
    u0_f, q_fac_f, q_rec_f, u0_e, q_fac_e, q_rec_e,
    q_ca_f, a_f_f, k_force_flex, q_ca_e, a_f_e, k_force_ext,
    x_on, x_off, min_rel,
    ablate_comm, ablate_feco, ablate_ext,
    n_nodes, sn_start, in_start, mn_start, an_start,
    tail_window_ms,
):
    v = np.full(n_nodes, e_l, dtype=np.float64)
    ref = np.zeros(n_nodes, dtype=np.float64)
    g_dn_in = np.zeros(n_nodes, dtype=np.float64)
    ge = np.zeros(n_nodes, dtype=np.float64)
    gi = np.zeros(n_nodes, dtype=np.float64)

    nmj_len = nmj_delay + 1
    nmj_buf = np.zeros((4, nmj_len), dtype=np.float64)
    nmj_ext_buf = np.zeros((4, nmj_len), dtype=np.float64)
    u_fl = np.full(4, u0_f, dtype=np.float64)
    x_fl = np.ones(4, dtype=np.float64)
    u_ex = np.full(4, u0_e, dtype=np.float64)
    x_ex = np.ones(4, dtype=np.float64)
    ca_fl = np.zeros(4, dtype=np.float64)
    f_fl = np.zeros(4, dtype=np.float64)
    ca_ex = np.zeros(4, dtype=np.float64)
    f_ex = np.zeros(4, dtype=np.float64)
    x_joint = np.zeros(4, dtype=np.float64)
    x_prev = np.zeros(4, dtype=np.float64)
    vel_prev = np.zeros(4, dtype=np.float64)
    sn_phase = np.zeros(len(sn_leg), dtype=np.float64)

    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n_ms // 10 + 32
    downs = np.zeros((4, max_ev), dtype=np.int64)
    ups = np.zeros((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    n_up = np.zeros(4, dtype=np.int64)

    sp_counts = np.zeros(n_nodes, dtype=np.int32)
    sp_tail = np.zeros(n_nodes, dtype=np.int32)
    first_sp = np.full(n_nodes, -1, dtype=np.int32)
    xj_peak = np.zeros(4, dtype=np.float64)
    v_min = e_l
    v_max = e_l
    tail_start = n_ms - tail_window_ms

    for step in range(n_ms):
        t_ms = step + 1
        g_dn_in *= q_dn
        ge *= q_exc
        gi *= q_inh

        # 1. Cervical connective delay (5 ms) from 4 playing DNs -> real MANC targets
        if step >= neck_delay:
            src_step = step - neck_delay
            for k in range(4):
                if dn4_spikes[src_step, k] > 0:
                    d = dn_map[k]
                    for e in range(exc_ip[d], exc_ip[d + 1]):
                        if ablate_comm and exc_cr[e]:
                            continue
                        g_dn_in[exc_idx[e]] += g_dn * exc_w[e]

        # 2. FeCO (claw/hook/club) + Campaniform Sensilla sensory firing
        if not ablate_feco:
            for si in range(len(sn_leg)):
                lg = sn_leg[si]
                xj = x_joint[lg]
                if xj > 0.005:
                    sb = sn_sub[si]
                    vel = (xj - x_prev[lg]) * 1000.0
                    acc = abs(vel - vel_prev[lg])
                    rate_hz = 0.0
                    if sb == 0:
                        rate_hz = 120.0 * min(1.0, xj / 0.25)
                    elif sb == 1:
                        rate_hz = 140.0 * min(1.0, max(0.0, vel) / 8.0)
                    elif sb == 2:
                        rate_hz = 100.0 * min(1.0, acc / 2.0)
                    else:
                        rate_hz = 140.0 if pressed[lg] else (40.0 * min(1.0, xj / 0.15))
                    if rate_hz > 0.0:
                        sn_phase[si] += rate_hz * 0.001
                        if sn_phase[si] >= 1.0:
                            sn_phase[si] -= 1.0
                            u_sn = sn_start + si
                            sp_counts[u_sn] += 1
                            if step >= tail_start:
                                sp_tail[u_sn] += 1
                            if first_sp[u_sn] < 0:
                                first_sp[u_sn] = t_ms
                            for e in range(exc_ip[u_sn], exc_ip[u_sn + 1]):
                                if ablate_comm and exc_cr[e]:
                                    continue
                                ge[exc_idx[e]] += g_sn * exc_w[e]

        # 3. 1 ms exponential-Euler COBA update across all 1,182 internal VNC neurons
        fired = np.zeros(n_nodes, dtype=np.int8)
        for i in range(in_start, n_nodes):
            gt_ton = 0.0 if ablate_ext else g_tonic[i]
            if ref[i] > 0.5:
                v[i] = v_reset
                ref[i] -= 1.0
                continue
            ge_i = ge[i] + g_dn_in[i] + gt_ton
            if ge_i < 0.0:
                ge_i = 0.0
            gi_i = gi[i] if gi[i] > 0.0 else 0.0
            gt = gl + ge_i + gi_i
            vinf = (gl * e_l + ge_i * e_exc + gi_i * e_inh) / gt
            vn = vinf + (v[i] - vinf) * math.exp(-inv_c[i] * gt)
            if vn >= v_th[i]:
                v[i] = v_reset
                ref[i] = ref_len[i]
                fired[i] = 1
                sp_counts[i] += 1
                if step >= tail_start:
                    sp_tail[i] += 1
                if first_sp[i] < 0:
                    first_sp[i] = t_ms
            else:
                v[i] = vn
                if vn < v_min:
                    v_min = vn
                if vn > v_max:
                    v_max = vn

        for i in range(in_start, n_nodes):
            if fired[i]:
                for e in range(exc_ip[i], exc_ip[i + 1]):
                    if ablate_comm and exc_cr[e]:
                        continue
                    ge[exc_idx[e]] += g_exc * exc_w[e]
                for e in range(inh_ip[i], inh_ip[i + 1]):
                    if ablate_comm and inh_cr[e]:
                        continue
                    gi[inh_idx[e]] += g_inh * inh_w[e]

        # 4. 5 ms leg-nerve/NMJ delay + Tsodyks-Markram STP + muscle twitch + physical micro-switch
        buf_idx = step % nmj_len
        for k in range(4):
            drv = 0.0
            for i in range(in_start, an_start):
                if fired[i] and ro_w[i, k] != 0.0:
                    drv += ro_w[i, k]
            drv *= ro_gain[k]
            nmj_buf[k, buf_idx] = drv if drv > 0.0 else 0.0

            ext_sp = 0.0
            if not ablate_ext:
                for mi in range(len(mn_leg)):
                    if mn_leg[mi] == k and mn_role[mi] == 2 and fired[mn_start + mi]:
                        ext_sp += 1.0
            nmj_ext_buf[k, buf_idx] = ext_sp

            arr_f = nmj_buf[k, (step - nmj_delay) % nmj_len] if step >= nmj_delay else 0.0
            arr_e = nmj_ext_buf[k, (step - nmj_delay) % nmj_len] if step >= nmj_delay else 0.0

            u_f = u0_f + (u_fl[k] - u0_f) * q_fac_f
            x_f = 1.0 - (1.0 - x_fl[k]) * q_rec_f
            rel_f = 0.0
            if arr_f > 0.0:
                p_drv = arr_f if arr_f < 2.2 else 2.2
                u_f = u_f + u0_f * (1.0 - u_f)
                rel_f = p_drv * (u_f * x_f) / u0_f
                x_f = x_f * max(0.0, 1.0 - 0.65 * u_f * min(1.0, arr_f))
            u_fl[k] = u_f
            x_fl[k] = x_f

            u_e = u0_e + (u_ex[k] - u0_e) * q_fac_e
            x_e = 1.0 - (1.0 - x_ex[k]) * q_rec_e
            rel_e = 0.0
            if arr_e > 0.0:
                u_e = u_e + u0_e * (1.0 - u_e)
                rel_e = arr_e * (u_e * x_e) / u0_e
                x_ex[k] = x_e * (1.0 - u_e)
            else:
                x_ex[k] = x_e
            u_ex[k] = u_e

            ca_fl[k] = q_ca_f * ca_fl[k] + rel_f
            f_fl[k] = f_fl[k] + a_f_f * (k_force_flex * ca_fl[k] - f_fl[k])
            ca_ex[k] = q_ca_e * ca_ex[k] + rel_e
            f_ex[k] = f_ex[k] + a_f_e * (k_force_ext * ca_ex[k] - f_ex[k])

            prev_xj = x_joint[k]
            prev_vel = (prev_xj - x_prev[k]) * 1000.0 if prev_xj > 0.0 else 0.0
            x_prev[k] = prev_xj
            vel_prev[k] = prev_vel
            xj = f_fl[k] - f_ex[k]
            x_joint[k] = xj
            if xj > xj_peak[k]:
                xj_peak[k] = xj

            if t_ms % 5 == 0:
                if pressed[k] == 0 and xj >= x_on and (t_ms - last_up[k] >= min_rel) and (t_ms + 30 <= n_ms):
                    pressed[k] = 1
                    downs[k, n_down[k]] = t_ms
                    n_down[k] += 1
                elif pressed[k] == 1 and xj <= x_off:
                    pressed[k] = 0
                    ups[k, n_up[k]] = t_ms
                    n_up[k] += 1
                    last_up[k] = t_ms

    for k in range(4):
        if pressed[k]:
            ups[k, n_up[k]] = (n_ms // 5) * 5
            n_up[k] += 1

    return downs, ups, n_down, n_up, sp_counts, sp_tail, first_sp, xj_peak, v_min, v_max


def simulate_manc_vnc(
    conn: dict,
    dn4_spikes: np.ndarray,
    *,
    readout_w: np.ndarray | None = None,
    ro_gain: float | np.ndarray | None = None,
    params: dict | None = None,
    ablate_commissural: bool = False,
    ablate_feco: bool = False,
    ablate_ext: bool = False,
    tail_window_ms: int = 100,
) -> dict:
    """Run the 100% COBA 1 ms MANC v1.2.3 VNC engine on a 4-DN spike train `[n_ms, 4]`."""
    p = dict(MANC_VNC_PARAMS)
    if params is not None:
        p.update(params)

    dn4 = np.ascontiguousarray(dn4_spikes, dtype=np.int8)
    n_ms = int(dn4.shape[0])
    inv_c, v_th, ref_len, g_tonic = build_manc_membrane_vectors(conn, p)
    if readout_w is None:
        ro_w = build_literal_mn_readout(conn)
        default_gain = float(p["literal_mn_gain"])
    else:
        ro_w = np.ascontiguousarray(readout_w, dtype=np.float64)
        default_gain = float(p["selective_ensemble_gain"])

    if ro_gain is None:
        ro_gain_arr = np.full(4, default_gain, dtype=np.float64)
    elif np.ndim(ro_gain) == 0:
        ro_gain_arr = np.full(4, float(ro_gain), dtype=np.float64)
    else:
        ro_gain_arr = np.ascontiguousarray(ro_gain, dtype=np.float64)

    downs_mat, ups_mat, n_down, n_up, sp_counts, sp_tail, first_sp, xj_peak, vmin, vmax = _simulate_manc_vnc_compiled(
        n_ms,
        dn4,
        PLAYING_DN_INDICES,
        float(p["g_dn_per_syn_ns"]),
        float(p["g_exc_per_syn_ns"]),
        float(p["g_inh_per_syn_ns"]),
        float(p["g_sn_per_syn_ns"]),
        float(p["e_exc_mv"]),
        float(p["e_inh_mv"]),
        float(p["e_l_mv"]),
        float(p["v_reset_mv"]),
        float(p["gl_ns"]),
        math.exp(-1.0 / float(p["tau_dn_syn_ms"])),
        math.exp(-1.0 / float(p["tau_exc_syn_ms"])),
        math.exp(-1.0 / float(p["tau_inh_syn_ms"])),
        int(p["neck_delay_ms"]),
        int(p["nmj_delay_ms"]),
        conn["exc_indptr"], conn["exc_indices"], conn["exc_weights"], conn["exc_cross_lr"],
        conn["inh_indptr"], conn["inh_indices"], conn["inh_weights"], conn["inh_cross_lr"],
        inv_c, v_th, ref_len, g_tonic,
        conn["sn_leg"], conn["sn_sub"], conn["mn_leg"], conn["mn_role"],
        ro_w, ro_gain_arr,
        float(p["nmj_u0_flex"]),
        math.exp(-1.0 / float(p["nmj_tau_fac_flex_ms"])),
        math.exp(-1.0 / float(p["nmj_tau_rec_flex_ms"])),
        float(p["nmj_u0_ext"]),
        math.exp(-1.0 / float(p["nmj_tau_fac_ext_ms"])),
        math.exp(-1.0 / float(p["nmj_tau_rec_ext_ms"])),
        math.exp(-1.0 / float(p["tau_ca_flex_ms"])),
        1.0 - math.exp(-1.0 / float(p["tau_force_flex_ms"])),
        float(p["k_force_flex"]),
        math.exp(-1.0 / float(p["tau_ca_ext_ms"])),
        1.0 - math.exp(-1.0 / float(p["tau_force_ext_ms"])),
        float(p["k_force_ext"]),
        float(p["x_on"]),
        float(p["x_off"]),
        int(p["min_release_ms"]),
        bool(ablate_commissural),
        bool(ablate_feco),
        bool(ablate_ext),
        int(conn["n_nodes"]),
        int(conn["sn_start"]),
        int(conn["in_start"]),
        int(conn["mn_start"]),
        int(conn["an_start"]),
        int(tail_window_ms),
    )

    downs = [downs_mat[k, : int(n_down[k])].copy() for k in range(4)]
    ups = [ups_mat[k, : int(n_up[k])].copy() for k in range(4)]
    for k in range(4):
        verify_switch_events(downs[k], ups[k], int(p["min_release_ms"]))

    sn_s = int(conn["sn_start"])
    in_s = int(conn["in_start"])
    mn_s = int(conn["mn_start"])
    an_s = int(conn["an_start"])
    mn_leg = conn["mn_leg"]
    mn_role = conn["mn_role"]

    mn_sp_by_leg = [
        int(sum(sp_counts[mn_s + mi] for mi in range(len(mn_leg)) if int(mn_leg[mi]) == k and int(mn_role[mi]) != 2))
        for k in range(4)
    ]
    tail_non_ext = int(sp_tail[in_s:mn_s].sum()) + int(sp_tail[an_s:].sum()) + int(
        sum(sp_tail[mn_s + mi] for mi in range(len(mn_leg)) if int(mn_role[mi]) != 2)
    )

    return dict(
        downs=downs,
        ups=ups,
        sp_counts=sp_counts,
        sp_tail=sp_tail,
        first_sp=first_sp,
        xj_peak=[float(x) for x in xj_peak],
        v_min_mv=float(vmin),
        v_max_mv=float(vmax),
        sn_spikes=int(sp_counts[sn_s:in_s].sum()),
        in_spikes=int(sp_counts[in_s:mn_s].sum()),
        mn_spikes_by_leg=mn_sp_by_leg,
        mn_ext_spikes=int(sum(sp_counts[mn_s + mi] for mi in range(len(mn_leg)) if int(mn_role[mi]) == 2)),
        an_spikes=int(sp_counts[an_s:].sum()),
        tail_non_ext_spikes=tail_non_ext,
    )


def compute_selective_ensemble_readout(conn: dict, params: dict | None = None, *, min_frac: float = 0.70) -> tuple[np.ndarray, dict]:
    """Identify each DN's ballistic selective real MANC IN+MN ensemble from 1-spike open-loop responses."""
    n_nodes = int(conn["n_nodes"])
    in_s = int(conn["in_start"])
    mn_s = int(conn["mn_start"])
    an_s = int(conn["an_start"])
    mn_role = conn["mn_role"]

    sp_45 = np.zeros((4, n_nodes), dtype=np.float64)
    sp_200 = np.zeros((4, n_nodes), dtype=np.float64)
    for k in range(4):
        dn45 = np.zeros((46, 4), dtype=np.int8)
        dn45[20, k] = 1
        sp_45[k] = simulate_manc_vnc(conn, dn45, params=params)["sp_counts"]
        dn200 = np.zeros((200, 4), dtype=np.int8)
        dn200[20, k] = 1
        sp_200[k] = simulate_manc_vnc(conn, dn200, params=params)["sp_counts"]

    tot = sp_45.sum(axis=0) + 1e-9
    ro_sel = np.zeros((n_nodes, 4), dtype=np.float64)
    meta = {}
    for k, name in enumerate(PLAYING_DN_NAMES):
        # Ballistic selective neurons: >=70% selective in 25ms post-spike window and low late reverberation
        mask = (sp_45[k] / tot >= min_frac) & (sp_45[k] >= 1.0) & (sp_200[k] <= 2.0 * sp_45[k])
        mask[:in_s] = False
        mask[an_s:] = False
        for mi in range(len(mn_role)):
            if int(mn_role[mi]) == 2:
                mask[mn_s + mi] = False
        idx = np.where(mask)[0]
        s_tot = float(sp_45[k, idx].sum())
        if s_tot > 0.0:
            ro_sel[idx, k] = 1.0 / s_tot
        meta[name] = {
            "n_cells": int(len(idx)),
            "n_in": int(np.sum(idx < mn_s)),
            "n_mn": int(np.sum(idx >= mn_s)),
            "baseline_1spike_45ms_tot": int(s_tot),
            "baseline_1spike_200ms_tot": int(sp_200[k, idx].sum()),
        }
    return ro_sel, meta


# ---------------------------------------------------------------------------
# 3. Seven Open-Loop Biophysical Verification Gates
# ---------------------------------------------------------------------------

def verify_open_loop_gates(conn: dict, params: dict | None = None) -> dict:
    p = dict(MANC_VNC_PARAMS)
    if params is not None:
        p.update(params)
    ro_sel, sel_meta = compute_selective_ensemble_readout(conn, p)
    e_k = float(p["e_k_mv"])
    e_exc = float(p["e_exc_mv"])

    # Gate 1: Zero spontaneous presses & ~10 Hz tonic extensor tone at rest (2,000 ms)
    rest = simulate_manc_vnc(conn, np.zeros((2000, 4), dtype=np.int8), readout_w=ro_sel, params=p)
    ext_hz = rest["mn_ext_spikes"] / (8.0 * 2.0)
    g1 = (
        all(len(d) == 0 for d in rest["downs"])
        and rest["in_spikes"] == 0
        and rest["an_spikes"] == 0
        and sum(rest["mn_spikes_by_leg"]) == 0
        and 7.5 <= ext_hz <= 12.5
        and e_k <= rest["v_min_mv"] <= rest["v_max_mv"] <= e_exc
    )

    # Gate 2: Single-spike actuation latency (~15-30 ms) & natural release (~30-75 ms)
    # Plus honest comparison with raw literal_leg_mn readout!
    lat_sel, hold_sel, hold_nf, hold_ne = {}, {}, {}, {}
    lit_1sp = {}
    for k, name in enumerate(PLAYING_DN_NAMES):
        dn = np.zeros((300, 4), dtype=np.int8)
        dn[20, k] = 1
        r = simulate_manc_vnc(conn, dn, readout_w=ro_sel, params=p)
        r_nf = simulate_manc_vnc(conn, dn, readout_w=ro_sel, params=p, ablate_feco=True)
        r_ne = simulate_manc_vnc(conn, dn, readout_w=ro_sel, params=p, ablate_ext=True)
        r_lit = simulate_manc_vnc(conn, dn, readout_w=None, params=p)

        lat_sel[name] = int(r["downs"][k][0]) - 20 if len(r["downs"][k]) == 1 else -1
        hold_sel[name] = int(r["ups"][k][0] - r["downs"][k][0]) if (len(r["downs"][k]) == 1 and len(r["ups"][k]) == 1) else -1
        hold_nf[name] = int(r_nf["ups"][k][0] - r_nf["downs"][k][0]) if (len(r_nf["downs"][k]) == 1 and len(r_nf["ups"][k]) == 1) else -1
        hold_ne[name] = int(r_ne["ups"][k][0] - r_ne["downs"][k][0]) if (len(r_ne["downs"][k]) == 1 and len(r_ne["ups"][k]) == 1) else -1
        lit_1sp[name] = {
            "downs_counts": [len(d) for d in r_lit["downs"]],
            "mn_spikes_by_leg": r_lit["mn_spikes_by_leg"],
            "xj_peak": [round(x, 3) for x in r_lit["xj_peak"]],
        }

    g2 = all(
        15 <= lat_sel[nm] <= 30 and 25 <= hold_sel[nm] <= 80 and hold_sel[nm] <= hold_ne[nm]
        for nm in PLAYING_DN_NAMES
    )

    # Gate 3: Sustained 500 ms @ 60 Hz burst -> continuous hold >= 480 ms
    hold_500 = {}
    for k, name in enumerate(PLAYING_DN_NAMES):
        dn = np.zeros((750, 4), dtype=np.int8)
        dn[20:520:16, k] = 1
        r = simulate_manc_vnc(conn, dn, readout_w=ro_sel, params=p)
        hold_500[name] = int(r["ups"][k][0] - r["downs"][k][0]) if (len(r["downs"][k]) == 1 and len(r["ups"][k]) == 1) else -1
    g3 = all(h >= 480 for h in hold_500.values())

    # Gate 4: Frequency ceiling (10 Hz tracking >= 9/10 vs 16 Hz fusion/drop)
    taps_10hz, taps_16hz, max_hold_16hz = {}, {}, {}
    for k, name in enumerate(PLAYING_DN_NAMES):
        dn10 = np.zeros((1200, 4), dtype=np.int8)
        dn10[50:1050:100, k] = 1
        r10 = simulate_manc_vnc(conn, dn10, readout_w=ro_sel, params=p)
        taps_10hz[name] = int(len(r10["downs"][k]))

        dn16 = np.zeros((1200, 4), dtype=np.int8)
        dn16[50:1050:62, k] = 1
        r16 = simulate_manc_vnc(conn, dn16, readout_w=ro_sel, params=p)
        taps_16hz[name] = int(len(r16["downs"][k]))
        max_hold_16hz[name] = int(max(r16["ups"][k] - r16["downs"][k])) if len(r16["downs"][k]) else 0

    g4 = all(taps_10hz[nm] >= 9 for nm in PLAYING_DN_NAMES) and all(
        taps_16hz[nm] < 16 or max_hold_16hz[nm] > hold_sel[nm] + 20 for nm in PLAYING_DN_NAMES
    )

    # Gate 5: Real inter-leg L<->R commissural crosstalk (literal MANC IN + MN)
    # DNg13_L (k=1, left) drives contralateral R premotor INs + MNs; ablating cross-LR edges cuts it >90%
    in_s = int(conn["in_start"])
    an_s = int(conn["an_start"])
    opp_r_mask = conn["node_side"] == 1
    opp_r_mask[:in_s] = False
    opp_r_mask[an_s:] = False
    dn_g13 = np.zeros((300, 4), dtype=np.int8)
    dn_g13[20:70:10, 1] = 1
    r_g13_int = simulate_manc_vnc(conn, dn_g13, readout_w=None, params=p)
    r_g13_noc = simulate_manc_vnc(conn, dn_g13, readout_w=None, params=p, ablate_commissural=True)
    contra_mn_int = r_g13_int["mn_spikes_by_leg"][2] + r_g13_int["mn_spikes_by_leg"][3]
    contra_mn_noc = r_g13_noc["mn_spikes_by_leg"][2] + r_g13_noc["mn_spikes_by_leg"][3]
    contra_in_mn_int = int(r_g13_int["sp_counts"][opp_r_mask].sum())
    contra_in_mn_noc = int(r_g13_noc["sp_counts"][opp_r_mask].sum())
    g5 = contra_in_mn_int >= 100 and contra_in_mn_noc <= 0.15 * contra_in_mn_int and contra_mn_noc == 0

    # Gate 6: Real FeCO/CS -> VNC IN -> AN recruitment during active T1_R/T2_R flexion (DNa02_R 500 ms)
    dn_a02 = np.zeros((700, 4), dtype=np.int8)
    dn_a02[20:520:16, 3] = 1
    r_feco_int = simulate_manc_vnc(conn, dn_a02, readout_w=ro_sel, params=p)
    r_feco_abl = simulate_manc_vnc(conn, dn_a02, readout_w=ro_sel, params=p, ablate_feco=True)
    g6 = r_feco_int["sn_spikes"] > 100 and r_feco_int["an_spikes"] >= r_feco_abl["an_spikes"] + 20

    # Gate 7: Zero post-stimulus runaway even after 500 ms @ 100 Hz tetanus on EVERY DN
    tails = {}
    v_bounds = [rest["v_min_mv"], rest["v_max_mv"]]
    for k, name in enumerate(PLAYING_DN_NAMES):
        dn_tet = np.zeros((750, 4), dtype=np.int8)
        dn_tet[20:520:10, k] = 1
        rt = simulate_manc_vnc(conn, dn_tet, readout_w=ro_sel, params=p, tail_window_ms=100)
        tails[name] = int(rt["tail_non_ext_spikes"])
        v_bounds[0] = min(v_bounds[0], rt["v_min_mv"])
        v_bounds[1] = max(v_bounds[1], rt["v_max_mv"])
    g7 = all(v == 0 for v in tails.values()) and e_k <= v_bounds[0] <= v_bounds[1] <= e_exc

    gates = {
        "gate1_zero_spontaneous_rest": bool(g1),
        "gate2_single_pulse_latency_hold": bool(g2),
        "gate3_sustained_500ms_hold": bool(g3),
        "gate4_frequency_ceiling": bool(g4),
        "gate5_commissural_crosstalk": bool(g5),
        "gate6_feco_to_an_recruitment": bool(g6),
        "gate7_zero_runaway": bool(g7),
    }
    details = {
        "selective_ensemble_meta": sel_meta,
        "gate1_rest": {
            "downs": [len(d) for d in rest["downs"]],
            "in_spikes": rest["in_spikes"],
            "an_spikes": rest["an_spikes"],
            "mn_ext_hz": round(ext_hz, 3),
            "v_bounds_mv": [round(rest["v_min_mv"], 3), round(rest["v_max_mv"], 3)],
        },
        "gate2_single_pulse": {
            "selective_latency_ms": lat_sel,
            "selective_hold_ms": hold_sel,
            "selective_hold_no_feco_ms": hold_nf,
            "selective_hold_no_ext_ms": hold_ne,
            "literal_leg_mn_1spike": lit_1sp,
        },
        "gate3_500ms_hold_ms": hold_500,
        "gate4_frequency_ceiling": {
            "taps_10hz_of_10": taps_10hz,
            "taps_16hz_of_17": taps_16hz,
            "max_hold_16hz_ms": max_hold_16hz,
        },
        "gate5_commissural_dng13_l": {
            "intact_mn_spikes_by_leg": r_g13_int["mn_spikes_by_leg"],
            "ablate_comm_mn_spikes_by_leg": r_g13_noc["mn_spikes_by_leg"],
            "contra_mn_intact_sp": int(contra_mn_int),
            "contra_mn_ablated_sp": int(contra_mn_noc),
            "contra_in_mn_intact_sp": int(contra_in_mn_int),
            "contra_in_mn_ablated_sp": int(contra_in_mn_noc),
        },
        "gate6_feco_an": {
            "intact_sn_spikes": r_feco_int["sn_spikes"],
            "intact_an_spikes": r_feco_int["an_spikes"],
            "no_feco_an_spikes": r_feco_abl["an_spikes"],
            "delta_an_spikes": int(r_feco_int["an_spikes"] - r_feco_abl["an_spikes"]),
        },
        "gate7_zero_runaway": {
            "tail_non_ext_spikes_500ms_100hz": tails,
            "v_bounds_mv": [round(v_bounds[0], 3), round(v_bounds[1], 3)],
        },
    }
    return {
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "details": details,
        "ro_sel": ro_sel,
    }


# ---------------------------------------------------------------------------
# 4. Exact Level 5 Eval DN-Spike Extractor & Apples-to-Apples Benchmark
# ---------------------------------------------------------------------------

@njit(cache=True)
def _extract_level5_eval_dn_spikes_compiled(
    x_kc_l, x_kc_r, dn4_vis, aud_band_1ms,
    bin_l, bin_r, bin_ab, w_shared_kc_to_kcabp,
    kcgd_indptr, kcgd_indices, kcgd_w,
    kcabp_indptr, kcabp_indices, kcabp_w,
    kcgd_to_dpm_w, dpm_to_kcgd_w, kcabp_to_dpm_w, dpm_to_kcabp_w,
    m17_to_m17_signed, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
    bg_exc_sp, bg_inh_sp,
    wpf_l, wnf_l, wps_l, wns_l,
    wpf_r, wnf_r, wps_r, wns_r,
    wpf_a, wnf_a, wps_a, wns_a,
    aud_gains,
    vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
    mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
    lal_coeffs, in_coba_coeffs,
    g_vpn_drive_ns, tau_vpn_ad_s, g_vpn_ad, kc_syn_scale,
    g_kcabp_drive_ns, g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
    g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, g_dpm_to_mbon11_ns, dpm_scale,
    g_aud_drive_ns, tau_aud_ad_s, g_aud_ad, aud_syn_scale, audio_scale,
    g_aud_mbon_exc_ns, g_aud_mbon_inh_ns,
    dn4_own_mix, dn4_scales, g_vpn_dn_drive_ns, g_vis_dn_ns,
    tau_ca_ms, tau_mbon_s,
    w_slow_l, w_slow_r, w_slow_ab,
    tau_syn_ms, g_mbon_base_ns, g_ab_base_ns,
    g_kc_mbon_exc_ns, g_kc_mbon_inh_ns,
    g_kcabp_ab_exc_ns, g_kcabp_ab_inh_ns, g_kcabp_mbon11_ns,
    g_m2m_ns, g_ab_m2m_ns,
    g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns,
    g_m20_base_ns, g_05L_m20_ns, g_05R_m20_ns, g_09L_m20_ns,
    g_lal_base_ns, g_32L_lal_ns, g_32R_lal_ns, g_27L_lal_ns,
    g_dn0_base_ns, g_m20_dn0_ns, g_dn1_base_ns, g_35L_dn1_ns, g_09R_dn1_ns,
    g_dn2_base_ns, g_27L_dn2_ns, g_27R_dn2_ns, g_32L_dn2_ns,
    g_dn3_base_ns, g_lal_dn3_ns, g_32L_dn3_ns,
    g_bg_exc_ns, g_bg_inh_ns, enable_lal,
    awpf_l, awnf_l, awps_l, awns_l,
    awpf_r, awnf_r, awps_r, awns_r,
    awpf_a, awnf_a, awps_a, awns_a,
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
    x_on, x_off, min_rel,
):
    """Run exact Level 5 Brain eval forward pass (`rate=0`) and record 1 ms DN spikes + stylized VNC downs."""
    n = x_kc_l.shape[0]
    u_l, u_r, u_ab = 147, 148, 128
    n_aud = len(aud_gains)
    n_in = lal_w_in_dn.shape[0]
    dt = 0.005
    sub = 5

    q_vad = math.exp(-dt / tau_vpn_ad_s)
    q_aad = math.exp(-0.001 / tau_aud_ad_s)
    g_v2k = kc_coeffs[KC_G_VPN_TO_KC]
    e_l = mbon_coba_coeffs[CC_E_L]
    q_ca_1ms = math.exp(-1.0 / tau_ca_ms)
    q_dpm_m_1ms = math.exp(-1.0 / 25.0)
    q_dpm_gaba_1ms = math.exp(-1.0 / 150.0)
    q_dpm_5ht_1ms = math.exp(-0.001 / 2.0)

    ad = np.zeros(295, dtype=np.float64)
    gin = np.zeros(295, dtype=np.float64)
    v_vpn = np.full(295, e_l, dtype=np.float64)
    r_vpn = np.zeros(295, dtype=np.int32)
    sf_vpn = np.zeros(295, dtype=np.float64)
    s_vpn = np.zeros(295, dtype=np.float64)

    v_g = np.full(295, e_l, dtype=np.float64)
    r_g = np.zeros(295, dtype=np.int32)
    sf_g = np.zeros(295, dtype=np.float64)
    s_g = np.zeros(295, dtype=np.float64)
    ca_g = np.zeros(295, dtype=np.float64)
    g_exc_g = np.zeros(295, dtype=np.float64)
    buf_g = np.zeros(295, dtype=np.float64)

    v_a = np.full(u_ab, e_l, dtype=np.float64)
    r_a = np.zeros(u_ab, dtype=np.int32)
    sf_a = np.zeros(u_ab, dtype=np.float64)
    s_a = np.zeros(u_ab, dtype=np.float64)
    ca_a = np.zeros(u_ab, dtype=np.float64)
    g_drv_a = np.zeros(u_ab, dtype=np.float64)
    buf_a = np.zeros(u_ab, dtype=np.float64)

    s_apl = np.zeros(2, dtype=np.float64)
    v_dpm = np.zeros(2, dtype=np.float64)
    s_dpm_gaba = np.zeros(2, dtype=np.float64)
    dpm_5ht = np.zeros(2, dtype=np.float64)

    ad_aud = np.zeros(n_aud, dtype=np.float64)
    v_aud = np.full(n_aud, e_l, dtype=np.float64)
    r_aud = np.zeros(n_aud, dtype=np.int32)
    sf_aud = np.zeros(n_aud, dtype=np.float64)
    s_aud = np.zeros(n_aud, dtype=np.float64)
    gin_aud = np.zeros(n_aud, dtype=np.float64)

    q_dn_ad = math.exp(-dt / 0.25)
    dn_ad = np.zeros(4, dtype=np.float64)
    if n > 0:
        for k in range(4):
            dn_ad[k] = dn4_vis[0, k]
    dn_on = np.zeros(4, dtype=np.float64)
    pool_gain = np.array([0.85, 1.00, 1.15, 1.30], dtype=np.float64)
    v_vdn = np.full(16, e_l, dtype=np.float64)
    r_vdn = np.zeros(16, dtype=np.int32)
    sf_vdn = np.zeros(16, dtype=np.float64)
    s_vdn_each = np.zeros(16, dtype=np.float64)
    g_in_vdn = np.zeros(16, dtype=np.float64)

    q_syn = math.exp(-1.0 / tau_syn_ms)
    q_mbon = math.exp(-dt / tau_mbon_s)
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

    vd_mbab = np.full(6, e_l, dtype=np.float64)
    vs_mbab = np.full(6, e_l, dtype=np.float64)
    ahp_mbab = np.zeros(6, dtype=np.float64)
    ref_mbab = np.zeros(6, dtype=np.int32)
    s_mbab = np.zeros(6, dtype=np.float64)
    ge_mbab = np.zeros(6, dtype=np.float64)
    gi_mbab = np.zeros(6, dtype=np.float64)

    vd_fbn6 = np.full(6, e_l, dtype=np.float64)
    vs_fbn6 = np.full(6, e_l, dtype=np.float64)
    ahp_fbn6 = np.zeros(6, dtype=np.float64)
    ref_fbn6 = np.zeros(6, dtype=np.int32)
    s_fbn8 = np.zeros(8, dtype=np.float64)
    s_fbn_prev = np.zeros(8, dtype=np.float64)
    s17 = np.zeros(17, dtype=np.float64)
    fbn_sp_tot = np.zeros(8, dtype=np.int64)

    vd_m20 = e_l; vs_m20 = e_l; ahp_m20 = 0.0; ref_m20 = 0; s_m20 = 0.0
    vd_lal = e_l; vs_lal = e_l; ahp_lal = 0.0; ref_lal = 0; s_lal = 0.0

    vd_dn = np.full(4, e_l, dtype=np.float64)
    vs_dn = np.full(4, e_l, dtype=np.float64)
    ahp_dn = np.zeros(4, dtype=np.float64)
    ref_dn = np.zeros(4, dtype=np.int32)
    s_bge = np.zeros(4, dtype=np.float64)
    s_bgi = np.zeros(4, dtype=np.float64)
    dn_prev_sp = np.zeros(4, dtype=np.int8)

    vd_in = np.full(n_in, e_l, dtype=np.float64)
    vs_in = np.full(n_in, e_l, dtype=np.float64)
    ahp_in = np.zeros(n_in, dtype=np.float64)
    ref_in = np.zeros(n_in, dtype=np.int32)
    s_in = np.zeros(n_in, dtype=np.float64)
    s_in_prev = np.zeros(n_in, dtype=np.float64)
    s_dn_in = np.zeros(4, dtype=np.float64)
    s_dn_dir = np.zeros(4, dtype=np.float64)
    g_dn_exc_dir = np.zeros(4, dtype=np.float64)
    g_dn_inh_lal = np.zeros(4, dtype=np.float64)
    in_sp_tot = np.zeros(n_in, dtype=np.int64)

    dn_spikes_1ms = np.zeros((n * 5, 4), dtype=np.int8)
    pressed = np.zeros(4, dtype=np.int8)
    last_up = np.full(4, -1000, dtype=np.int64)
    max_ev = n // 4 + 32
    downs = np.empty((4, max_ev), dtype=np.int64)
    n_down = np.zeros(4, dtype=np.int64)
    step_ms = 0

    for f in range(n):
        t = (f + 1) * 5
        for u in range(u_l):
            xi = x_kc_l[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[u]
            gin[u] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[u] = q_vad * ad[u] + (1.0 - q_vad) * xi
        for u in range(u_r):
            idx = u_l + u
            xi = x_kc_r[f, u]
            if xi < 0.0:
                xi = 0.0
            tr = xi - g_vpn_ad * ad[idx]
            gin[idx] = g_vpn_drive_ns * tr if tr > 0.0 else 0.0
            ad[idx] = q_vad * ad[idx] + (1.0 - q_vad) * xi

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
            for p in range(4):
                g_in_vdn[base_idx + p] = g_vpn_dn_drive_ns * pool_gain[p] * blend_k

        for s_i in range(sub):
            spiking_vpn_step_1ms(v_vpn, r_vpn, sf_vpn, s_vpn, gin, vpn_coeffs)
            for u in range(295):
                g_exc_g[u] = g_v2k * s_vpn[u]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    g_drv_a[u] = 0.0
                for j in range(295):
                    svj = s_vpn[j]
                    if svj > 1e-6:
                        sc_j = g_kcabp_drive_ns * svj
                        for u in range(u_ab):
                            g_drv_a[u] += sc_j * w_shared_kc_to_kcabp[j, u]
            l5.unified_423kc_dpm_apl_step_1ms(
                v_g, r_g, sf_g, s_g, ca_g, g_exc_g,
                v_a, r_a, sf_a, s_a, ca_a, g_drv_a,
                s_apl, v_dpm, s_dpm_gaba, dpm_5ht,
                kcgd_indptr, kcgd_indices, kcgd_w,
                kcabp_indptr, kcabp_indices, kcabp_w,
                kcgd_to_dpm_w, dpm_to_kcgd_w,
                kcabp_to_dpm_w, dpm_to_kcabp_w,
                g_kc_kc_ns, g_kcabp_rec_ns, kcabp_scale,
                g_dpm_to_kc_ns, g_dpm_to_kcabp_ns, g_dpm_to_apl, dpm_scale,
                q_ca_1ms, q_dpm_m_1ms, q_dpm_gaba_1ms, q_dpm_5ht_1ms,
                kc_coeffs, buf_g, buf_a,
            )
            if audio_scale > 0.0:
                ms_idx = f * 5 + s_i
                for ua in range(n_aud):
                    b_idx = ua % 6
                    xa = aud_band_1ms[ms_idx, b_idx]
                    ona = xa - g_aud_ad * ad_aud[ua]
                    ad_aud[ua] = q_aad * ad_aud[ua] + (1.0 - q_aad) * xa
                    gin_aud[ua] = audio_scale * g_aud_drive_ns * aud_gains[ua] * ona if ona > 0.0 else 0.0
                spiking_vpn_step_1ms(v_aud, r_aud, sf_aud, s_aud, gin_aud, aud_vpn_coeffs)

        g_dpm_m11 = g_dpm_to_mbon11_ns * (0.926 * s_dpm_gaba[0] + 0.074 * s_dpm_gaba[1])
        kcabp_m11_exc = g_kcabp_mbon11_ns * (float(s_a.sum()) / 128.0) if kcabp_scale > 0.0 else 0.0

        for m in range(7):
            mp = 0.0; mn = 0.0; ws = w_slow_l[m]
            for u in range(u_l):
                if bin_l[m, u] > 0.0:
                    xk = s_g[u] * kc_syn_scale
                    if xk > 1e-8:
                        wpe = (1.0 - ws) * wpf_l[m, u] + ws * wps_l[m, u]
                        wne = (1.0 - ws) * wnf_l[m, u] + ws * wns_l[m, u]
                        du = bin_l[m, u] * xk
                        mp += wpe * du; mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_l[m, ua] + ws * awps_l[m, ua]
                        awne = (1.0 - ws) * awnf_l[m, ua] + ws * awns_l[m, ua]
                        amp += awpe * xa; amn += awne * xa
            pol = l5.LEFT_MBON_POL[m]
            if pol > 0.0:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbl[m] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbl[m] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbl[m] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp
            if m == 0:
                ge_mbl[0] += kcabp_m11_exc
                gi_mbl[0] += g_dpm_m11

        for r in range(4):
            mp = 0.0; mn = 0.0; ws = w_slow_r[r]
            for u in range(u_r):
                if bin_r[r, u] > 0.0:
                    xk = s_g[u_l + u] * kc_syn_scale
                    if xk > 1e-8:
                        wpe = (1.0 - ws) * wpf_r[r, u] + ws * wps_r[r, u]
                        wne = (1.0 - ws) * wnf_r[r, u] + ws * wns_r[r, u]
                        du = bin_r[r, u] * xk
                        mp += wpe * du; mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_r[r, ua] + ws * awps_r[r, ua]
                        awne = (1.0 - ws) * awnf_r[r, ua] + ws * awns_r[r, ua]
                        amp += awpe * xa; amn += awne * xa
            pol = l5.RIGHT_MBON_POL[r]
            if pol > 0.0:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbr[r] = g_kc_mbon_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbr[r] = g_mbon_base_ns + g_kc_mbon_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbr[r] = g_kc_mbon_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for a in range(6):
            mp = 0.0; mn = 0.0; ws = w_slow_ab[a]
            if kcabp_scale > 0.0:
                for u in range(u_ab):
                    if bin_ab[a, u] > 0.0:
                        xk = s_a[u] * kc_syn_scale
                        if xk > 1e-8:
                            wpe = (1.0 - ws) * wpf_a[a, u] + ws * wps_a[a, u]
                            wne = (1.0 - ws) * wnf_a[a, u] + ws * wns_a[a, u]
                            du = bin_ab[a, u] * xk
                            mp += wpe * du; mn += wne * du
            amp = 0.0; amn = 0.0
            if audio_scale > 0.0:
                for ua in range(n_aud):
                    xa = s_aud[ua] * aud_syn_scale
                    if xa > 1e-8:
                        awpe = (1.0 - ws) * awpf_a[a, ua] + ws * awps_a[a, ua]
                        awne = (1.0 - ws) * awnf_a[a, ua] + ws * awns_a[a, ua]
                        amp += awpe * xa; amn += awne * xa
            pol = l5.AB_MBON_POL[a]
            if pol > 0.0:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mp + g_aud_mbon_exc_ns * amp
                gi_mbab[a] = g_kcabp_ab_inh_ns * mn + g_aud_mbon_inh_ns * amn
            else:
                ge_mbab[a] = g_ab_base_ns + g_kcabp_ab_exc_ns * mn + g_aud_mbon_exc_ns * amn
                gi_mbab[a] = g_kcabp_ab_inh_ns * mp + g_aud_mbon_inh_ns * amp

        for _ in range(sub):
            spiking_vpn_step_1ms(v_vdn, r_vdn, sf_vdn, s_vdn_each, g_in_vdn, vpn_dn_coeffs)
            for m in range(7):
                s17[m] = s_mbl[m]
            for r in range(4):
                s17[7 + r] = s_mbr[r]
            for a in range(6):
                s17[11 + a] = s_mbab[a]

            for m in range(7):
                s_mbl[m] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, m]
                        if w_jm != 0.0:
                            g_x = g_m2m_ns if j < 7 else g_ab_m2m_ns
                            if w_jm > 0.0: ce += g_x * w_jm * sj
                            else: ci += g_x * (-w_jm) * sj
                vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], sp = coba_2c_step_1ms(
                    vd_mbl[m], vs_mbl[m], ahp_mbl[m], ref_mbl[m], ge_mbl[m] + ce, gi_mbl[m] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbl[m] += 1.0

            for r in range(4):
                s_mbr[r] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 7 + r]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], sp = coba_2c_step_1ms(
                    vd_mbr[r], vs_mbr[r], ahp_mbr[r], ref_mbr[r], ge_mbr[r] + ce, gi_mbr[r] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbr[r] += 1.0

            for a in range(6):
                s_mbab[a] *= q_syn
                ce = 0.0; ci = 0.0
                for j in range(17):
                    sj = s17[j]
                    if sj > 1e-6:
                        w_jm = m17_to_m17_signed[j, 11 + a]
                        if w_jm != 0.0:
                            if w_jm > 0.0: ce += g_ab_m2m_ns * w_jm * sj
                            else: ci += g_ab_m2m_ns * (-w_jm) * sj
                vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], sp = coba_2c_step_1ms(
                    vd_mbab[a], vs_mbab[a], ahp_mbab[a], ref_mbab[a], ge_mbab[a] + ce, gi_mbab[a] + ci, 0.0, 0.0, mbon_coba_coeffs
                )
                if sp: s_mbab[a] += 1.0

            l5.unified_fbn8_step_1ms(
                vd_fbn6, vs_fbn6, ahp_fbn6, ref_fbn6, s_fbn8, s_fbn_prev,
                s_mbl, s_mbr, s_mbab, m17_to_fbn8_signed, fbn8_to_fbn8_signed,
                g_fbn_base_ns, g_m17_fbn_ns, g_fbn_fbn_ns, q_syn, fbn_coba_coeffs, fbn_sp_tot,
            )

            s_m20 *= q_syn
            vd_m20, vs_m20, ahp_m20, ref_m20, sp = coba_2c_step_1ms(
                vd_m20, vs_m20, ahp_m20, ref_m20,
                g_m20_base_ns + g_05L_m20_ns * s_mbl[4] + g_05R_m20_ns * s_mbr[0],
                g_09L_m20_ns * s_mbl[3], 0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_m20 += 1.0

            s_lal *= q_syn
            vd_lal, vs_lal, ahp_lal, ref_lal, sp = coba_2c_step_1ms(
                vd_lal, vs_lal, ahp_lal, ref_lal,
                g_lal_base_ns + g_27L_lal_ns * s_mbl[5],
                g_32L_lal_ns * s_mbl[1] + g_32R_lal_ns * s_mbr[3], 0.0, 0.0, mbon_coba_coeffs,
            )
            if sp: s_lal += 1.0

            if enable_lal:
                l5.unified_lal_step_1ms(
                    vd_in, vs_in, ahp_in, ref_in, s_in, s_in_prev, s_dn_in, s_dn_dir,
                    s_mbl, s_mbr, s_m20, s_lal, dn_prev_sp,
                    lal_w_dn_in, lal_w_in_dn, lal_w_in_in, lal_w_mb_in, lal_w_rl_in, lal_w_dn_dn,
                    lal_coeffs, in_coba_coeffs, g_dn_exc_dir, g_dn_inh_lal, in_sp_tot,
                )

            for k in range(4):
                s_bge[k] = q_syn * s_bge[k] + (g_bg_exc_ns * bg_exc_sp[f, k]) / sub
                s_bgi[k] = q_syn * s_bgi[k] + (g_bg_inh_ns * bg_inh_sp[f, k]) / sub
                base_idx = k * 4
                s_vdn_pool = 0.25 * (
                    s_vdn_each[base_idx] + s_vdn_each[base_idx + 1]
                    + s_vdn_each[base_idx + 2] + s_vdn_each[base_idx + 3]
                )
                g_vis = g_vis_dn_ns * s_vdn_pool
                if k == 0:
                    ge_d = g_dn0_base_ns + g_vis + s_bge[0] + g_dn_exc_dir[0]
                    gi_d = g_m20_dn0_ns * s_m20 + s_bgi[0] + g_dn_inh_lal[0]
                elif k == 1:
                    ge_d = g_dn1_base_ns + g_vis + s_bge[1] + g_35L_dn1_ns * s_mbl[2] + g_09R_dn1_ns * s_mbr[1] + g_dn_exc_dir[1]
                    gi_d = s_bgi[1] + g_dn_inh_lal[1]
                elif k == 2:
                    ge_d = g_dn2_base_ns + g_vis + s_bge[2] + g_27L_dn2_ns * s_mbl[5] + g_27R_dn2_ns * s_mbr[2] + g_dn_exc_dir[2]
                    gi_d = g_32L_dn2_ns * s_mbl[1] + s_bgi[2] + g_dn_inh_lal[2]
                else:
                    ge_d = g_dn3_base_ns + g_vis + s_bge[3] + g_lal_dn3_ns * s_lal + g_dn_exc_dir[3]
                    gi_d = g_32L_dn3_ns * s_mbl[1] + s_bgi[3] + g_dn_inh_lal[3]
                vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], sp = coba_2c_step_1ms(
                    vd_dn[k], vs_dn[k], ahp_dn[k], ref_dn[k], ge_d, gi_d, 0.0, 0.0, dn_coba_coeffs
                )
                dn_prev_sp[k] = sp
                if sp:
                    dn_spikes_1ms[step_ms, k] = 1
                l5.coba_vnc_premotor_step_1ms(
                    vnc_st[k], vnc_neck[k], vnc_nmj_s[k], vnc_nmj_f[k], vnc_nmj_e[k],
                    step_ms, float(sp), vnc_coeffs,
                )
            step_ms += 1

        for k in range(4):
            xj = vnc_st[k, l5.CV_X_JOINT]
            if pressed[k] == 0 and xj >= x_on and (t - last_up[k] >= min_rel) and (t + 30 <= n * 5):
                pressed[k] = 1
                downs[k, n_down[k]] = t
                n_down[k] += 1
            elif pressed[k] == 1 and xj <= x_off:
                pressed[k] = 0
                last_up[k] = t

    return dn_spikes_1ms, downs, n_down


def extract_level5_eval_dn_spikes(
    kc_l, kc_r, dn4, *, seed: int, rng_seed: int, init_state,
    cfg: dict, bconn: dict, uconn: dict,
    visual_off: bool = False, audio_mode: str = "sync",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract exact 1 ms DN spikes for a trained Level 5 Brain eval episode (zero retraining)."""
    n = kc_l.shape[0]
    dur_ms = n * 5
    n_aud = int(cfg["n_aud_relays"])
    audio_scale = float(cfg["audio_scale"])
    if visual_off or audio_scale <= 0.0 or audio_mode in ("muted", "vision_only", "av_trained_muted"):
        aud_band = np.zeros((dur_ms, 6), dtype=np.float64)
    else:
        pcm = jon_audio.waveform(dur_ms, seed)
        band = compute_auditory_6band_1ms(pcm)
        aud_band = np.ascontiguousarray(pack_phase_control_audio(band, audio_mode), dtype=np.float64)

    gains_list = cfg["aud_gains"]
    aud_gains = np.array([gains_list[ua // 6] for ua in range(n_aud)], dtype=np.float64)
    rng = np.random.default_rng(rng_seed)
    bg_exc = rng.poisson(float(cfg["bg_exc_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    bg_inh = rng.poisson(float(cfg["bg_inh_hz"]) * 0.005, size=(n, 4)).astype(np.float64)
    # Match Level 5 RNG draws for tonic_pam / tonic_ppl1 even though rate=0 during eval
    for _ in range(8):
        sample_real_tonic_da(n, rng)

    kl_in = np.zeros_like(kc_l, dtype=np.float64) if visual_off else np.asarray(kc_l, dtype=np.float64)
    kr_in = np.zeros_like(kc_r, dtype=np.float64) if visual_off else np.asarray(kc_r, dtype=np.float64)
    d4_in = np.zeros_like(dn4, dtype=np.float64) if visual_off else np.asarray(dn4, dtype=np.float64)

    (
        wpf_l, wnf_l, wps_l, wns_l,
        wpf_r, wnf_r, wps_r, wns_r,
        wpf_a, wnf_a, wps_a, wns_a,
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        _hl, _hr, _hab,
    ) = [np.asarray(a, dtype=np.float64) for a in init_state]

    vpn_coeffs = pack_spiking_vpn_coeffs(SPIKING_VPN_PARAMS, dg_sfa_ns=float(cfg["dg_vpn_sfa_ns"]))
    vpn_dn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(SPIKING_VPN_PARAMS["dg_vpn_dn_sfa_ns"]),
        ref_steps=int(SPIKING_VPN_PARAMS["dn_vpn_ref_steps"]),
        tau_syn_ms=float(SPIKING_VPN_PARAMS["tau_vpn_dn_syn_ms"]),
    )
    aud_vpn_coeffs = pack_spiking_vpn_coeffs(
        SPIKING_VPN_PARAMS,
        dg_sfa_ns=float(cfg["dg_aud_sfa_ns"]),
        ref_steps=int(cfg["aud_ref_steps"]),
        tau_syn_ms=float(cfg["tau_aud_syn_ms"]),
    )
    kc_coeffs = pack_coba_kc_coeffs(dict(
        SPIKING_VPN_PARAMS,
        g_vpn_to_kc_ns=float(cfg["g_vpn_to_kc_ns"]),
        g_apl_max_ns=float(cfg["g_apl_max_ns"]),
        k_apl_sat=float(cfg["k_apl_sat"]),
        dg_kc_sfa_ns=float(cfg["dg_kc_sfa_ns"]),
    ))
    mbon_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    fbn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_mbon_ns"]), ref_steps=int(cfg["ref_steps"]))
    dn_coba_coeffs = pack_coba_2c_coeffs(COBA_2C_PARAMS, dg_ahp_ns=float(cfg["dg_ahp_dn_ns"]), ref_steps=int(cfg["ref_steps"]))
    lal_coeffs, in_coba_coeffs = pack_lal_premotor_coeffs(LAL_PREMOTOR_PARAMS)
    vnc_coeffs = l5.pack_coba_vnc_coeffs(l5.COBA_VNC_PARAMS)
    vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e = l5.init_coba_vnc_state(4)

    kc_kc_scale = float(cfg["kc_kc_scale"])
    kcabp_scale = float(cfg["kcabp_scale"])
    dpm_scale = float(cfg["dpm_scale"])

    # Note: in eval, dend_l/r/ab == bin_l/r/ab? Let's pass dend_l/r/ab via bin_l/r/ab?
    # Wait: check line 3070 in level5_unified_bio.py: du = dend_l[m, u] * xk, NOT bin_l!
    # So pass bconn["dend_l"], bconn["dend_r"], uconn["dend_ab"]!
    dn_sp, downs_mat, n_down = _extract_level5_eval_dn_spikes_compiled(
        kl_in, kr_in, d4_in, aud_band,
        bconn["dend_l"], bconn["dend_r"], uconn["dend_ab"],
        uconn["w_shared_kc_to_kcabp"],
        uconn["kcgd_indptr"], uconn["kcgd_indices"], uconn["kcgd_w"],
        uconn["kcabp_indptr"], uconn["kcabp_indices"], uconn["kcabp_w"],
        uconn["kcgd_to_dpm_w"], uconn["dpm_to_kcgd_w"],
        uconn["kcabp_to_dpm_w"], uconn["dpm_to_kcabp_w"],
        uconn["m17_to_m17_signed"], uconn["m17_to_fbn8_signed"], uconn["fbn8_to_fbn8_signed"],
        uconn["lal_w_dn_in"], uconn["lal_w_in_dn"], uconn["lal_w_in_in"],
        uconn["lal_w_mb_in"], uconn["lal_w_rl_in"], uconn["lal_w_dn_dn"],
        bg_exc, bg_inh,
        wpf_l * bconn["bin_l"], wnf_l * bconn["bin_l"], wps_l * bconn["bin_l"], wns_l * bconn["bin_l"],
        wpf_r * bconn["bin_r"], wnf_r * bconn["bin_r"], wps_r * bconn["bin_r"], wns_r * bconn["bin_r"],
        wpf_a * uconn["bin_ab"], wnf_a * uconn["bin_ab"], wps_a * uconn["bin_ab"], wns_a * uconn["bin_ab"],
        aud_gains,
        vpn_coeffs, vpn_dn_coeffs, aud_vpn_coeffs, kc_coeffs,
        mbon_coba_coeffs, fbn_coba_coeffs, dn_coba_coeffs,
        lal_coeffs, in_coba_coeffs,
        float(cfg["g_vpn_drive_ns"]), float(cfg["tau_vpn_ad_s"]), float(cfg["g_vpn_ad"]), float(cfg["kc_syn_scale"]),
        float(cfg["g_kcabp_drive_ns"]), float(cfg["g_kc_kc_ns"]) * kc_kc_scale,
        float(cfg["g_kcabp_rec_ns"]) * kcabp_scale, kcabp_scale,
        float(cfg["g_dpm_to_kc_ns"]) * dpm_scale, float(cfg["g_dpm_to_kcabp_ns"]) * dpm_scale,
        float(cfg["g_dpm_to_apl"]) * dpm_scale, float(cfg["g_dpm_to_mbon11_ns"]) * dpm_scale, dpm_scale,
        float(cfg["g_aud_drive_ns"]), float(cfg["tau_aud_ad_s"]), float(cfg["g_aud_ad"]),
        float(cfg["aud_syn_scale"]), audio_scale,
        float(cfg["g_aud_mbon_exc_ns"]), float(cfg["g_aud_mbon_inh_ns"]),
        float(cfg["dn4_own_mix"]), np.asarray(cfg["dn4_scales"], dtype=np.float64),
        float(cfg["g_vpn_dn_drive_ns"]), float(cfg["g_vis_dn_ns"]),
        float(cfg["tau_ca_ms"]), float(cfg["tau_mbon_s"]),
        np.asarray(l5.GAMMA_W_SLOW_MIX, dtype=np.float64),
        np.asarray(l5.RIGHT_MBON_W_SLOW_MIX, dtype=np.float64),
        l5.AB_W_SLOW_MIX,
        float(cfg["tau_syn_ms"]), float(cfg["g_mbon_base_ns"]), float(cfg["g_ab_base_ns"]),
        float(cfg["g_kc_mbon_exc_ns"]), float(cfg["g_kc_mbon_inh_ns"]),
        float(cfg["g_kcabp_ab_exc_ns"]), float(cfg["g_kcabp_ab_inh_ns"]), float(cfg["g_kcabp_mbon11_ns"]),
        float(cfg["g_m2m_ns"]), float(cfg["g_ab_m2m_ns"]),
        float(cfg["g_fbn_base_ns"]), float(cfg["g_m17_fbn_ns"]), float(cfg["g_fbn_fbn_ns"]),
        float(cfg["g_m20_base_ns"]), float(cfg["g_mbon05L_to_m20_ns"]),
        float(cfg["g_mbon05R_to_m20_ns"]), float(cfg["g_mbon09L_to_m20_ns"]),
        float(cfg["g_lal_base_ns"]), float(cfg["g_mbon32L_to_lal_ns"]),
        float(cfg["g_mbon32R_to_lal_ns"]), float(cfg["g_mbon27L_to_lal_ns"]),
        float(cfg["g_dn0_base_ns"]), float(cfg["g_m20_to_dn0_ns"]),
        float(cfg["g_dn1_base_ns"]), float(cfg["g_mbon35L_to_dn1_ns"]), float(cfg["g_mbon09R_to_dn1_ns"]),
        float(cfg["g_dn2_base_ns"]), float(cfg["g_mbon27L_to_dn2_ns"]),
        float(cfg["g_mbon27R_to_dn2_ns"]), float(cfg["g_mbon32L_to_dn2_ns"]),
        float(cfg["g_dn3_base_ns"]), float(cfg["g_lal_to_dn3_ns"]), float(cfg["g_mbon32L_to_dn3_ns"]),
        float(cfg["g_bg_exc_ns"]), float(cfg["g_bg_inh_ns"]), bool(cfg["enable_lal"]),
        awpf_l, awnf_l, awps_l, awns_l,
        awpf_r, awnf_r, awps_r, awns_r,
        awpf_a, awnf_a, awps_a, awns_a,
        vnc_st, vnc_neck, vnc_nmj_s, vnc_nmj_f, vnc_nmj_e, vnc_coeffs,
        float(l5.COBA_VNC_PARAMS["x_on"]), float(l5.COBA_VNC_PARAMS["x_off"]),
        int(l5.COBA_VNC_PARAMS["min_release_ms"]),
    )
    downs = [downs_mat[k, : int(n_down[k])].copy() for k in range(4)]
    return dn_sp, downs


def benchmark_dev_3seed_replay(conn: dict, ro_sel: np.ndarray, seeds=LANE_SEEDS) -> dict:
    """Apples-to-apples dev 3-seed comparison using identical Level 5 DN spikes (zero brain retraining)."""
    bconn = load_bilateral_connectome()
    uconn = l5.load_unified_connectome()
    cfg = l5.DEFAULT_UNIFIED_CFG

    per_seed = {}
    phase_arms = (
        ("singles", ("trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("av_sync", "rotated", "visual_off")),
    )

    for seed in seeds:
        seed = int(seed)
        kl_st, kr_st, d4_st, t_st, _, _ = load_any_bilateral_stream(seed, "singles_train")
        kl_si, kr_si, d4_si, t_si, _, _ = load_any_bilateral_stream(seed, "singles")
        kl_pr, kr_pr, d4_pr, t_pr, _, _ = load_any_bilateral_stream(seed, "practice")
        kl_ch, kr_ch, d4_ch, t_ch, _, _ = load_any_bilateral_stream(seed, "chords")
        kl_sg, kr_sg, d4_sg, t_sg, _, _ = load_any_bilateral_stream(seed, "song")

        tr = l5.run_unified_level5_episode(
            kl_st, kr_st, d4_st, t_st, seed=seed, rng_seed=seed * 100 + 1,
            regime="compartment_da", training=True, init_state=None, cfg=cfg, unified_conn=uconn,
        )
        pr = l5.run_unified_level5_episode(
            kl_pr, kr_pr, d4_pr, t_pr, seed=seed, rng_seed=seed * 100 + 30,
            regime="compartment_da", training=True, init_state=tr["state"], cfg=cfg, unified_conn=uconn,
        )

        seed_res = {"stylized_coba_20": {}, "manc_literal_mn": {}, "manc_selective_ensemble": {}}
        eval_specs = (
            ("singles", "singles", "trained", kl_si, kr_si, d4_si, t_si, seed * 100 + 10, tr["state"], False, "sync"),
            ("singles", "singles", "visual_off", kl_si, kr_si, d4_si, t_si, seed * 100 + 10, tr["state"], True, "muted"),
            ("chords_post", "chords", "trained", kl_ch, kr_ch, d4_ch, t_ch, seed * 100 + 35, pr["state"], False, "sync"),
            ("chords_post", "chords", "visual_off", kl_ch, kr_ch, d4_ch, t_ch, seed * 100 + 35, pr["state"], True, "muted"),
            ("song", "song", "av_sync", kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, pr["state"], False, "sync"),
            ("song", "song", "visual_off", kl_sg, kr_sg, d4_sg, t_sg, seed * 100 + 40, pr["state"], True, "muted"),
        )

        for phase, sc_phase, arm, kl_e, kr_e, d4_e, t_e, rseed, st_in, voff, amode in eval_specs:
            # 1. Exact Level 5 stylized 20-neuron VNC reference
            ref = l5.run_unified_level5_episode(
                kl_e, kr_e, d4_e, t_e, seed=seed, rng_seed=rseed,
                regime="compartment_da", training=False, init_state=st_in,
                cfg=cfg, unified_conn=uconn, visual_off=voff, audio_mode=amode,
            )
            # 2. Extract exact 1 ms DN spikes & verify bit-for-bit match against ref["downs"]
            dn_sp, check_downs = extract_level5_eval_dn_spikes(
                kl_e, kr_e, d4_e, seed=seed, rng_seed=rseed, init_state=st_in,
                cfg=cfg, bconn=bconn, uconn=uconn, visual_off=voff, audio_mode=amode,
            )
            for k in range(4):
                assert np.array_equal(check_downs[k], ref["downs"][k]), (
                    f"DN spike replay mismatch seed={seed} {phase}/{arm} leg={k}"
                )

            # 3. Replay identical DN spikes through MANC v1.2.3 (literal MN + selective ensemble)
            r_lit = simulate_manc_vnc(conn, dn_sp, readout_w=None)
            r_sel = simulate_manc_vnc(conn, dn_sp, readout_w=ro_sel)

            for model_key, downs in (
                ("stylized_coba_20", ref["downs"]),
                ("manc_literal_mn", r_lit["downs"]),
                ("manc_selective_ensemble", r_sel["downs"]),
            ):
                seed_res[model_key].setdefault(phase, {})[arm] = score_four_keys(seed, sc_phase, downs, t_e)
                if arm in ("trained", "av_sync"):
                    seed_res[model_key][phase]["rotated"] = score_four_keys(seed, sc_phase, downs, t_e, rotate=True)

        per_seed[str(seed)] = seed_res

    agg = {}
    for model_key in ("stylized_coba_20", "manc_literal_mn", "manc_selective_ensemble"):
        model_per_seed = {s: per_seed[s][model_key] for s in per_seed}
        agg[model_key] = l5._aggregate_phase_arms(model_per_seed, seeds, phase_arms)

    return {"per_seed": per_seed, "dev_3seed": agg}


# ---------------------------------------------------------------------------
# 5. Report Rendering & CLI Entry Point
# ---------------------------------------------------------------------------

def render_readme(summary: dict) -> str:
    an = summary["anatomy"]
    g = summary["gates"]
    gd = summary["open_loop_gates"]
    dev = summary["dev_3seed_comparison"]

    lines = [
        "# Literal `MANC v1.2.3` Ventral Nerve Cord (`manc-vnc-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](manc_v12_leg_connectome.npz) · [Implementation](../../synapses/manc_v12_vnc.py) · [Tests](../../tests/test_manc_v12_vnc.py)",
        "",
        f"Replaces the 20-neuron stylized `COBA` VNC in `level5_unified_bio.py` with a **1,394-neuron 100% conductance-based (`COBA`, 1 ms) Janelia FlyEM `MANC v1.2.3`** VNC sub-connectome (`{an['source_url']}`, dataset `{an['dataset']}`, {an['total_manc_neurons']:,} total VNC neurons) using uniform global synaptic conductance scaling (**zero per-neuron hand-tuned weights**).",
        "",
        "## 1. Exact MANC v1.2.3 Connectome Census (`manc_v12_leg_connectome.npz`)",
        "",
        f"- **Extracted VNC Graph (`{an['extracted_nodes']['total']:,}` neurons, `{an['extracted_edges_total']:,}` directed `synapsed_to` edges; `{an['csr_exc_edges']:,}` excitatory + `{an['csr_inh_edges']:,}` inhibitory CSR edges):**",
        f"  - **`{an['extracted_nodes']['dn']}` Descending Neurons (`DNs`):** `DNa02_L/R`, `DNa03_L/R`, `DNg13_L/R`, `DNp42_L/R` (all `acetylcholine`).",
        f"  - **`{an['extracted_nodes']['in']}` VNC Interneurons (`INs`):** `ACh={an['in_nt_counts'].get('ACh',0)}`, `GABA={an['in_nt_counts'].get('GABA',0)}`, `Glu={an['in_nt_counts'].get('Glu',0)}` (plus dual-NT `{sum(v for k,v in an['in_nt_counts'].items() if '+' in k)}`, UNK `{an['in_nt_counts'].get('UNK',0)}`); neuromeres `T1={an['in_neuromere_counts'].get('T1',0)}`, `T2={an['in_neuromere_counts'].get('T2',0)}`, `T3={an['in_neuromere_counts'].get('T3',0)}`, `Abd={an['in_neuromere_counts'].get('Abd',0)}`.",
        f"  - **Ipsilateral vs Commissural / Inter-Leg IN Connectivity:** `IN->IN` = `{an['edge_group_counts']['IN->IN']:,}` edges (`{an['edge_group_syn']['IN->IN']:,}` syn), of which **`{an['commissural_lr_edge_counts']['IN->IN']:,}` edges (`{an['commissural_lr_syn']['IN->IN']:,}` syn) cross `L <-> R`** and **`{an['inter_leg_t1_t2_edge_counts']['IN->IN']:,}` edges (`{an['inter_leg_t1_t2_syn']['IN->IN']:,}` syn) cross `T1 <-> T2`**; `IN->MN` = `{an['edge_group_counts']['IN->MN']:,}` edges (`{an['edge_group_syn']['IN->MN']:,}` syn), of which **`{an['commissural_lr_edge_counts']['IN->MN']:,}` (`{an['commissural_lr_syn']['IN->MN']:,}` syn) cross `L <-> R`** (`{an['in_projecting_both_lr_mns']}` INs synapse onto BOTH L and R MNs).",
        f"  - **`{an['extracted_nodes']['mn_t1_t2']}` Identified `T1` & `T2` Leg MNs:** `T1_L={an['mn_neuromere_counts']['T1_L']}`, `T1_R={an['mn_neuromere_counts']['T1_R']}`, `T2_L={an['mn_neuromere_counts']['T2_L']}`, `T2_R={an['mn_neuromere_counts']['T2_R']}` (`primary={an['mn_size_counts']['primary']}`, `secondary={an['mn_size_counts']['secondary']}`, `unspec={an['mn_size_counts']['unspec']}`; muscles: `Ti_flex={an['mn_muscle_counts']['Ti_flex']}`, `Ti_ext={an['mn_muscle_counts']['Ti_ext']}`, `Tr={an['mn_muscle_counts']['Tr']}`, `Cx={an['mn_muscle_counts']['Cx']}`, `Fe={an['mn_muscle_counts']['Fe']}`, `Ta={an['mn_muscle_counts']['Ta']}`, `Ti_pt_dep={an['mn_muscle_counts']['Ti_pt_dep']}`, `Other={an['mn_muscle_counts']['Other']}`).",
        f"  - **`{an['extracted_nodes']['sn_feco_cs']}` `T1`/`T2` `FeCO` & Campaniform Sensilla -> VNC `IN` -> `{an['extracted_nodes']['an']}` Ascending Neurons (`ANs`):** `FeCO_club={an['sn_subtype_counts']['FeCO_club']}`, `FeCO_claw={an['sn_subtype_counts']['FeCO_claw']}`, `FeCO_hook={an['sn_subtype_counts']['FeCO_hook']}`, `CS_trochanter={an['sn_subtype_counts']['CS_trochanter']}` (`SN->IN={an['edge_group_syn']['SN->IN']:,}` syn, `IN->AN={an['edge_group_syn']['IN->AN']:,}` syn, direct `SN->AN={an['edge_group_syn']['SN->AN']:,}` syn).",
        "",
        "## 2. Honest `MANC v1.2.3` Anatomy Check for Our 4 Playing DNs",
        "",
        "| Brain Key | DN (`MANC ID`, Type) | 1-Hop Targets / Syn | 1-Hop MN Syn (`T1/T2/T3/Wing/Abd`) | Top 2-Hop Excitatory MN Neuromeres (`sum w1*w2`) | Biological Interpretation |",
        "|---|---|---:|---|---|---|",
    ]

    key_map = {
        "DNp42_L": ("L1 (J)", "0 direct MNs; overwhelmingly bilateral `Wing` + `AN` + `T3`, weak `T1/T2` leg MNs (backing-up/escape & wing-posture coordination)"),
        "DNg13_L": ("L2 (D)", "Strong ipsilateral `T1_L` & `T2_L` leg MNs + contralateral `T1_R`/`T3_R` steering coordination"),
        "DNa03_R": ("R1 (K)", "~11x fewer synapses (`628`); `IntTct`/wing/neck steering + weak `T1_R` (`DNa03` drives `DNa02` in brain LAL [301 syn])"),
        "DNa02_R": ("R2 (F)", "Massive direct + 2-hop ipsilateral `T1_R/T2_R/T3_R` leg MNs + commissural `T2_L/T3_L`"),
    }
    for dn_nm in PLAYING_DN_NAMES:
        d = an["dn_anatomy"][dn_nm]
        k_lbl, interp = key_map[dn_nm]
        h1_mn = ", ".join(f"{k}:{v}" for k, v in sorted(d["hop1_mn_neuromere_syn"].items(), key=lambda x: -x[1])[:4]) or "none"
        h2_top = ", ".join(f"{k}:{v:,}" for k, v in list(d["hop2_mn_exc_prod"].items())[:4])
        lines.append(
            f"| `{k_lbl}` | `{dn_nm}` (`{d['manc_id']}`, `{d['type']}`) | {d['n_1hop_targets']} / {d['total_out_syn']:,} | {h1_mn} | {h2_top} | {interp} |"
        )

    lines.extend([
        "",
        "## 3. Seven Open-Loop Biophysical Verification Gates (`all_gates_passed = " + str(summary["all_gates_passed"]) + "`)",
        "",
        "| Gate | Status | Key Measurement |",
        "|---|---|---|",
        f"| 1. `zero_spontaneous_rest` | **{'PASS' if g['gate1_zero_spontaneous_rest'] else 'FAIL'}** | `0` rest presses, `0` IN/AN/flexor spikes, `Ti_ext = {gd['gate1_rest']['mn_ext_hz']:.2f} Hz`, `V in {gd['gate1_rest']['v_bounds_mv']} mV` |",
        f"| 2. `single_pulse_latency_hold` | **{'PASS' if g['gate2_single_pulse_latency_hold'] else 'FAIL'}** | Selective ensemble lat=`{list(gd['gate2_single_pulse']['selective_latency_ms'].values())} ms`, hold=`{list(gd['gate2_single_pulse']['selective_hold_ms'].values())} ms` (no-ext=`{list(gd['gate2_single_pulse']['selective_hold_no_ext_ms'].values())} ms`) |",
        f"| 3. `sustained_500ms_hold` | **{'PASS' if g['gate3_sustained_500ms_hold'] else 'FAIL'}** | 500 ms@60 Hz continuous holds: `{gd['gate3_500ms_hold_ms']}` ms |",
        f"| 4. `frequency_ceiling` | **{'PASS' if g['gate4_frequency_ceiling'] else 'FAIL'}** | 10 Hz taps: `{gd['gate4_frequency_ceiling']['taps_10hz_of_10']}` vs 16 Hz taps: `{gd['gate4_frequency_ceiling']['taps_16hz_of_17']}` (fused holds up to `{max(gd['gate4_frequency_ceiling']['max_hold_16hz_ms'].values())} ms`) |",
        f"| 5. `commissural_crosstalk` | **{'PASS' if g['gate5_commissural_crosstalk'] else 'FAIL'}** | `DNg13_L` contralateral `R` `IN+MN` spikes: intact **`{gd['gate5_commissural_dng13_l']['contra_in_mn_intact_sp']}`** -> cross-LR ablated **`{gd['gate5_commissural_dng13_l']['contra_in_mn_ablated_sp']}`** (MN `{gd['gate5_commissural_dng13_l']['contra_mn_intact_sp']}->{gd['gate5_commissural_dng13_l']['contra_mn_ablated_sp']}`) |",
        f"| 6. `feco_to_an_recruitment` | **{'PASS' if g['gate6_feco_to_an_recruitment'] else 'FAIL'}** | Active flexion (`{gd['gate6_feco_an']['intact_sn_spikes']}` FeCO/CS sp): `AN` spikes `{gd['gate6_feco_an']['intact_an_spikes']}` intact vs `{gd['gate6_feco_an']['no_feco_an_spikes']}` FeCO-ablated (`+{gd['gate6_feco_an']['delta_an_spikes']}` AN spikes) |",
        f"| 7. `zero_runaway` | **{'PASS' if g['gate7_zero_runaway'] else 'FAIL'}** | 500 ms@100 Hz tetanus final-100ms non-extensor spikes = `{gd['gate7_zero_runaway']['tail_non_ext_spikes_500ms_100hz']}`, `V in {gd['gate7_zero_runaway']['v_bounds_mv']} mV` |",
        "",
        "## 4. Apples-to-Apples Dev 3-Seed (`7201–7203`) Benchmark (Identical Level 5 DN Spikes, Zero Brain Retraining)",
        "",
        "| Phase | Arm | `stylized_coba_20` Acc / Exact | `manc_literal_mn` Acc / Exact | `manc_selective_ensemble` Acc / Exact |",
        "|---|---|---:|---:|---:|",
    ])

    for phase, arms in (
        ("singles", ("trained", "rotated", "visual_off")),
        ("chords_post", ("trained", "rotated", "visual_off")),
        ("song", ("av_sync", "rotated", "visual_off")),
    ):
        for arm in arms:
            s20 = dev["stylized_coba_20"][phase][arm]
            mlit = dev["manc_literal_mn"][phase][arm]
            msel = dev["manc_selective_ensemble"][phase][arm]
            is_ch = phase == "chords_post"
            e20 = s20["chord_exact_keys"] if is_ch and s20["chord_exact_keys"] is not None else s20["exact_keys"]
            elit = mlit["chord_exact_keys"] if is_ch and mlit["chord_exact_keys"] is not None else mlit["exact_keys"]
            esel = msel["chord_exact_keys"] if is_ch and msel["chord_exact_keys"] is not None else msel["exact_keys"]
            lines.append(
                f"| `{phase}` | `{arm}` | {s20['lazer_acc']*100:.2f}% / {e20*100:.2f}% | "
                f"{mlit['lazer_acc']*100:.2f}% / {elit*100:.2f}% | "
                f"**{msel['lazer_acc']*100:.2f}% / {esel*100:.2f}%** |"
            )

    lines.extend([
        "",
        "## Verification",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"',
        r".\.venv\Scripts\python.exe -m synapses.manc_v12_vnc --verify",
        r".\.venv\Scripts\python.exe -m pytest tests/test_manc_v12_vnc.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_study(out: Path = OUT, seeds=LANE_SEEDS, verify: bool = False) -> dict:
    t0 = time.perf_counter()
    npz_path = out / "manc_v12_leg_connectome.npz"
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        conn = extract_manc_v12_leg_connectome(save_path=npz_path)
    else:
        conn = load_manc_v12_connectome(path=npz_path)

    gate_res = verify_open_loop_gates(conn, MANC_VNC_PARAMS)
    print(f"7 MANC Open-loop gates ({time.perf_counter()-t0:.1f}s): all={gate_res['all_gates_passed']} | {gate_res['gates']}", flush=True)

    bench = benchmark_dev_3seed_replay(conn, gate_res["ro_sel"], seeds=seeds)
    for mkey in ("stylized_coba_20", "manc_literal_mn", "manc_selective_ensemble"):
        d = bench["dev_3seed"][mkey]
        print(
            f"  [{mkey:23s}] singles={d['singles']['trained']['lazer_acc']*100:5.2f}%/{d['singles']['trained']['exact_keys']*100:5.2f}% "
            f"(rot={d['singles']['rotated']['exact_keys']*100:4.1f}%) | "
            f"chPost={d['chords_post']['trained']['lazer_acc']*100:5.2f}% | "
            f"song={d['song']['av_sync']['lazer_acc']*100:5.2f}%/{d['song']['av_sync']['exact_keys']*100:5.2f}%",
            flush=True,
        )

    summary = dict(
        study="manc-vnc-001",
        dev_seeds=[int(s) for s in seeds],
        all_gates_passed=bool(gate_res["all_gates_passed"]),
        gates=gate_res["gates"],
        anatomy=conn["census"],
        open_loop_gates=gate_res["details"],
        dev_3seed_comparison=bench["dev_3seed"],
        per_seed=bench["per_seed"],
    )

    if verify:
        archived = json.loads((out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "manc-vnc-001 summary mismatch!"
        assert summary["all_gates_passed"], f"Gates failed: {summary['gates']}"
        return summary

    write(out / "summary.json", summary)
    write(out / "study.json", dict(
        name="manc-vnc-001",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_url=VFB_CYPHER_URL,
        dataset=VFB_DATASET,
        dev_seeds=[int(s) for s in seeds],
        connectome_npz=str(npz_path),
        connectome_bytes=int(npz_path.stat().st_size),
        connectome_sha256=sha(npz_path),
        manc_vnc_params=MANC_VNC_PARAMS,
        wall_s=round(time.perf_counter() - t0, 2),
    ))
    (out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv[1:]
    res = run_study(verify=verify_flag)
    print(f"Completed manc-vnc-001 (all_gates_passed={res['all_gates_passed']})", flush=True)
    if not res["all_gates_passed"]:
        raise SystemExit(1)

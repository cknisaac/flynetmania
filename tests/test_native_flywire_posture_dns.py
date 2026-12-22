"""CPU-only verification tests for Stage 2 Native FlyWire Posture/Release DNs & AN/DN->DAN Corollary-Discharge Audit."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("VISUAL_KC_CACHE", ".cache/visual-002")

from synapses import native_flywire_posture_dns as nfpd
from synapses import whole_brain_139k as wb
from synapses import whole_brain_139k_v2_plastic as wv2


@pytest.fixture(scope="module")
def anatomy() -> dict:
    return wv2.build_v2_plastic_anatomy()


@pytest.fixture(scope="module")
def neurons_tsv_meta() -> dict[int, dict[str, str]]:
    cache_dir = Path(os.environ.get("VISUAL_KC_CACHE", ".cache/visual-002"))
    path = cache_dir / "neurons.tsv"
    assert path.exists(), f"Missing {path}"
    meta: dict[int, dict[str, str]] = {}
    with open(path, encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            meta[int(row["root_id"])] = row
    return meta


@pytest.fixture(scope="module")
def posture_result(anatomy: dict) -> dict:
    return nfpd.select_native_flywire_posture_dns(anatomy)


@pytest.fixture(scope="module")
def corollary_result(anatomy: dict) -> dict:
    return nfpd.build_traced_corollary_discharge_map(anatomy)


def test_posture_dns_exist_in_flywire_and_are_disjoint_descending(
    anatomy: dict,
    neurons_tsv_meta: dict[int, dict[str, str]],
    posture_result: dict,
):
    root_ids = anatomy["csr_data"]["root_ids"]
    n_neurons = len(root_ids)
    assert n_neurons == 139248
    assert posture_result["selection_audit"]["n_descending_queried"] == 1303

    dn_hold = posture_result["dn_hold"]
    dn_ext = posture_result["dn_ext"]
    assert len(dn_hold) == 4
    assert len(dn_ext) == 4

    playing_rids = {int(rid) for _, rid in wb.TARGET_DNS}
    classic_rids = {int(rid) for _, rid, _ in wb.CLASSIC_LANDMARK_DNS}
    chosen_rids: list[int] = []
    chosen_idxs: list[int] = []

    for rec in dn_hold + dn_ext:
        rid = int(rec["root_id"])
        gi = int(rec["global_idx"])
        assert 0 <= gi < n_neurons
        assert int(root_ids[gi]) == rid
        assert rid in neurons_tsv_meta, f"Root ID {rid} missing from neurons.tsv"
        row = neurons_tsv_meta[rid]
        assert row["super_class"].strip() == "descending"
        assert rec["super_class"] == "descending"
        assert row["cell_type"].strip() == rec["cell_type"]
        assert row["side"].strip().lower() == rec["side"]
        assert row["top_nt"].strip().lower() == rec["nt_type"]
        assert rid not in playing_rids, f"Overlap with primary playing DN: {rid}"
        assert rid not in classic_rids, f"Overlap with classic landmark DN: {rid}"
        chosen_rids.append(rid)
        chosen_idxs.append(gi)

    # Pairwise distinct across all 8 posture/release DNs
    assert len(set(chosen_rids)) == 8
    assert len(set(chosen_idxs)) == 8

    # Index and root_id convenience arrays match records exactly
    assert posture_result["dn_hold_root_ids"] == [r["root_id"] for r in dn_hold]
    assert posture_result["dn_ext_root_ids"] == [r["root_id"] for r in dn_ext]
    assert np.array_equal(posture_result["dn_hold_idxs"], np.array([r["global_idx"] for r in dn_hold], dtype=np.int64))
    assert np.array_equal(posture_result["dn_ext_idxs"], np.array([r["global_idx"] for r in dn_ext], dtype=np.int64))


def test_posture_dns_bilateral_balance_and_visual_synapses(
    anatomy: dict,
    neurons_tsv_meta: dict[int, dict[str, str]],
    posture_result: dict,
):
    dn_hold = posture_result["dn_hold"]
    dn_ext = posture_result["dn_ext"]

    # Exact [L1, L2, R1, R2] bilateral pairing: 2 left + 2 right for both groups
    assert [r["slot"] for r in dn_hold] == ["L1", "L2", "R1", "R2"]
    assert [r["side"] for r in dn_hold] == ["left", "left", "right", "right"]
    assert dn_hold[0]["cell_type"] == dn_hold[2]["cell_type"]
    assert dn_hold[1]["cell_type"] == dn_hold[3]["cell_type"]
    assert dn_hold[0]["cell_type"] != dn_hold[1]["cell_type"]

    assert [r["slot"] for r in dn_ext] == ["L1", "L2", "R1", "R2"]
    assert [r["side"] for r in dn_ext] == ["left", "left", "right", "right"]
    assert dn_ext[0]["cell_type"] == dn_ext[2]["cell_type"]
    assert dn_ext[1]["cell_type"] == dn_ext[3]["cell_type"]
    assert dn_ext[0]["cell_type"] != dn_ext[1]["cell_type"]

    # Independent sparse-matrix verification on w_both_sp
    w_both = anatomy["w_both_sp"]
    root_ids = anatomy["csr_data"]["root_ids"]
    ct = anatomy["csr_data"]["cell_type"].astype(str)
    ht = anatomy["csr_data"]["hemibrain_type"].astype(str)
    n = len(root_ids)
    w_exc = w_both[:n, :].tocsr()
    w_inh = w_both[n:, :].tocsr()
    w_abs = (w_exc + w_inh).tocsr()

    aotu_mask = np.array([ct[i].startswith("AOTU") or ht[i].startswith("AOTU") for i in range(n)], dtype=bool)
    lc10_mask = np.array([ct[i].startswith("LC10") or ht[i].startswith("LC10") for i in range(n)], dtype=bool)
    lal_mask = np.array([ct[i].startswith("LAL") or ht[i].startswith("LAL") for i in range(n)], dtype=bool)
    lob_strict_mask = np.array(
        [
            neurons_tsv_meta[int(root_ids[i])]["super_class"].strip() == "visual_projection"
            and not (ct[i].startswith("LC10") or ht[i].startswith("LC10"))
            and (
                ct[i].startswith(nfpd.LOBULA_VPN_STRICT_PREFIXES)
                or ht[i].startswith(nfpd.LOBULA_VPN_STRICT_PREFIXES)
            )
            for i in range(n)
        ],
        dtype=bool,
    )

    for rec in dn_hold:
        gi = int(rec["global_idx"])
        row = w_abs[gi, :].toarray().ravel()
        aotu_direct = int(round(float(row[aotu_mask].sum())))
        lc10_direct = int(round(float(row[lc10_mask].sum())))
        lal_direct = int(round(float(row[lal_mask].sum())))
        assert aotu_direct == rec["direct_inputs"]["aotu_syn"]
        assert lc10_direct == rec["direct_inputs"]["lc10_syn"]
        assert lal_direct == rec["direct_inputs"]["lal_syn"]
        assert aotu_direct >= 100
        assert rec["two_hop_inputs"]["lc10_via_aotu_tubu_lal_syn"] >= 100
        assert (aotu_direct + lc10_direct + lal_direct) > rec["direct_inputs"]["lobula_vpn_all_syn"]

    for rec in dn_ext:
        gi = int(rec["global_idx"])
        row = w_abs[gi, :].toarray().ravel()
        lob_direct = int(round(float(row[lob_strict_mask].sum())))
        assert lob_direct == rec["direct_inputs"]["lobula_vpn_strict_syn"]
        assert lob_direct >= 500
        assert rec["two_hop_inputs"]["lobula_vpn_2hop_syn"] > 0

    # Verify intra-brain outgoing degree & zero cross-talk directly on w_both_sp
    play_idxs = anatomy["landmarks"]["dn_idxs"]
    hold_idxs = posture_result["dn_hold_idxs"]
    ext_idxs = posture_result["dn_ext_idxs"]
    posture_idxs = np.concatenate([hold_idxs, ext_idxs])
    mbon17_idxs = np.array(sorted({int(i) for sp in anatomy["m17_specs"] for i in sp["idxs"]}), dtype=np.int64)
    dan_idxs = anatomy["dan"]["all_idxs"]

    for rec in dn_hold + dn_ext:
        gi = int(rec["global_idx"])
        col_abs = w_abs[:, gi]
        col_exc = w_exc[:, gi]
        assert int(col_abs.nnz) == rec["intra_brain_outgoing"]["out_degree"]
        assert int(round(float(col_exc.sum()))) == rec["intra_brain_outgoing"]["out_exc_syn"]
        assert rec["intra_brain_outgoing"]["out_degree"] <= 80
        assert rec["intra_brain_outgoing"]["out_exc_syn"] <= 1000

    assert float(w_abs[ext_idxs, :][:, hold_idxs].sum()) == 0.0
    assert float(w_abs[hold_idxs, :][:, ext_idxs].sum()) == 0.0
    assert float(w_abs[play_idxs, :][:, posture_idxs].sum()) == 0.0
    assert float(w_abs[mbon17_idxs, :][:, posture_idxs].sum()) == 0.0
    assert float(w_abs[dan_idxs, :][:, posture_idxs].sum()) == 0.0
    cea = posture_result["cross_edge_audit"]
    assert cea["hold_to_ext_syn"] == 0
    assert cea["ext_to_hold_syn"] == 0
    assert cea["hold_intra_hemi_cross_syn"] == 0
    assert cea["ext_intra_hemi_cross_syn"] == 0
    assert cea["posture_to_playing_dn_syn"] == 0


def test_traced_an_and_dn_to_dan_paths_match_direct_sparse_queries(
    anatomy: dict,
    corollary_result: dict,
):
    w_both = anatomy["w_both_sp"]
    csr_data = anatomy["csr_data"]
    n = len(csr_data["root_ids"])
    w_exc = w_both[:n, :].tocsr()
    w_inh = w_both[n:, :].tocsr()
    w_abs = (w_exc + w_inh).tocsr()

    sc_id = csr_data["super_class_id"]
    sc_names = [str(s) for s in csr_data["super_class_names"]]
    all_an = np.where(sc_id == sc_names.index("ascending"))[0].astype(np.int64)
    closed_an = anatomy["periph"]["an_idxs"].astype(np.int64)
    dan = anatomy["dan"]["all_idxs"].astype(np.int64)
    ct = csr_data["cell_type"].astype(str)
    pam = np.array([int(i) for i in dan if str(ct[i]).startswith("PAM")], dtype=np.int64)
    ppl1 = np.array([int(i) for i in dan if str(ct[i]).startswith("PPL1")], dtype=np.int64)
    play_dn = anatomy["landmarks"]["dn_idxs"].astype(np.int64)
    mbon17 = np.array(sorted({int(i) for sp in anatomy["m17_specs"] for i in sp["idxs"]}), dtype=np.int64)

    pops = corollary_result["populations"]
    assert pops["n_all_an"] == len(all_an) == 1750
    assert pops["n_closed_loop_an"] == len(closed_an) == 131
    assert pops["n_dan_total"] == len(dan) == 323
    assert pops["n_pam"] == len(pam) == 307
    assert pops["n_ppl1"] == len(ppl1) == 16

    # Direct verification of 1-hop queries
    pairs_to_check = [
        ("closed_an_to_dan", closed_an, dan),
        ("closed_an_to_pam", closed_an, pam),
        ("closed_an_to_ppl1", closed_an, ppl1),
        ("all_an_to_dan", all_an, dan),
        ("all_an_to_pam", all_an, pam),
        ("all_an_to_ppl1", all_an, ppl1),
        ("playing_dn_to_dan", play_dn, dan),
        ("playing_dn_to_mbon17", play_dn, mbon17),
    ]
    for key, src, dst in pairs_to_check:
        sub_e = w_exc[dst, :][:, src]
        sub_i = w_inh[dst, :][:, src]
        sub_a = (sub_e + sub_i).tocsr()
        got = corollary_result["one_hop"][key]
        assert got["n_edges"] == int(sub_a.nnz)
        assert got["n_exc_edges"] == int(sub_e.nnz)
        assert got["n_inh_edges"] == int(sub_i.nnz)
        assert got["total_syn"] == int(round(float(sub_a.sum())))
        assert got["exc_syn"] == int(round(float(sub_e.sum())))
        assert got["inh_syn"] == int(round(float(sub_i.sum())))

        # Direct verification of 2-hop queries
        s_e = (w_exc[:, src] > 0).astype(np.int32)
        s_i = (w_inh[:, src] > 0).astype(np.int32)
        d_e = (w_exc[dst, :] > 0).astype(np.int32)
        d_i = (w_inh[dst, :] > 0).astype(np.int32)
        pp = int((d_e @ s_e).sum())
        mm = int((d_i @ s_i).sum())
        pm = int((d_i @ s_e).sum())
        mp = int((d_e @ s_i).sum())

        in_s = np.asarray(w_abs[:, src].sum(axis=1)).ravel()
        out_d = np.asarray(w_abs[dst, :].sum(axis=0)).ravel()
        relays = np.where((in_s > 0) & (out_d > 0))[0]

        got2 = corollary_result["two_hop"][key]
        assert got2["n_relays"] == int(len(relays))
        assert got2["n_pp_paths"] == pp
        assert got2["n_mm_paths"] == mm
        assert got2["n_pm_paths"] == pm
        assert got2["n_mp_paths"] == mp
        assert got2["n_net_exc_paths"] == pp + mm
        assert got2["n_net_inh_paths"] == pm + mp
        assert got2["n_paths"] == pp + mm + pm + mp
        assert got2["syn_src_to_relay"] == int(round(float(in_s[relays].sum())))
        assert got2["syn_relay_to_dst"] == int(round(float(out_d[relays].sum())))

    # Verify shared convergence hubs directly
    an_r = np.asarray(w_abs[:, closed_an].sum(axis=1)).ravel() > 0
    dn_r = np.asarray(w_abs[:, play_dn].sum(axis=1)).ravel() > 0
    r_dan = np.asarray(w_abs[dan, :].sum(axis=0)).ravel() > 0
    expected_shared = set(np.where(an_r & dn_r & r_dan)[0].tolist())
    reported_shared = {int(h["global_idx"]) for h in corollary_result["shared_convergence_hubs"]}
    assert reported_shared == expected_shared
    assert len(reported_shared) > 0

    # Verify sparse 2-hop closed-AN -> DAN matrix matches exact product
    expected_m2 = (w_abs[dan, :] @ w_abs[:, closed_an]).tocsr()
    got_m2 = corollary_result["matrices"]["closed_an_to_dan_2hop_abs"]
    assert got_m2.shape == (323, 131)
    assert (got_m2 - expected_m2).nnz == 0


def test_export_writes_valid_json(anatomy: dict, tmp_path: Path):
    out_file = tmp_path / "summary.json"
    written = nfpd.export_wave1_connectome_audit(out_path=out_file, anatomy=anatomy)
    assert written == out_file
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf8"))
    assert data["n_brain_neurons"] == 139248
    assert len(data["native_posture_dns"]["dn_hold"]) == 4
    assert len(data["native_posture_dns"]["dn_ext"]) == 4
    assert data["corollary_discharge_map"]["populations"]["n_dan_total"] == 323
    assert data["corollary_discharge_map"]["scientific_conclusion"]["supports_global_da_convergence"] is True

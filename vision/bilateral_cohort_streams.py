"""Unseen 3-seed bilateral 4-lane cohort (7301-7303) & Seed 7201 pre-KC VPN streams.

Generates and verifies two strictly pixels-only, zero-chart-leak biological visual datasets
on CUDA GPU by reusing the verified FlyVis-24 FAFB v783 pipelines:
  1. Unseen 3-seed out-of-sample generalization cohort (`seeds 7301, 7302, 7303` x 5 phases:
     `singles_train, singles, chords, practice, song`):
       - Left eye (`runs/bio-lanes-002/`): `{seed}_{phase}_kc.npy` (T, 147),
         `_dn.npy` (T,), `_whole.npy` (T,), and `.json` manifest (identical schema to
         `runs/bio-lanes-001/`).
       - Right eye + per-DN `dn4` (`runs/bio-lanes-bilateral-002/`):
         `{seed}_{phase}_kc_right.npy` (T, 148), `_dn4.npy` (T, 4), and `.json` manifest
         (identical schema to `runs/bio-lanes-bilateral-001/`, with verified pixel digest
         match against `runs/bio-lanes-002/`).
  2. Seed 7201 pre-KC active lobula/medulla VPN projection streams (`runs/bio-lanes-vpn-001/`)
     for `("singles", "chords", "song")`:
       - `7201_{phase}_vpn_l.npy` (T, 117) float32 active left VPN drive
       - `7201_{phase}_vpn_r.npy` (T, 189) float32 active right VPN drive
       - `vpn_connectome.npz` storing exact NT-signed `W_vpn_kc_l` (117, 147) and
         `W_vpn_kc_r` (189, 148) matrices + VPN/KC IDs and relay decompositions
       - Verified exact algebraic consistency: `relu(vpn_l @ W_vpn_kc_l)` reproduces
         `runs/bio-lanes-001/7201_{phase}_kc.npy` and `relu(vpn_r @ W_vpn_kc_r)` reproduces
         `runs/bio-lanes-bilateral-001/7201_{phase}_kc_right.npy` within `< 1e-4`.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

from behavior.lanes import PHASES, events, movie
from behavior.screens import sha, write
from synapses.bio_lanes_streams import (
    BiologicalLanesGPU,
    render_all as render_left_all,
)
from synapses.bio_od9_streams import BATCH as LEFT_BATCH
from vision.bilateral_connectome import (
    BATCH as RIGHT_BATCH,
    BilateralOpticsGPU,
    DN_ORDER,
    evaluate_4lane_decode,
    evaluate_dn4_diagnostics,
    load_weights as load_bilateral_weights,
    render_all as render_bilateral_all,
    verify_rendered_streams as verify_bilateral_rendered_streams,
)
from vision.biological_stream import load_connectome_bundle

COHORT_SEEDS = (7301, 7302, 7303)
VPN_SEED = 7201
VPN_PHASES = ("singles", "chords", "song")

LEFT_OUT = Path("runs/bio-lanes-002")
BILATERAL_OUT = Path("runs/bio-lanes-bilateral-002")
VPN_OUT = Path("runs/bio-lanes-vpn-001")
PRIOR_LEFT_7201 = Path("runs/bio-lanes-001")
PRIOR_BILATERAL_7201 = Path("runs/bio-lanes-bilateral-001")
RESULTS_OUT = Path("results/bilateral-cohort-001")

RECON_TOL = 1e-4


def _clear_cuda():
    """Release cached GPU memory cleanly between separate CUDAGraph optics instances."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def build_vpn_connectome(weights=None):
    """Build exact active left & right VPN -> KCg-d NT-signed projection matrices."""
    bundle = load_connectome_bundle(
        prefer="visual-connectome-002",
        signed_flyvis=True,
        kc_sign_mode="nt",
        use_native_fields=True,
    )
    if weights is None:
        weights = load_bilateral_weights()

    active_mask_l = (bundle.pooling.sum(0) > 0) & (
        np.linalg.norm(bundle.channel_weights, axis=0) > 0
    )
    proj_l_full = (bundle.direct + bundle.relay) @ bundle.kc_weights
    w_vpn_kc_l = np.asarray(proj_l_full[active_mask_l], dtype=np.float64)

    active_mask_r = (weights["pooling_right"].sum(0) > 0) & (
        np.linalg.norm(weights["ch_right_signed"], axis=0) > 0
    )
    proj_r_full = np.asarray(weights["proj_to_kc_right"], dtype=np.float64)
    w_vpn_kc_r = np.asarray(proj_r_full[active_mask_r], dtype=np.float64)

    vpn_ids_l = np.asarray(
        [bundle.vpn_ids[i] for i in np.flatnonzero(active_mask_l)]
    )
    vpn_ids_r = np.asarray(weights["vpn_right_ids"][active_mask_r])
    kc_ids_l = np.asarray(bundle.kc_ids)
    kc_ids_r = np.asarray(weights["kc_right_ids"])
    kc_ids_bilateral = np.concatenate([kc_ids_l, kc_ids_r])

    stats = dict(
        left_total_vpns=int(len(bundle.vpn_ids)),
        left_active_vpns=int(active_mask_l.sum()),
        left_kcs=int(len(kc_ids_l)),
        left_nonzero_entries=int(np.count_nonzero(w_vpn_kc_l)),
        left_pos_entries=int((w_vpn_kc_l > 0).sum()),
        left_neg_entries=int((w_vpn_kc_l < 0).sum()),
        right_total_vpns=int(len(weights["vpn_right_ids"])),
        right_active_vpns=int(active_mask_r.sum()),
        right_kcs=int(len(kc_ids_r)),
        right_nonzero_entries=int(np.count_nonzero(w_vpn_kc_r)),
        right_pos_entries=int((w_vpn_kc_r > 0).sum()),
        right_neg_entries=int((w_vpn_kc_r < 0).sum()),
        bilateral_active_vpns=int(active_mask_l.sum() + active_mask_r.sum()),
        bilateral_kcs=int(len(kc_ids_bilateral)),
        source_bundle=bundle.source_name,
        field_mode=bundle.field_mode,
        kc_sign_mode=bundle.kc_sign_mode,
    )

    return dict(
        types=np.asarray(bundle.types),
        W_vpn_kc_l=w_vpn_kc_l,
        W_vpn_kc_r=w_vpn_kc_r,
        vpn_ids_l=vpn_ids_l,
        vpn_ids_r=vpn_ids_r,
        vpn_active_mask_l=np.asarray(active_mask_l, dtype=bool),
        vpn_active_mask_r=np.asarray(active_mask_r, dtype=bool),
        kc_ids_l=kc_ids_l,
        kc_ids_r=kc_ids_r,
        kc_ids_bilateral=kc_ids_bilateral,
        direct_l=np.asarray(bundle.direct[active_mask_l], dtype=np.float64),
        relay_l=np.asarray(bundle.relay[active_mask_l], dtype=np.float64),
        kc_weights_l=np.asarray(bundle.kc_weights, dtype=np.float64),
        source_signs_l=np.asarray(bundle.source_signs, dtype=np.float64),
        direct_r=np.asarray(weights["direct_right"][active_mask_r], dtype=np.float64),
        relay_r=np.asarray(weights["relay_right"][active_mask_r], dtype=np.float64),
        kc_weights_r=np.asarray(weights["kc_weights_right"], dtype=np.float64),
        source_signs_r=np.asarray(weights["source_nt_signs_right"], dtype=np.float64),
        stats=stats,
    )


def save_vpn_connectome(built, path=VPN_OUT / "vpn_connectome.npz"):
    """Save deterministic active VPN -> KCg-d connectivity matrices to compressed NPZ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in built.items() if k != "stats"}
    np.savez_compressed(path, **arrays)
    return path


def load_vpn_connectome(path=VPN_OUT / "vpn_connectome.npz"):
    """Load saved VPN connectome arrays from NPZ."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def stream_vpn_left(optics_left: BiologicalLanesGPU, bank, ids, active_mask_l):
    """Stream a 4-lane Raster through left-eye FlyVis-24 -> active left VPN drive `(T, N_vpn_l)`."""
    import torch

    dev = optics_left.w.device
    active_idx = torch.as_tensor(np.flatnonzero(active_mask_l), dtype=torch.long, device=dev)
    with torch.no_grad():
        optics_left.state.copy_(optics_left.v0)
        eye_chunks = [optics_left.eye(bank[i : i + 64]) for i in range(0, len(bank), 64)]
        eye = torch.cat(eye_chunks)
        n = len(ids)
        padded = np.pad(ids, (0, (-n) % LEFT_BATCH))
        inputs = eye[torch.as_tensor(padded, dtype=torch.long, device=dev)]
        vpns = []
        for start in range(0, len(inputs), 1024):
            outputs = []
            for chunk in inputs[start : start + 1024].split(LEFT_BATCH):
                optics_left.input.copy_(chunk)
                optics_left.graph.replay()
                outputs.append(optics_left.result.clone())
            activity = torch.cat(outputs) - optics_left.grey
            pooled = torch.matmul(activity, optics_left.pool)
            vpn = (pooled * optics_left.ch_w.unsqueeze(0)).sum(1).relu()
            vpns.append(vpn[:, active_idx].cpu().numpy())
    return np.concatenate(vpns)[:n].astype(np.float32)


def stream_vpn_right(optics_bi: BilateralOpticsGPU, bank, ids, active_mask_r):
    """Stream a mirrored 4-lane Raster through right-eye FlyVis-24 -> active right VPN drive `(T, N_vpn_r)`."""
    import torch

    dev = optics_bi.w.device
    active_idx = torch.as_tensor(np.flatnonzero(active_mask_r), dtype=torch.long, device=dev)
    with torch.no_grad():
        optics_bi.state.copy_(optics_bi.v0)
        eye_r = optics_bi._encode_bank(bank, mirror=True)
        n = len(ids)
        padded = np.pad(ids, (0, (-n) % RIGHT_BATCH))
        inputs_r = eye_r[torch.as_tensor(padded, dtype=torch.long, device=dev)]
        vpns = []
        for start in range(0, len(inputs_r), 1024):
            outputs = []
            for chunk in inputs_r[start : start + 1024].split(RIGHT_BATCH):
                optics_bi.input.copy_(chunk)
                optics_bi.graph.replay()
                outputs.append(optics_bi.result.clone())
            activity = torch.cat(outputs) - optics_bi.grey
            pooled_kc = torch.matmul(activity, optics_bi.pool_r)
            vpn_kc = (pooled_kc * optics_bi.ch_r.unsqueeze(0)).sum(1).relu()
            vpns.append(vpn_kc[:, active_idx].cpu().numpy())
    return np.concatenate(vpns)[:n].astype(np.float32)


def check_vpn_kc_reconstruction(vpn, w_vpn_kc, kc_ref, *, tol=RECON_TOL):
    """Verify `relu(vpn @ W_vpn_kc)` reproduces reference KC stream within `tol`."""
    vpn_arr = np.asarray(vpn, dtype=np.float32)
    kc_arr = np.asarray(kc_ref, dtype=np.float32)
    w64 = np.asarray(w_vpn_kc, dtype=np.float64)
    w32 = np.asarray(w_vpn_kc, dtype=np.float32)

    recon_f64 = np.maximum(vpn_arr.astype(np.float64) @ w64, 0.0)
    recon_f32 = np.maximum(vpn_arr @ w32, 0.0)

    diff64 = np.abs(recon_f64 - kc_arr.astype(np.float64))
    diff32 = np.abs(recon_f32 - kc_arr)

    max_abs_f64 = float(diff64.max())
    rmse_f64 = float(np.sqrt(np.mean(diff64 ** 2)))
    max_abs_f32 = float(diff32.max())
    rmse_f32 = float(np.sqrt(np.mean(diff32 ** 2)))

    if max_abs_f64 >= tol or max_abs_f32 >= tol:
        raise ValueError(
            f"VPN->KC reconstruction error exceeded tol={tol}: "
            f"max_abs_f64={max_abs_f64:.3e}, max_abs_f32={max_abs_f32:.3e}"
        )

    return dict(
        max_abs_err_f64=max_abs_f64,
        rmse_f64=rmse_f64,
        max_abs_err_f32=max_abs_f32,
        rmse_f32=rmse_f32,
        tol=float(tol),
        passed=True,
    )


def render_cohort_left(out=LEFT_OUT, seeds=COHORT_SEEDS, phases=PHASES):
    """Render left-eye 4-lane streams for unseen cohort seeds into `runs/bio-lanes-002/`."""
    t0 = time.perf_counter()
    summary = render_left_all(out=out, seeds=seeds, phases=phases)
    elapsed = time.perf_counter() - t0
    _clear_cuda()
    return summary, elapsed


def render_cohort_bilateral(
    weights,
    *,
    out=BILATERAL_OUT,
    prior_left=LEFT_OUT,
    seeds=COHORT_SEEDS,
    phases=PHASES,
):
    """Render right-eye KC + 4-DN streams for unseen cohort into `runs/bio-lanes-bilateral-002/`."""
    t0 = time.perf_counter()
    summary = render_bilateral_all(
        weights,
        out=out,
        prior_left=prior_left,
        seeds=seeds,
        phases=phases,
    )
    elapsed = time.perf_counter() - t0
    _clear_cuda()
    return summary, elapsed


def render_vpn_streams(
    weights,
    vpn_conn,
    *,
    out=VPN_OUT,
    seed=VPN_SEED,
    phases=VPN_PHASES,
    prior_left=PRIOR_LEFT_7201,
    prior_bilateral=PRIOR_BILATERAL_7201,
):
    """Render & export Seed 7201 active left & right VPN streams + connectome NPZ."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    conn_path = out / "vpn_connectome.npz"
    save_vpn_connectome(vpn_conn, conn_path)
    conn_sha = sha(conn_path)

    active_mask_l = vpn_conn["vpn_active_mask_l"]
    active_mask_r = vpn_conn["vpn_active_mask_r"]
    w_l = vpn_conn["W_vpn_kc_l"]
    w_r = vpn_conn["W_vpn_kc_r"]
    n_vpn_l = int(active_mask_l.sum())
    n_vpn_r = int(active_mask_r.sum())

    # Identify which phases still need GPU rendering.
    pending = []
    phase_movies = {}
    for phase in phases:
        bank, ids, targets = movie(seed, phase)
        digest = bank.digest(ids)
        left_meta_path = prior_left / f"{seed}_{phase}.json"
        right_meta_path = prior_bilateral / f"{seed}_{phase}.json"
        if not left_meta_path.exists():
            raise FileNotFoundError(f"Missing prior left metadata: {left_meta_path}")
        if not right_meta_path.exists():
            raise FileNotFoundError(f"Missing prior bilateral metadata: {right_meta_path}")
        left_meta = json.loads(left_meta_path.read_text(encoding="utf8"))
        right_meta = json.loads(right_meta_path.read_text(encoding="utf8"))
        if left_meta["pixels"] != digest:
            raise ValueError(f"Pixel digest mismatch vs {left_meta_path}")
        if right_meta["pixels"] != digest:
            raise ValueError(f"Pixel digest mismatch vs {right_meta_path}")

        vpn_l_path = out / f"{seed}_{phase}_vpn_l.npy"
        vpn_r_path = out / f"{seed}_{phase}_vpn_r.npy"
        meta_path = out / f"{seed}_{phase}.json"
        phase_movies[phase] = (bank, ids, targets, digest, left_meta, right_meta)

        if vpn_l_path.exists() and vpn_r_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf8"))
            if (
                meta.get("pixels") == digest
                and meta.get("vpn_connectome_sha256") == conn_sha
                and meta.get("files", {}).get("vpn_l") == sha(vpn_l_path)
                and meta.get("files", {}).get("vpn_r") == sha(vpn_r_path)
            ):
                continue
        pending.append(phase)

    if pending:
        # Pass 1: Left eye VPNs via BiologicalLanesGPU.
        optics_l = BiologicalLanesGPU()
        rendered_l = {}
        try:
            for phase in pending:
                bank, ids, *_ = phase_movies[phase]
                vpn_l = stream_vpn_left(optics_l, bank, ids, active_mask_l)
                if vpn_l.shape != (len(ids), n_vpn_l) or not np.isfinite(vpn_l).all():
                    raise ValueError(f"Invalid left VPN output for {seed}_{phase}: {vpn_l.shape}")
                rendered_l[phase] = vpn_l
        finally:
            del optics_l
            _clear_cuda()

        # Pass 2: Right eye VPNs via BilateralOpticsGPU.
        optics_r = BilateralOpticsGPU(weights)
        rendered_r = {}
        try:
            for phase in pending:
                bank, ids, *_ = phase_movies[phase]
                vpn_r = stream_vpn_right(optics_r, bank, ids, active_mask_r)
                if vpn_r.shape != (len(ids), n_vpn_r) or not np.isfinite(vpn_r).all():
                    raise ValueError(f"Invalid right VPN output for {seed}_{phase}: {vpn_r.shape}")
                rendered_r[phase] = vpn_r
        finally:
            del optics_r
            _clear_cuda()

        for phase in pending:
            bank, ids, targets, digest, left_meta, right_meta = phase_movies[phase]
            vpn_l = rendered_l[phase]
            vpn_r = rendered_r[phase]

            kc_l_ref = np.load(prior_left / f"{seed}_{phase}_kc.npy", mmap_mode="r")
            kc_r_ref = np.load(prior_bilateral / f"{seed}_{phase}_kc_right.npy", mmap_mode="r")
            recon_l = check_vpn_kc_reconstruction(vpn_l, w_l, kc_l_ref)
            recon_r = check_vpn_kc_reconstruction(vpn_r, w_r, kc_r_ref)

            vpn_l_path = out / f"{seed}_{phase}_vpn_l.npy"
            vpn_r_path = out / f"{seed}_{phase}_vpn_r.npy"
            meta_path = out / f"{seed}_{phase}.json"
            np.save(vpn_l_path, vpn_l)
            np.save(vpn_r_path, vpn_r)
            write(
                meta_path,
                dict(
                    seed=int(seed),
                    phase=phase,
                    frames=int(len(ids)),
                    notes_per_key=[int(len(t)) for t in targets],
                    pixels=digest,
                    prior_left_pixels_match=True,
                    prior_bilateral_pixels_match=True,
                    prior_left_kc_sha256=left_meta["files"]["kc"],
                    prior_right_kc_sha256=right_meta["files"]["kc_right"],
                    vpn_connectome_sha256=conn_sha,
                    n_vpn_l=n_vpn_l,
                    n_vpn_r=n_vpn_r,
                    dtype="float32",
                    right_eye_mirrored=True,
                    reconstruction_left=recon_l,
                    reconstruction_right=recon_r,
                    files=dict(vpn_l=sha(vpn_l_path), vpn_r=sha(vpn_r_path)),
                ),
            )
            print(
                f"VPN {seed}_{phase}: {len(ids)} frames, "
                f"vpn_l={vpn_l.shape} (err={recon_l['max_abs_err_f64']:.2e}), "
                f"vpn_r={vpn_r.shape} (err={recon_r['max_abs_err_f64']:.2e})",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"VPN streams ready in {elapsed:.1f}s", flush=True)
    return elapsed


def verify_left_streams(out=LEFT_OUT, seeds=COHORT_SEEDS, phases=PHASES):
    """Verify SHA-256 checksums, shapes, dtypes, finiteness, and pixel digests for left streams."""
    checked = {}
    for seed in seeds:
        for phase in phases:
            bank, ids, _ = movie(seed, phase)
            digest = bank.digest(ids)
            meta_path = out / f"{seed}_{phase}.json"
            kc_path = out / f"{seed}_{phase}_kc.npy"
            dn_path = out / f"{seed}_{phase}_dn.npy"
            wh_path = out / f"{seed}_{phase}_whole.npy"

            meta = json.loads(meta_path.read_text(encoding="utf8"))
            assert meta["seed"] == int(seed), f"Seed mismatch in {meta_path}"
            assert meta["phase"] == phase, f"Phase mismatch in {meta_path}"
            assert meta["frames"] == int(len(ids)), f"Frame count mismatch in {meta_path}"
            assert meta["pixels"] == digest, f"Pixel digest mismatch in {meta_path}"
            assert meta["files"]["kc"] == sha(kc_path), f"kc SHA mismatch for {seed}_{phase}"
            assert meta["files"]["dn"] == sha(dn_path), f"dn SHA mismatch for {seed}_{phase}"
            assert meta["files"]["whole"] == sha(wh_path), f"whole SHA mismatch for {seed}_{phase}"

            kc = np.load(kc_path, mmap_mode="r")
            dn = np.load(dn_path, mmap_mode="r")
            wh = np.load(wh_path, mmap_mode="r")
            assert kc.shape == (len(ids), 147) and kc.dtype == np.float32
            assert dn.shape == (len(ids),) and dn.dtype == np.float32
            assert wh.shape == (len(ids),) and wh.dtype == np.float32
            assert np.isfinite(kc).all() and np.isfinite(dn).all() and np.isfinite(wh).all()
            assert float(kc.min()) >= 0.0

            checked[f"{seed}_{phase}"] = dict(
                frames=int(len(ids)),
                kc_sha256=meta["files"]["kc"],
                dn_sha256=meta["files"]["dn"],
                whole_sha256=meta["files"]["whole"],
                kc_p95=round(float(np.percentile(kc, 95)), 6),
                kc_max=round(float(np.max(kc)), 6),
            )
    return checked


def verify_bilateral_streams(
    out=BILATERAL_OUT,
    prior_left=LEFT_OUT,
    seeds=COHORT_SEEDS,
    phases=PHASES,
):
    """Verify all 15 right-eye + dn4 streams and exact left-eye pixel & KC SHA cross-links."""
    base = verify_bilateral_rendered_streams(
        out=out,
        prior_left=prior_left,
        seeds=seeds,
        phases=phases,
    )
    checked = {}
    for seed in seeds:
        for phase in phases:
            key = f"{seed}_{phase}"
            left_meta = json.loads((prior_left / f"{key}.json").read_text(encoding="utf8"))
            bi_meta = json.loads((out / f"{key}.json").read_text(encoding="utf8"))
            assert bi_meta["prior_left_pixels_match"] is True
            assert bi_meta["prior_left_kc_sha256"] == left_meta["files"]["kc"]
            assert bi_meta["right_eye_mirrored"] is True
            assert tuple(bi_meta["dn_order"]) == DN_ORDER
            kc_r = np.load(out / f"{key}_kc_right.npy", mmap_mode="r")
            assert float(kc_r.min()) >= 0.0
            checked[key] = dict(
                **base[key],
                kc_right_p95=round(float(np.percentile(kc_r, 95)), 6),
                kc_right_max=round(float(np.max(kc_r)), 6),
            )
    return checked


def verify_vpn_streams(
    vpn_conn,
    *,
    out=VPN_OUT,
    seed=VPN_SEED,
    phases=VPN_PHASES,
    prior_left=PRIOR_LEFT_7201,
    prior_bilateral=PRIOR_BILATERAL_7201,
    tol=RECON_TOL,
):
    """Verify vpn_connectome.npz, SHA-256 manifests, and `< 1e-4` VPN->KC reconstruction."""
    conn_path = out / "vpn_connectome.npz"
    assert conn_path.exists(), f"Missing {conn_path}"
    saved_conn = load_vpn_connectome(conn_path)
    for key, value in vpn_conn.items():
        if key == "stats":
            continue
        assert key in saved_conn, f"Missing key {key} in {conn_path}"
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(saved_conn[key], value, atol=1e-12, rtol=0.0)
        else:
            np.testing.assert_array_equal(saved_conn[key], value)

    conn_sha = sha(conn_path)
    w_l = saved_conn["W_vpn_kc_l"]
    w_r = saved_conn["W_vpn_kc_r"]
    n_vpn_l = int(w_l.shape[0])
    n_vpn_r = int(w_r.shape[0])

    checked = {}
    for phase in phases:
        key = f"{seed}_{phase}"
        bank, ids, _ = movie(seed, phase)
        digest = bank.digest(ids)
        left_meta = json.loads((prior_left / f"{key}.json").read_text(encoding="utf8"))
        right_meta = json.loads((prior_bilateral / f"{key}.json").read_text(encoding="utf8"))
        meta_path = out / f"{key}.json"
        vpn_l_path = out / f"{key}_vpn_l.npy"
        vpn_r_path = out / f"{key}_vpn_r.npy"

        meta = json.loads(meta_path.read_text(encoding="utf8"))
        assert meta["pixels"] == digest, f"Pixel digest mismatch in {meta_path}"
        assert left_meta["pixels"] == digest, f"Prior left pixel mismatch for {key}"
        assert right_meta["pixels"] == digest, f"Prior right pixel mismatch for {key}"
        assert meta["vpn_connectome_sha256"] == conn_sha, f"Connectome SHA mismatch in {meta_path}"
        assert meta["prior_left_kc_sha256"] == left_meta["files"]["kc"]
        assert meta["prior_right_kc_sha256"] == right_meta["files"]["kc_right"]
        assert meta["files"]["vpn_l"] == sha(vpn_l_path), f"vpn_l SHA mismatch for {key}"
        assert meta["files"]["vpn_r"] == sha(vpn_r_path), f"vpn_r SHA mismatch for {key}"

        vpn_l = np.load(vpn_l_path, mmap_mode="r")
        vpn_r = np.load(vpn_r_path, mmap_mode="r")
        assert vpn_l.shape == (len(ids), n_vpn_l) and vpn_l.dtype == np.float32
        assert vpn_r.shape == (len(ids), n_vpn_r) and vpn_r.dtype == np.float32
        assert np.isfinite(vpn_l).all() and np.isfinite(vpn_r).all()
        assert float(vpn_l.min()) >= 0.0 and float(vpn_r.min()) >= 0.0

        kc_l_ref = np.load(prior_left / f"{key}_kc.npy", mmap_mode="r")
        kc_r_ref = np.load(prior_bilateral / f"{key}_kc_right.npy", mmap_mode="r")
        recon_l = check_vpn_kc_reconstruction(vpn_l, w_l, kc_l_ref, tol=tol)
        recon_r = check_vpn_kc_reconstruction(vpn_r, w_r, kc_r_ref, tol=tol)

        checked[key] = dict(
            frames=int(len(ids)),
            vpn_l_shape=list(vpn_l.shape),
            vpn_r_shape=list(vpn_r.shape),
            dtype="float32",
            vpn_l_sha256=meta["files"]["vpn_l"],
            vpn_r_sha256=meta["files"]["vpn_r"],
            vpn_l_p95=round(float(np.percentile(vpn_l, 95)), 6),
            vpn_r_p95=round(float(np.percentile(vpn_r, 95)), 6),
            reconstruction_left=recon_l,
            reconstruction_right=recon_r,
        )
    return dict(
        vpn_connectome_sha256=conn_sha,
        stats=vpn_conn["stats"],
        streams=checked,
    )


def evaluate_cohort_singles(
    *,
    left_out=LEFT_OUT,
    bilateral_out=BILATERAL_OUT,
    seeds=COHORT_SEEDS,
):
    """Compute 5-fold 4-lane linear decode + per-DN diagnostics on unseen cohort singles."""
    singles_decode = {}
    singles_dn4 = {}
    for seed in seeds:
        ev_list, _ = events(seed, "singles")
        kc_left = np.load(left_out / f"{seed}_singles_kc.npy", mmap_mode="r")
        kc_right = np.load(bilateral_out / f"{seed}_singles_kc_right.npy", mmap_mode="r")
        dn4 = np.load(bilateral_out / f"{seed}_singles_dn4.npy", mmap_mode="r")
        singles_decode[f"{seed}_singles"] = evaluate_4lane_decode(kc_left, kc_right, ev_list)
        singles_dn4[f"{seed}_singles"] = evaluate_dn4_diagnostics(dn4, ev_list)

    aggregate = {}
    for pop in ("kc_left_147", "kc_right_148", "kc_bilateral_295"):
        pop_agg = {}
        for metric in ("hit_window_pm10", "single_frame_t0", "single_frame_early_tm50"):
            vals = [singles_decode[f"{s}_singles"][pop][metric]["mean"] for s in seeds]
            pop_agg[metric] = dict(
                mean=float(np.mean(vals)),
                min=float(np.min(vals)),
                max=float(np.max(vals)),
                by_seed={str(s): float(v) for s, v in zip(seeds, vals)},
            )
        aggregate[pop] = pop_agg
    return singles_decode, singles_dn4, aggregate


def render_readme(summary):
    """Render concise Markdown summary for `results/bilateral-cohort-001/README.md`."""
    seeds_str = ", ".join(str(s) for s in summary["cohort_seeds"])
    vpn_info = summary["vpn_export"]
    vstats = vpn_info["stats"]
    dec = summary["singles_decode"]
    agg = summary["singles_decode_aggregate"]

    lines = [
        "# Unseen Bilateral 4-Lane Cohort (`7301–7303`) & Seed `7201` Pre-KC VPN Streams (`bilateral-cohort-001`)",
        "",
        "[Summary JSON](summary.json)",
        "",
        f"Strictly pixels-only, zero-chart-leak FlyVis-24 FAFB v783 bilateral visual streams for three completely unseen out-of-sample generalization seeds (`{seeds_str}` × 5 phases = 15 left-eye + 15 right-eye/DN4 streams) plus pre-KC active lobula/medulla VPN projection streams for Seed `{summary['vpn_seed']}` (`singles`, `chords`, `song`).",
        "",
        "## 1. Rendered Cohort Artifacts",
        "",
        f"- **Left eye (`runs/bio-lanes-002/`)**: `15` streams (`{seeds_str}` × `singles_train, singles, chords, practice, song`), exact schema match to `runs/bio-lanes-001/` (`_kc.npy` `(T, 147)`, `_dn.npy` `(T,)`, `_whole.npy` `(T,)`, SHA-256 `.json`).",
        f"- **Right eye + per-DN `dn4` (`runs/bio-lanes-bilateral-002/`)**: `15` streams (`{seeds_str}` × 5 phases), exact schema match to `runs/bio-lanes-bilateral-001/` (`_kc_right.npy` `(T, 148)`, `_dn4.npy` `(T, 4)`, horizontally mirrored right eye, verified pixel digest match against `runs/bio-lanes-002/`).",
        f"- **Pre-KC VPN streams (`runs/bio-lanes-vpn-001/`)**: Seed `{summary['vpn_seed']}` × `singles, chords, song` (`_vpn_l.npy` `(T, {vstats['left_active_vpns']})` float32, `_vpn_r.npy` `(T, {vstats['right_active_vpns']})` float32) + `vpn_connectome.npz` (`W_vpn_kc_l` `({vstats['left_active_vpns']}, {vstats['left_kcs']})`, `W_vpn_kc_r` `({vstats['right_active_vpns']}, {vstats['right_kcs']})`, NT-signed).",
        "",
        "## 2. 5-Fold Linear 4-Lane Decode on Unseen Cohort (`7301–7303` Singles)",
        "",
        "| Seed | Population | Units (Active) | Hit Window (`t ± 10`) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for seed in summary["cohort_seeds"]:
        d_seed = dec[f"{seed}_singles"]
        for key, label in (
            ("kc_left_147", "`kc_left` (147)"),
            ("kc_right_148", "`kc_right` (148)"),
            ("kc_bilateral_295", "**`bilateral` (295)**"),
        ):
            d = d_seed[key]
            lines.append(
                f"| `{seed}` | {label} | {d['units']} ({d['active_units']}) | "
                f"{d['hit_window_pm10']['mean']*100:.2f}% | "
                f"{d['single_frame_t0']['mean']*100:.2f}% | "
                f"{d['single_frame_early_tm50']['mean']*100:.2f}% |"
            )

    lines.extend([
        "",
        "### Cross-Seed Mean (`7301–7303` Singles)",
        "",
        "| Population | Hit Window (`t ± 10`) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |",
        "|---|---:|---:|---:|",
    ])
    for key, label in (
        ("kc_left_147", "`kc_left` (147)"),
        ("kc_right_148", "`kc_right` (148)"),
        ("kc_bilateral_295", "**`bilateral` (295)**"),
    ):
        a = agg[key]
        lines.append(
            f"| {label} | {a['hit_window_pm10']['mean']*100:.2f}% | "
            f"{a['single_frame_t0']['mean']*100:.2f}% | "
            f"{a['single_frame_early_tm50']['mean']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Seed `7201` Pre-KC VPN Export & Exact `VPN -> KC` Algebraic Consistency",
        "",
        f"- **Connectome (`runs/bio-lanes-vpn-001/vpn_connectome.npz`)**: SHA-256 `{vpn_info['vpn_connectome_sha256'][:16]}...`, `{vstats['left_active_vpns']}/{vstats['left_total_vpns']}` active left VPNs -> `{vstats['left_kcs']}` left `KCg-d` (`{vstats['left_pos_entries']}` pos / `{vstats['left_neg_entries']}` neg NT-signed weights), `{vstats['right_active_vpns']}/{vstats['right_total_vpns']}` active right VPNs -> `{vstats['right_kcs']}` right `KCg-d` (`{vstats['right_pos_entries']}` pos / `{vstats['right_neg_entries']}` neg NT-signed weights).",
        "",
        "| Phase | Frames | Left VPN Shape | Left `relu(vpn_l @ W_l)` Max Err (f64 / f32) | Right VPN Shape | Right `relu(vpn_r @ W_r)` Max Err (f64 / f32) |",
        "|---|---:|---|---:|---|---:|",
    ])
    for phase in summary["vpn_phases"]:
        st = vpn_info["streams"][f"{summary['vpn_seed']}_{phase}"]
        rl = st["reconstruction_left"]
        rr = st["reconstruction_right"]
        lines.append(
            f"| `{phase}` | {st['frames']:,} | `{tuple(st['vpn_l_shape'])}` | "
            f"`{rl['max_abs_err_f64']:.2e}` / `{rl['max_abs_err_f32']:.2e}` | "
            f"`{tuple(st['vpn_r_shape'])}` | "
            f"`{rr['max_abs_err_f64']:.2e}` / `{rr['max_abs_err_f32']:.2e}` |"
        )

    lines.extend([
        "",
        "## 4. Verification & Replay",
        "",
        "```powershell",
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"; .\.venv\Scripts\python.exe -m vision.bilateral_cohort_streams --verify',
        r'$env:VISUAL_KC_CACHE=".cache/visual-002"; .\.venv\Scripts\python.exe -m pytest tests/test_bilateral_cohort_streams.py -q',
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_all(
    *,
    verify=False,
    left_out=LEFT_OUT,
    bilateral_out=BILATERAL_OUT,
    vpn_out=VPN_OUT,
    results_out=RESULTS_OUT,
    prior_left_7201=PRIOR_LEFT_7201,
    prior_bilateral_7201=PRIOR_BILATERAL_7201,
    cohort_seeds=COHORT_SEEDS,
    phases=PHASES,
    vpn_seed=VPN_SEED,
    vpn_phases=VPN_PHASES,
):
    """Render or verify unseen 7301-7303 bilateral cohort + Seed 7201 VPN streams."""
    weights = load_bilateral_weights()
    vpn_conn = build_vpn_connectome(weights)

    timings = {}
    if not verify:
        _, timings["left_cohort_s"] = render_cohort_left(
            out=left_out, seeds=cohort_seeds, phases=phases
        )
        _, timings["bilateral_cohort_s"] = render_cohort_bilateral(
            weights,
            out=bilateral_out,
            prior_left=left_out,
            seeds=cohort_seeds,
            phases=phases,
        )
        timings["vpn_7201_s"] = render_vpn_streams(
            weights,
            vpn_conn,
            out=vpn_out,
            seed=vpn_seed,
            phases=vpn_phases,
            prior_left=prior_left_7201,
            prior_bilateral=prior_bilateral_7201,
        )
        timings["total_render_s"] = sum(timings.values())
        print(
            f"Render timings: left={timings['left_cohort_s']:.1f}s, "
            f"bilateral={timings['bilateral_cohort_s']:.1f}s, "
            f"vpn={timings['vpn_7201_s']:.1f}s, total={timings['total_render_s']:.1f}s",
            flush=True,
        )

    left_checked = verify_left_streams(out=left_out, seeds=cohort_seeds, phases=phases)
    bilateral_checked = verify_bilateral_streams(
        out=bilateral_out, prior_left=left_out, seeds=cohort_seeds, phases=phases
    )
    vpn_checked = verify_vpn_streams(
        vpn_conn,
        out=vpn_out,
        seed=vpn_seed,
        phases=vpn_phases,
        prior_left=prior_left_7201,
        prior_bilateral=prior_bilateral_7201,
    )
    singles_decode, singles_dn4, decode_agg = evaluate_cohort_singles(
        left_out=left_out, bilateral_out=bilateral_out, seeds=cohort_seeds
    )

    summary = dict(
        study="bilateral-cohort-001",
        cohort_seeds=list(cohort_seeds),
        phases=list(phases),
        vpn_seed=int(vpn_seed),
        vpn_phases=list(vpn_phases),
        left_streams=left_checked,
        bilateral_streams=bilateral_checked,
        vpn_export=vpn_checked,
        singles_decode=singles_decode,
        singles_decode_aggregate=decode_agg,
        singles_dn4=singles_dn4,
    )

    if verify:
        archived = json.loads((results_out / "summary.json").read_text(encoding="utf8"))
        assert archived == summary, "bilateral-cohort-001 summary mismatch during --verify"
        return summary

    results_out.mkdir(parents=True, exist_ok=True)
    write(results_out / "summary.json", summary)
    (results_out / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    verify_flag = "--verify" in sys.argv
    result = run_all(verify=verify_flag)
    print(
        json.dumps(
            dict(
                study=result["study"],
                verified=verify_flag,
                left_streams_count=len(result["left_streams"]),
                bilateral_streams_count=len(result["bilateral_streams"]),
                vpn_streams_count=len(result["vpn_export"]["streams"]),
                vpn_reconstruction={
                    k: dict(
                        left_max_abs_f64=v["reconstruction_left"]["max_abs_err_f64"],
                        right_max_abs_f64=v["reconstruction_right"]["max_abs_err_f64"],
                    )
                    for k, v in result["vpn_export"]["streams"].items()
                },
                singles_decode_summary={
                    seed_key: {
                        pop: dict(
                            hit_window_pm10=vals["hit_window_pm10"]["mean"],
                            single_frame_t0=vals["single_frame_t0"]["mean"],
                            single_frame_early_tm50=vals["single_frame_early_tm50"]["mean"],
                        )
                        for pop, vals in seed_vals.items()
                    }
                    for seed_key, seed_vals in result["singles_decode"].items()
                },
            ),
            indent=2,
        )
    )

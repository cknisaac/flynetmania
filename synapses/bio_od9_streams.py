"""Render fresh OD9 pixel charts through the 24-type v783 FlyVis biological visual stack.

Generates strictly pixel-derived sensory streams on GPU (CUDAGraph) for fresh unseen
pilot seeds (6101, 6102, 6103) without modifying behavior/stream.py, results/local-001/,
or any closed OD9 evaluations:
  - kc:     (T, 147) float32 visual KC activity from visual-connectome-002
            (24 direct FlyVis types + native_matched fields + full NT-signed VPN->KC)
  - dn_vis: (T,)     float32 contact-weighted direct visual projection drive onto
            left DNp42 (LTe51, MTe28, LT67; 10 contacts each), zero blank subtraction
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from behavior.screens import game, packed, sha, write
from vision.biological_stream import load_connectome_bundle
from vision.frontend import Vision

ROOT = Path("runs/bio-od9-001")
PILOT_SEEDS = (6101, 6102, 6103)
PILOT_STAGES = ("train", "familiar", "transfer")
DIRECT_CFG = Path("results/fast-timing-001/direct/config.json")
BATCH = 32


class BiologicalOpticsGPU:
    """Fast GPU CUDAGraph runner for the 24-type direct v783 biological visual stack."""

    @torch.no_grad()
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for full-stream biological FlyVis rendering")
        self.bundle = load_connectome_bundle(
            prefer="visual-connectome-002",
            signed_flyvis=True,
            kc_sign_mode="nt",
            use_native_fields=True,
        )
        self.v = v = Vision()
        n = v.net
        p = n._param_api()
        src, dst = n._source_indices.flatten(), n._target_indices.flatten()
        self.w = torch.sparse_coo_tensor(
            torch.stack([dst, src]),
            p.edges.weight.flatten(),
            (n.n_nodes, n.n_nodes),
        ).coalesce().to_sparse_csr()

        # Build exact (24, 721) index tensor matching self.bundle.types.
        nodes = n.connectome.nodes
        names = nodes.type[:].astype(str)
        u, v_coord = nodes.u[:], nodes.v[:]
        uv = [(i, j) for i in range(-15, 16) for j in range(max(-15, -15 - i), min(15, 15 - i) + 1)]
        indexes = []
        for tname in self.bundle.types:
            lookup = {(int(u[k]), int(v_coord[k])): int(k) for k in np.flatnonzero(names == tname)}
            indexes.append([lookup[pt] for pt in uv])
        self.type_index = torch.tensor(indexes, dtype=torch.long, device=self.w.device)

        self.v0 = v.state.nodes.activity[0].clone().to(self.w.device)
        self.state = self.v0.clone()
        self.bias = p.nodes.bias.flatten()
        self.factor = 1.0 / p.nodes.time_const.flatten().clamp(min=0.005)
        self.input = torch.zeros(BATCH, 721, device=self.w.device)
        self.external = torch.zeros(BATCH, n.n_nodes, device=self.w.device)
        self.idx = torch.as_tensor(n.stimulus.input_index, dtype=torch.long, device=self.w.device)

        # Projection tensors on GPU (zero random mixtures).
        self.pool = torch.as_tensor(self.bundle.pooling, dtype=torch.float32, device=self.w.device)
        self.ch_w = torch.as_tensor(self.bundle.channel_weights, dtype=torch.float32, device=self.w.device)
        self.proj_to_kc = torch.as_tensor(
            (self.bundle.direct + self.bundle.relay) @ self.bundle.kc_weights,
            dtype=torch.float32,
            device=self.w.device,
        )

        # Exact left DNp42 direct visual projection weights (LTe51, MTe28, LT67: 10 contacts each).
        dcfg = json.loads(DIRECT_CFG.read_text(encoding="utf8"))["targets"]
        (dn_root,) = [k for k, info in dcfg.items() if info["name"] == "DNp42" and info["side"] == "left"]
        dn_weights_map = dcfg[dn_root]["weights"]
        # Resolve VPN IDs via bank conversion matching visual-connectome-002.
        from vision.registration import CACHE
        from vision.visual_fields import indexed, tables
        data = tables(CACHE, False)
        convert = {s: r["updated_id"] for s, r in indexed(data["bank"], "vpn").items()}
        dn_vec = np.zeros(len(self.bundle.vpn_ids), dtype=np.float32)
        matched_roots = []
        for j, vpn in enumerate(self.bundle.vpn_ids):
            upd = convert.get(vpn, vpn)
            if upd in dn_weights_map:
                dn_vec[j] = float(dn_weights_map[upd])
                matched_roots.append(upd)
            elif vpn in dn_weights_map:
                dn_vec[j] = float(dn_weights_map[vpn])
                matched_roots.append(vpn)
        assert dn_vec.sum() > 0, "Failed to match left DNp42 direct visual VPNs"
        dn_vec /= dn_vec.sum()
        self.dn_vec = torch.as_tensor(dn_vec, dtype=torch.float32, device=self.w.device)
        self.dn_matched_roots = sorted(matched_roots)

        # Capture CUDAGraph for 32-frame stepping.
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._chunk()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.result = self._chunk()
        self.state.copy_(self.v0)

        # Compute exact grey steady-state baseline across all 24 types (41 frames at 0.5 luminance).
        grey_eye = self.eye(np.full((64, 416, 416), 0.5, dtype=np.float32))
        self.state.copy_(self.v0)
        for chunk in grey_eye.split(BATCH):
            self.input.copy_(chunk)
            self.graph.replay()
        self.grey = self.result[-1].clone()
        self.state.copy_(self.v0)

    def _chunk(self):
        self.external[:, self.idx] = self.input[:, None, :]
        a = self.state
        out = []
        for stim in self.external.unbind():
            currents = torch.mv(self.w, torch.relu(a))
            a = a + self.factor * (-a + self.bias + currents + stim) * 0.005
            out.append(a[self.type_index])
        self.state.copy_(a)
        return torch.stack(out)

    @torch.no_grad()
    def eye(self, frames):
        return self.v.eye(torch.as_tensor(frames, dtype=torch.float32, device=self.w.device)[None])[0, :, 0]

    @torch.no_grad()
    def stream(self, bank, ids):
        """Run one continuous rendered pixel movie -> (kc[T, 147], dn_vis[T])."""
        self.state.copy_(self.v0)
        eye = torch.cat([self.eye(bank[i : i + 64]) for i in range(0, len(bank), 64)])
        n = len(ids)
        padded = np.pad(ids, (0, (-n) % BATCH))
        inputs = eye[torch.as_tensor(padded, dtype=torch.long, device=self.w.device)]
        kcs = []
        dns = []
        for start in range(0, len(inputs), 1024):
            outputs = []
            for chunk in inputs[start : start + 1024].split(BATCH):
                self.input.copy_(chunk)
                self.graph.replay()
                outputs.append(self.result.clone())
            activity = torch.cat(outputs) - self.grey  # (B, 24, 721)
            pooled = torch.matmul(activity, self.pool)  # (B, 24, 250)
            vpn = (pooled * self.ch_w.unsqueeze(0)).sum(1).relu()  # (B, 250)
            dn = torch.matmul(vpn, self.dn_vec)  # (B,)
            kc = torch.matmul(vpn, self.proj_to_kc).relu()  # (B, 147)
            kcs.append(kc.cpu().numpy())
            dns.append(dn.cpu().numpy())
        return np.concatenate(kcs)[:n].astype(np.float32), np.concatenate(dns)[:n].astype(np.float32)


def render_all(out=ROOT, seeds=PILOT_SEEDS, stages=PILOT_STAGES):
    out.mkdir(parents=True, exist_ok=True)
    optics = BiologicalOpticsGPU()
    t0 = time.perf_counter()
    summary = {}
    for seed in seeds:
        for stage in stages:
            bank, ids, targets, speeds = game(seed, stage)
            kc_path = out / f"{seed}_{stage}_kc.npy"
            dn_path = out / f"{seed}_{stage}_dn.npy"
            meta_path = out / f"{seed}_{stage}.json"
            if kc_path.exists() and dn_path.exists() and meta_path.exists():
                kc = np.load(kc_path, mmap_mode="r")
                dn = np.load(dn_path, mmap_mode="r")
            else:
                kc, dn = optics.stream(bank, ids)
                np.save(kc_path, kc)
                np.save(dn_path, dn)
                write(meta_path, dict(
                    seed=seed,
                    stage=stage,
                    frames=int(len(ids)),
                    notes=int(len(targets)),
                    pixels=[packed(bank), packed(ids)],
                    source_bundle=optics.bundle.source_name,
                    field_mode=optics.bundle.field_mode,
                    kc_sign_mode=optics.bundle.kc_sign_mode,
                    dn_matched_roots=optics.dn_matched_roots,
                    files=dict(kc=sha(kc_path), dn=sha(dn_path)),
                ))
            summary[f"{seed}_{stage}"] = dict(
                frames=int(len(ids)),
                notes=int(len(targets)),
                kc_mean=float(np.mean(kc)),
                kc_p95=float(np.percentile(kc, 95)),
                kc_max=float(np.max(kc)),
                dn_mean=float(np.mean(dn)),
                dn_p95=float(np.percentile(dn, 95)),
                dn_max=float(np.max(dn)),
            )
            print(f"Rendered {seed}_{stage}: {len(ids)} frames, dn_p95={summary[f'{seed}_{stage}']['dn_p95']:.4f}, dn_max={summary[f'{seed}_{stage}']['dn_max']:.4f}, kc_p95={summary[f'{seed}_{stage}']['kc_p95']:.4f}", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    render_all()

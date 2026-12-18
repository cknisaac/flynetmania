"""Render fresh 4-lane OD9 pixel charts through the 24-type v783 FlyVis biological visual stack.

Generates strictly pixel-derived, whole-screen visual streams on GPU (CUDAGraph) for
three completely fresh unseen 4-lane seeds (7201, 7202, 7203) across all five Stage 9/10
phases (singles_train, singles, chords, practice, song), without touching behavior/,
results/keys-001/, results/sequence-001/, or results/local-001/:
  - kc:       (T, 147) float32 visual KC drive from visual-connectome-002
              (24 direct FlyVis types + native_matched fields + full NT-signed VPN->KC)
  - dn_dnp42: (T,)     float32 contact-weighted drive from left DNp42's 3 matched VPNs
  - dn_whole: (T,)     float32 whole-screen mean VPN drive across all matched native VPNs
                       (identical for all four keys — zero lane-to-key routing!)
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch

from behavior.lanes import PHASES, movie
from behavior.screens import sha, write
from .bio_od9_streams import BATCH, BiologicalOpticsGPU

ROOT = Path("runs/bio-lanes-001")
LANE_SEEDS = (7201, 7202, 7203)


class BiologicalLanesGPU(BiologicalOpticsGPU):
    """Extends BiologicalOpticsGPU to stream lossless Raster 4-lane movies cleanly."""

    @torch.no_grad()
    def __init__(self):
        super().__init__()
        # Whole-screen uniform weight over all matched active native VPNs (identical for all 4 keys).
        active_mask = (self.bundle.pooling.sum(0) > 0) & (np.linalg.norm(self.bundle.channel_weights, axis=0) > 0)
        whole = active_mask.astype(np.float32)
        whole /= max(whole.sum(), 1.0)
        self.whole_vec = torch.as_tensor(whole, dtype=torch.float32, device=self.w.device)

    @torch.no_grad()
    def stream_raster(self, bank, ids):
        """Stream a behavior.lanes.Raster (lossless pixel encoding) -> (kc, dn_dnp42, dn_whole)."""
        self.state.copy_(self.v0)
        eye_chunks = [self.eye(bank[i : i + 64]) for i in range(0, len(bank), 64)]
        eye = torch.cat(eye_chunks)
        n = len(ids)
        padded = np.pad(ids, (0, (-n) % BATCH))
        inputs = eye[torch.as_tensor(padded, dtype=torch.long, device=self.w.device)]
        kcs, dns, wholes = [], [], []
        for start in range(0, len(inputs), 1024):
            outputs = []
            for chunk in inputs[start : start + 1024].split(BATCH):
                self.input.copy_(chunk)
                self.graph.replay()
                outputs.append(self.result.clone())
            activity = torch.cat(outputs) - self.grey
            pooled = torch.matmul(activity, self.pool)
            vpn = (pooled * self.ch_w.unsqueeze(0)).sum(1).relu()
            dn = torch.matmul(vpn, self.dn_vec)
            wh = torch.matmul(vpn, self.whole_vec)
            kc = torch.matmul(vpn, self.proj_to_kc).relu()
            kcs.append(kc.cpu().numpy())
            dns.append(dn.cpu().numpy())
            wholes.append(wh.cpu().numpy())
        return (
            np.concatenate(kcs)[:n].astype(np.float32),
            np.concatenate(dns)[:n].astype(np.float32),
            np.concatenate(wholes)[:n].astype(np.float32),
        )


def render_all(out=ROOT, seeds=LANE_SEEDS, phases=PHASES):
    out.mkdir(parents=True, exist_ok=True)
    optics = BiologicalLanesGPU()
    t0 = time.perf_counter()
    summary = {}
    for seed in seeds:
        for phase in phases:
            bank, ids, targets = movie(seed, phase)
            kc_path = out / f"{seed}_{phase}_kc.npy"
            dn_path = out / f"{seed}_{phase}_dn.npy"
            wh_path = out / f"{seed}_{phase}_whole.npy"
            meta_path = out / f"{seed}_{phase}.json"
            if kc_path.exists() and dn_path.exists() and wh_path.exists() and meta_path.exists():
                kc = np.load(kc_path, mmap_mode="r")
                dn = np.load(dn_path, mmap_mode="r")
                wh = np.load(wh_path, mmap_mode="r")
            else:
                kc, dn, wh = optics.stream_raster(bank, ids)
                np.save(kc_path, kc)
                np.save(dn_path, dn)
                np.save(wh_path, wh)
                write(meta_path, dict(
                    seed=seed,
                    phase=phase,
                    frames=int(len(ids)),
                    notes_per_key=[int(len(t)) for t in targets],
                    pixels=bank.digest(ids),
                    source_bundle=optics.bundle.source_name,
                    field_mode=optics.bundle.field_mode,
                    kc_sign_mode=optics.bundle.kc_sign_mode,
                    dn_matched_roots=optics.dn_matched_roots,
                    files=dict(kc=sha(kc_path), dn=sha(dn_path), whole=sha(wh_path)),
                ))
            summary[f"{seed}_{phase}"] = dict(
                frames=int(len(ids)),
                kc_p95=float(np.percentile(kc, 95)),
                dn_p95=float(np.percentile(dn, 95)),
                wh_p95=float(np.percentile(wh, 95)),
            )
            print(
                f"Rendered {seed}_{phase}: {len(ids)} frames, "
                f"kc_p95={summary[f'{seed}_{phase}']['kc_p95']:.4f}, "
                f"dn_p95={summary[f'{seed}_{phase}']['dn_p95']:.4f}, "
                f"wh_p95={summary[f'{seed}_{phase}']['wh_p95']:.4f}",
                flush=True,
            )
    print(f"All 4-lane streams rendered in {time.perf_counter() - t0:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    render_all()

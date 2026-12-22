"""Causal tensor plasticity for native excitatory KC and auditory edges.

The caller supplies pre-synaptic spikes and measured DA concentrations in uM.
No chart, action target or future observation enters this module. DA production
and its feedback timing remain the responsibility of the brain simulation.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class Wave2Plasticity(nn.Module):
    """One nonnegative weight per anatomical edge, with persistent molecular state.

    pre and pool are edge-aligned integer indices. A single global DA signal
    broadcasts in global_da mode. In compartment_da mode pool indexes DA.
    Audio edges use the same molecular rule and their own presynaptic indices.
    """

    def __init__(self, kc_pre, kc_pool, aud_pre, aud_pool, *, mode="global_da",
                 device=None, w_max=1.25, dt_ms=5.0, kc_pol=None, aud_pol=None,
                 baseline_da=0.0):
        super().__init__()
        if mode not in ("global_da", "compartment_da"):
            raise ValueError("unknown dopamine mode")
        if dt_ms <= 0 or w_max <= 0:
            raise ValueError("dt_ms and w_max must be positive")
        self.mode, self.dt_ms, self.w_max = mode, float(dt_ms), float(w_max)
        self.baseline_da = float(baseline_da)
        for name, pre, pool in (("kc", kc_pre, kc_pool), ("aud", aud_pre, aud_pool)):
            pre = torch.as_tensor(pre, dtype=torch.long, device=device).reshape(-1)
            pool = torch.as_tensor(pool, dtype=torch.long, device=device).reshape(-1)
            if pre.shape != pool.shape or bool((pre < 0).any()) or bool((pool < 0).any()):
                raise ValueError("edge indices must be nonnegative and aligned")
            self.register_buffer(name + "_pre", pre)
            self.register_buffer(name + "_pool", pool)
            pol = kc_pol if name == "kc" else aud_pol
            pol = torch.full(pre.shape, -1.0, device=pre.device) if pol is None else torch.as_tensor(
                pol, dtype=torch.float32, device=pre.device).reshape(-1)
            if pol.shape != pre.shape:
                raise ValueError("polarity must align with edges")
            self.register_buffer(name + "_pol", pol)
            for field in ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "machrb"):
                value = self.w_max * 0.45 if field == "w" else (
                    self.baseline_da**2 / (self.baseline_da**2 + 0.1**2) if field == "d1des" else
                    self.baseline_da / (self.baseline_da + 0.0567) if field == "gq" else 0.0)
                self.register_buffer(name + "_" + field, torch.full(pre.shape, value, device=pre.device))

    @torch.no_grad()
    def step(self, kc_spikes, audio_spikes, da_pools, kc_calcium=None):
        """Advance one tick. Spike vectors contain counts over dt_ms."""
        dev = self.kc_w.device
        da = torch.as_tensor(da_pools, dtype=self.kc_w.dtype, device=dev).reshape(-1).clamp_min(0)
        dt = self.dt_ms / 1000.0
        q = lambda tau: math.exp(-self.dt_ms / tau)
        for name, spikes in (("kc", kc_spikes), ("aud", audio_spikes)):
            pre, pool = getattr(self, name + "_pre"), getattr(self, name + "_pool")
            if not pre.numel():
                continue
            s = torch.as_tensor(spikes, dtype=self.kc_w.dtype, device=dev).reshape(-1)[pre]
            # Native pool order is PAM[0:4], PPL1[4:8]. A single
            # scalar remains supported for isolated molecular probes.
            if da.numel() == 1:
                pam = ppl = da[0].expand_as(s)
            elif self.mode == "global_da":
                pam = da[:4].mean().expand_as(s)
                ppl = da[4:8].mean().expand_as(s)
            else:
                pam, ppl = da[pool], da[4 + pool]
            avoid = getattr(self, name + "_pol") < 0
            ltd_da = torch.where(avoid, pam, ppl)
            ltp_da = torch.where(avoid, ppl, pam)
            ca, cam, occ, camp, gq, des, w, mb = (
                getattr(self, name + "_" + f)
                for f in ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "machrb")
            )
            if name == "kc" and kc_calcium is not None:
                ca.copy_(torch.as_tensor(kc_calcium, device=dev).reshape(-1)[pre])
            else:
                ca.mul_(q(20)).add_(s)
            cam_target = ca.square() / (ca.square() + 0.8**2) * (1 - occ).clamp_min(0)
            cam.copy_(torch.where(cam_target > cam, cam + (1-q(5))*(cam_target-cam),
                                  q(50)*cam + (1-q(50))*cam_target))
            d1 = ltd_da.square() / (ltd_da.square() + 0.1**2)
            base_d1 = self.baseline_da**2 / (self.baseline_da**2 + 0.1**2)
            gs = (d1 - 0.7 * des - 0.3 * base_d1).clamp_min(0)
            des.mul_(q(1000)).add_(d1, alpha=1-q(1000))
            occ_target = (3.5 * gs * (1-cam).clamp_min(0)).clamp(max=1)
            occ.copy_(torch.where(occ_target > occ, occ + (1-q(20))*(occ_target-occ), q(400)*occ))
            camp.copy_(q(100)*camp + (1-q(100))*cam*gs*(1-occ))
            d2 = ltp_da / (ltp_da + 0.0567)
            q2 = torch.where(d2 > gq, q(250), q(3500))
            gq.copy_(q2*gq + (1-q2)*d2)
            ltd = -180.0 * (camp - 0.03).clamp_min(0) * w / self.w_max * dt
            base_gq = self.baseline_da / (self.baseline_da + 0.0567)
            ltp = 1.2 * cam * (gq - base_gq - 0.03).clamp_min(0) * (self.w_max-w) / self.w_max * dt
            w.add_(ltd + ltp).clamp_(0, self.w_max)
            # Slow muscarinic trace for local KC inhibition and calcium suppression.
            if name == "kc":
                mb.mul_(q(150)).add_(s, alpha=1-q(150))

    def multipliers(self):
        """Nonnegative excitatory multipliers for the two native edge sets."""
        return self.kc_w / (0.45 * self.w_max), self.aud_w / (0.45 * self.w_max)

    def kc_machrb_drive(self):
        """Edge-aligned slow inhibitory drive for KC lateral connections."""
        return self.kc_machrb


from .pure_bio_complete_fly import PureBio139kBrain


def dense_edge_matrix(n, dst, src, weights):
    """Build a fixed CPU matrix for collision-free runtime matrix products."""
    matrix = np.zeros((n, n), dtype=np.float32)
    np.add.at(matrix, (np.asarray(dst, dtype=np.int64), np.asarray(src, dtype=np.int64)),
              np.asarray(weights, dtype=np.float32))
    return matrix


class Wave2Brain(PureBio139kBrain):
    """Native brain with edge-local, positive KC/audio plasticity.

    Molecular state is allocated before CUDA graph capture. The inherited
    graph invokes the overridden learning method on each learning tick.
    """

    rule = Wave2Plasticity

    def __init__(self, *args, da_mode="global_da", **kwargs):
        self.da_mode = da_mode
        super().__init__(*args, **kwargs)

    def _init_plastic_edge_tensors(self):
        super()._init_plastic_edge_tensors()
        k, a = self.kc_meta, self.aud_meta
        self.wave2 = self.rule(
            k["pre_loc"], k["ch"], a["pre_loc"], a["ch"],
            mode=self.da_mode, device=self.device,
            w_max=float(self.params["w_max"]), kc_pol=k["eff_pol"], aud_pol=a["eff_pol"],
            baseline_da=self.c0_da,
        )
        # Replace fast chemical KC-to-KC excitation by slow muscarinic
        # inhibition. Electrical coupling, where modeled, is unaffected.
        kc_ids = self.kc_i.detach().cpu().numpy()
        crow = self.w_both_gpu.crow_indices().cpu().numpy()
        cols = self.w_both_gpu.col_indices().cpu().numpy()
        lookup = {int(idx): i for i, idx in enumerate(kc_ids)}
        positions, src, dst = [], [], []
        for local, post in enumerate(kc_ids):
            for pos in range(int(crow[post]), int(crow[post + 1])):
                pre = lookup.get(int(cols[pos]))
                if pre is not None:
                    positions.append(pos)
                    src.append(pre)
                    dst.append(local)
        dev = self.device
        self.mb_src = torch.tensor(src, dtype=torch.long, device=dev)
        self.mb_dst = torch.tensor(dst, dtype=torch.long, device=dev)
        pos = torch.tensor(positions, dtype=torch.long, device=dev)
        vals = self.w_both_gpu.values()
        self.mb_w = vals[pos].clone() * float(self.dg_inh)
        vals[pos] = 0
        self.mb_trace = torch.zeros(self.n_kc, device=dev)
        self.mb_post = torch.zeros(self.n_kc, device=dev)
        if self.deterministic_fast_path:
            matrix = dense_edge_matrix(self.n_kc, dst, src, self.mb_w.detach().cpu().numpy())
            self.mb_matrix = torch.from_numpy(matrix).to(dev)

    @torch.no_grad()
    def _one_frame_5ms_gpu_ops(self):
        super()._one_frame_5ms_gpu_ops()
        # Five-ms approximation to the slow 150-ms mAChR-B conductance.
        self.mb_trace.mul_(math.exp(-5 / 150)).add_(
            self.buf_kc_sp_5ms, alpha=1 - math.exp(-5 / 150)
        )
        if self.deterministic_fast_path:
            drive = torch.mv(self.mb_matrix, self.mb_trace)
        else:
            drive = torch.zeros_like(self.mb_post)
            drive.index_add_(0, self.mb_dst, self.mb_w * self.mb_trace[self.mb_src])
        self.mb_post.copy_(drive)
        self.gi[self.kc_i, 0] += drive
        self.ca_kc.mul_(torch.exp(-0.05 * drive))

    @torch.no_grad()
    def _update_plasticity_5ms(self):
        self.wave2.step(self.buf_kc_sp_5ms, self.buf_aud_sp_5ms, self.c_da, self.ca_kc)
        self._apply_plastic_weights_to_csr()

    @torch.no_grad()
    def _apply_plastic_weights_to_csr(self):
        k, a = self.wave2.multipliers()
        vals = self.w_both_gpu.values()
        for meta, mult in ((self.kc_meta, k), (self.aud_meta, a)):
            if meta["n"]:
                vals.index_copy_(0, meta["csr_pos"], meta["orig_w"] * mult)

    def reset(self, *, rng_seed=None, reset_weights=True, reset_membrane=True):
        super().reset(rng_seed=rng_seed, reset_weights=False, reset_membrane=reset_membrane)
        if not hasattr(self, "wave2"):
            return
        if reset_membrane:
            self.mb_trace.zero_()
            self.mb_post.zero_()
            for prefix in ("kc", "aud"):
                for field in ("ca", "cam", "occ", "camp", "gq", "d1des", "machrb"):
                    value = getattr(self.wave2, prefix + "_" + field)
                    b = self.wave2.baseline_da
                    value.fill_(b / (b + 0.0567) if field == "gq" else
                                b*b / (b*b + 0.1**2) if field == "d1des" else 0.0)
        if reset_weights:
            self.wave2.kc_w.fill_(0.45 * self.wave2.w_max)
            self.wave2.aud_w.fill_(0.45 * self.wave2.w_max)
            self._apply_plastic_weights_to_csr()

    def get_plastic_state(self):
        return {k: v.detach().cpu().numpy().copy() for k, v in self.wave2.named_buffers()
                if k not in ("kc_pre", "kc_pool", "kc_pol", "aud_pre", "aud_pool", "aud_pol")}

    @torch.no_grad()
    def set_plastic_state(self, state):
        buffers = dict(self.wave2.named_buffers())
        for key, value in state.items():
            if key not in buffers or key in ("kc_pre", "kc_pool", "kc_pol", "aud_pre", "aud_pool", "aud_pol"):
                raise ValueError(f"Unknown plastic state field {key}")
            t = torch.as_tensor(value, dtype=buffers[key].dtype, device=self.device)
            if t.shape != buffers[key].shape or not bool(torch.isfinite(t).all()):
                raise ValueError(f"Invalid plastic state field {key}")
            if key.endswith("_w") and bool(((t < 0) | (t > self.wave2.w_max)).any()):
                raise ValueError("Weight outside Dale bounds")
        for key, value in state.items():
            buffers[key].copy_(torch.as_tensor(value, device=self.device))
        self._apply_plastic_weights_to_csr()

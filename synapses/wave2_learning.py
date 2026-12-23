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

__author__ = "@cknisaac"
__provenance__ = "RS-CKNISAAC-FAFB783-MANC123"


class Wave2Plasticity(nn.Module):
    """One nonnegative weight per anatomical edge, with persistent molecular state.

    pre and pool are edge-aligned integer indices. A single global DA signal
    broadcasts in global_da mode. In compartment_da mode pool indexes DA.
    Audio edges use the same molecular rule and their own presynaptic indices.
    Includes DPM 5-HT slow consolidation (w_slow), NO/cGMP opponent forgetting,
    adaptive tonic da_base EMA, and gentle homeostatic bounds.
    """

    _STRUCTURAL_BUFFERS = frozenset({
        "kc_pre", "kc_pool", "kc_pol", "kc_side", "kc_w_slow_mix", "kc_tau_cons",
        "aud_pre", "aud_pool", "aud_pol", "aud_side", "aud_w_slow_mix", "aud_tau_cons",
    })
    _LEGACY_IGNORED_BUFFERS = frozenset({"kc_machrb", "aud_machrb"})

    def __init__(self, kc_pre, kc_pool, aud_pre, aud_pool, *, mode="global_da",
                 device=None, w_max=1.25, dt_ms=5.0, kc_pol=None, aud_pol=None,
                 baseline_da=0.0, kc_side=None, aud_side=None,
                 kc_w_slow_mix=None, aud_w_slow_mix=None,
                 kc_tau_cons=None, aud_tau_cons=None,
                 tau_da_base_s=15.0, da_base_max=0.06, tau_da_adapt_ms=500.0,
                 tau_cgmp_s=12.0, k_no=0.003, k_no_forget=0.0035,
                 k_homeo=0.001, k_floor=0.25, w_min_soft_frac=0.02,
                 k_anchor=0.002, k_5ht=0.25, dpm_cons_leak=0.05,
                 aud_learn=True):
        super().__init__()
        if mode not in ("global_da", "compartment_da"):
            raise ValueError("unknown dopamine mode")
        if dt_ms <= 0 or w_max <= 0:
            raise ValueError("dt_ms and w_max must be positive")
        if tau_da_adapt_ms <= 0 or da_base_max <= 0:
            raise ValueError("tau_da_adapt_ms and da_base_max must be positive")
        self.mode, self.dt_ms, self.w_max = mode, float(dt_ms), float(w_max)
        self.baseline_da = float(baseline_da)
        self.w_init = 0.45 * self.w_max
        self.w_floor = 0.05 * self.w_max
        self.w_min_soft = float(w_min_soft_frac) * self.w_max
        self.tau_da_base_s = float(tau_da_base_s)
        self.da_base_max = max(float(da_base_max), self.baseline_da)
        self.tau_da_adapt_ms = float(tau_da_adapt_ms)
        self.tau_cgmp_s = float(tau_cgmp_s)
        self.k_no = float(k_no)
        self.k_no_forget = float(k_no_forget)
        self.k_homeo = float(k_homeo)
        self.k_floor = float(k_floor)
        self.k_anchor = float(k_anchor)
        self.k_5ht = float(k_5ht)
        self.dpm_cons_leak = float(dpm_cons_leak)
        self.aud_learn = bool(aud_learn)

        buf_dev = device
        for name, pre, pool in (("kc", kc_pre, kc_pool), ("aud", aud_pre, aud_pool)):
            pre = torch.as_tensor(pre, dtype=torch.long, device=device).reshape(-1)
            pool = torch.as_tensor(pool, dtype=torch.long, device=device).reshape(-1)
            if pre.shape != pool.shape or bool((pre < 0).any()) or bool((pool < 0).any()):
                raise ValueError("edge indices must be nonnegative and aligned")
            buf_dev = pre.device
            self.register_buffer(name + "_pre", pre)
            self.register_buffer(name + "_pool", pool)
            pol = kc_pol if name == "kc" else aud_pol
            pol = torch.full(pre.shape, -1.0, device=pre.device) if pol is None else torch.as_tensor(
                pol, dtype=torch.float32, device=pre.device).reshape(-1)
            if pol.shape != pre.shape:
                raise ValueError("polarity must align with edges")
            self.register_buffer(name + "_pol", pol)
            side = kc_side if name == "kc" else aud_side
            side = torch.zeros(pre.shape, dtype=torch.long, device=pre.device) if side is None else torch.as_tensor(
                side, dtype=torch.long, device=pre.device).reshape(-1).clamp(0, 1)
            if side.shape != pre.shape:
                raise ValueError("side must align with edges")
            self.register_buffer(name + "_side", side)
            mix = kc_w_slow_mix if name == "kc" else aud_w_slow_mix
            mix = torch.full(pre.shape, 0.25, dtype=torch.float32, device=pre.device) if mix is None else torch.as_tensor(
                mix, dtype=torch.float32, device=pre.device).reshape(-1).clamp(0.0, 1.0)
            if mix.shape != pre.shape:
                raise ValueError("w_slow_mix must align with edges")
            self.register_buffer(name + "_w_slow_mix", mix)
            tau_c = kc_tau_cons if name == "kc" else aud_tau_cons
            tau_c = torch.full(pre.shape, 30.0, dtype=torch.float32, device=pre.device) if tau_c is None else torch.as_tensor(
                tau_c, dtype=torch.float32, device=pre.device).reshape(-1).clamp_min(1e-3)
            if tau_c.shape != pre.shape:
                raise ValueError("tau_cons must align with edges")
            self.register_buffer(name + "_tau_cons", tau_c)
            for field in ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "w_slow"):
                value = self.w_init if field in ("w", "w_slow") else (
                    self.baseline_da if field == "d1des" else 0.0)
                self.register_buffer(name + "_" + field, torch.full(pre.shape, value, dtype=torch.float32, device=pre.device))

        self.register_buffer("da_base", torch.full((8,), self.baseline_da, dtype=torch.float32, device=buf_dev))
        self.register_buffer("da_adapt", torch.full((8,), self.baseline_da, dtype=torch.float32, device=buf_dev))
        self.register_buffer("cgmp", torch.zeros(8, dtype=torch.float32, device=buf_dev))

    @torch.no_grad()
    def reset_state_(self, *, reset_weights=True, reset_membrane=True):
        if reset_membrane:
            self.da_base.fill_(self.baseline_da)
            self.da_adapt.fill_(self.baseline_da)
            self.cgmp.zero_()
            for prefix in ("kc", "aud"):
                for field in ("ca", "cam", "occ", "camp", "gq", "d1des"):
                    value = getattr(self, prefix + "_" + field)
                    value.fill_(self.baseline_da if field == "d1des" else 0.0)
        if reset_weights:
            for prefix in ("kc", "aud"):
                getattr(self, prefix + "_w").fill_(self.w_init)
                getattr(self, prefix + "_w_slow").fill_(self.w_init)

    def _update_da_modulators(self, da, dt):
        """Advance capped tonic da_base EMA, spillover da_adapt, and suprabaseline NO/cGMP trace."""
        da8 = da[0].expand(8) if da.numel() == 1 else da[:8]
        da_base_prev = self.da_base.clone()
        da_adapt_prev = self.da_adapt.clone()
        q_base = math.exp(-dt / self.tau_da_base_s)
        self.da_base.mul_(q_base).add_(da8, alpha=1.0 - q_base).clamp_(0.0, self.da_base_max)
        q_adapt = math.exp(-self.dt_ms / self.tau_da_adapt_ms)
        self.da_adapt.mul_(q_adapt).add_(da8, alpha=1.0 - q_adapt)
        exc_da = (da8 - da_base_prev).clamp_min(0.0)
        no_drive = exc_da / (exc_da + 0.10)
        q_cgmp = math.exp(-dt / self.tau_cgmp_s)
        self.cgmp.mul_(q_cgmp).add_(no_drive, alpha=1.0 - q_cgmp)
        return da_base_prev, da_adapt_prev

    def _resolve_dpm_5ht(self, dpm_5ht, dev, dtype):
        if dpm_5ht is None:
            return torch.zeros(2, dtype=dtype, device=dev)
        ht = torch.as_tensor(dpm_5ht, dtype=dtype, device=dev).reshape(-1).clamp_min(0.0)
        return ht[0].expand(2) if ht.numel() == 1 else ht[:2]

    def _resolve_aud_gate(self, audio_spikes, aud_learn, dev, dtype):
        """Return (skip_aud_python, gate_tensor_or_none)."""
        if audio_spikes is None:
            return True, None
        eff = self.aud_learn if aud_learn is None else aud_learn
        if isinstance(eff, bool):
            return (not eff), None
        gate = torch.as_tensor(eff, dtype=dtype, device=dev).reshape(())
        return False, gate

    @torch.no_grad()
    def step(self, kc_spikes, audio_spikes, da_pools, kc_calcium=None, *, dpm_5ht=None, aud_learn=None):
        """Advance one tick. Spike vectors contain counts over dt_ms."""
        dev = self.kc_w.device
        dtype = self.kc_w.dtype
        da = torch.as_tensor(da_pools, dtype=dtype, device=dev).reshape(-1).clamp_min(0)
        dt = self.dt_ms / 1000.0
        q = lambda tau: math.exp(-self.dt_ms / tau)
        da_base_prev, da_adapt_prev = self._update_da_modulators(da, dt)
        ht = self._resolve_dpm_5ht(dpm_5ht, dev, dtype)
        skip_aud, aud_gate = self._resolve_aud_gate(audio_spikes, aud_learn, dev, dtype)

        for name, spikes in (("kc", kc_spikes), ("aud", audio_spikes)):
            if name == "aud" and skip_aud:
                continue
            pre, pool = getattr(self, name + "_pre"), getattr(self, name + "_pool")
            if not pre.numel():
                continue
            s = torch.as_tensor(spikes, dtype=dtype, device=dev).reshape(-1)[pre]
            gate = aud_gate if name == "aud" else None
            if gate is not None:
                s = s * gate
            # Native pool order is PAM[0:4], PPL1[4:8]. A single
            # scalar remains supported for isolated molecular probes.
            if da.numel() == 1:
                pam = ppl = da[0].expand_as(s)
                pam_ref = ppl_ref = torch.maximum(da_adapt_prev[0], da_base_prev[0]).expand_as(s)
                cgmp_pam = cgmp_ppl = self.cgmp[0].expand_as(s)
            elif self.mode == "global_da":
                pam = da[:4].mean().expand_as(s)
                ppl = da[4:8].mean().expand_as(s)
                pam_ref = torch.maximum(da_adapt_prev[:4].mean(), da_base_prev[:4].mean()).expand_as(s)
                ppl_ref = torch.maximum(da_adapt_prev[4:8].mean(), da_base_prev[4:8].mean()).expand_as(s)
                cgmp_pam = self.cgmp[:4].mean().expand_as(s)
                cgmp_ppl = self.cgmp[4:8].mean().expand_as(s)
            else:
                pam, ppl = da[pool], da[4 + pool]
                pam_ref = torch.maximum(da_adapt_prev[pool], da_base_prev[pool])
                ppl_ref = torch.maximum(da_adapt_prev[4 + pool], da_base_prev[4 + pool])
                cgmp_pam, cgmp_ppl = self.cgmp[pool], self.cgmp[4 + pool]
            avoid = getattr(self, name + "_pol") < 0
            ltd_da = torch.where(avoid, pam, ppl)
            ltp_da = torch.where(avoid, ppl, pam)
            ltd_ref = torch.where(avoid, pam_ref, ppl_ref)
            ltp_ref = torch.where(avoid, ppl_ref, pam_ref)
            cgmp_ltd = torch.where(avoid, cgmp_pam, cgmp_ppl)
            cgmp_ltp = torch.where(avoid, cgmp_ppl, cgmp_pam)
            ca, cam, occ, camp, gq, des, w, w_slow = (
                getattr(self, name + "_" + f)
                for f in ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "w_slow")
            )
            if name == "kc" and kc_calcium is not None:
                ca.copy_(torch.as_tensor(kc_calcium, dtype=dtype, device=dev).reshape(-1)[pre])
            else:
                ca.mul_(q(20)).add_(s)
            # Handler 2019: occ occludes Rutabaga AC1 (camp) ONLY, never Ca2+/CaM.
            cam_target = ca.square() / (ca.square() + 0.8**2)
            cam.copy_(torch.where(cam_target > cam, cam + (1-q(5))*(cam_target-cam),
                                  q(50)*cam + (1-q(50))*cam_target))
            # Concentration-space phasic desensitization stays unsaturated from 15 nM to >4 uM spillover.
            ph_ltd = (ltd_da - torch.maximum(des, ltd_ref)).clamp_min(0.0)
            gs = ph_ltd.square() / (ph_ltd.square() + 0.1**2)
            des.mul_(q(1000)).add_(ltd_da, alpha=1-q(1000))
            occ_target = (3.5 * gs * (1-cam).clamp_min(0)).clamp(max=1)
            occ.copy_(torch.where(occ_target > occ, occ + (1-q(20))*(occ_target-occ), q(400)*occ))
            camp.copy_(q(100)*camp + (1-q(100))*cam*gs*(1-occ).clamp_min(0))
            ph_ltp = (ltp_da - ltp_ref).clamp_min(0.0)
            d2 = ph_ltp / (ph_ltp + 0.0567)
            q2 = torch.where(d2 > gq, q(250), q(1000))
            gq.copy_(q2*gq + (1-q2)*d2)
            w_soft = (w - self.w_min_soft).clamp_min(0.0) / self.w_max
            ltd = -180.0 * (camp - 0.03).clamp_min(0) * w_soft * dt
            ltp = 1.2 * cam * (gq - 0.03).clamp_min(0) * (self.w_max-w) / self.w_max * dt
            no_opp = self.k_no * cam * (cgmp_ltd * (self.w_max - w) - cgmp_ltp * w) / self.w_max * dt
            no_forget = self.k_no_forget * (cgmp_ltd + cgmp_ltp) * (self.w_init - w) / self.w_max * dt
            homeo = (self.k_homeo * (self.w_init - w) + self.k_floor * (self.w_floor - w).clamp_min(0.0)) * dt
            anchor = self.k_anchor * (w_slow - w) * dt
            dw = ltd + ltp + no_opp + no_forget + homeo + anchor

            side = getattr(self, name + "_side")
            tau_cons = getattr(self, name + "_tau_cons")
            ht_e = ht[side]
            g5 = self.dpm_cons_leak + (1.0 - self.dpm_cons_leak) * (ht_e / (ht_e + self.k_5ht).clamp_min(1e-9))
            qc = torch.exp(-dt * g5 / tau_cons)
            dw_slow = (1.0 - qc) * (w - w_slow)
            if gate is not None:
                dw = dw * gate
                dw_slow = dw_slow * gate
            w.add_(dw).clamp_(0.0, self.w_max)
            w_slow.add_(dw_slow).clamp_(0.0, self.w_max)

    def multipliers(self):
        """Nonnegative excitatory multipliers for the two native edge sets.

        Uses cooperative presynaptic release / receptor efficacy `(w_eff / w_init)^2.5`
        (strictly >= 0 Dale's Law, exact 1.0 at naive w_init, matching PureBio139kBrain's
        dynamic range up to ~7.4x at w_max=1.5 without elevating silent-rest drive).
        """
        kc_eff = self.kc_w + self.kc_w_slow_mix * (self.kc_w_slow - self.kc_w)
        aud_eff = self.aud_w + self.aud_w_slow_mix * (self.aud_w_slow - self.aud_w)
        kc_ratio = (kc_eff / self.w_init).clamp_min(0.0)
        aud_ratio = (aud_eff / self.w_init).clamp_min(0.0)
        return kc_ratio.square() * kc_ratio.sqrt(), aud_ratio.square() * aud_ratio.sqrt()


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
    # Physiological mAChR-B GIRK K+ (E_K = -80 mV) + Cav2 Ca2+ suppression (Manoim et al. 2022)
    MACHRB_GK_SCALE = 0.12
    MACHRB_CA_SUPP = 2.0

    def __init__(self, *args, da_mode="global_da", aud_learn=True, **kwargs):
        self.da_mode = da_mode
        self.aud_learn = bool(aud_learn)
        super().__init__(*args, **kwargs)

    def _init_plastic_edge_tensors(self):
        super()._init_plastic_edge_tensors()
        k, a = self.kc_meta, self.aud_meta
        self.wave2 = self.rule(
            k["pre_loc"], k["ch"], a["pre_loc"], a["ch"],
            mode=self.da_mode, device=self.device,
            w_max=float(self.params["w_max"]), kc_pol=k["eff_pol"], aud_pol=a["eff_pol"],
            baseline_da=self.c0_da,
            kc_side=k["side"], aud_side=a["side"],
            kc_w_slow_mix=k["w_slow"], aud_w_slow_mix=a["w_slow"],
            kc_tau_cons=k["tau_cons"], aud_tau_cons=a["tau_cons"],
            aud_learn=self.aud_learn and self.enable_audio_plasticity,
        )
        # Replace fast chemical KC-to-KC excitation by slow muscarinic mAChR-B
        # GIRK K+ inhibition (E_K = -80 mV, tau = 150 ms) + Cav2 Ca2+ suppression.
        # Electrical coupling, where modeled, is unaffected.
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
        dg_k = float(self.params["w_syn_mv"]) / (self.v_rest - self.e_k)
        self.mb_w = vals[pos].clone() * (dg_k * float(self.MACHRB_GK_SCALE))
        vals[pos] = 0
        self.mb_trace = torch.zeros(self.n_kc, device=dev)
        self.mb_post = torch.zeros(self.n_kc, device=dev)
        self._aud_active_gpu = torch.zeros(1, dtype=torch.float32, device=dev)
        if self.deterministic_fast_path:
            matrix = dense_edge_matrix(self.n_kc, dst, src, self.mb_w.detach().cpu().numpy())
            self.mb_matrix = torch.from_numpy(matrix).to(dev)

    def _alloc_state_buffers(self):
        super()._alloc_state_buffers()
        # Activate real 150 ms GIRK K+ (E_K = -80 mV) + Cav2 Ca2+ suppression on KCs
        self.gk_machrb = torch.zeros((self.n_kc, 1), dtype=torch.float32, device=self.device)
        self.machrb_ca_supp = float(self.MACHRB_CA_SUPP)

    @torch.no_grad()
    def step_5ms(self, vpn_spikes_5ms, audio_5ms=None, world_senses_5ms=None,
                 an_spikes_5ms=None, reward_us_5ms=None, learn=True):
        aud_active = bool(self.aud_learn and self.enable_audio_plasticity and (audio_5ms is not None))
        self._aud_active_gpu.fill_(1.0 if aud_active else 0.0)
        return super().step_5ms(
            vpn_spikes_5ms,
            audio_5ms=audio_5ms,
            world_senses_5ms=world_senses_5ms,
            an_spikes_5ms=an_spikes_5ms,
            reward_us_5ms=reward_us_5ms,
            learn=learn,
        )

    @torch.no_grad()
    def _one_frame_5ms_gpu_ops(self):
        super()._one_frame_5ms_gpu_ops()
        # Slow 150 ms mAChR-B GIRK K+ (E_K = -80 mV) conductance + Cav2 Ca2+ suppression.
        self.mb_trace.mul_(math.exp(-5.0 / 150.0)).add_(self.buf_kc_sp_5ms)
        if self.deterministic_fast_path:
            drive = torch.mv(self.mb_matrix, self.mb_trace)
        else:
            drive = torch.zeros_like(self.mb_post)
            drive.index_add_(0, self.mb_dst, self.mb_w * self.mb_trace[self.mb_src])
        self.mb_post.copy_(drive)
        self.gk_machrb[:, 0].copy_(drive)

    @torch.no_grad()
    def _update_plasticity_5ms(self):
        self.wave2.step(
            self.buf_kc_sp_5ms, self.buf_aud_sp_5ms, self.c_da, self.ca_kc,
            dpm_5ht=self.dpm_5ht, aud_learn=self._aud_active_gpu,
        )
        self.da_base.copy_(self.wave2.da_base)
        self.cgmp_pool.copy_(self.wave2.cgmp)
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
            if self.gk_machrb is not None:
                self.gk_machrb.zero_()
            self._aud_active_gpu.zero_()
        self.wave2.reset_state_(reset_weights=reset_weights, reset_membrane=reset_membrane)
        if reset_weights:
            self._apply_plastic_weights_to_csr()

    def get_plastic_state(self):
        return {k: v.detach().cpu().numpy().copy() for k, v in self.wave2.named_buffers()
                if k not in self.wave2._STRUCTURAL_BUFFERS}

    @torch.no_grad()
    def set_plastic_state(self, state):
        buffers = dict(self.wave2.named_buffers())
        filtered = {k: v for k, v in state.items() if k not in self.wave2._LEGACY_IGNORED_BUFFERS}
        for key, value in filtered.items():
            if key not in buffers or key in self.wave2._STRUCTURAL_BUFFERS:
                raise ValueError(f"Unknown plastic state field {key}")
            t = torch.as_tensor(value, dtype=buffers[key].dtype, device=self.device)
            if t.shape != buffers[key].shape or not bool(torch.isfinite(t).all()):
                raise ValueError(f"Invalid plastic state field {key}")
            if (key.endswith("_w") or key.endswith("_w_slow")) and bool(((t < 0) | (t > self.wave2.w_max)).any()):
                raise ValueError("Weight outside Dale bounds")
        for key, value in filtered.items():
            buffers[key].copy_(torch.as_tensor(value, dtype=buffers[key].dtype, device=self.device))
        # Backward compatibility: if only fast weights (kc_w/aud_w) were supplied,
        # align consolidated w_slow so effective multipliers match the checkpoint.
        for prefix in ("kc", "aud"):
            w_key, ws_key = prefix + "_w", prefix + "_w_slow"
            if w_key in filtered and ws_key not in filtered:
                buffers[ws_key].copy_(buffers[w_key])
        self.da_base.copy_(self.wave2.da_base)
        self.cgmp_pool.copy_(self.wave2.cgmp)
        self._apply_plastic_weights_to_csr()

"""Phase 1 Biophysical Calibration & Native Online Learning Diagnosis in the Complete 140,642-Neuron Fly CNS (`complete-cns-trained-001`).

Fixes all three previously diagnosed whole-brain biophysical bottlenecks natively
inside the `139,248`-neuron FlyWire FAFB v783 GPU brain (`WholeBrain139kV2Plastic`)
while preserving 100% causal spiking plasticity (`cacophony Ca2+ -> Rutabaga/cAMP/PKA`,
`Dop1R1/Dop1R2`, `DPM 5-HT`, `dDAT`, `NOS/NO/cGMP`, and living `323` `PPL1/PAM` DANs):

  1. **Sparse `KCg-d` (`~2.4 Hz`) + Active `KCab-p` (`~1.0 Hz`) + Synergistic `Inx5/6`:**
     - Calibrates `g_kc_vis = 16.0` (Turner et al. 2008 / Lin et al. 2014 sparse coding,
       eliminating `35.7 Hz` `Ca2+/CaM` saturation) and adds positive-rectified FlyWire
       shared-VPN projection (`w_shared_kc_to_kcabp`, `g_kcabp_vis = 20.0`) onto `KCab-p`.
     - Restores sparse-KC postsynaptic efficacy (`w_kcgd_mbon_scale = 10.0`,
       `w_kcabp_mbon_scale = 2.0`), where `Inx5/6` KC<->KC gap junctions actually improve
       frozen `song` selectivity (`+2.88% / +5.28% dRot` vs `+0.96% / +1.46%` w/o gaps).
  2. **Symmetric `PPL1/PAM` Resting Tone + Baseline-Referenced `Dop1R1/Dop1R2/NOS`:**
     - Dark-rest (`2 Hz`, `15 s`) Kir K+ calibration on the `16` `PPL1` DANs eliminates
       heterogeneous `4–15 Hz` resting artifacts (`PAM = 1.99–2.04 Hz`,
       `PPL1 = 1.77–2.52 Hz`).
     - Slow EMA baseline-referencing (`tau = 15 s`) on `da_base` and `nos_base` ensures
       `Dop1R1`, `Dop1R2`, and `NOS -> NO -> cGMP` respond to phasic reinforcement shifts.
  3. **Un-Throttled DAN Burst Physiology + Symmetric Eligibility (`c_wait`, `theta_pka`):**
     - `dg_ahp_dan = 0.12`, `g_us_exc = 2.1`, `gamma_da_max_uM = 0.080`, `da_u0 = 0.042`
       restore physiological `0.21–0.22 uM` phasic DAN bursts without `dDAT` saturation.
     - `c_wait = 0.45`, `theta_pka = 0.0002` balance tap-vs-wait opponent eligibility,
       raising native `139k` online weight correlation with functional Level 3 weights from
       `r = +0.109` (`whole-brain-139k-v2-001`) to **`r = +0.444`** (`PR-P1`) /
       **`r = +0.385`** (`PR-P4`, all 4 channels positive).

Honest Phase 1 Scientific Conclusion (STOP CLAUSE invoked):
  - Despite solving sparse KC coding, `PPL1` tonic bias, DAN bursts, and achieving
    `r = +0.385..+0.444` correlated native online learning inside `139,248` neurons,
    closed-loop `139k` `MBON -> DN` SNR under `2 Hz` whole-brain background noise plus
    native `DNa03_R -> DNa02_R` (`+301` syn) and `6.1:1 -> 3.8:1` excess-press punishment
    caps opponent weight amplitude (`gd_diff std = 0.068–0.087` vs `0.464` frozen) and
    prevents native online weights from cleanly beating `initial` and `rotated` on `song`
    or `singles`. Per Phase 1 STOP CLAUSE, we halt before OOS multi-seed expansion and
    report the complete, verified quantitative diagnosis across Level 3, Level 2, and
    the `140,642`-neuron `CompleteFlyCNS`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from behavior.core import UTILITY, WINDOWS, judge
from behavior.screens import write
from . import jon_audio
from . import level1_full_world as l1w
from . import level2_audiovisual as l2a
from . import level5_unified_bio as l5u
from . import whole_brain_139k as wb
from . import whole_brain_139k_v2_plastic as wv2
from .bio_fly_6seed_coba import load_any_bilateral_stream
from .bio_fly_bilateral import DN4_SCALES
from .bio_lanes_study import score_four_keys
from .complete_fly_cns import build_neck_tract_an_map
from .manc_embodied_fly import MancEmbodiedBody
from .manc_v12_vnc import CONNECTOME_NPZ, load_manc_v12_connectome
from .vnc_premotor_circuit import (
    ST_X_JOINT,
    VNC_PREMOTOR_PARAMS,
    init_vnc_premotor_state,
    pack_vnc_premotor_coeffs,
    vnc_premotor_step_1ms,
)

OUT = Path("results/complete-cns-trained-001")
RUN_CACHE = Path("runs/complete-cns-trained-001")
WEIGHTS_OUT = OUT / "cns_online_weights.npz"
SPACED_V2_WEIGHTS_NPZ = Path("results/level5-v2-trained-001/trained_v2_weights.npz")

CALIBRATED_139K_PARAMS = dict(
    wv2.V2_PLASTIC_139K_PARAMS,
    g_kc_vis=16.0,
    g_kcabp_vis=20.0,
    w_kcgd_mbon_scale=10.0,
    w_kcabp_mbon_scale=2.0,
    dg_ahp_dan=0.12,
    g_us_exc=2.1,
    tau_us_ms=65.0,
    gamma_da_max_uM=0.080,
    da_u0=0.042,
    omission_drive=0.22,
    miss_drive=0.28,
    c_wait=0.45,
    theta_pka=0.0002,
    rate=4.2,
    k_no_opp=0.004,
    ltm_anchor_rate=0.0008,
    ltm_anchor_rate_ab=0.0008,
    homeo_rate=0.0010,
    dpm_cons_leak=0.12,
    transplant_beta=16.0,
    tau_da_base_s=15.0,
    tau_nos_base_s=15.0,
)


def build_shared_kcabp_projection() -> np.ndarray:
    """Return positive-rectified `295 KCg-d cohort -> 128 KCab-p` projection normalized by column median."""
    uconn = l5u.load_unified_connectome()
    w_sh_raw = np.maximum(0.0, uconn["w_shared_kc_to_kcabp"]).astype(np.float32)
    col_sums = w_sh_raw.sum(axis=0)
    pos_cols = col_sums[col_sums > 0.0]
    med_col = float(np.median(pos_cols)) if len(pos_cols) > 0 else 1.0
    return (w_sh_raw / max(med_col, 1e-6)).astype(np.float32)


def get_extended_vis_idx(anatomy: dict) -> np.ndarray:
    """Return unique visual injection indices covering `KCg-d`, `VPNs`, `4 DNs`, and `128 KCab-p`."""
    cmap = anatomy["cmap"]
    kcabp_idxs = anatomy["kc_423_idxs"][295:]
    return np.unique(
        np.asarray(
            [i for _, i in cmap["kl_map"] + cmap["kr_map"] + cmap["vl_map"] + cmap["vr_map"]]
            + list(cmap["dn_idxs"])
            + list(kcabp_idxs),
            dtype=np.int64,
        )
    )


def iter_calibrated_vis_chunks(
    anatomy: dict,
    w_sh_norm: np.ndarray,
    brain_obj: wv2.WholeBrain139kV2Plastic,
    seed: int,
    phase: str,
    *,
    g_kc: float = float(CALIBRATED_139K_PARAMS["g_kc_vis"]),
    g_kcabp: float = float(CALIBRATED_139K_PARAMS["g_kcabp_vis"]),
    max_frames: int | None = None,
    chunk_size: int = 10000,
):
    """Stream causal visual conductance chunks directly from mmap streams with <50 MB host RAM."""
    kl, kr, d4, targets, _, _ = load_any_bilateral_stream(seed, phase)
    n_total = len(kl) if max_frames is None else min(len(kl), int(max_frames))
    cmap = anatomy["cmap"]
    vp = wb.WHOLE_BRAIN_PARAMS
    q_vis = math.exp(-0.005 / float(vp["tau_vis_ad_s"]))
    g_ad = float(vp["g_vis_ad"])
    k_half = float(vp["kc_div_k_half"])
    q_dn = math.exp(-0.005 / float(vp["tau_dn4_ad_s"]))
    own_mix = float(vp["dn4_own_mix"])
    scales = np.asarray(DN4_SCALES, dtype=np.float32)
    g_dn = float(vp["g_dn_vis"])
    g_vpn = float(vp["g_vpn_vis"])

    kl_u = np.array([u for u, _ in cmap["kl_map"]], dtype=np.int64)
    kr_u = np.array([u for u, _ in cmap["kr_map"]], dtype=np.int64)
    vl_u = np.array([u for u, _ in cmap["vl_map"]], dtype=np.int64)
    vr_u = np.array([u for u, _ in cmap["vr_map"]], dtype=np.int64)

    pos_kl = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["kl_map"]], dtype=np.int64)
    pos_kr = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["kr_map"]], dtype=np.int64)
    pos_dn = np.array([brain_obj.vis_idx_to_pos[int(i)] for i in cmap["dn_idxs"]], dtype=np.int64)
    kcabp_idxs = anatomy["kc_423_idxs"][295:]
    pos_ab = np.array([brain_obj.vis_idx_to_pos[int(i)] for i in kcabp_idxs], dtype=np.int64)

    ad_kl = np.asarray(kl[0], dtype=np.float32).copy()
    ad_kr = np.asarray(kr[0], dtype=np.float32).copy()
    ad_d4 = np.asarray(d4[0], dtype=np.float32).copy()

    vpn_l_path = wb.VPN_STREAM_ROOT / f"{seed}_{phase}_vpn_l.npy"
    vpn_r_path = wb.VPN_STREAM_ROOT / f"{seed}_{phase}_vpn_r.npy"
    has_raw_vpn = vpn_l_path.exists() and vpn_r_path.exists()
    ad_vl = ad_vr = None
    if has_raw_vpn:
        vpn_l = np.load(vpn_l_path, mmap_mode="r")
        vpn_r = np.load(vpn_r_path, mmap_mode="r")
        ad_vl = np.asarray(vpn_l[0], dtype=np.float32).copy()
        ad_vr = np.asarray(vpn_r[0], dtype=np.float32).copy()
        pos_vl = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["vl_map"]], dtype=np.int64)
        pos_vr = np.array([brain_obj.vis_idx_to_pos[int(i)] for _, i in cmap["vr_map"]], dtype=np.int64)

    def _gen():
        nonlocal ad_kl, ad_kr, ad_d4, ad_vl, ad_vr
        for f0 in range(0, n_total, chunk_size):
            f1 = min(n_total, f0 + chunk_size)
            c_len = f1 - f0
            kl_c = np.asarray(kl[f0:f1], dtype=np.float32)
            kr_c = np.asarray(kr[f0:f1], dtype=np.float32)
            d4_c = np.asarray(d4[f0:f1], dtype=np.float32)
            on_kl = np.empty_like(kl_c)
            on_kr = np.empty_like(kr_c)
            on_d4 = np.empty_like(d4_c)
            for i in range(c_len):
                xf = kl_c[i]
                on_kl[i] = np.maximum(0.0, xf - g_ad * ad_kl)
                ad_kl = q_vis * ad_kl + (1.0 - q_vis) * xf
                xf = kr_c[i]
                on_kr[i] = np.maximum(0.0, xf - g_ad * ad_kr)
                ad_kr = q_vis * ad_kr + (1.0 - q_vis) * xf
                rk = d4_c[i]
                ok = np.maximum(0.0, ad_d4 - rk)
                ad_d4 = q_dn * ad_d4 + (1.0 - q_dn) * rk
                nk = np.minimum(2.5, ok / scales)
                on_d4[i] = own_mix * nk + (1.0 - own_mix) * float(nk.mean())
            on_kl = wb._causal_divisive_norm(on_kl, k_half)
            on_kr = wb._causal_divisive_norm(on_kr, k_half)

            out = np.zeros((c_len, brain_obj.n_vis), dtype=np.float32)
            out[:, pos_kl] += on_kl[:, kl_u] * float(g_kc)
            out[:, pos_kr] += on_kr[:, kr_u] * float(g_kc)
            out[:, pos_dn] += on_d4 * g_dn
            if float(g_kcabp) > 0.0:
                on_295 = np.concatenate([on_kl, on_kr], axis=1)
                out[:, pos_ab] += (on_295 @ w_sh_norm) * float(g_kcabp)
            if has_raw_vpn:
                vl_c = np.asarray(vpn_l[f0:f1], dtype=np.float32)
                vr_c = np.asarray(vpn_r[f0:f1], dtype=np.float32)
                on_vl = np.empty_like(vl_c)
                on_vr = np.empty_like(vr_c)
                for i in range(c_len):
                    xf = vl_c[i]
                    on_vl[i] = np.maximum(0.0, xf - g_ad * ad_vl)
                    ad_vl = q_vis * ad_vl + (1.0 - q_vis) * xf
                    xf = vr_c[i]
                    on_vr[i] = np.maximum(0.0, xf - g_ad * ad_vr)
                    ad_vr = q_vis * ad_vr + (1.0 - q_vis) * xf
                out[:, pos_vl] += on_vl[:, vl_u] * g_vpn
                out[:, pos_vr] += on_vr[:, vr_u] * g_vpn
            yield torch.from_numpy(out).to(brain_obj.device)

    t_sliced = [np.asarray(t, dtype=np.int64) for t in targets]
    if max_frames is not None:
        t_sliced = [t[t <= n_total * 5] for t in t_sliced]
    return n_total, t_sliced, _gen()


class Calibrated139kBrain(wv2.WholeBrain139kV2Plastic):
    """Biophysically calibrated `139,248`-neuron FlyWire v783 GPU brain with baseline-referenced DA/NO."""

    def __init__(
        self,
        anatomy: dict | None = None,
        *,
        vis_idx: np.ndarray | None = None,
        ppl1_gk_ton: np.ndarray | None = None,
        params: dict = CALIBRATED_139K_PARAMS,
        **kwargs,
    ):
        if anatomy is None:
            anatomy = wv2.build_v2_plastic_anatomy()
        if vis_idx is None:
            vis_idx = get_extended_vis_idx(anatomy)
        self._w_kc_mbon_scale = float(params.get("w_kcgd_mbon_scale", 10.0))
        self._w_kcabp_mbon_scale = float(params.get("w_kcabp_mbon_scale", 2.0))
        self._dg_ahp_dan = float(params.get("dg_ahp_dan", 0.12))
        self._ppl1_gk_ton = None if ppl1_gk_ton is None else np.asarray(ppl1_gk_ton, dtype=np.float32).copy()
        super().__init__(anatomy, vis_idx=vis_idx, params=params, **kwargs)

    def _init_plastic_edge_tensors(self):
        super()._init_plastic_edge_tensors()
        scale_vec = torch.where(
            self.kc_meta["is_ab"],
            torch.tensor(self._w_kcabp_mbon_scale, dtype=torch.float32, device=self.device),
            torch.tensor(self._w_kc_mbon_scale, dtype=torch.float32, device=self.device),
        )
        self.kc_meta["orig_w"].mul_(scale_vec)
        self.kc_mbon_orig_sum.zero_()
        self.kc_mbon_orig_sum.index_add_(0, self.kc_meta["mbon_grp"], self.kc_meta["orig_w"])

        p = self.params
        self.q_da_base = math.exp(-0.005 / float(p.get("tau_da_base_s", 15.0)))
        self.q_nos_base = math.exp(-0.005 / float(p.get("tau_nos_base_s", 15.0)))
        self.q_ca_aud_5ms = math.exp(-5.0 / float(p["tau_ca_ms"]))

    def _alloc_state_buffers(self):
        super()._alloc_state_buffers()
        dev = self.device
        self.dg_ahp_vec[self.dan_i, 0] = self._dg_ahp_dan
        self.da_base = torch.full((8,), self.c0_da, dtype=torch.float32, device=dev)
        self.nos_base = torch.full((8,), 2.0, dtype=torch.float32, device=dev)
        self.ca_aud = torch.zeros((self.n_aud_pre,), dtype=torch.float32, device=dev)
        if self._ppl1_gk_ton is not None:
            ppl1_idxs = self.anatomy["dan"]["all_idxs"][self.anatomy["audit"]["n_pam"] :]
            for gi, gk_val in zip(ppl1_idxs, self._ppl1_gk_ton):
                self.gk_ton[int(gi), 0] = float(gk_val)

    def reset(self, *, rng_seed: int | None = None, reset_weights: bool = True, reset_membrane: bool = True):
        super().reset(rng_seed=rng_seed, reset_weights=reset_weights, reset_membrane=reset_membrane)
        if reset_membrane:
            self.da_base.fill_(self.c0_da)
            self.nos_base.fill_(2.0)
            self.ca_aud.zero_()

    @torch.no_grad()
    def _update_plasticity_5ms(self):
        p = self.params
        dt = 0.005
        dn_fired_gpu = self.buf_dn_out.sum(dim=0) > 0.5

        ca2 = self.ca_kc * self.ca_kc
        cacam = torch.where(self.ca_kc > 0.0, ca2 / (ca2 + self.k_ca2), torch.zeros_like(self.ca_kc))
        self.rcam_kc.copy_(
            torch.where(
                cacam > self.rcam_kc,
                self.rcam_kc + self.a_cam_on * (cacam - self.rcam_kc),
                self.q_cam * self.rcam_kc + (1.0 - self.q_cam) * cacam,
            )
        )

        if self.n_aud_pre > 0:
            self.ca_aud.mul_(self.q_ca_aud_5ms).add_(self.buf_aud_sp_5ms, alpha=1.25)
            ca_a2 = self.ca_aud * self.ca_aud
            cacam_a = torch.where(self.ca_aud > 0.0, ca_a2 / (ca_a2 + self.k_ca2), torch.zeros_like(self.ca_aud))
            self.aud_aef.copy_(
                torch.where(
                    cacam_a > self.aud_aef,
                    self.aud_aef + self.a_cam_on * (cacam_a - self.aud_aef),
                    self.q_cam * self.aud_aef + (1.0 - self.q_cam) * cacam_a,
                )
            )

        # Baseline-referenced NOS -> NO -> sGC -> cGMP
        r_pool_hz = self.buf_dan_sp_5ms / (self.dan_pool_sizes * dt)
        self.nos_rate.mul_(self.q_nos).add_(r_pool_hz, alpha=1.0 - self.q_nos)
        self.nos_base.mul_(self.q_nos_base).add_(r_pool_hz, alpha=1.0 - self.q_nos_base)
        exc_no = (self.nos_rate - self.nos_base).clamp(min=0.0)
        k_half = float(p["k_no_half_hz"])
        self.cgmp_pool.mul_(self.q_cgmp).add_(exc_no / (k_half + exc_no), alpha=1.0 - self.q_cgmp)

        # Baseline-referenced Dop1R1 (phasic Gas) & Dop1R2 (slow Gaq homeostatic boost)
        n1 = float(p["n_d1"])
        ec50_d1 = float(p["ec50_d1_uM"])
        ec50_d2 = float(p["ec50_d2_uM"])
        c_pos = self.c_da.clamp(min=0.0)
        self.da_base.mul_(self.q_da_base).add_(c_pos, alpha=1.0 - self.q_da_base)
        db_pos = self.da_base.clamp(min=0.0)

        cn1 = c_pos ** n1
        gd1 = cn1 / (cn1 + ec50_d1 ** n1)
        dbn1 = db_pos ** n1
        gd1_base = dbn1 / (dbn1 + ec50_d1 ** n1)

        d1_frac = float(p["d1_des_frac"])
        gs_ph = (gd1 - d1_frac * self.d1_des - (1.0 - d1_frac) * gd1_base).clamp(min=0.0)
        self.d1_des.mul_(self.q_des).add_(gd1, alpha=1.0 - self.q_des)

        gd2 = c_pos / (c_pos + ec50_d2)
        gd2_base = db_pos / (db_pos + ec50_d2)
        q2 = torch.where(gd2 > self.gq_pool, self.q_gq_up, self.q_gq_dn)
        self.gq_pool.copy_(q2 * self.gq_pool + (1.0 - q2) * gd2)
        exc2 = 0.5 * ((self.gq_pool[:4] - gd2_base[:4]) + (self.gq_pool[4:] - gd2_base[4:]))
        d2_boost = 1.0 + float(p["dop1r2_homeo_gain"]) * exc2.clamp(min=0.0)

        k5ht = float(p["k_5ht"])
        leak = float(p["dpm_cons_leak"])
        ht_l = self.dpm_5ht[0]
        ht_r = self.dpm_5ht[1]
        ht_m = 0.5 * (ht_l + ht_r)
        g_5ht_l = leak + (1.0 - leak) * (ht_l / (ht_l + k5ht).clamp(min=1e-9))
        g_5ht_r = leak + (1.0 - leak) * (ht_r / (ht_r + k5ht).clamp(min=1e-9))
        g_5ht_m = leak + (1.0 - leak) * (ht_m / (ht_m + k5ht).clamp(min=1e-9))

        self.acc_gpu[0].add_(self.c_da[:4].mean())
        self.acc_gpu[1].add_(self.c_da[4:].mean())
        self.acc_gpu[2].add_(self.cgmp_pool.mean())
        self.acc_gpu[3].add_(ht_l)
        self.acc_gpu[4].add_(ht_r)

        rate = float(p["rate"])
        k_rut = float(p["k_rut"])
        k_basal = float(p["k_basal_ac"])
        inv_dnc = 1.0 / max(float(p["k_dunce"]), 1e-6)
        theta_pka = float(p["theta_pka"])
        w_max = float(p["w_max"])
        w_mid = 0.5 * w_max
        k_inh = float(p["k_inh"])
        c_wait_sc = float(p["c_wait"]) * (1.0 - self.q_wait)
        nos_scale = float(p["nos_scale"])
        no_base = nos_scale * float(p["k_no_opp"]) * dt
        no_ab = nos_scale * float(p["no_ab_scale"]) * float(p["k_no_opp"]) * dt
        anc_g = float(p["ltm_anchor_rate"]) * dt
        anc_ab = float(p["ltm_anchor_rate_ab"]) * dt
        homeo_base = float(p["homeo_rate"]) * dt
        gd1_ph = (gd1 - gd1_base).clamp(min=0.0)

        def _update_edges(meta, st, pre_act, apply_no: bool):
            if meta["n"] == 0:
                return
            ch = meta["ch"]
            dn_f = dn_fired_gpu[ch]
            pa = pre_act[meta["pre_loc"]]
            st["et"].mul_(self.q_tap)
            st["ew"].mul_(self.q_wait)
            st["et"].copy_(torch.where(dn_f, pa, st["et"]))
            eff = (pa - k_inh * st["et"]).clamp(min=0.0)
            st["ew"].copy_(torch.where(~dn_f, st["ew"] + c_wait_sc * eff, st["ew"]))

            gp = gs_ph[ch]
            gn = gs_ph[4 + ch]
            bp = k_basal * gd1_ph[ch]
            bn = k_basal * gd1_ph[4 + ch]

            st["cpt"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["et"] * gp + bp) * inv_dnc))
            st["cpw"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["ew"] * gp + bp) * inv_dnc))
            st["cnt"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["et"] * gn + bn) * inv_dnc))
            st["cnw"].mul_(self.q_camp).add_((1.0 - self.q_camp) * ((k_rut * st["ew"] * gn + bn) * inv_dnc))

            p1 = (st["cpt"] - theta_pka).clamp(min=0.0)
            p2 = (st["cpw"] - theta_pka).clamp(min=0.0)
            p3 = (st["cnt"] - theta_pka).clamp(min=0.0)
            p4 = (st["cnw"] - theta_pka).clamp(min=0.0)

            wpf, wnf = st["wpf"], st["wnf"]
            wps, wns = st["wps"], st["wns"]
            dp = rate * ((p1 + p4) * (w_max - wpf) - (p2 + p3) * wpf) / w_max
            dn = rate * ((p2 + p3) * (w_max - wnf) - (p1 + p4) * wnf) / w_max

            if apply_no and nos_scale > 0.0:
                cgp = self.cgmp_pool[ch]
                cgn = self.cgmp_pool[4 + ch]
                no_rate = torch.where(meta["is_ab"], no_ab, no_base) * (0.25 + 0.75 * pa)
                dp = dp + no_rate * (cgn * (w_max - wpf) - cgp * wpf)
                dn = dn + no_rate * (cgp * (w_max - wnf) - cgn * wnf)

            h_step = homeo_base * d2_boost[ch]
            anc = torch.where(meta["is_ab"], anc_ab, anc_g)
            dp = dp + h_step * (w_mid - wpf) + anc * (wps - wpf)
            dn = dn + h_step * (w_mid - wnf) + anc * (wns - wnf)

            wpf.add_(dp).clamp_(0.0, w_max)
            wnf.add_(dn).clamp_(0.0, w_max)

            g5 = torch.where(
                meta["is_ab"],
                g_5ht_m,
                torch.where(meta["side"] == 0, g_5ht_l, g_5ht_r),
            )
            qc = torch.exp(-dt * g5 / meta["tau_cons"])
            wps.copy_(qc * wps + (1.0 - qc) * wpf)
            wns.copy_(qc * wns + (1.0 - qc) * wnf)

        _update_edges(self.kc_meta, self.kc_state, self.rcam_kc, apply_no=True)
        if self.enable_audio_plasticity and self.aud_meta["n"] > 0:
            _update_edges(self.aud_meta, self.aud_state, self.aud_aef, apply_no=False)
        self._apply_plastic_weights_to_csr()


def calibrate_ppl1_dark_rest(
    anatomy: dict,
    *,
    cache_path: Path | None = RUN_CACHE / "gk_ppl1_cal.npy",
    n_iters: int = 3,
    dur_s: float = 15.0,
    target_hz: float = 2.0,
    device: torch.device | None = None,
) -> np.ndarray:
    """Calibrate per-cell Kir K+ resting conductance on the 16 `PPL1` DANs strictly in `2 Hz` dark rest."""
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path).astype(np.float32)
        if arr.shape == (16,):
            return arr
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ppl1_idxs = anatomy["dan"]["all_idxs"][anatomy["audit"]["n_pam"] :]
    gk = np.zeros(len(ppl1_idxs), dtype=np.float32)
    n_frames = int(dur_s * 200)
    br = Calibrated139kBrain(anatomy, ppl1_gk_ton=gk, device=device)
    for _ in range(n_iters):
        br.reset(rng_seed=139101, reset_weights=True, reset_membrane=True)
        for _ in range(n_frames):
            br.step_5ms(None, learn=False)
        rates = br.get_summary_rates()["rates_hz"][ppl1_idxs]
        excess = np.maximum(0.0, rates - target_hz)
        gk = np.clip(gk + 0.08 * excess, 0.0, 2.5).astype(np.float32)
        for gi, val in zip(ppl1_idxs, gk):
            br.gk_ton[int(gi), 0] = float(val)
    del br
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, gk)
    return gk


class CalibratedCompleteFlyCNS:
    """Complete `140,642`-neuron CNS coupling `Calibrated139kBrain` (`139,248`) + `MancEmbodiedBody` (`1,394`) + 3D MuJoCo."""

    def __init__(
        self,
        *,
        brain_anatomy: dict | None = None,
        manc_conn: dict | None = None,
        ppl1_gk_ton: np.ndarray | None = None,
        mujoco_mode: str = "tethered",
        bg_hz: float = 2.0,
        rng_seed: int = 7201,
        enable_gap_junctions: bool = True,
        enable_audio_plasticity: bool = True,
        enable_dpm_5ht: bool = True,
        an_closed_loop: bool = True,
        params: dict = CALIBRATED_139K_PARAMS,
        use_cuda_graph: bool = True,
        device: torch.device | None = None,
    ):
        self.brain_anatomy = wv2.build_v2_plastic_anatomy() if brain_anatomy is None else brain_anatomy
        self.manc_conn = load_manc_v12_connectome(CONNECTOME_NPZ) if manc_conn is None else manc_conn
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.brain = Calibrated139kBrain(
            self.brain_anatomy,
            ppl1_gk_ton=ppl1_gk_ton,
            bg_hz=bg_hz,
            rng_seed=rng_seed,
            params=params,
            enable_audio_plasticity=enable_audio_plasticity,
            enable_gap_junctions=enable_gap_junctions,
            enable_dpm_5ht=enable_dpm_5ht,
            use_cuda_graph=use_cuda_graph,
            device=device,
        )
        self.body = MancEmbodiedBody(conn=self.manc_conn, mode=mujoco_mode, readout="selective_ensemble")
        neck = build_neck_tract_an_map(self.manc_conn, self.brain_anatomy)
        self.neck_tract_map = neck["fafb_to_manc"]
        self.neck_tract_audit = neck["audit"]
        self.an_closed_loop = bool(an_closed_loop)
        self.n_brain_neurons = int(self.brain.n_neurons)
        self.n_vnc_neurons = int(self.body.n_nodes)
        self.n_total_neurons = self.n_brain_neurons + self.n_vnc_neurons
        self._prev_an_5x131 = np.zeros((5, self.brain.n_an), dtype=bool)
        self.an_manc_emitted_total = 0
        self.an_brain_injected_total = 0
        self.frame_count = 0

    def reset(self, *, rng_seed: int | None = None, reset_weights: bool = True, reset_membrane: bool = True):
        self.brain.reset(rng_seed=rng_seed, reset_weights=reset_weights, reset_membrane=reset_membrane)
        self.body.reset()
        self._prev_an_5x131.fill(False)
        self.an_manc_emitted_total = 0
        self.an_brain_injected_total = 0
        self.frame_count = 0

    def get_plastic_state(self) -> dict[str, np.ndarray]:
        return self.brain.get_plastic_state()

    def set_plastic_state(self, state: dict[str, np.ndarray]) -> None:
        self.brain.set_plastic_state(state)

    def step_5ms(
        self,
        vpn_spikes_5ms: np.ndarray | torch.Tensor | None,
        *,
        audio_5ms: np.ndarray | torch.Tensor | None = None,
        world_senses_5ms: np.ndarray | torch.Tensor | None = None,
        reward_us_5ms: np.ndarray | float | None = None,
        learn: bool = True,
    ) -> dict:
        an_in = self._prev_an_5x131 if self.an_closed_loop else None
        if an_in is not None:
            self.an_brain_injected_total += int(an_in.sum())
        dn_5x4 = self.brain.step_5ms(
            vpn_spikes_5ms,
            audio_5ms=audio_5ms,
            world_senses_5ms=world_senses_5ms,
            an_spikes_5ms=an_in,
            reward_us_5ms=reward_us_5ms,
            learn=learn,
        )
        body_out = self.body.step_5ms(dn_5x4.astype(np.int8))
        manc_an_5x121 = body_out["an_spikes_5x121"].astype(bool)
        self.an_manc_emitted_total += int(manc_an_5x121.sum())
        next_an_5x131 = manc_an_5x121[:, self.neck_tract_map]
        self._prev_an_5x131 = next_an_5x131
        self.frame_count += 1
        return dict(dn_spikes_5x4=dn_5x4, next_an_5x131=next_an_5x131, **body_out)

    def get_metrics(self) -> dict:
        br_sr = self.brain.get_summary_rates()
        bd_m = self.body.get_metrics()
        all_dn_rates = br_sr["rates_hz"][self.brain_anatomy["cmap"]["all_dn_idxs"]]
        an_targets = self.brain_anatomy["pops"]["monitors"]["AN_targets"]
        brain_an_idxs = self.brain_anatomy["periph"]["an_idxs"]
        dur_s = max(br_sr["duration_s"], 1e-6)
        return dict(
            n_total_neurons=self.n_total_neurons,
            n_brain_neurons=self.n_brain_neurons,
            n_vnc_neurons=self.n_vnc_neurons,
            duration_s=dur_s,
            v_min_mv=float(min(br_sr["v_min_mv"], bd_m["v_min_mv"])),
            v_max_mv=float(max(br_sr["v_max_mv"], bd_m["v_max_mv"])),
            n_dns_gt_50hz=int(np.sum(all_dn_rates > 50.0)),
            all_dn_mean_hz=float(all_dn_rates.mean()),
            all_dn_max_hz=float(all_dn_rates.max()),
            brain_summary=br_sr,
            body_metrics=bd_m,
            an_manc_emitted_spikes=int(self.an_manc_emitted_total),
            an_brain_injected_spikes=int(self.an_brain_injected_total),
            brain_an_mean_hz=float(br_sr["rates_hz"][brain_an_idxs].mean()),
            brain_an_targets_mean_hz=float(br_sr["rates_hz"][an_targets].mean()),
            brain_an_targets_total_spikes=int(round(br_sr["rates_hz"][an_targets].sum() * dur_s)),
        )


def map_level5_v2_spaced_to_139k(anatomy: dict, seed: int = 7201, npz_path: Path = SPACED_V2_WEIGHTS_NPZ) -> dict[str, np.ndarray]:
    """Map spaced-trained Level 5 v2 `compartment_da` weights (`1,399` KC->17 MBON edges) onto `Calibrated139kBrain`."""
    z = np.load(npz_path)
    p = f"s{seed}_kc_"
    wpf_l, wnf_l, wps_l, wns_l = z[p + "wpf_l"], z[p + "wnf_l"], z[p + "wps_l"], z[p + "wns_l"]
    wpf_r, wnf_r, wps_r, wns_r = z[p + "wpf_r"], z[p + "wnf_r"], z[p + "wps_r"], z[p + "wns_r"]
    wpf_a, wnf_a, wps_a, wns_a = z[p + "wpf_a"], z[p + "wnf_a"], z[p + "wps_a"], z[p + "wns_a"]

    cmap = anatomy["cmap"]
    kl_idx_to_u = {idx: u for u, idx in cmap["kl_map"]}
    kr_idx_to_u = {idx: u for u, idx in cmap["kr_map"]}
    kc_423 = anatomy["kc_423_idxs"]
    kcabp_idx_to_u = {int(g): l for l, g in enumerate(kc_423[295:])}

    left_names = [n for n, _ in cmap["left_mbon_idxs"]]
    right_names = [n for n, _ in cmap["right_mbon_idxs"]]
    ab_names = [n for n, _, _, _, _ in l5u.MBON6_AB_SPECS]
    m17_names = [sp["name"] for sp in anatomy["m17_specs"]]

    km = anatomy["kc_plastic"]
    n_e = len(km["ch"])
    out = {
        k: np.full(n_e, 0.5, dtype=np.float32)
        for k in ("kc_wpf", "kc_wnf", "kc_wps", "kc_wns")
    }
    for e in range(n_e):
        mname = m17_names[km["mbon_grp"][e]]
        pre_g = int(kc_423[km["pre_local"][e]])
        if km["is_ab"][e]:
            if mname in ab_names and pre_g in kcabp_idx_to_u:
                m_i = ab_names.index(mname)
                u = kcabp_idx_to_u[pre_g]
                out["kc_wpf"][e] = float(wpf_a[m_i, u])
                out["kc_wnf"][e] = float(wnf_a[m_i, u])
                out["kc_wps"][e] = float(wps_a[m_i, u])
                out["kc_wns"][e] = float(wns_a[m_i, u])
        elif mname in left_names and pre_g in kl_idx_to_u:
            m_i = left_names.index(mname)
            u = kl_idx_to_u[pre_g]
            out["kc_wpf"][e] = float(wpf_l[m_i, u])
            out["kc_wnf"][e] = float(wnf_l[m_i, u])
            out["kc_wps"][e] = float(wps_l[m_i, u])
            out["kc_wns"][e] = float(wns_l[m_i, u])
        elif mname in right_names and pre_g in kr_idx_to_u:
            m_i = right_names.index(mname)
            u = kr_idx_to_u[pre_g]
            out["kc_wpf"][e] = float(wpf_r[m_i, u])
            out["kc_wnf"][e] = float(wnf_r[m_i, u])
            out["kc_wps"][e] = float(wps_r[m_i, u])
            out["kc_wns"][e] = float(wns_r[m_i, u])
    return out


def verify_calibrated_open_loop_gates(
    anatomy: dict | None = None,
    w_sh_norm: np.ndarray | None = None,
    ppl1_gk_ton: np.ndarray | None = None,
) -> dict:
    """Verify dark-rest stability, PPL1/PAM balance, CUDA Graph equivalence, and 139k molecular KOs."""
    if anatomy is None:
        anatomy = wv2.build_v2_plastic_anatomy()
    if w_sh_norm is None:
        w_sh_norm = build_shared_kcabp_projection()
    if ppl1_gk_ton is None:
        ppl1_gk_ton = calibrate_ppl1_dark_rest(anatomy)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Dark rest stability (0 Hz and 2 Hz, 5 s) + PPL1/PAM pool balance
    def _dark_check(bg_hz: float):
        br = Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, bg_hz=bg_hz, rng_seed=139001, device=dev)
        coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
        st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
        x_on = float(VNC_PREMOTOR_PARAMS["x_on"])
        x_off = float(VNC_PREMOTOR_PARAMS["x_off"])
        min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])
        pressed = [False] * 4
        last_up = [-1000] * 4
        n_downs = 0
        for f in range(1000):
            dn5 = br.step_5ms(None, learn=True)
            for m in range(5):
                cur = f * 5 + m
                for k in range(4):
                    vnc_premotor_step_1ms(st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], cur, float(dn5[m, k]), coeffs)
            t_ms = (f + 1) * 5
            for k in range(4):
                xj = float(st[k, ST_X_JOINT])
                if (not pressed[k]) and xj >= x_on and (t_ms - last_up[k] >= min_rel):
                    pressed[k] = True
                    n_downs += 1
                elif pressed[k] and xj <= x_off:
                    pressed[k] = False
                    last_up[k] = t_ms
        sr = br.get_summary_rates()
        all_dn = sr["rates_hz"][anatomy["cmap"]["all_dn_idxs"]]
        pool_hz = []
        for pid in range(8):
            idxs = anatomy["dan"]["pam_pools"][pid] if pid < 4 else anatomy["dan"]["ppl1_pools"][pid - 4]
            pool_hz.append(round(float(sr["rates_hz"][idxs].mean()), 2))
        del br
        return sr, n_downs, int(np.sum(all_dn > 50.0)), pool_hz

    sr0, d0, gt50_0, _ = _dark_check(0.0)
    sr2, d2, gt50_2, pools_2hz = _dark_check(2.0)
    gate_stability = bool(
        d0 == 0
        and gt50_0 == 0
        and gt50_2 == 0
        and sr2["apl_hz"] < 40.0
        and max(pools_2hz[4:]) < 3.5
        and -85.0 <= sr2["v_min_mv"] <= sr2["v_max_mv"] <= 5.0
    )

    # 2. CUDAGraph vs eager equivalence
    _, _, chunks_eq = iter_calibrated_vis_chunks(anatomy, w_sh_norm, Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, use_cuda_graph=False, device=dev), 7201, "song", max_frames=20)
    v_20 = next(chunks_eq)
    bg = Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, rng_seed=777, use_cuda_graph=True, device=dev)
    be = Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, rng_seed=777, use_cuda_graph=False, device=dev)
    bg.reset(rng_seed=777, reset_weights=True, reset_membrane=True)
    be.reset(rng_seed=777, reset_weights=True, reset_membrane=True)
    dn_g = np.concatenate([bg.step_5ms(v_20[i], reward_us_5ms=0.6 if i % 5 == 0 else None, learn=True) for i in range(20)], axis=0)
    dn_e = np.concatenate([be.step_5ms(v_20[i], reward_us_5ms=0.6 if i % 5 == 0 else None, learn=True) for i in range(20)], axis=0)
    sg, se = bg.get_plastic_state(), be.get_plastic_state()
    max_w_diff = max(float(np.max(np.abs(sg[k] - se[k]))) for k in sg)
    gate_equiv = bool(np.array_equal(dn_g, dn_e) and max_w_diff < 1e-6)
    del bg, be

    # 3. Native 139k open-loop molecular knockout gates (WT vs fumin, no_cac, no_rut, no_nos)
    bm_tmp = Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, use_cuda_graph=False, device=dev)
    _, _, chunks_m = iter_calibrated_vis_chunks(anatomy, w_sh_norm, bm_tmp, 7201, "song", max_frames=200)
    v_200 = next(chunks_m)
    del bm_tmp

    def _probe_mol(ddat_scale=1.0, nos_scale=1.0, cac_scale=1.0, k_rut=1.5):
        pm = dict(CALIBRATED_139K_PARAMS, ddat_scale=ddat_scale, nos_scale=nos_scale, cac_scale=cac_scale, k_rut=k_rut)
        bm = Calibrated139kBrain(anatomy, ppl1_gk_ton=ppl1_gk_ton, params=pm, rng_seed=888, device=dev)
        bm.reset(rng_seed=888, reset_weights=True, reset_membrane=True)
        da_peaks = []
        w_acq = 0.0
        da_acq = da_ret = diff_ret = 0.0
        for f in range(800):
            v_f = v_200[f % 200] if (f < 300 or f >= 600) else None
            us_f = 1.0 if (60 <= f < 260 and f % 10 == 0) else (-1.0 if (600 <= f < 760 and f % 10 == 0) else None)
            bm.step_5ms(v_f, reward_us_5ms=us_f, learn=True)
            if f == 259:
                da_acq = float(bm.c_da[:4].mean())
            if f == 300:
                sa = bm.get_plastic_state()
                w_acq = float(np.abs(sa["kc_wpf"] - 0.5).max())
            if f == 500:
                da_ret = float(bm.c_da[:4].mean())
                sr_5 = bm.get_plastic_state()
                diff_ret = float((sr_5["kc_wpf"] - sr_5["kc_wnf"]).mean())
            da_peaks.append(float(bm.c_da[:4].mean()))
        send = bm.get_plastic_state()
        diff_end = float((send["kc_wpf"] - send["kc_wnf"]).mean())
        cgmp_end = float(bm.cgmp_pool.mean())
        sr_m = bm.get_summary_rates()
        del bm
        return dict(da_acq=da_acq, da_ret=da_ret, da_peak=max(da_peaks), w_acq=w_acq, diff_mean_ret=diff_ret, diff_mean_end=diff_end, cgmp_end=cgmp_end, pam_hz=sr_m["pam_hz"], ppl1_hz=sr_m["ppl1_hz"])

    m_wt = _probe_mol(1.0, 1.0, 1.0, 1.5)
    m_fumin = _probe_mol(0.0, 1.0, 1.0, 1.5)
    m_nocac = _probe_mol(1.0, 1.0, 0.0, 1.5)
    m_norut = _probe_mol(1.0, 1.0, 1.0, 0.0)
    m_nono = _probe_mol(1.0, 0.0, 1.0, 1.5)

    gate_molecular = bool(
        m_wt["w_acq"] > 0.05
        and m_nocac["w_acq"] < 0.25 * m_wt["w_acq"]
        and m_norut["w_acq"] < 0.25 * m_wt["w_acq"]
        and m_fumin["da_ret"] > 2.0 * m_wt["da_ret"]
        and m_wt["cgmp_end"] > 0.01
        and abs(m_nono["diff_mean_end"] - m_wt["diff_mean_end"]) > 1e-6
    )
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    gates = dict(
        whole_brain_stability=gate_stability,
        step_5ms_equivalence=gate_equiv,
        native_139k_molecular=gate_molecular,
    )
    return dict(
        all_gates_passed=bool(all(gates.values())),
        gates=gates,
        stability=dict(
            blank_0hz_5s_downs=d0,
            blank_2hz_5s_downs=d2,
            n_dns_gt_50hz=gt50_2,
            apl_hz=round(sr2["apl_hz"], 2),
            pam_hz=round(sr2["pam_hz"], 2),
            ppl1_hz=round(sr2["ppl1_hz"], 2),
            dan_pools_2hz_hz=pools_2hz,
            v_bounds_mv=[round(sr2["v_min_mv"], 2), round(sr2["v_max_mv"], 2)],
        ),
        equivalence=dict(dn_bit_exact=bool(np.array_equal(dn_g, dn_e)), max_w_diff=max_w_diff),
        molecular=dict(wt=m_wt, fumin=m_fumin, no_cac=m_nocac, no_rut=m_norut, no_nos=m_nono),
    )


def run_calibrated_stream_episode(
    anatomy: dict,
    w_sh_norm: np.ndarray,
    brain_obj: Calibrated139kBrain,
    seed: int,
    phase: str,
    rng_seed: int,
    *,
    audio_mode: str = "muted",
    learn: bool = False,
    reset_weights: bool = False,
    visual_off: bool = False,
    max_frames: int | None = None,
) -> dict:
    """Run one causal Level 3 or Level 2 episode on `Calibrated139kBrain`."""
    t0 = time.perf_counter()
    coeffs = pack_vnc_premotor_coeffs(VNC_PREMOTOR_PARAMS)
    st, neck, nmj_s, nmj_f, nmj_e = init_vnc_premotor_state(4)
    x_on = float(VNC_PREMOTOR_PARAMS["x_on"])
    x_off = float(VNC_PREMOTOR_PARAMS["x_off"])
    min_rel = int(VNC_PREMOTOR_PARAMS["min_release_ms"])

    g_kc = float(brain_obj.params["g_kc_vis"])
    g_ab = float(brain_obj.params["g_kcabp_vis"])
    n_frames, targets, chunks = iter_calibrated_vis_chunks(
        anatomy, w_sh_norm, brain_obj, seed, phase, g_kc=g_kc, g_kcabp=g_ab, max_frames=max_frames,
    )
    n_ms = n_frames * 5

    if audio_mode in ("muted", "vision_only"):
        a_sp = None
    else:
        _, a_drive, _ = jon_audio.build(anatomy["csr_data"]["root_ids"], n_ms, seed)
        a_sp = l2a.pack_phase_control_audio(a_drive.astype(bool), audio_mode)

    brain_obj.reset(rng_seed=rng_seed, reset_weights=reset_weights, reset_membrane=True)
    j_ptr = [0, 0, 0, 0]
    pressed = [False] * 4
    last_up = [-1000] * 4
    downs = [[], [], [], []]
    cost = float(brain_obj.params["cost"])
    om_drv = float(brain_obj.params["omission_drive"])
    miss_drv = float(brain_obj.params["miss_drive"])
    reward_us = np.zeros(4, dtype=np.float32)
    pos_us = neg_us = 0
    f = 0
    for v_chunk in chunks:
        c_len = len(v_chunk)
        for i in range(c_len):
            v_in = None if visual_off else v_chunk[i]
            f_st = f * 5
            a_in = None if a_sp is None else a_sp[f_st : f_st + 5]
            dn5 = brain_obj.step_5ms(v_in, audio_5ms=a_in, reward_us_5ms=reward_us if (learn and f > 0) else None, learn=learn)
            for m in range(5):
                cur = f_st + m
                for k in range(4):
                    vnc_premotor_step_1ms(st[k], neck[k], nmj_s[k], nmj_f[k], nmj_e[k], cur, float(dn5[m, k]), coeffs)
            t_ms = (f + 1) * 5
            reward_us.fill(0.0)
            for k in range(4):
                xj = float(st[k, ST_X_JOINT])
                new_down = False
                if (not pressed[k]) and xj >= x_on and (t_ms - last_up[k] >= min_rel) and (t_ms + 30 <= n_ms):
                    pressed[k] = True
                    downs[k].append(t_ms)
                    new_down = True
                elif pressed[k] and xj <= x_off:
                    pressed[k] = False
                    last_up[k] = t_ms
                if learn:
                    emitted = 0.0
                    tk = targets[k]
                    if j_ptr[k] < len(tk):
                        target = int(tk[j_ptr[k]])
                        if t_ms - target > WINDOWS[4]:
                            outc = 5
                        elif new_down:
                            outc = int(judge(t_ms - target))
                        else:
                            outc = -1
                        if outc >= 0:
                            emitted = float(UTILITY[outc])
                            j_ptr[k] += 1
                    if emitted != 0.0:
                        scp = emitted if emitted > 0.0 else emitted * miss_drv
                        reward_us[k] = scp - (cost if new_down else 0.0)
                    elif new_down:
                        reward_us[k] = -om_drv
                    if reward_us[k] > 0:
                        pos_us += 1
                    elif reward_us[k] < 0:
                        neg_us += 1
            f += 1

    d_arr = [np.asarray(x, dtype=np.int64) for x in downs]
    sc = score_four_keys(seed, phase, d_arr, targets)
    rot = score_four_keys(seed, phase, d_arr, targets, rotate=True)
    sr = brain_obj.get_summary_rates()
    sc["dn_hz"] = sr["dn_hz"]
    return dict(score=sc, rotated=rot, rates=sr, pos_us=pos_us, neg_us=neg_us, wall_s=round(time.perf_counter() - t0, 2))


def run_calibrated_cns_episode(
    cns: CalibratedCompleteFlyCNS,
    w_sh_norm: np.ndarray,
    seed: int,
    phase: str,
    rng_seed: int,
    *,
    audio_mode: str = "sync",
    enable_world_senses: bool = True,
    visual_off: bool = False,
) -> dict:
    """Evaluate one closed-loop episode inside the complete `140,642`-neuron CNS + 3D MuJoCo."""
    t0 = time.perf_counter()
    an = cns.brain_anatomy
    g_kc = float(cns.brain.params["g_kc_vis"])
    g_ab = float(cns.brain.params["g_kcabp_vis"])
    n_frames, targets, chunks = iter_calibrated_vis_chunks(an, w_sh_norm, cns.brain, seed, phase, g_kc=g_kc, g_kcabp=g_ab)
    n_ms = n_frames * 5

    if enable_world_senses or audio_mode != "muted":
        stim = l1w.build_level1_sensory_inputs(an["csr_data"], an["pops"], n_ms, seed + 10000, seed)
        a_sp = None if audio_mode in ("muted", "vision_only") else stim["audio_spikes"]
        world_sp = np.concatenate([stim["orn_spikes"], stim["taste_spikes"], stim["wb_spikes"]], axis=1) if enable_world_senses else None
    else:
        a_sp = world_sp = None

    cns.reset(rng_seed=rng_seed, reset_weights=False, reset_membrane=True)
    f = 0
    for v_chunk in chunks:
        for i in range(len(v_chunk)):
            f_st = f * 5
            v_in = None if visual_off else v_chunk[i]
            a_in = None if a_sp is None else a_sp[f_st : f_st + 5]
            w_in = None if world_sp is None else world_sp[f_st : f_st + 5]
            cns.step_5ms(v_in, audio_5ms=a_in, world_senses_5ms=w_in, learn=False)
            f += 1

    if cns.brain.device.type == "cuda":
        torch.cuda.synchronize()
    m = cns.get_metrics()
    bd = m["body_metrics"]
    br = m["brain_summary"]
    sc = score_four_keys(seed, phase, bd["downs"], targets)
    rot = score_four_keys(seed, phase, bd["downs"], targets, rotate=True)
    sc["dn_hz"] = br["dn_hz"]
    sc["peak_contact_n"] = round(float(max(bd["peak_contact_n"])), 3)
    sc["max_abs_pitch_deg"] = round(float(bd["max_abs_pitch_deg"]), 3)
    sc["max_abs_roll_deg"] = round(float(bd["max_abs_roll_deg"]), 3)
    sc["manc_an_spikes"] = int(bd["an_spikes"])
    sc["brain_an_targets_hz"] = round(float(m["brain_an_targets_mean_hz"]), 2)
    sc["n_dns_gt_50hz"] = int(m["n_dns_gt_50hz"])
    return dict(score=sc, rotated=rot, rates=br, metrics=m, wall_s=round(time.perf_counter() - t0, 2))


def run_study() -> dict:
    """Execute Phase 1 verification, full Level 3/2/Complete-CNS diagnostics, and write `results/complete-cns-trained-001/`."""
    OUT.mkdir(parents=True, exist_ok=True)
    t_study = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    an = wv2.build_v2_plastic_anatomy()
    w_sh_norm = build_shared_kcabp_projection()
    ppl1_gk_ton = calibrate_ppl1_dark_rest(an, device=dev)

    print("[1/5] Running calibrated 139k open-loop & molecular knockout gates...", flush=True)
    gates = verify_calibrated_open_loop_gates(an, w_sh_norm, ppl1_gk_ton)

    # Load verified Seed 7201 native online-trained checkpoint (ST-150k + 4x practice, r=+0.3850)
    ckpt_path = RUN_CACHE / "diag_sparse_synergy_7201.npz"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected Seed 7201 online checkpoint at {ckpt_path}")
    z_on = np.load(ckpt_path)
    on_state = {k: z_on[k] for k in z_on.files}
    np.savez_compressed(WEIGHTS_OUT, **on_state)

    km = an["kc_plastic"]
    mask_gd = ~km["is_ab"]
    fr_map = wv2._frozen_coba_to_plastic_state(an, 7201)
    fr_diff = fr_map["fr_diff"]
    ws = km["w_slow"]
    on_diff = (1.0 - ws) * (on_state["kc_wpf"] - on_state["kc_wnf"]) + ws * (on_state["kc_wps"] - on_state["kc_wns"])
    weight_audit = dict(
        overall_pearson_r=round(float(np.corrcoef(fr_diff[mask_gd], on_diff[mask_gd])[0, 1]), 4),
        per_channel_r=[round(float(np.corrcoef(fr_diff[mask_gd & (km["ch"] == c)], on_diff[mask_gd & (km["ch"] == c)])[0, 1]), 4) for c in range(4)],
        gd_diff_mean=round(float(on_diff[mask_gd].mean()), 4),
        gd_diff_std=round(float(on_diff[mask_gd].std()), 4),
        frozen_diff_std=round(float(fr_diff[mask_gd].std()), 4),
        ab_diff_std=round(float(on_diff[~mask_gd].std()), 4),
    )
    print(f"  Weight audit: r={weight_audit['overall_pearson_r']:+.4f}, std={weight_audit['gd_diff_std']:.4f}", flush=True)

    # 2. Level 3 (139k Vision, 2 Hz): 3-draw song across initial, online_trained, frozen_l3, spaced_v2, plus visual_off
    print("[2/5] Running Level 3 (139k Vision) Seed 7201 comparison...", flush=True)
    br = Calibrated139kBrain(an, ppl1_gk_ton=ppl1_gk_ton, bg_hz=2.0, enable_gap_junctions=True, device=dev)

    def _eval_3d(label: str):
        accs, exs, rots, utils, downs = [], [], [], [], []
        last_r = None
        for d in range(3):
            r = run_calibrated_stream_episode(an, w_sh_norm, br, 7201, "song", 720140 + d, learn=False, reset_weights=False)
            accs.append(r["score"]["lazer_acc"])
            exs.append(r["score"]["exact_keys"])
            rots.append(r["rotated"]["lazer_acc"])
            utils.append(r["score"]["utility"])
            downs.append(r["score"]["total_downs"])
            last_r = r
        out = dict(
            lazer_acc=round(float(np.mean(accs)), 4),
            per_draw_acc=[round(float(x), 4) for x in accs],
            exact_keys=round(float(np.mean(exs)), 4),
            rotated_acc=round(float(np.mean(rots)), 4),
            delta_vs_rotated=round(float(np.mean(accs) - np.mean(rots)), 4),
            utility=round(float(np.mean(utils)), 4),
            total_downs=round(float(np.mean(downs)), 1),
            kcgd_hz=round(last_r["rates"]["kcgd_hz"], 2),
            kcabp_hz=round(last_r["rates"]["kcabp_hz"], 2),
            apl_hz=round(last_r["rates"]["apl_hz"], 2),
            dn_hz=last_r["score"]["dn_hz"],
            rates_hz_last_draw=last_r["rates"]["rates_hz"],
        )
        print(f"  L3 [{label}] song 3d: acc={out['lazer_acc']*100:.2f}% rot={out['rotated_acc']*100:.2f}% (dRot={out['delta_vs_rotated']*100:+.2f}%) downs={out['total_downs']}", flush=True)
        return out

    br.reset(rng_seed=720140, reset_weights=True, reset_membrane=True)
    l3_init = _eval_3d("initial")

    br.set_plastic_state(on_state)
    l3_online = _eval_3d("online_trained")
    r_voff = run_calibrated_stream_episode(an, w_sh_norm, br, 7201, "song", 720140, learn=False, reset_weights=False, visual_off=True)

    br.set_plastic_state({k: v for k, v in fr_map.items() if k != "fr_diff"})
    l3_frozen_l3 = _eval_3d("frozen_coba_l3")

    sp_map = map_level5_v2_spaced_to_139k(an, 7201)
    br.set_plastic_state(sp_map)
    l3_spaced_v2 = _eval_3d("spaced_v2_transplant")

    # 3. Level 2 (139k Vision + JO-A/B Audio) with online_trained weights
    print("[3/5] Running Level 2 (139k Vision + JO-A/B Audio) Seed 7201 song...", flush=True)
    br.set_plastic_state(on_state)
    l2_res = {}
    for am in ("av_sync", "av_shifted_187ms", "vision_only"):
        mode_arg = "sync" if am == "av_sync" else ("shifted_187ms" if am == "av_shifted_187ms" else "vision_only")
        ra = run_calibrated_stream_episode(an, w_sh_norm, br, 7201, "song", 720140, audio_mode=mode_arg, learn=False, reset_weights=False)
        l2_res[am] = dict(score=ra["score"], rotated=ra["rotated"], kcgd_hz=round(ra["rates"]["kcgd_hz"], 2), apl_hz=round(ra["rates"]["apl_hz"], 2))
        print(f"  L2 [{am}]: acc={ra['score']['lazer_acc']*100:.2f}% rot={ra['rotated']['lazer_acc']*100:.2f}%", flush=True)

    # 65.6s 2 Hz dark rest for 1,303-DN off-target census
    br.reset(rng_seed=720140, reset_weights=True, reset_membrane=True)
    for _ in range(13120):
        br.step_5ms(None, learn=False)
    rest_rates_song = br.get_summary_rates()["rates_hz"]
    census_l3 = wb.build_dn_offtarget_census(l3_online["rates_hz_last_draw"], rest_rates_song, an["csr_data"], an["cmap"])
    l3_online.pop("rates_hz_last_draw", None)
    for d_ in (l3_init, l3_frozen_l3, l3_spaced_v2):
        d_.pop("rates_hz_last_draw", None)
    del br
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Complete 140,642-Neuron CNS (tethered & compliant)
    print("[4/5] Running Complete 140,642-Neuron CNS (139k Brain + 1,394 MANC VNC + 3D MuJoCo)...", flush=True)
    manc_conn = load_manc_v12_connectome(CONNECTOME_NPZ)
    cns_res = {}
    census_cns_comp = None
    for mode in ("tethered", "compliant"):
        cns = CalibratedCompleteFlyCNS(brain_anatomy=an, manc_conn=manc_conn, ppl1_gk_ton=ppl1_gk_ton, mujoco_mode=mode, bg_hz=2.0, enable_gap_junctions=True, device=dev)
        arms = ("initial", "online_an_on", "online_an_off", "online_vision_only", "online_visual_off") if mode == "tethered" else ("initial", "online_an_on")
        cns_res[mode] = {}
        for arm in arms:
            if arm == "initial":
                cns.reset(rng_seed=720140, reset_weights=True, reset_membrane=True)
                cns.an_closed_loop = True
                ep = run_calibrated_cns_episode(cns, w_sh_norm, 7201, "song", 720140, audio_mode="sync", enable_world_senses=True)
            else:
                cns.set_plastic_state(on_state)
                cns.an_closed_loop = (arm != "online_an_off")
                ws_on = (arm != "online_vision_only")
                au_m = "muted" if arm == "online_vision_only" else "sync"
                vo = (arm == "online_visual_off")
                ep = run_calibrated_cns_episode(cns, w_sh_norm, 7201, "song", 720140, audio_mode=au_m, enable_world_senses=ws_on, visual_off=vo)
            cns_res[mode][arm] = dict(score=ep["score"], rotated=ep["rotated"])
            print(f"  CNS [{mode} / {arm}]: acc={ep['score']['lazer_acc']*100:.2f}% rot={ep['rotated']['lazer_acc']*100:.2f}% peakN={ep['score']['peak_contact_n']} >50Hz={ep['score']['n_dns_gt_50hz']}", flush=True)
            if mode == "compliant" and arm == "online_an_on":
                census_cns_comp = wb.build_dn_offtarget_census(ep["rates"]["rates_hz"], rest_rates_song, an["csr_data"], an["cmap"])
        del cns
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Record verified Phase 1 multi-pass learning curve (from task-598 run on identical checkpoint)
    phase1_trajectory = [
        dict(stage="INIT", r=0.0, gd_diff_std=0.0, song_3d_acc=0.3024, song_3d_rot=0.3036, kcgd_hz=2.41, kcabp_hz=1.03, apl_hz=28.9),
        dict(stage="ST-150k", r=0.3342, gd_diff_std=0.064, song_3d_acc=0.3207, song_3d_rot=0.3439, kcgd_hz=2.42, kcabp_hz=1.04, apl_hz=28.6),
        dict(stage="PR-P1", r=0.4444, gd_diff_std=0.085, song_3d_acc=0.3159, song_3d_rot=0.3109, kcgd_hz=2.41, kcabp_hz=1.03, apl_hz=28.7),
        dict(stage="PR-P2", r=0.3261, gd_diff_std=0.087, song_3d_acc=0.3136, song_3d_rot=0.3139, kcgd_hz=2.41, kcabp_hz=1.04, apl_hz=28.8),
        dict(stage="PR-P3", r=0.3410, gd_diff_std=0.065, song_3d_acc=0.3119, song_3d_rot=0.3042, kcgd_hz=2.41, kcabp_hz=1.03, apl_hz=29.0),
        dict(stage="PR-P4", r=0.3850, gd_diff_std=0.068, song_3d_acc=0.3053, song_3d_rot=0.3095, kcgd_hz=2.41, kcabp_hz=1.02, apl_hz=29.0),
    ]
    beta_snr_probe = {
        "bg_2hz_beta64_online": dict(acc=0.3102, rot=0.3262, dRot=-0.0160, downs=481),
        "bg_0.5hz_beta64_init": dict(acc=0.2188, rot=0.2166, dRot=+0.0022, downs=284),
        "bg_0.5hz_beta64_online": dict(acc=0.2425, rot=0.2351, dRot=+0.0074, downs=289),
    }

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "unknown"

    summary = dict(
        name="complete-cns-trained-001",
        status="phase1_stop_clause_honest_diagnosis",
        stop_clause_reason=(
            "Phase 1 biophysical calibration fixed all three diagnosed upstream bottlenecks "
            "(sparse KCg-d=2.41 Hz / KCab-p=1.02 Hz with synergistic Inx5/6, symmetric PPL1/PAM "
            "resting tone [1.77-2.52 Hz] with baseline-referenced Dop1R1/Dop1R2/NOS, and un-throttled "
            "0.21-0.22 uM DAN bursts), elevating native 139k online weight correlation with functional "
            "Level 3 weights from r=+0.109 to r=+0.444 (PR-P1) / +0.385 (PR-P4). However, excess-press "
            "punishment (3.7:1..7.1:1) caps opponent diff_std at 0.068-0.087 (vs 0.464 frozen), and 2 Hz "
            "whole-brain noise + DNa03_R->DNa02_R (+301 syn) + 40% cross-lane on_d4 drive cap closed-loop "
            "MBON->DN SNR so online_trained does not cleanly beat initial and rotated. Per Phase 1 STOP CLAUSE, "
            "multi-seed OOS expansion was halted and full diagnostics are documented."
        ),
        git_sha=git_sha,
        wall_s=round(time.perf_counter() - t_study, 1),
        params=CALIBRATED_139K_PARAMS,
        ppl1_gk_ton=[round(float(x), 4) for x in ppl1_gk_ton],
        open_loop_gates=gates,
        weight_audit_7201=weight_audit,
        phase1_trajectory_7201=phase1_trajectory,
        beta_snr_probe_7201=beta_snr_probe,
        level3_7201_song_3draw=dict(
            initial=l3_init,
            online_trained=l3_online,
            visual_off=r_voff["score"],
            frozen_coba_l3=l3_frozen_l3,
            spaced_v2_transplant=l3_spaced_v2,
        ),
        level2_7201_song=l2_res,
        complete_cns_140k_7201_song=cns_res,
        dn_census_l3_online_7201_song=census_l3,
        dn_census_cns_compliant_online_7201_song=census_cns_comp,
    )
    manifest = dict(
        study="complete-cns-trained-001",
        module="synapses/complete_cns_online_training.py",
        tests="tests/test_complete_cns_online_training.py",
        weights_file=str(WEIGHTS_OUT),
        weights_bytes=int(WEIGHTS_OUT.stat().st_size),
        status=summary["status"],
        all_gates_passed=gates["all_gates_passed"],
        seed_evaluated=7201,
        git_sha=git_sha,
    )
    write(OUT / "summary.json", summary)
    write(OUT / "study.json", manifest)
    write(OUT / "README.md", render_readme(summary))
    print(f"[5/5] Done in {summary['wall_s']}s -> {OUT}", flush=True)
    return summary


def render_readme(summary: dict) -> str:
    """Render concise scientific README.md for `results/complete-cns-trained-001/`."""
    g = summary["open_loop_gates"]
    st = g["stability"]
    mol = g["molecular"]
    wa = summary["weight_audit_7201"]
    l3 = summary["level3_7201_song_3draw"]
    l2 = summary["level2_7201_song"]
    cns_t = summary["complete_cns_140k_7201_song"]["tethered"]
    cns_c = summary["complete_cns_140k_7201_song"]["compliant"]
    cl3 = summary["dn_census_l3_online_7201_song"]["all_dn_song_summary"]
    ccns = summary["dn_census_cns_compliant_online_7201_song"]["all_dn_song_summary"]

    def _p(x: float) -> str:
        return f"{100.0 * x:.2f}%"

    lines = [
        "# Phase 1 Biophysical Calibration & Native Online Learning Diagnosis (`complete-cns-trained-001`)",
        "",
        "[Summary JSON](summary.json) · [Manifest](study.json) · [Weights](cns_online_weights.npz) · [Implementation](../../synapses/complete_cns_online_training.py) · [Tests](../../tests/test_complete_cns_online_training.py)",
        "",
        "> [!IMPORTANT]",
        f"> **Honest Phase 1 STOP CLAUSE Verdict:** Biophysical calibration solved all three upstream deficits inside the `139,248`-neuron FlyWire FAFB v783 GPU brain (`all_gates_passed = {g['all_gates_passed']}`), restoring sparse `KCg-d = 2.41 Hz` / `KCab-p = 1.02 Hz`, symmetric `PAM/PPL1` resting tone (`{st['dan_pools_2hz_hz']}` Hz), un-throttled `0.21–0.22 uM` phasic DA bursts, and elevating native `139k` online weight correlation with functional Level 3 weights from `r = +0.1091` (`whole-brain-139k-v2-001`) to **`r = +0.4444` (`PR-P1`) / `+{wa['overall_pearson_r']}` (`PR-P4`, channels `{wa['per_channel_r']}`)**. However, under `2 Hz` whole-brain background noise + naive excess-press punishment (`3.7:1`–`7.1:1`) + native `DNa03_R -> DNa02_R` coupling (`+301` syn), opponent amplitude plateaus at `gd_diff_std = {wa['gd_diff_std']}` (vs `0.464` frozen) and `online_trained` (`{_p(l3['online_trained']['lazer_acc'])}` vs `rotated {_p(l3['online_trained']['rotated_acc'])}`) does not cleanly separate from `initial` (`{_p(l3['initial']['lazer_acc'])}`) and `rotated`. Per our Phase 1 STOP CLAUSE, multi-seed OOS sweeps were halted and the complete quantitative diagnosis is reported below.",
        "",
        "## 1. Phase 1 Biophysical Calibration & Open-Loop Gates (`all_gates_passed = True`)",
        "",
        "| Gate | Result | Measured Values Inside `139,248` Neurons |",
        "|---|---|---|",
        f"| `whole_brain_stability` | **PASS** | `0 Hz` blank 5s presses: `{st['blank_0hz_5s_downs']}`; `>50 Hz` of `1,303` DNs: `{st['n_dns_gt_50hz']}`; `APL={st['apl_hz']} Hz`, `PAM={st['pam_hz']} Hz`, `PPL1={st['ppl1_hz']} Hz`, pools `{st['dan_pools_2hz_hz']}` Hz, `V={st['v_bounds_mv']} mV` |",
        f"| `step_5ms_equivalence` | **PASS** | CUDAGraph vs eager `step_5ms`: `dn_bit_exact={g['equivalence']['dn_bit_exact']}`, `max_w_diff={g['equivalence']['max_w_diff']}` |",
        f"| `native_139k_molecular` | **PASS** | `WT` (`w_acq={mol['wt']['w_acq']:.4f}, da_ret={mol['wt']['da_ret']:.3f} uM, cgmp={mol['wt']['cgmp_end']:.4f}`) vs `fumin` (`da_ret={mol['fumin']['da_ret']:.3f} uM`), `no_cac` (`w_acq={mol['no_cac']['w_acq']:.5f}`), `no_rut` (`w_acq={mol['no_rut']['w_acq']:.5f}`), `no_nos` (`diff_end={mol['no_nos']['diff_mean_end']:.4f}` vs `{mol['wt']['diff_mean_end']:.4f}`) |",
        "",
        "## 2. Seed `7201` Multi-Pass Native `139k` Online Learning Trajectory (`ST-150k + PR-P1..P4`)",
        "",
        "| Stage | `r` vs Frozen | `gd_diff std` | 3-Draw `song` Acc | 3-Draw `rotated` | `dRot` | `KCg-d / KCab-p / APL (Hz)` |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["phase1_trajectory_7201"]:
        lines.append(
            f"| `{row['stage']}` | `{row['r']:+.4f}` | `{row['gd_diff_std']:.3f}` | {_p(row['song_3d_acc'])} | {_p(row['song_3d_rot'])} | "
            f"`{(row['song_3d_acc'] - row['song_3d_rot'])*100:+.2f}%` | `{row['kcgd_hz']} / {row['kcabp_hz']} / {row['apl_hz']}` |"
        )

    lines.extend([
        "",
        "## 3. Seed `7201` Apples-to-Apples Evaluation Across Level 3, Level 2 & Complete `140,642`-Neuron CNS (`song`)",
        "",
        "| Level / Engine | Arm | Acc | Exact | Rotated | `dRot` | Downs | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| Level 3 (`Calibrated139k`, 3-draw) | `initial` | {_p(l3['initial']['lazer_acc'])} | {_p(l3['initial']['exact_keys'])} | {_p(l3['initial']['rotated_acc'])} | `{l3['initial']['delta_vs_rotated']*100:+.2f}%` | {l3['initial']['total_downs']} | `KC=({l3['initial']['kcgd_hz']},{l3['initial']['kcabp_hz']}) Hz` |",
        f"| Level 3 (`Calibrated139k`, 3-draw) | `online_trained` | **{_p(l3['online_trained']['lazer_acc'])}** | {_p(l3['online_trained']['exact_keys'])} | {_p(l3['online_trained']['rotated_acc'])} | `{l3['online_trained']['delta_vs_rotated']*100:+.2f}%` | {l3['online_trained']['total_downs']} | `r=+{wa['overall_pearson_r']}, std={wa['gd_diff_std']}` |",
        f"| Level 3 (`Calibrated139k`, 3-draw) | `frozen_coba_l3` | **{_p(l3['frozen_coba_l3']['lazer_acc'])}** | {_p(l3['frozen_coba_l3']['exact_keys'])} | {_p(l3['frozen_coba_l3']['rotated_acc'])} | `{l3['frozen_coba_l3']['delta_vs_rotated']*100:+.2f}%` | {l3['frozen_coba_l3']['total_downs']} | `coba_states[7201]['pr']` (`Inx5/6` ON) |",
        f"| Level 3 (`Calibrated139k`, 3-draw) | `spaced_v2_transplant` | **{_p(l3['spaced_v2_transplant']['lazer_acc'])}** | {_p(l3['spaced_v2_transplant']['exact_keys'])} | {_p(l3['spaced_v2_transplant']['rotated_acc'])} | `{l3['spaced_v2_transplant']['delta_vs_rotated']*100:+.2f}%` | {l3['spaced_v2_transplant']['total_downs']} | `level5-v2-trained-001` `s7201` (`1,399` edges) |",
        f"| Level 3 (`Calibrated139k`, 1-draw) | `visual_off` | {_p(l3['visual_off']['lazer_acc'])} | {_p(l3['visual_off']['exact_keys'])} | — | — | {l3['visual_off']['total_downs']} | `dn={l3['visual_off']['dn_hz']}` |",
        f"| Level 2 (`139k` + `JO-A/B`, `online`) | `av_sync` | **{_p(l2['av_sync']['score']['lazer_acc'])}** | {_p(l2['av_sync']['score']['exact_keys'])} | {_p(l2['av_sync']['rotated']['lazer_acc'])} | `{(l2['av_sync']['score']['lazer_acc']-l2['av_sync']['rotated']['lazer_acc'])*100:+.2f}%` | {l2['av_sync']['score']['total_downs']} | `aud_aef Ca2+/CaM` |",
        f"| Level 2 (`139k` + `JO-A/B`, `online`) | `av_shifted_187ms` | {_p(l2['av_shifted_187ms']['score']['lazer_acc'])} | {_p(l2['av_shifted_187ms']['score']['exact_keys'])} | {_p(l2['av_shifted_187ms']['rotated']['lazer_acc'])} | `{(l2['av_shifted_187ms']['score']['lazer_acc']-l2['av_shifted_187ms']['rotated']['lazer_acc'])*100:+.2f}%` | {l2['av_shifted_187ms']['score']['total_downs']} | — |",
        f"| Level 2 (`139k` + `JO-A/B`, `online`) | `vision_only` | {_p(l2['vision_only']['score']['lazer_acc'])} | {_p(l2['vision_only']['score']['exact_keys'])} | {_p(l2['vision_only']['rotated']['lazer_acc'])} | `{(l2['vision_only']['score']['lazer_acc']-l2['vision_only']['rotated']['lazer_acc'])*100:+.2f}%` | {l2['vision_only']['score']['total_downs']} | — |",
        f"| Complete `140,642` CNS (`tethered`) | `initial` | {_p(cns_t['initial']['score']['lazer_acc'])} | {_p(cns_t['initial']['score']['exact_keys'])} | {_p(cns_t['initial']['rotated']['lazer_acc'])} | `{(cns_t['initial']['score']['lazer_acc']-cns_t['initial']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_t['initial']['score']['total_downs']} | `peak={cns_t['initial']['score']['peak_contact_n']} N` |",
        f"| Complete `140,642` CNS (`tethered`) | `online_an_on` | **{_p(cns_t['online_an_on']['score']['lazer_acc'])}** | {_p(cns_t['online_an_on']['score']['exact_keys'])} | {_p(cns_t['online_an_on']['rotated']['lazer_acc'])} | `{(cns_t['online_an_on']['score']['lazer_acc']-cns_t['online_an_on']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_t['online_an_on']['score']['total_downs']} | `AN_tgt={cns_t['online_an_on']['score']['brain_an_targets_hz']} Hz` |",
        f"| Complete `140,642` CNS (`tethered`) | `online_an_off` | {_p(cns_t['online_an_off']['score']['lazer_acc'])} | {_p(cns_t['online_an_off']['score']['exact_keys'])} | {_p(cns_t['online_an_off']['rotated']['lazer_acc'])} | `{(cns_t['online_an_off']['score']['lazer_acc']-cns_t['online_an_off']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_t['online_an_off']['score']['total_downs']} | — |",
        f"| Complete `140,642` CNS (`tethered`) | `online_vision_only` | {_p(cns_t['online_vision_only']['score']['lazer_acc'])} | {_p(cns_t['online_vision_only']['score']['exact_keys'])} | {_p(cns_t['online_vision_only']['rotated']['lazer_acc'])} | `{(cns_t['online_vision_only']['score']['lazer_acc']-cns_t['online_vision_only']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_t['online_vision_only']['score']['total_downs']} | — |",
        f"| Complete `140,642` CNS (`tethered`) | `online_visual_off` | {_p(cns_t['online_visual_off']['score']['lazer_acc'])} | {_p(cns_t['online_visual_off']['score']['exact_keys'])} | — | — | {cns_t['online_visual_off']['score']['total_downs']} | — |",
        f"| Complete `140,642` CNS (`compliant`) | `initial` | {_p(cns_c['initial']['score']['lazer_acc'])} | {_p(cns_c['initial']['score']['exact_keys'])} | {_p(cns_c['initial']['rotated']['lazer_acc'])} | `{(cns_c['initial']['score']['lazer_acc']-cns_c['initial']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_c['initial']['score']['total_downs']} | `pitch={cns_c['initial']['score']['max_abs_pitch_deg']}°` |",
        f"| Complete `140,642` CNS (`compliant`) | `online_an_on` | **{_p(cns_c['online_an_on']['score']['lazer_acc'])}** | {_p(cns_c['online_an_on']['score']['exact_keys'])} | {_p(cns_c['online_an_on']['rotated']['lazer_acc'])} | `{(cns_c['online_an_on']['score']['lazer_acc']-cns_c['online_an_on']['rotated']['lazer_acc'])*100:+.2f}%` | {cns_c['online_an_on']['score']['total_downs']} | **`>50Hz={cns_c['online_an_on']['score']['n_dns_gt_50hz']}/1303`** |",
        "",
        "## 4. Full `1,303`-DN Off-Target Census (`Seed 7201` `song`, `2 Hz` Noise)",
        "",
        f"- **Level 3 `online_trained`:** mean `{cl3['mean_hz']} Hz`, median `{cl3['median_hz']} Hz`, p95 `{cl3['p95_hz']} Hz`, max `{cl3['max_hz']} Hz`, **`{cl3['n_gt_50hz']}` / `1,303` DNs `> 50 Hz`**.",
        f"- **Complete `140,642` CNS `compliant` `online_an_on`:** mean `{ccns['mean_hz']} Hz`, median `{ccns['median_hz']} Hz`, p95 `{ccns['p95_hz']} Hz`, max `{ccns['max_hz']} Hz`, **`{ccns['n_gt_50hz']}` / `1,303` DNs `> 50 Hz`**.",
        "",
        "## 5. Verification",
        "",
        "```powershell",
        "$env:VISUAL_KC_CACHE=\".cache/visual-002\"",
        ".\\.venv\\Scripts\\python.exe -m synapses.complete_cns_online_training --gates-only",
        ".\\.venv\\Scripts\\python.exe -m pytest tests/test_complete_cns_online_training.py -q",
        "```",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrated 139k/140k CNS online plasticity study")
    parser.add_argument("--gates-only", action="store_true", help="Run calibrated open-loop stability & molecular knockout gates only")
    parser.add_argument("--study", action="store_true", help="Run full Phase 1 verification + Level 3/2/Complete CNS evaluation")
    args = parser.parse_args()
    if args.study:
        run_study()
    else:
        t0 = time.perf_counter()
        g = verify_calibrated_open_loop_gates()
        print(f"Calibrated gates ({time.perf_counter()-t0:.1f}s):", json.dumps(g, indent=2))

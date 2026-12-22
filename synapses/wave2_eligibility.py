"""Optional local tap/wait eligibility for Wave 2 molecular plasticity."""
import math

import torch

from .wave2_learning import Wave2Plasticity


class Wave2EligiblePlasticity(Wave2Plasticity):
    """Handler-style coincidence with local motor reafference.

    In global_da mode, ONLY dopamine (and its derived baseline/cGMP modulators)
    broadcasts as a 1-channel scalar across compartments, while motor efference
    copy (motor_trace, recent_tap, fired) remains strictly local per compartment
    pool. A 2-stage biomechanical alpha cascade (recent_tap -> motor_trace)
    matches physical DN-to-switch latency (~35 ms onset, ~85 ms peak, ~175 ms
    offset) so pre-reafference in-flight misses are not inverted while false
    taps and excess presses are cleanly suppressed.
    """

    def __init__(self, *args, motor_tau_ms=85.0, eligibility_tau_ms=130.0,
                 tap_suppress_tau_ms=85.0, tap_suppress_thresh=0.27,
                 tau_da_adapt_ms=35.0, **kwargs):
        super().__init__(*args, tau_da_adapt_ms=tau_da_adapt_ms, **kwargs)
        if motor_tau_ms <= 0 or eligibility_tau_ms <= 0 or tap_suppress_tau_ms <= 0:
            raise ValueError("Trace time constants must be positive")
        if not (0.0 < tap_suppress_thresh < 1.0):
            raise ValueError("tap_suppress_thresh must lie in (0, 1)")
        self.motor_tau_ms = float(motor_tau_ms)
        self.eligibility_tau_ms = float(eligibility_tau_ms)
        self.tap_suppress_tau_ms = float(tap_suppress_tau_ms)
        self.tap_suppress_thresh = float(tap_suppress_thresh)
        self.motor_q = math.exp(-self.dt_ms / self.motor_tau_ms)
        self.eligibility_q = math.exp(-self.dt_ms / self.eligibility_tau_ms)
        self.tap_suppress_q = math.exp(-self.dt_ms / self.tap_suppress_tau_ms)
        self.register_buffer("motor_trace", torch.zeros(4, device=self.kc_w.device))
        self.register_buffer("recent_tap", torch.zeros(4, device=self.kc_w.device))
        self.register_buffer("kc_eligibility", torch.zeros_like(self.kc_w))
        self.register_buffer("aud_eligibility", torch.zeros_like(self.aud_w))
        self.register_buffer("kc_camp_wait", torch.zeros_like(self.kc_w))
        self.register_buffer("aud_camp_wait", torch.zeros_like(self.aud_w))
        self.register_buffer("kc_gq_wait", torch.zeros_like(self.kc_w))
        self.register_buffer("aud_gq_wait", torch.zeros_like(self.aud_w))
        self.register_buffer("kc_wait_des", self.kc_d1des.clone())
        self.register_buffer("aud_wait_des", self.aud_d1des.clone())

    @torch.no_grad()
    def reset_eligibility_(self):
        for v in (self.motor_trace, self.recent_tap, self.kc_eligibility, self.aud_eligibility,
                  self.kc_camp_wait, self.aud_camp_wait, self.kc_gq_wait, self.aud_gq_wait):
            v.zero_()
        self.kc_wait_des.copy_(self.kc_d1des)
        self.aud_wait_des.copy_(self.aud_d1des)

    @torch.no_grad()
    def reset_state_(self, *, reset_weights=True, reset_membrane=True):
        super().reset_state_(reset_weights=reset_weights, reset_membrane=reset_membrane)
        if reset_membrane:
            self.reset_eligibility_()

    @torch.no_grad()
    def step(self, kc_spikes, audio_spikes, da_pools, kc_calcium=None, *,
             dn_spikes=None, dpm_5ht=None, aud_learn=None):
        dev = self.kc_w.device
        dtype = self.kc_w.dtype
        da = torch.as_tensor(da_pools, dtype=dtype, device=dev).reshape(-1).clamp_min(0)
        # Accept four motor counts or a 5x4 raster of spikes.
        motor = torch.zeros_like(self.motor_trace) if dn_spikes is None else (
            torch.as_tensor(dn_spikes, dtype=dtype, device=dev).reshape(-1, 4).sum(0).clamp(0, 1)
        )
        # 2-stage biomechanical alpha reafference cascade: recent_tap (command)
        # drives motor_trace (delayed reafference peaking ~85 ms, active ~35..175 ms).
        self.motor_trace.mul_(self.motor_q).add_(self.recent_tap, alpha=1.0 - self.motor_q)
        self.recent_tap.mul_(self.tap_suppress_q)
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
            # Ipsilateral motor efference copy is always local per compartment pool.
            reaff = self.motor_trace[pool]
            cmd = self.recent_tap[pool]
            fired = motor[pool]
            avoid = getattr(self, name + "_pol") < 0
            ltd_da = torch.where(avoid, pam, ppl)
            ltp_da = torch.where(avoid, ppl, pam)
            ltd_ref = torch.where(avoid, pam_ref, ppl_ref)
            ltp_ref = torch.where(avoid, ppl_ref, pam_ref)
            cgmp_ltd = torch.where(avoid, cgmp_pam, cgmp_ppl)
            cgmp_ltp = torch.where(avoid, cgmp_ppl, cgmp_pam)
            ca, cam, occ, camp, gq, des, w, w_slow, et, cw, gqw = (
                getattr(self, name + "_" + f) for f in
                ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "w_slow",
                 "eligibility", "camp_wait", "gq_wait")
            )
            if name == "kc" and kc_calcium is not None:
                ca.copy_(torch.as_tensor(kc_calcium, dtype=dtype, device=dev).reshape(-1)[pre])
            else:
                ca.mul_(q(20)).add_(s)
            # Handler 2019: occ occludes Rutabaga AC1 (camp) ONLY, never Ca2+/CaM.
            rcu = ca.square() / (ca.square() + 0.8**2)
            cam_target = rcu
            cam.copy_(torch.where(cam_target > cam, cam + (1-q(10))*(cam_target-cam),
                                  q(140)*cam + (1-q(140))*cam_target))
            rcu = cam
            # Tap eligibility latches KCs at DN onset and through the ~35 ms leg swing.
            et.mul_(self.eligibility_q)
            swing_latch = torch.maximum(fired, ((cmd - 0.65) / 0.35).clamp(0.0, 1.0))
            et.copy_(torch.maximum(et, rcu * swing_latch))
            reaff_gate = reaff >= self.tap_suppress_thresh
            reaff_f = reaff_gate.to(dtype)
            reaff_norm = (reaff / 0.368).clamp(max=1.0)
            zt = et * reaff_norm * reaff_f
            # Sensory activity outside the reafference window supplies wait trace zw.
            zw = rcu * (1.0 - reaff_f)
            # Concentration-space GRK/arrestin phasic Dop1R1 desensitization
            # stays unsaturated from 15 nM rest up through >4 uM dense spillover.
            ph_ltd = (ltd_da - torch.maximum(des, ltd_ref)).clamp_min(0.0)
            gs = ph_ltd.square() / (ph_ltd.square() + 0.1**2)
            des.mul_(q(35)).add_(ltd_da, alpha=1.0 - q(35))
            # Avoid MBONs learn from hits and waits with opposite DA polarity.
            wait_da = torch.where(avoid, ppl, torch.zeros_like(ppl))
            wait_ph = (wait_da - torch.maximum(getattr(self, name + "_wait_des"), ppl_ref)).clamp_min(0.0)
            wait_gs = wait_ph.square() / (wait_ph.square() + 0.1**2)
            wait_des = getattr(self, name + "_wait_des")
            wait_des.mul_(q(35)).add_(wait_da, alpha=1.0 - q(35))
            # Handler 2019 backward-pairing occlusion when LTD DA precedes KC+reafference pairing.
            # Fast rise (q(2)) + cooperative AC1 block (1-occ)^2 strongly blocks in-flight backward
            # pulses (~35 ms) while q(150) clears cleanly between notes during dense 10 NPS play.
            pair_ready = cam * reaff_f
            occ_target = (3.5 * gs * (1.0 - pair_ready).clamp_min(0.0)).clamp(max=1.0)
            occ.copy_(torch.where(occ_target > occ, occ + (1.0 - q(2))*(occ_target - occ), q(150)*occ))
            # Pure-Bio Handler probe uses k_rut=1.5, tau_camp=350 ms
            # and theta_pka=0.0025 (level5_pure_bio_v2.py).
            occ_free = (1.0 - occ).clamp_min(0.0).square()
            camp.copy_(q(350)*camp + (1.0 - q(350))*1.5*gs*occ_free*zt)
            cw.copy_(q(350)*cw + (1.0 - q(350))*1.5*wait_gs*zw)
            # Concentration-space phasic Dop1R2 prevents stale dDAT tail & spillover saturation.
            ph_ltp = (ltp_da - ltp_ref).clamp_min(0.0)
            d2 = ph_ltp / (ph_ltp + 0.0567)
            q2 = torch.where(d2 > gq, q(60), q(250))
            gq.copy_(q2*gq + (1.0 - q2)*d2)
            ph_wait_ppl = (ppl - ppl_ref).clamp_min(0.0)
            wait_d2 = torch.where(avoid, torch.zeros_like(ppl), ph_wait_ppl / (ph_wait_ppl + 0.0567))
            qw = torch.where(wait_d2 > gqw, q(60), q(250))
            gqw.copy_(qw*gqw + (1.0 - qw)*wait_d2)
            rate, rate_ltp = (15.0, 6.2) if self.mode == "global_da" else (12.0, 5.4)
            w_soft = (w - self.w_min_soft).clamp_min(0.0) / self.w_max
            ltd = -rate * ((camp-0.0025).clamp_min(0) + (cw-0.0025).clamp_min(0)) * w_soft * dt
            ltp = rate_ltp * (
                (gq - 0.03).clamp_min(0.0) * zt * (d2 > 0.02).to(dtype)
                + (gqw - 0.03).clamp_min(0.0) * zw * (wait_d2 > 0.02).to(dtype)
            ) * (self.w_max - w) / self.w_max * dt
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
        self.recent_tap.copy_(torch.maximum(self.recent_tap, motor))

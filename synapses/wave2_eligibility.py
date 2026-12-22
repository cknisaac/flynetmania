"""Optional local tap/wait eligibility for Wave 2 molecular plasticity."""
import math

import torch

from .wave2_learning import Wave2Plasticity


class Wave2EligiblePlasticity(Wave2Plasticity):
    """Handler-style coincidence with recent motor activity.

    Global mode shares one motor trace across all edges. Compartment mode
    uses the corresponding motor pool. No target or judgment enters here.
    """

    def __init__(self, *args, motor_tau_ms=30.0, eligibility_tau_ms=30.0, **kwargs):
        super().__init__(*args, **kwargs)
        if motor_tau_ms <= 0 or eligibility_tau_ms <= 0:
            raise ValueError("Trace time constants must be positive")
        self.motor_q = math.exp(-self.dt_ms / motor_tau_ms)
        self.eligibility_q = math.exp(-self.dt_ms / eligibility_tau_ms)
        self.register_buffer("motor_trace", torch.zeros(4, device=self.kc_w.device))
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
        for v in (self.motor_trace, self.kc_eligibility, self.aud_eligibility,
                  self.kc_camp_wait, self.aud_camp_wait, self.kc_gq_wait, self.aud_gq_wait):
            v.zero_()
        self.kc_wait_des.copy_(self.kc_d1des)
        self.aud_wait_des.copy_(self.aud_d1des)

    @torch.no_grad()
    def step(self, kc_spikes, audio_spikes, da_pools, kc_calcium=None, *, dn_spikes=None):
        dev = self.kc_w.device
        da = torch.as_tensor(da_pools, dtype=self.kc_w.dtype, device=dev).reshape(-1).clamp_min(0)
        # Accept four motor counts or a 5x4 raster of spikes.
        motor = torch.zeros_like(self.motor_trace) if dn_spikes is None else (
            torch.as_tensor(dn_spikes, dtype=self.kc_w.dtype, device=dev).reshape(-1, 4).sum(0).clamp(0, 1)
        )
        self.motor_trace.mul_(self.motor_q)
        dt = self.dt_ms / 1000.0
        q = lambda tau: math.exp(-self.dt_ms / tau)
        for name, spikes in (("kc", kc_spikes), ("aud", audio_spikes)):
            pre, pool = getattr(self, name + "_pre"), getattr(self, name + "_pool")
            if not pre.numel():
                continue
            s = torch.as_tensor(spikes, dtype=self.kc_w.dtype, device=dev).reshape(-1)[pre]
            if da.numel() == 1:
                pam = ppl = da[0].expand_as(s)
            elif self.mode == "global_da":
                pam = da[:4].mean().expand_as(s)
                ppl = da[4:8].mean().expand_as(s)
            else:
                pam, ppl = da[pool], da[4 + pool]
            if self.mode == "global_da":
                recent = self.motor_trace.max().expand_as(s)
                fired = motor.max().expand_as(s)
            else:
                recent, fired = self.motor_trace[pool], motor[pool]
            avoid = getattr(self, name + "_pol") < 0
            ltd_da = torch.where(avoid, pam, ppl)
            ltp_da = torch.where(avoid, ppl, pam)
            ca, cam, occ, camp, gq, des, w, mb, et, cw, gqw = (
                getattr(self, name + "_" + f) for f in
                ("ca", "cam", "occ", "camp", "gq", "d1des", "w", "machrb",
                 "eligibility", "camp_wait", "gq_wait")
            )
            if name == "kc" and kc_calcium is not None:
                ca.copy_(torch.as_tensor(kc_calcium, device=dev).reshape(-1)[pre])
            else:
                ca.mul_(q(20)).add_(s)
            rcu = ca.square() / (ca.square() + 0.8**2)
            cam_target = rcu
            cam.copy_(torch.where(cam_target > cam, cam + (1-q(10))*(cam_target-cam),
                                  q(140)*cam + (1-q(140))*cam_target))
            rcu = cam
            et.mul_(self.eligibility_q)
            et.copy_(torch.where(fired > 0, rcu, et))
            zk = et - recent * rcu
            zt = torch.maximum(zk.clamp_min(0), et * torch.maximum(recent, fired))
            # Sensory activity without a recent motor event supplies a wait
            # trace even before the first play spike in an episode.
            zw = rcu * (recent < 0.1) * (1-fired)
            d1 = ltd_da.square() / (ltd_da.square() + 0.1**2)
            base_d1 = self.baseline_da**2 / (self.baseline_da**2 + 0.1**2)
            gs = (d1 - 0.92 * des - 0.08 * base_d1).clamp_min(0)
            des.mul_(q(90)).add_(d1, alpha=1-q(90))
            # Avoid MBONs learn from hits and waits with opposite DA polarity.
            wait_da = torch.where(avoid, ppl, torch.zeros_like(ppl))
            wait_d1 = wait_da.square() / (wait_da.square() + 0.1**2)
            wait_des = getattr(self, name + "_wait_des")
            wait_gs = (wait_d1 - 0.92 * wait_des - 0.08 * base_d1).clamp_min(0)
            wait_des.mul_(q(90)).add_(wait_d1, alpha=1-q(90))
            phase_gs = torch.maximum(gs, wait_gs)
            occ_target = (3.5 * phase_gs * (1-cam).clamp_min(0)).clamp(max=1)
            occ.copy_(torch.where(occ_target > occ, occ + (1-q(20))*(occ_target-occ), q(400)*occ))
            # Pure-Bio Handler probe uses k_rut=1.5, tau_camp=350 ms
            # and theta_pka=0.0025 (level5_pure_bio_v2.py).
            camp.copy_(q(350)*camp + (1-q(350))*1.5*gs*(1-occ)*zt)
            cw.copy_(q(350)*cw + (1-q(350))*1.5*wait_gs*(1-occ)*zw)
            d2 = ltp_da / (ltp_da + 0.0567)
            q2 = torch.where(d2 > gq, q(250), q(3500))
            gq.copy_(q2*gq + (1-q2)*d2)
            wait_d2 = torch.where(avoid, torch.zeros_like(ppl), ppl / (ppl + 0.0567))
            qw = torch.where(wait_d2 > gqw, q(250), q(3500))
            gqw.copy_(qw*gqw + (1-qw)*wait_d2)
            base_gq = self.baseline_da / (self.baseline_da + 0.0567)
            rate, rate_ltp = (180.0, 1.2) if self.mode == "global_da" else (120.0, 0.25)
            ltd = -rate * ((camp-0.0025).clamp_min(0) + (cw-0.0025).clamp_min(0)) * w / self.w_max * dt
            ltp = rate_ltp * ((gq-base_gq-0.03).clamp_min(0) * zt +
                              (gqw-base_gq-0.03).clamp_min(0) * zw *
                              (wait_d2 > base_gq)) * (self.w_max-w) / self.w_max * dt
            w.add_(ltd + ltp).clamp_(0, self.w_max)
            if name == "kc":
                mb.mul_(q(150)).add_(s, alpha=1-q(150))
        self.motor_trace.copy_(torch.maximum(self.motor_trace, motor))

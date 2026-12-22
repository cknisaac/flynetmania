"""Optional motor eligibility for native Wave 2 experiments."""
import torch

from .wave2_eligibility import Wave2EligiblePlasticity
from .wave2_learning import Wave2Brain


class MotorEligibleBrain(Wave2Brain):
    rule = Wave2EligiblePlasticity

    @torch.no_grad()
    def _update_plasticity_5ms(self):
        self.wave2.step(
            self.buf_kc_sp_5ms, self.buf_aud_sp_5ms, self.c_da, self.ca_kc,
            dn_spikes=self.buf_dn_out, dpm_5ht=self.dpm_5ht, aud_learn=self._aud_active_gpu,
        )
        self.da_base.copy_(self.wave2.da_base)
        self.cgmp_pool.copy_(self.wave2.cgmp)
        self._apply_plastic_weights_to_csr()

    def reset(self, *, rng_seed=None, reset_weights=True, reset_membrane=True):
        super().reset(rng_seed=rng_seed, reset_weights=reset_weights, reset_membrane=reset_membrane)

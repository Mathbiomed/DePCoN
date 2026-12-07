"""Predictor-corrector network shared by all benchmark systems.

The coarsest-scale estimate p_{tau_N} (``p0``) is a trainable parameter.
The predictor g_theta (d_p -> 64 -> 32 -> 16 -> d_p, ReLU) propagates it
along the smoothing hierarchy with a scale-dependent residual update

    p_{tau_{n-1}} = p_{tau_n} + (tau_n - tau_{n-1}) g_theta(p_{tau_n}),

optionally followed by an absolute value to keep the parameters positive.
Subclasses implement ``vector_field``, the right-hand side of the
tau-dependent system used by the corrector (Neural ODE) stage.
"""

import numpy as np
import torch
from torch import nn


def sample_initial_guess(true_params, init_range, device="cpu", bound_dtype=torch.float32):
    """Sample p_{tau_N} uniformly from [lower * p_o, upper * p_o] with NumPy's RNG.

    ``bound_dtype`` is the precision in which the bounds are formed; it is kept
    per system so that seeded initial guesses match the original experiments.
    """
    real_params = torch.tensor(np.asarray(true_params).tolist(), dtype=bound_dtype, device=device)
    lower_lim, upper_lim = init_range
    inits = np.random.uniform(
        low=(real_params * lower_lim).detach().cpu().numpy(),
        high=(real_params * upper_lim).detach().cpu().numpy(),
    )
    return torch.from_numpy(inits).to(device=device, dtype=torch.float32)


class PredictorCorrector(nn.Module):
    def __init__(self, init_params, signals, abs_residual=True):
        super().__init__()
        d_p = len(init_params)
        self.p0 = nn.Parameter(init_params.clone())
        self.p_net = nn.Sequential(
            nn.Linear(d_p, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, d_p),
        )
        self.abs_residual = abs_residual
        self.signals = signals          # {tau: smoothed input}, ordered coarse -> fine (tau = 0 last).
        self.taus = list(signals.keys())
        self.p_tau = {}

    def param_init(self):
        """Predictor: generate {p_tau} recursively from the coarsest to the finest scale."""
        for l in range(len(self.taus)):
            if l == 0:
                self.p_tau[self.taus[l]] = self.p0
            else:
                dtau = self.taus[l - 1] - self.taus[l]
                prev = self.p_tau[self.taus[l - 1]]
                update = prev + dtau * self.p_net(prev)
                self.p_tau[self.taus[l]] = torch.abs(update) if self.abs_residual else update

    def log_param(self):
        """Return the current estimates at every scale as NumPy arrays (coarse -> fine)."""
        self.param_init()
        return [self.p_tau[tau].clone().detach().cpu().numpy().copy().reshape(-1)
                for tau in self.taus]

    def forward(self, t, state, t_col, tau):
        """Corrector: right-hand side of the tau-dependent system with p = p_tau."""
        self.param_init()
        params = self.p_tau[tau].view(-1)
        return self.vector_field(t, state, t_col, tau, params)

    def vector_field(self, t, state, t_col, tau, params):
        raise NotImplementedError

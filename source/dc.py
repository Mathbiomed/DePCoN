"""Non-ideal switched DC buck converter (DC).

State y = (i_L, v_c); estimated parameters (code order) p = (r1, r2, Vg, vfd).
The switching signal S(t) in {0, 1} follows a random two-state Markov sequence.
"""

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from scipy.interpolate import interp1d

from .model import PredictorCorrector, sample_initial_guess
from .smoothing import compute_K, heat_diffusion_convolve, TorchInterp1d
from .utils import coefficient_of_variation, mape, rk4_solve, sample_observations

# ----------------------------------------------------------------------------
# Model definition
# ----------------------------------------------------------------------------
T = 0.1
Vg, rg, rL, ron, rd, rc, vfd = 12.0, 0.03, 0.24, 0.05, 0.03, 0.1, 0.5
L, C, R = 489e-6, 100e-6, 10.0

L_rec = 1 / L
C_rec = 1 / C

r1 = rg + ron + rL
r2 = rL + rd
r3 = R / (R + rc)
r4 = 1 / (R + rc)
TRUE_PARAMS = np.array((r1, r2, Vg, vfd))
PARAM_NAMES = ("r1", "r2", "Vg", "vfd")
OBS_COLUMNS = ("y1", "y2")
N_OBS = 100
TRUE_GRID = 100000
Y0 = np.array([0, 0])


def trans_matrix(y_prev, threshold, prob):
    """Two-state Markov switching: change state with probability ``prob``."""
    if y_prev == 1:
        y = 1 if threshold > prob else 0
    else:
        y = 0 if threshold > prob else 1
    return y


def build_input(device="cpu"):
    """Randomly switched input (data seed 0)."""
    rng = np.random.RandomState(0)
    n_switch = 5000
    switch_t = np.linspace(-1, T + .1, n_switch)
    thr = rng.uniform(0, 1, size=n_switch)
    switch_y = np.zeros_like(switch_t)
    for k in range(len(switch_y) - 1):
        switch_y[k + 1] = trans_matrix(switch_y[k], thr[k], prob=0.01)
    t = torch.linspace(0, switch_t.max(), n_switch).to(device)
    S = torch.from_numpy(switch_y).to(device)
    return t, S


def system(t, state, h):
    x, y = state
    dx_on = (Vg - r1 * x - y) / L
    dx_off = (-y - vfd - r2 * x) / L
    dx = h(t) * dx_on + (1 - h(t)) * dx_off
    dy = (R / (C * (R + rc))) * x - (1 / (C * (R + rc))) * y
    return np.array([dx, dy], dtype=float)


def generate_data():
    t, S = build_input()
    h = interp1d(t.numpy(), S.numpy())
    true_t = np.linspace(0, T, TRUE_GRID)
    true_data = rk4_solve(lambda t, y: system(t, y, h), true_t, Y0)
    exp_t, exp_data = sample_observations(true_t, true_data, N_OBS)
    return pd.DataFrame({"t": exp_t, "y1": exp_data[:, 0], "y2": exp_data[:, 1]})


# ----------------------------------------------------------------------------
# DePCoN components
# ----------------------------------------------------------------------------
def build_signals(cfg, device="cpu"):
    """Smoothed inputs {S_tau}: tau = 10**(-linspace(a, b, m))[1:], followed by tau = 0."""
    t, S = build_input(device)
    dt = t[1] - t[0]
    taus = 10**(-(torch.linspace(*cfg["tau_exponents"]).to(device)))[1:]
    signals = {}
    for tau in taus:
        K = compute_K(tau, dt, c=cfg["kernel_c"])
        signals[tau] = TorchInterp1d(t, heat_diffusion_convolve(S, dt, tau, K=K))
    signals[torch.Tensor([0]).to(device).reshape(-1)] = TorchInterp1d(t, S)
    return signals


class DCDePCoN(PredictorCorrector):
    def __init__(self, signals, init_range, device="cpu"):
        inits = sample_initial_guess(TRUE_PARAMS, init_range, device, bound_dtype=torch.float64)
        super().__init__(inits, signals, abs_residual=True)

    def vector_field(self, t, state, t_col, tau, params):
        r1, r2, Vg, vfd = params
        S = self.signals[tau]
        x = state[..., 0]
        y = state[..., 1]
        sol = torch.zeros_like(state)
        t_in = (t_col + t).to(device=state.device, dtype=state.dtype)

        dx_on = (Vg - r1 * x - y) * L_rec
        dx_off = (-y - vfd - r2 * x) * L_rec
        sol[..., 0] = S(t_in) * dx_on + (1.0 - S(t_in)) * dx_off
        sol[..., 1] = C_rec * r3 * x - C_rec * r4 * y
        return sol


def train(model, obs_data, cfg, max_epochs, log_report, device="cpu"):
    from torchdiffeq import odeint as torch_odeint

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_f = nn.L1Loss()
    t_span = torch.linspace(*obs_data[0, -2:].tolist(), steps=cfg["step_size"]).to(device)
    t_col = obs_data[:, 4]
    y_data = obs_data[:, [0, 1]]
    param_list, losses = [], []
    stop_reason = "max_epochs"
    start = time.time()
    for j in range(max_epochs):
        model.param_init()
        loss = 0
        optimizer.zero_grad()
        for tau in model.taus:
            sol = torch_odeint(lambda t, y: model.forward(t, y, t_col, tau),
                               y_data, t_span, method="rk4")[-1]
            loss_tmp = loss_f(sol, obs_data[:, 2:4])
            loss += loss_tmp
            if tau == model.taus[-1]:
                losses.append(loss_tmp.item())
        loss.backward(retain_graph=True)
        optimizer.step()
        if j % log_report == 0:
            print(f"epoch={j}, loss={losses[-1]:.9f}")
            print(model.log_param()[-1])
            param_list.append(model.log_param())
        # Loss-gated CV criterion (the history may be shorter than ten logs).
        if losses[-1] < cfg["loss_threshold"]:
            cv = coefficient_of_variation(param_list)
            print(cv)
            if int(np.sum(cv < cfg["cv_threshold"])) == np.array(param_list).shape[-1]:
                stop_reason = "CV threshold"
                break
        if math.isnan(loss.item()):
            stop_reason = "NaN loss"
            break
    elapsed = time.time() - start
    estimated = model.log_param()[-1]
    return {"epoch": j + 1, "time": elapsed, "stop_reason": stop_reason,
            "estimated": estimated, "mape": mape(estimated, TRUE_PARAMS),
            "loss_history": losses, "param_history": param_list}

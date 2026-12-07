"""Circadian pacemaker (CP) model driven by measured wearable light input.

State y = (y1, y2); estimated parameters (code order) p = (G, gamma, tau_c, k).
The photic drive B(t) depends on the light input S(t), which switches abruptly
(e.g. at sleep/wake transitions).
"""

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from scipy.integrate import odeint
from scipy.interpolate import interp1d

from .model import PredictorCorrector, sample_initial_guess
from .smoothing import heat_diffusion_convolve, TorchInterp1d
from .utils import coefficient_of_variation, mape, sample_observations

# ----------------------------------------------------------------------------
# Model definition
# ----------------------------------------------------------------------------
TRUE_PARAMS = np.array([20, 0.23, 24, 0.55])
PARAM_NAMES = ("G", "gamma", "tau_c", "k")
OBS_COLUMNS = ("y1", "y2")
T = 144                 # Simulation window (hours).
N_OBS = 80
WARMUP_GRID = 10_000
TRUE_GRID = 20_000
Y0 = np.array([1, 1])

# Fixed model parameters.
kappa_inv = np.pi / 12
f = 0.99669
alpha_0 = 0.16
I_0 = 9500
b = 0.4
p = 0.6
n = 0


def load_light_data(path):
    """Return the minute-level time grid (hours) and the transformed photic input."""
    data = pd.read_csv(path).copy()
    data.loc[data["SleepStatus"] == "Sleep", "light"] = 0
    data["timespan"] = np.linspace(0, len(data) - 1, len(data)) / 60
    data["light"] = np.clip(data["light"], a_min=None, a_max=5000)
    data["light"] = data["light"].fillna(0)

    switch_t = data["timespan"].values
    switch_I_p = (250 * data["light"].values / I_0) ** p
    return switch_t, switch_I_p


def cp_rhs(y1, y2, params, signal):
    """CP vector field for NumPy or PyTorch inputs."""
    G, gamma, tau_c, k = params
    B = G * alpha_0 * (1 - n) * (1 - b * y1) * (1 - b * y2) * signal
    dy1 = kappa_inv * (gamma * (y1 - 4 * (y1**3) / 3)
                       - y2 * (((24 / (f * tau_c))**2) + k * B))
    dy2 = kappa_inv * (y1 + B)
    return dy1, dy2


def generate_data(light_path):
    """Integrate the true system and sample 80 noise-free observations."""
    switch_t, switch_I_p = load_light_data(light_path)
    h = interp1d(switch_t, switch_I_p)

    def sleep(xs, t, params):
        y1, y2 = xs
        return list(cp_rhs(y1, y2, params, h(t)))

    # Warm-up over [0, T] from (1, 1), then restart the same window from the final state.
    t_intrain = np.linspace(0, T, WARMUP_GRID)
    intrain_data = odeint(sleep, Y0, t_intrain, args=(TRUE_PARAMS,))
    true_t = np.linspace(0, T, TRUE_GRID)
    true_data = odeint(sleep, intrain_data[-1], true_t, args=(TRUE_PARAMS,))

    exp_t, exp_data = sample_observations(true_t, true_data, N_OBS)
    return pd.DataFrame({"t": exp_t, "y1": exp_data[:, 0], "y2": exp_data[:, 1]})


# ----------------------------------------------------------------------------
# DePCoN components
# ----------------------------------------------------------------------------
def build_signals(cfg, device="cpu"):
    """Smoothed inputs {S_tau}: tau = 1e-1, ..., 10^-n_scales, followed by tau = 0."""
    switch_t, switch_I_p = load_light_data(cfg["light_path"])
    t_light = torch.tensor(switch_t, dtype=torch.float32, device=device)
    S_light = torch.tensor(switch_I_p, dtype=torch.float32, device=device)
    dt = t_light[1] - t_light[0]
    taus = [torch.Tensor([1 * 10**(-l - 1)]).to(device)[0] for l in range(cfg["n_scales"])]
    signals = {}
    for tau in taus:
        signals[tau] = TorchInterp1d(
            t_light, heat_diffusion_convolve(S_light, dt, tau, K=cfg["kernel_radius"])
        )
    signals[torch.Tensor([0]).to(device).reshape(-1)] = TorchInterp1d(t_light, S_light)
    return signals


class CPDePCoN(PredictorCorrector):
    def __init__(self, signals, init_range, device="cpu"):
        inits = sample_initial_guess(TRUE_PARAMS, init_range, device, bound_dtype=torch.float32)
        super().__init__(inits, signals, abs_residual=True)
        self.device = device

    def vector_field(self, t, y, t_col, tau, params):
        S = self.signals[tau]
        y1, y2 = y[..., 0], y[..., 1]
        sol = torch.zeros_like(y)
        t_in = torch.as_tensor(t_col + t, dtype=torch.float32, device=self.device)
        dy1, dy2 = cp_rhs(y1, y2, params, S(t_in))
        sol[..., 0] = dy1
        sol[..., 1] = dy2
        return sol


def train(model, obs_data, cfg, max_epochs, log_report, device="cpu"):
    """Jointly train p_{tau_N} and the predictor with the multi-scale corrector loss."""
    from torchdiffeq import odeint as torch_odeint

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_f = nn.MSELoss()
    t_span = torch.linspace(*obs_data[0, -2:].tolist(), steps=cfg["step_size"]).to(device)
    t_col = obs_data[:, 4]
    y_data = obs_data[:, [0, 1]]
    param_list, losses = [], []
    stop_reason = "max_epochs"
    start = time.time()

    for j in range(max_epochs):
        optimizer.zero_grad()
        loss = 0
        model.param_init()

        # Corrector: sum the trajectory loss across all smoothing scales.
        for tau in model.taus:
            sol = torch_odeint(
                lambda t, y: model.forward(t, y, t_col, tau),
                y_data, t_span, method="rk4", rtol=1e-6, atol=1e-9
            )[-1]
            loss_tmp = loss_f(sol, obs_data[:, 2:4])
            loss += loss_tmp
            if tau == model.taus[-1]:
                losses.append(loss_tmp.item())

        loss.backward(retain_graph=True)
        optimizer.step()

        if j % log_report == 0:
            print(f"epoch={j}, loss={losses[-1]:.9f}")
            params_at_scales = model.log_param()
            print(params_at_scales[-1])
            param_list.append(params_at_scales)

        # Stopping rule: CV over the last ten logged estimates at tau = 0.
        if j > cfg["cv_min_epoch"]:
            cv = coefficient_of_variation(param_list)
            if int(np.sum(cv < cfg["cv_threshold"])) == len(PARAM_NAMES):
                stop_reason = "CV threshold"
                print(model.log_param()[-1])
                break

        if math.isnan(loss.item()):
            stop_reason = "NaN loss"
            print("loss error | NaN")
            print(model.log_param()[-1])
            break

    elapsed = time.time() - start
    estimated = model.log_param()[-1]
    return {"epoch": j + 1, "time": elapsed, "stop_reason": stop_reason,
            "estimated": estimated, "mape": mape(estimated, TRUE_PARAMS),
            "loss_history": losses, "param_history": param_list}

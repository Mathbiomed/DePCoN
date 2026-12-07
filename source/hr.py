"""Memristive Hindmarsh-Rose (HR) neuron with a bipolar square-wave stimulus.

State (x, y, phi); only the membrane potential x is observed.
Estimated parameters (code order) p = (a, b, A, k0). Besides the discontinuous
input S(t) = sgn(sin(4 pi t)), the phi-dynamics contain sign terms, so the
vector field itself is non-smooth.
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
T = 3
a, b, c, d, A, k0, alpha, beta = 1, 3, 1, 5, 0.6, 0.9, 0.01, 0.1
TRUE_PARAMS = np.array([a, b, A, k0])
PARAM_NAMES = ("a", "b", "A", "k0")
OBS_COLUMNS = ("x", "y", "phi")     # y and phi are reference values; training uses x only.
N_OBS = 30
TRUE_GRID = 300000
Y0 = np.array([1, 1, 1])


def h(t):
    """Discontinuous bipolar stimulus."""
    return np.sign(np.sin(2 * np.pi * 2 * t))


def build_input():
    t = np.linspace(0, int(T), 10000)
    return t, h(t)


def system(t, state):
    """True HR system driven by the unsmoothed input (used for data generation)."""
    x, y, phi = state
    dx = y - a * (x**3) + b * (x**2) + A * h(t) - k0 * x * phi
    dy = c - d * (x**2) - y
    dphi = alpha * (np.sign(phi + 1) + np.sign(phi - 1) - phi) + beta * x
    return np.array([dx, dy, dphi], dtype=float)


def train_system(t, state, a, b, A, k0, smoothed_signal):
    """HR system with given parameters and input (used to reconstruct latent states)."""
    x, y, phi = state
    dx = y - a * (x**3) + b * (x**2) + A * smoothed_signal(t) - k0 * x * phi
    dy = c - d * (x**2) - y
    dphi = alpha * (np.sign(phi + 1) + np.sign(phi - 1) - phi) + beta * x
    return np.array([dx, dy, dphi], dtype=float)


def generate_data():
    true_t = np.linspace(0, T, TRUE_GRID)
    true_data = rk4_solve(system, true_t, Y0)
    exp_t, exp_data = sample_observations(true_t, true_data, N_OBS)
    return pd.DataFrame({"t": exp_t, "x": exp_data[:, 0], "y": exp_data[:, 1], "phi": exp_data[:, 2]})


# ----------------------------------------------------------------------------
# DePCoN components
# ----------------------------------------------------------------------------
def build_signals(cfg, device="cpu"):
    """Smoothed inputs {S_tau}: tau = 1, 1e-1, ..., followed by tau = 0.

    Returns torch interpolants (for the Neural ODE) and SciPy interpolants
    (for latent-state reconstruction). The input is smoothed as K_tau * (S - 1) + 1.
    """
    t, raw_signal = build_input()
    t_tensor = torch.tensor(t, dtype=torch.float64, device=device)
    S_tensor = torch.tensor(raw_signal, dtype=torch.float64, device=device)
    taus = [torch.Tensor([10**(-l)]).to(device)[0] for l in range(cfg["n_scales"])]
    dt = t[1] - t[0]
    signals, signals_np = {}, {}
    for tau in taus:
        K = compute_K(tau, dt, c=cfg["kernel_c"])
        smoothed = heat_diffusion_convolve(S_tensor - 1, dt, tau, K=K) + 1
        signals[tau] = TorchInterp1d(t_tensor, smoothed)
        signals_np[tau] = interp1d(t_tensor.numpy(), smoothed.numpy())
    tau0 = torch.Tensor([0]).to(device).reshape(-1)
    signals[tau0] = TorchInterp1d(t_tensor, S_tensor)
    signals_np[tau0] = interp1d(t_tensor.numpy(), S_tensor.numpy())
    return signals, signals_np


class HRDePCoN(PredictorCorrector):
    def __init__(self, signals, init_range, device="cpu"):
        inits = sample_initial_guess(TRUE_PARAMS, init_range, device, bound_dtype=torch.float64)
        super().__init__(inits, signals, abs_residual=False)

    def vector_field(self, t, state, t_col, tau, params):
        a_e, b_e, A_e, k0_e = params
        x = state[..., 0]
        y = state[..., 1]
        phi = state[..., 2]
        sol = torch.zeros_like(state)
        t_in = (t_col + t).to(device=state.device, dtype=state.dtype)

        sol[..., 0] = y - a_e * (x**3) + b_e * (x**2) + A_e * self.signals[tau](t_in) - k0_e * x * phi
        sol[..., 1] = c - d * (x**2) - y
        sol[..., 2] = alpha * (torch.sign(phi + 1) + torch.sign(phi - 1) - phi) + beta * x
        return sol


def train(model, obs_data, signals_np, cfg, max_epochs, log_report, device="cpu"):
    from torchdiffeq import odeint as torch_odeint

    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_f = nn.L1Loss()
    t_span = torch.linspace(*obs_data[0, -2:].tolist(), steps=cfg["step_size"]).to(device)
    t_col = obs_data[:, -2]
    train_data = obs_data.clone()
    train_data[1:, [1, 2, 4, 5]] = 0
    train_grid = cfg["latent_grid"]
    train_true_t = np.linspace(0, T, train_grid)
    obs_idx = [int(train_grid / N_OBS) * i for i in range(N_OBS)]
    param_list, losses = [], []
    stop_reason = "max_epochs"
    start = time.time()
    for j in range(max_epochs):
        optimizer.zero_grad()
        loss = 0
        model.param_init()
        for tau in model.taus:
            # Reconstruct the unobserved states (y, phi) with the current finest-scale
            # estimates; the reconstructed states are detached initial conditions.
            train_params = model.log_param()[-1]
            train_exp_data = rk4_solve(train_system, train_true_t, Y0, *train_params, signals_np[tau])
            train_exp_data = train_exp_data[obs_idx]
            train_exp_data = torch.tensor(train_exp_data, dtype=train_data.dtype, device=train_data.device)
            train_data[:, [1, 2]] = train_exp_data[:-1, [1, 2]]
            y_data = train_data[:, :3].detach().clone()
            sol = torch_odeint(lambda t, y: model.forward(t, y, t_col, tau),
                               y_data, t_span, method="rk4")[-1]
            loss_tmp = loss_f(sol[..., 0], obs_data[:, 3])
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

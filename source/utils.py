"""Utilities shared by the data-generation and training scripts."""

import random

import numpy as np
import pandas as pd
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rk4_step(f, t, y, dt, *params):
    k1 = np.asarray(f(t, y, *params))
    k2 = np.asarray(f(t + 0.5 * dt, y + 0.5 * dt * k1, *params))
    k3 = np.asarray(f(t + 0.5 * dt, y + 0.5 * dt * k2, *params))
    k4 = np.asarray(f(t + dt, y + dt * k3, *params))
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_solve(f, t_grid, y0, *params):
    """Classical fixed-step RK4 on ``t_grid`` (NumPy), used to generate synthetic data."""
    t_grid = np.asarray(t_grid)
    y = np.asarray(y0, dtype=float)
    Y = np.zeros((len(t_grid), y.size), dtype=float)
    Y[0] = y
    for i in range(len(t_grid) - 1):
        t = t_grid[i]
        dt = t_grid[i + 1] - t_grid[i]
        y = rk4_step(f, t, y, dt, *params)
        Y[i + 1] = y
    return Y


def sample_observations(true_t, true_data, n_obs):
    """Original index-based sampling: every (len/n_obs)-th grid point (last point < T)."""
    n_grid = len(true_t)
    indices = [int(n_grid / n_obs) * j for j in range(n_obs)]
    return true_t[indices], true_data[indices]


def load_observation_pairs(path, columns, device="cpu"):
    """Build consecutive observation pairs [y(t_i), y(t_{i+1}), t_i, t_{i+1}]."""
    data = pd.read_csv(path, float_precision="round_trip")
    exp_t = data["t"].to_numpy()
    exp_data = data[list(columns)].to_numpy()
    obs_data = np.concatenate([
        exp_data[:-1, :], exp_data[1:, :],
        exp_t[:-1].reshape(-1, 1), exp_t[1:].reshape(-1, 1),
    ], axis=1)
    return torch.FloatTensor(obs_data).to(device)


def coefficient_of_variation(param_list, window=10):
    """CV of the finest-scale estimate over the last ``window`` logged values."""
    param_np = np.array(param_list)[:, -1, :]
    return param_np[-window:, :].std(axis=0) / param_np[-window:, :].mean(axis=0)


def mape(estimated, true_params):
    """Parameter-averaged absolute percentage error (as a fraction)."""
    return np.mean(np.abs((estimated - true_params) / true_params))


def save_result(result, param_names, path):
    """Save one trial (seed, epochs, runtime, initial/final estimates, MAPE) as CSV."""
    columns = ["seed", "epoch", "time", "stop_reason",
               *[f"init_{p}" for p in param_names],
               *[f"est_{p}" for p in param_names], "MAPE"]
    row = [result["seed"], result["epoch"], result["time"], result["stop_reason"],
           *result["initial"], *result["estimated"], result["mape"]]
    df = pd.DataFrame([row], columns=columns)
    df.to_csv(path, index=False)
    return df

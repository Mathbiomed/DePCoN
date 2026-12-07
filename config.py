"""Experiment settings for the DePCoN benchmarks.

Every main_<system>.py script reads its settings from this file. The default
values reproduce the settings used in the manuscript (Supplementary Table S1).

Systems
-------
CP : circadian pacemaker driven by measured wearable light input
DC : non-ideal switched DC buck converter
HR : memristive Hindmarsh-Rose neuron with a bipolar square-wave stimulus
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

# Common settings
DEVICE = "cpu"
SEEDS = [0]                 # Random seeds for the initial guess; use range(30) for 30 trials.
INIT_RANGE = (1 / 4, 4)     # Initial guess sampled from [p_o/4, 4 p_o].
MAX_EPOCHS = 50_000
LOG_REPORT = 10             # Log (and store) the estimates every LOG_REPORT epochs.


CP_CONFIG = {
    "data_path": DATA_DIR / "data_CP.csv",
    "light_path": DATA_DIR / "real_light_data.csv",
    "n_scales": 4,              # Positive scales tau = 1e-1, 1e-2, 1e-3, 1e-4 (plus tau = 0).
    "kernel_radius": 1000,      # Half-width of the discrete heat kernel (grid points).
    "step_size": 36,            # RK4 grid points per observation interval.
    "learning_rate": 1e-3,
    "loss": "mse",
    "cv_threshold": 1e-3,       # Stop when the CV of p_{tau_0} over 10 logs is below this value.
    "cv_min_epoch": 10 * LOG_REPORT,  # CV is checked only after this epoch.
}

DC_CONFIG = {
    "data_path": DATA_DIR / "data_DC.csv",
    "tau_exponents": (0, 10, 5),  # tau = 10**(-linspace(0, 10, 5))[1:] = 10^-2.5, 1e-5, 10^-7.5, 1e-10.
    "kernel_c": 3.5,            # Kernel radius K = ceil(c * sqrt(2 tau) / dt).
    "step_size": 20,
    "learning_rate": 1e-3,
    "loss": "l1",
    "cv_threshold": 5e-3,
    "loss_threshold": 5e-2,     # CV is checked only when the finest-scale loss is below this value.
}

HR_CONFIG = {
    "data_path": DATA_DIR / "data_HR.csv",
    "n_scales": 5,              # Positive scales tau = 1, 1e-1, 1e-2, 1e-3, 1e-4 (plus tau = 0).
    "kernel_c": 3.5,
    "step_size": 20,
    "learning_rate": 5e-4,
    "loss": "l1",
    "cv_threshold": 5e-2,
    "loss_threshold": 5e-3,
    "latent_grid": 1000,        # RK4 grid used to reconstruct the unobserved states (y, phi).
}

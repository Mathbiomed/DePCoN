"""DePCoN parameter estimation for the memristive Hindmarsh-Rose (HR) benchmark.

Only the membrane potential x is used in the loss; y and phi are reconstructed.

Usage:  python main_HR.py [--seeds 0 1 2 ...] [--max-epochs N]
Input:  data/data_HR.csv
Output: results/HR_DePCoN_seed<k>.csv (and HR_DePCoN_summary.csv for several seeds)
Settings: config.HR_CONFIG
"""

import config
from source import hr
from source.runner import run


def main():
    cfg = config.HR_CONFIG
    run(
        "HR", hr, cfg,
        # build_signals returns (torch signals, SciPy signals) for HR.
        build_model=lambda signals, device: hr.HRDePCoN(signals[0], config.INIT_RANGE, device),
        train=lambda model, obs, signals, max_epochs: hr.train(
            model, obs, signals[1], cfg, max_epochs, config.LOG_REPORT, config.DEVICE),
    )


if __name__ == "__main__":
    main()

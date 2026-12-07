"""DePCoN parameter estimation for the circadian pacemaker (CP) benchmark.

Usage:  python main_CP.py [--seeds 0 1 2 ...] [--max-epochs N]
Input:  data/data_CP.csv, data/real_light_data.csv
Output: results/CP_DePCoN_seed<k>.csv (and CP_DePCoN_summary.csv for several seeds)
Settings: config.CP_CONFIG
"""

import config
from source import cp
from source.runner import run


def main():
    cfg = config.CP_CONFIG
    run(
        "CP", cp, cfg,
        build_model=lambda signals, device: cp.CPDePCoN(signals, config.INIT_RANGE, device),
        train=lambda model, obs, signals, max_epochs: cp.train(
            model, obs, cfg, max_epochs, config.LOG_REPORT, config.DEVICE),
    )


if __name__ == "__main__":
    main()

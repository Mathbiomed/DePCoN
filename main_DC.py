"""DePCoN parameter estimation for the switched DC buck converter (DC) benchmark.

Usage:  python main_DC.py [--seeds 0 1 2 ...] [--max-epochs N]
Input:  data/data_DC.csv
Output: results/DC_DePCoN_seed<k>.csv (and DC_DePCoN_summary.csv for several seeds)
Settings: config.DC_CONFIG
"""

import config
from source import dc
from source.runner import run


def main():
    cfg = config.DC_CONFIG
    run(
        "DC", dc, cfg,
        build_model=lambda signals, device: dc.DCDePCoN(signals, config.INIT_RANGE, device),
        train=lambda model, obs, signals, max_epochs: dc.train(
            model, obs, cfg, max_epochs, config.LOG_REPORT, config.DEVICE),
    )


if __name__ == "__main__":
    main()

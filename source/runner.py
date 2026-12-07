"""Command-line driver shared by main_CP.py, main_DC.py and main_HR.py."""

import argparse

import pandas as pd

import config
from .utils import load_observation_pairs, save_result, seed_all


def parse_args(system):
    parser = argparse.ArgumentParser(description=f"DePCoN parameter estimation ({system}).")
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS,
                        help="Random seeds for the initial guess (one trial per seed).")
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    return parser.parse_args()


def run(system, module, cfg, build_model, train):
    """Run one DePCoN trial per seed and save results/<system>_DePCoN_seed<k>.csv."""
    args = parse_args(system)
    device = config.DEVICE
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    signals = module.build_signals(cfg, device)
    obs_data = load_observation_pairs(cfg["data_path"], module.OBS_COLUMNS, device)

    trials = []
    for seed in args.seeds:
        seed_all(seed)
        model = build_model(signals, device).to(device)
        initial = model.p0.clone().detach().cpu().numpy().reshape(-1)
        print(f"[{system}] seed={seed}, initial parameters={initial}")
        print(f"step_size={cfg['step_size']}, lr={cfg['learning_rate']}, "
              f"CV threshold={cfg['cv_threshold']}")

        result = train(model, obs_data, signals, args.max_epochs)
        result.update(seed=seed, initial=initial)

        print(f"Parameter order: {module.PARAM_NAMES}")
        print(f"Stop reason: {result['stop_reason']}; epochs: {result['epoch']}")
        print(f"Initial:   {initial}")
        print(f"Estimated: {result['estimated']}")
        print(f"MAPE: {result['mape']:.9f}; time: {result['time']:.3f} s")

        path = config.RESULTS_DIR / f"{system}_DePCoN_seed{seed}.csv"
        trials.append(save_result(result, module.PARAM_NAMES, path))
        print(f"Saved results to {path}")

    if len(trials) > 1:
        summary = pd.concat(trials, ignore_index=True)
        path = config.RESULTS_DIR / f"{system}_DePCoN_summary.csv"
        summary.to_csv(path, index=False)
        print(f"[{system}] MAPE over {len(summary)} trials: "
              f"{summary['MAPE'].mean():.4f} +/- {summary['MAPE'].std():.4f}")
        print(f"Saved summary to {path}")

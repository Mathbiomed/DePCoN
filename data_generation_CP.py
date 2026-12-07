"""Generate the noise-free synthetic observations for the circadian pacemaker (CP) benchmark.

The light input (data/real_light_data.csv) is measured wearable data and must be
present; the oscillator observations are synthetic.

Usage:  python data_generation_CP.py
Output: data/data_CP.csv
"""

import config
from source.cp import generate_data


def main():
    cfg = config.CP_CONFIG
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    observations = generate_data(cfg["light_path"])
    observations.to_csv(cfg["data_path"], index=False)
    print(f"Saved {len(observations)} observations to {cfg['data_path']}")


if __name__ == "__main__":
    main()

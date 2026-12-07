"""Generate the noise-free synthetic observations for the switched DC buck converter (DC) benchmark.

Usage:  python data_generation_DC.py
Output: data/data_DC.csv
"""

import config
from source.dc import generate_data


def main():
    cfg = config.DC_CONFIG
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    observations = generate_data()
    observations.to_csv(cfg["data_path"], index=False)
    print(f"Saved {len(observations)} observations to {cfg['data_path']}")


if __name__ == "__main__":
    main()

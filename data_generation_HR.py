"""Generate the noise-free synthetic observations for the memristive Hindmarsh-Rose (HR) benchmark.

Usage:  python data_generation_HR.py
Output: data/data_HR.csv
"""

import config
from source.hr import generate_data


def main():
    cfg = config.HR_CONFIG
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    observations = generate_data()
    observations.to_csv(cfg["data_path"], index=False)
    print(f"Saved {len(observations)} observations to {cfg['data_path']}")


if __name__ == "__main__":
    main()

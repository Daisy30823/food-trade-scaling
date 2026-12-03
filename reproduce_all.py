from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from analysis.config import ROOT, ZIP_PATH


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / script), *args]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            "Set TRADE_ZIP to the downloaded FAOSTAT archive, or place it at "
            "data/raw/Trade_DetailedTradeMatrix_E_All_Data.zip."
        )
    run("run_all.py")
    run("run_all_v2_1.py")
    run("experiments/run_robustness_experiments.py")
    run("experiments/run_scaling_stability.py")
    print("Complete. All statistical tables and logs are under work/.")


if __name__ == "__main__":
    main()

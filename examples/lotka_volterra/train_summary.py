"""Editable training settings; run after example_lv_prior_predictive."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/lv_example/training"
EPOCHS = 20  # Small demonstration; increase data and epochs for scientific use.

if __name__ == "__main__":
    subprocess.run([
        sys.executable, str(ROOT / "scripts/training/train_summary_network.py"),
        "--x-bin", str(DATA / "trajectories.bin"),
        "--theta-bin", str(DATA / "parameters.bin"),
        "--out-dir", str(DATA / "network"),
        "--torchscript-name", "lv_summary.pt",
        "--epochs", str(EPOCHS), "--log-input", "--clip-input-max", "1e20",
        "--accelerator", "cpu", "--devices", "1",
    ], check=True)

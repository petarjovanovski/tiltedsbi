"""Edit the paths below, then run this script from the release directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotting import plot_trajectory

csv = Path("data/hh_example/observed.csv")
output = csv.with_suffix(".png")
plot_trajectory(csv, output, time_label="Time (ms)")

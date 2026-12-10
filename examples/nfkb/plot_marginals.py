"""Edit the paths below, then run this script from the release directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plotting import plot_marginals

directory = Path("data/nfkb_example/posterior")
output = directory / "marginals.png"
truth = [0.074,0.000022,0.0018,1]  # Set to None for observations with unknown parameters.
plot_marginals(directory, output, truth=truth)

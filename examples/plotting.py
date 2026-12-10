"""Plotting utilities for the four model examples (NumPy, SciPy, Matplotlib)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


def plot_trajectory(csv, output, time_label="Time"):
    data = np.atleast_1d(np.genfromtxt(csv, delimiter=",", names=True))
    names = [name for name in data.dtype.names if name != "t"]
    columns = 3 if len(names) > 6 else (2 if len(names) > 4 else 1)
    rows = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(9, 2 * rows), squeeze=False,
                             sharex=True)
    for ax, name in zip(axes.flat, names):
        ax.plot(data["t"], data[name], lw=0.8)
        ax.set_ylabel("V (mV)" if name == "V" else name)
        ax.set_xlabel(time_label)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


def plot_marginals(directory, output, truth=None):
    files = sorted(Path(directory).glob("round_[0-9][0-9]*.csv"))
    if not files:
        raise ValueError(f"No round particle CSV files found in {directory}")
    clouds = [np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True)) for f in files]
    names = [name for name in clouds[0].dtype.names if name != "weight"]
    if truth is not None and len(truth) != len(names):
        raise ValueError("Truth must have one value per inferred parameter")
    fig, axes = plt.subplots(len(names), len(files),
                             figsize=(max(5, 2.4 * len(files)), 2.1 * len(names)),
                             squeeze=False, sharex="row", sharey="row")
    for row, name in enumerate(names):
        grid = np.linspace(min(c[name].min() for c in clouds),
                           max(c[name].max() for c in clouds), 300)
        for column, (file, cloud) in enumerate(zip(files, clouds)):
            ax = axes[row, column]
            weights = cloud["weight"] / cloud["weight"].sum()
            density = gaussian_kde(cloud[name], weights=weights)
            ax.plot(grid, density(grid), color="#2166ac")
            if truth is not None:
                ax.axvline(truth[row], color="black", ls=":", lw=1)
            if row == 0:
                number = int(file.stem.split("_")[1])
                ax.set_title(f"Round {number}" + (" (prior)" if number == 0 else ""))
            ax.set_xlabel(name)
            if column == 0:
                ax.set_ylabel("Density")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)

#!/usr/bin/env python3
"""Plot multiseed corrected LV bank-average posteriors without a legacy reference."""

from __future__ import annotations

from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from lotka_volterra_posterior_plot_helpers import (
    COLORS,
    LABELS,
    PLABELS,
    SCALE,
    TRUE,
    contour_hpd,
    eval_kde,
    kde_levels,
    make_grid_from_data,
    read_final,
)

BASE = Path(os.environ.get("DATA_DIR",
    "data/lv_inference_stability/"
    "lv_final_obsdt2_T100_sigma0_goldemAref10000Aprior10000_N300000_P50_M10000"
))
OUT = BASE / "plots_kde_corrected"
SEEDS = (42, 43, 44, 45, 46)
AS = (200, 10, 4, 2)
METHODS = ("em", "stranglt", "ltlt", "kickdriftkick")
OBS_DT = 2.0
PAIRS = (("theta2", "theta1"), ("theta2", "theta3"))


def particle_path(method: str, a_value: int, seed: int) -> Path:
    filename = f"{method}_nn_A{a_value}_P50_seed{seed}_particles.csv"
    pipeline_path = BASE / f"abc_nn_{method}_P50" / filename
    if pipeline_path.is_file():
        return pipeline_path
    return (
        BASE
        / f"bankavg_target_preserving_M10000_seed{seed}"
        / f"abc_nn_{method}_P50"
        / filename
    )


def limits(datasets, xparam: str, yparam: str, pad_fraction: float = 0.18):
    xx, yy = make_grid_from_data(
        datasets, xparam, yparam, 0.006, 0.994, pad_fraction, 170
    )
    return (float(xx.min()), float(xx.max())), (float(yy.min()), float(yy.max()))


def make_figure(adaptive: bool) -> Path:
    data = {
        (method, a_value, seed): read_final(particle_path(method, a_value, seed))
        for method in METHODS
        for a_value in AS
        for seed in SEEDS
    }
    fits = {
        (method, a_value, seed, xparam, yparam): kde_levels(
            data[(method, a_value, seed)],
            xparam,
            yparam,
            (method, a_value, seed, xparam, yparam),
        )
        for xparam, yparam in PAIRS
        for method in METHODS
        for a_value in AS
        for seed in SEEDS
    }
    shared_limits = {
        pair: limits(list(data.values()), *pair)
        for pair in PAIRS
    }

    fig, axes = plt.subplots(2, 4, figsize=(6.85, 3.15), squeeze=False)
    fig.subplots_adjust(
        left=0.045, right=0.997, bottom=0.075, top=0.88,
        wspace=0.08, hspace=0.10,
    )

    for row, (xparam, yparam) in enumerate(PAIRS):
        for column, a_value in enumerate(AS):
            ax = axes[row, column]
            if adaptive:
                panel_data = [
                    data[(method, a_value, seed)]
                    for method in METHODS
                    for seed in SEEDS
                ]
                xlim, ylim = limits(panel_data, xparam, yparam)
            else:
                xlim, ylim = shared_limits[(xparam, yparam)]
            xx, yy = np.meshgrid(
                np.linspace(*xlim, 170), np.linspace(*ylim, 170)
            )
            for method in METHODS:
                for seed in SEEDS:
                    kde, level50, level90 = fits[
                        (method, a_value, seed, xparam, yparam)
                    ]
                    contour_hpd(
                        ax,
                        xx,
                        yy,
                        eval_kde(kde, xx, yy),
                        level50,
                        level90,
                        COLORS[method],
                        lw50=0.95,
                        lw90=0.62,
                        zorder=2 if method == "em" else 3,
                    )
            ax.axvline(TRUE[xparam] * SCALE[xparam], color="0.25", lw=0.65)
            ax.axhline(TRUE[yparam] * SCALE[yparam], color="0.25", lw=0.65)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            if row == 0:
                ax.set_title(rf"$h={OBS_DT / a_value:g}$", pad=4)
            else:
                ax.set_xlabel(PLABELS[xparam], labelpad=1)
            if column == 0:
                ax.set_ylabel(PLABELS[yparam], labelpad=1)
            ax.tick_params(labelleft=False, labelbottom=False, labelright=False)

    fig.legend(
        handles=[
            Line2D([0], [0], color=COLORS[method], lw=1.2, label=LABELS[method])
            for method in METHODS
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "adaptive" if adaptive else "shared"
    stem = OUT / f"lv_bankavg_corrected_multiseed_kde_{suffix}"
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return stem.with_suffix(".png")


def main() -> None:
    print(make_figure(adaptive=False))
    print(make_figure(adaptive=True))


if __name__ == "__main__":
    main()

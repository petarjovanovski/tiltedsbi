#!/usr/bin/env python3
"""Plot multiseed corrected repressilator bank-average posteriors."""

from __future__ import annotations

from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_repressilator_tilting_marginals import (
    PLABELS,
    TRUE,
    contour_hpd,
    eval_kde,
    kde_levels,
    read_final,
    weighted_quantile,
)

ROOT = Path(os.environ.get("DATA_DIR",
    "data/repressilator_inference_stability/"
    "repressilator_summary_retrain_full4_k20_x0_40_20_60_T100_obs2_sigma0_"
    "goldemAref10000Aprior10000_N1000000"
))
OUT = ROOT / "plots_kde_corrected"
SEEDS = (42, 43, 44, 45, 46)
AS = (200, 100, 40, 20)
OBS_DT = 2.0
PAIRS = (("alpha0", "alpha"), ("alpha0", "n"))
COLORS = {"em": "#2166ac", "split": "#d6604d"}
REFERENCE_PATH = Path(os.environ.get("REFERENCE_PATH", str(
    ROOT
    / "posterior_bankavg_q25q50_M10000_P50_seed42/em_A1000_reference"
    / "repressilator_em_nn_full_full4_A1000_P50_seed42_particles.csv"
)))


def particle_path(method: str, a_value: int, seed: int) -> Path:
    filename = f"repressilator_{method}_nn_full_full4_A{a_value}_P50_seed{seed}_particles.csv"
    pipeline_path = (ROOT / f"posterior_bankavg_q25q50_M10000_P50_seed{seed}"
                     / f"{method}_A{a_value}" / filename)
    if pipeline_path.is_file():
        return pipeline_path
    base = ROOT / f"bankavg_target_preserving_M10000_seed{seed}"
    return (
        base
        / f"abc_direct_bank_{method}_A{a_value}_P50_N10000_R20_seed{seed}"
        / filename
    )


def limits(datasets, parameter: str, pad_fraction: float = 0.10):
    low = min(
        weighted_quantile(data[parameter], data["weight"], 0.003)
        for data in datasets
    )
    high = max(
        weighted_quantile(data[parameter], data["weight"], 0.997)
        for data in datasets
    )
    pad = pad_fraction * (high - low if high > low else 1.0)
    return low - pad, high + pad


def make_figure(adaptive: bool) -> Path:
    reference = read_final(REFERENCE_PATH)
    data = {
        (method, a_value, seed): read_final(particle_path(method, a_value, seed))
        for method in ("em", "split")
        for a_value in AS
        for seed in SEEDS
    }
    fits = {
        (method, a_value, seed, xparam, yparam): kde_levels(
            data[(method, a_value, seed)], xparam, yparam
        )
        for xparam, yparam in PAIRS
        for method in ("em", "split")
        for a_value in AS
        for seed in SEEDS
    }
    reference_fits = {
        (xparam, yparam): kde_levels(reference, xparam, yparam)
        for xparam, yparam in PAIRS
    }
    shared_limits = {
        parameter: limits([*data.values(), reference], parameter)
        for parameter in {parameter for pair in PAIRS for parameter in pair}
    }

    fig, axes = plt.subplots(2, 4, figsize=(6.85, 3.15), squeeze=False)
    fig.subplots_adjust(
        left=0.045, right=0.997, bottom=0.075, top=0.91,
        wspace=0.08, hspace=0.10,
    )

    for row, (xparam, yparam) in enumerate(PAIRS):
        for column, a_value in enumerate(AS):
            ax = axes[row, column]
            if adaptive:
                panel_data = [
                    data[(method, a_value, seed)]
                    for method in ("em", "split")
                    for seed in SEEDS
                ]
                panel_data.append(reference)
                xlim = limits(panel_data, xparam)
                ylim = limits(panel_data, yparam)
            else:
                xlim = shared_limits[xparam]
                ylim = shared_limits[yparam]

            xx, yy = np.meshgrid(
                np.linspace(*xlim, 180), np.linspace(*ylim, 180)
            )
            for method in ("em", "split"):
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
                        alpha=1.0,
                        lw50=0.95,
                        lw90=0.62,
                        zorder=2 if method == "em" else 3,
                    )

            kde, level50, level90 = reference_fits[(xparam, yparam)]
            contour_hpd(
                ax,
                xx,
                yy,
                eval_kde(kde, xx, yy),
                level50,
                level90,
                "#111111",
                alpha=1.0,
                lw50=1.35,
                lw90=0.85,
                zorder=5,
            )

            ax.axvline(TRUE[xparam], color="0.25", lw=0.65, zorder=1)
            ax.axhline(TRUE[yparam], color="0.25", lw=0.65, zorder=1)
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
            Line2D([0], [0], color=COLORS["em"], lw=1.2, label="EuM"),
            Line2D([0], [0], color=COLORS["split"], lw=1.2, label="Lamperti"),
            Line2D([0], [0], color="#111111", lw=1.4, label="Reference"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "adaptive" if adaptive else "shared"
    stem = OUT / f"repressilator_bankavg_corrected_multiseed_reference_{suffix}"
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return stem.with_suffix(".png")


def main() -> None:
    print(make_figure(adaptive=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the completed EuM and NDN NF-kappa-B posterior populations."""

from __future__ import annotations

import csv
import os
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import wasserstein_distance

from plot_nfkb_inference_stability_kde_contours import (
    LABELS,
    PARAMS,
    SCALE,
    TRUE,
    draw_hpd,
    evaluate,
    kde_with_levels,
    read_final,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("DATA_DIR", str(ROOT /
    "data/nfkb_inference_stability/nfkb_summary_retrain_full11_fixTNFKB_T200_nobs41_omega10000_goldemAref10000Aprior10000_N1000000")))
PARTICLES = BASE / "complete_seed_particles"
REFERENCE = (
    BASE
    / "posterior_bankavg_q25q50_M10000_P50_seed42"
    / "em_A1000_reference"
    / "nfkb_em_nn_full11_A1000_P50_seed42_particles.csv"
)
OUT = BASE / "plots_kde_contours"

OBS_DT = 5.0
PAPER_3X4 = os.environ.get("PAPER_3X4", "0") == "1"
A_VALUES = (32, 25, 16, 10) if PAPER_3X4 else (32, 25, 20, 16, 10)
METHODS = ("em", "kickdriftkick")
ALL_PAIRWISE = os.environ.get("ALL_PAIRWISE", "0") == "1"
PAIRS = (
    (("dose", "kc1a"), ("dose", "c5a"), ("c5a", "kbA20"))
    if PAPER_3X4
    else (
        tuple(combinations(PARAMS, 2))
        if ALL_PAIRWISE
        else (("c5a", "kc1a"), ("c5a", "kbA20"))
    )
)
COLORS = {"em": "#2166ac", "kickdriftkick": "#d6604d"}
REFERENCE_COLOR = "#111111"
PAPER_LABELS = {
    "kc1a": r"$k_{c1a}$",
    "c5a": r"$c_{5a}$",
    "kbA20": r"$k_{b,\mathrm{A20}}$",
    "dose": r"$\mathrm{dose}$",
}


def fit_grid_task(task):
    key, dataset, x_parameter, y_parameter, x_limits, y_limits = task
    kde, level50, level90 = kde_with_levels(dataset, x_parameter, y_parameter)
    xx, yy = np.meshgrid(
        np.linspace(*x_limits, 180), np.linspace(*y_limits, 180)
    )
    return key, (evaluate(kde, xx, yy), level50, level90)


def particle_path(method: str, a_value: int, seed: int) -> Path:
    filename = f"nfkb_{method}_nn_full11_A{a_value}_P50_seed{seed}_particles.csv"
    collected = PARTICLES / filename
    if collected.is_file():
        return collected
    return (BASE / f"posterior_bankavg_q25q50_M10000_P50_seed{seed}"
            / f"{method}_A{a_value}" / filename)


def available_seeds() -> tuple[int, ...]:
    candidates = set()
    pattern = re.compile(r"_seed(\d+)_particles\.csv$")
    paths = list(PARTICLES.glob("*_particles.csv"))
    paths.extend(BASE.glob("posterior_bankavg_q25q50_M10000_P50_seed*/*/*_particles.csv"))
    for path in paths:
        match = pattern.search(path.name)
        if match:
            candidates.add(int(match.group(1)))
    return tuple(
        seed
        for seed in sorted(candidates)
        if all(
            particle_path(method, a_value, seed).is_file()
            for method in METHODS
            for a_value in A_VALUES
        )
    )


def systematic_resample(
    data: dict[str, np.ndarray], seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(data["weight"])
    positions = (rng.random() + np.arange(n)) / n
    indices = np.searchsorted(np.cumsum(data["weight"]), positions, side="right")
    result = {parameter: data[parameter][indices] for parameter in PARAMS}
    result["weight"] = np.full(n, 1.0 / n)
    return result


def limits(
    datasets: list[dict[str, np.ndarray]], parameter: str
) -> tuple[float, float]:
    low = min(float(np.quantile(data[parameter], 0.002)) for data in datasets)
    high = max(float(np.quantile(data[parameter], 0.998)) for data in datasets)
    truth = TRUE[parameter] * SCALE[parameter]
    low, high = min(low, truth), max(high, truth)
    padding = 0.10 * max(high - low, np.finfo(float).eps)
    return low - padding, high + padding


def expand_limits(bounds: tuple[float, float], factor: float) -> tuple[float, float]:
    midpoint = 0.5 * (bounds[0] + bounds[1])
    half_width = 0.5 * factor * (bounds[1] - bounds[0])
    return midpoint - half_width, midpoint + half_width


def main() -> None:
    seeds = available_seeds()
    if not seeds:
        raise RuntimeError("no seed has every EuM/NDN and A configuration")
    if not REFERENCE.is_file():
        raise FileNotFoundError(REFERENCE)

    reference = systematic_resample(read_final(REFERENCE), seed=1000)
    data = {}
    for method_index, method in enumerate(METHODS):
        for a_value in A_VALUES:
            for seed in seeds:
                resample_seed = 100_000 * method_index + 1_000 * a_value + seed
                data[(method, a_value, seed)] = systematic_resample(
                    read_final(particle_path(method, a_value, seed)),
                    seed=resample_seed,
                )

    finest_data = [
        reference,
        *(
            data[(method, A_VALUES[0], seed)]
            for method in METHODS
            for seed in seeds
        ),
    ]
    shared_limits = {
        parameter: expand_limits(limits(finest_data, parameter), factor=1.5)
        for parameter in {value for pair in PAIRS for value in pair}
    }
    fit_tasks = [
        (
            (method, a_value, seed, x_parameter, y_parameter),
            data[(method, a_value, seed)],
            x_parameter,
            y_parameter,
            shared_limits[x_parameter],
            shared_limits[y_parameter],
        )
        for x_parameter, y_parameter in PAIRS
        for method in METHODS
        for a_value in A_VALUES
        for seed in seeds
    ]
    workers = int(os.environ.get("KDE_WORKERS", "1"))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fits = dict(pool.map(fit_grid_task, fit_tasks, chunksize=1))
    else:
        fits = dict(fit_grid_task(task) for task in fit_tasks)
    reference_fits = dict(
        fit_grid_task(
            (
                pair,
                reference,
                pair[0],
                pair[1],
                shared_limits[pair[0]],
                shared_limits[pair[1]],
            )
        )
        for pair in PAIRS
    )

    n_rows = len(PAIRS)
    fig_height = 4.55 if PAPER_3X4 else (7.8 if ALL_PAIRWISE else 3.05)
    fig, axes = plt.subplots(
        n_rows, len(A_VALUES), figsize=(6.85, fig_height), squeeze=False
    )
    fig.subplots_adjust(
        left=0.065,
        right=0.997,
        bottom=0.055 if ALL_PAIRWISE else 0.095,
        top=0.955 if ALL_PAIRWISE else 0.90,
        wspace=0.08,
        hspace=0.20 if ALL_PAIRWISE else 0.14,
    )
    for row, (x_parameter, y_parameter) in enumerate(PAIRS):
        for column, a_value in enumerate(A_VALUES):
            ax = axes[row, column]
            x_limits = shared_limits[x_parameter]
            y_limits = shared_limits[y_parameter]
            xx, yy = np.meshgrid(
                np.linspace(*x_limits, 180), np.linspace(*y_limits, 180)
            )
            for method in METHODS:
                for seed in seeds:
                    z, level50, level90 = fits[
                        method, a_value, seed, x_parameter, y_parameter
                    ]
                    draw_hpd(
                        ax,
                        xx,
                        yy,
                        z,
                        level50,
                        level90,
                        COLORS[method],
                    )
            z, level50, level90 = reference_fits[x_parameter, y_parameter]
            draw_hpd(
                ax,
                xx,
                yy,
                z,
                level50,
                level90,
                REFERENCE_COLOR,
                reference=True,
            )
            ax.axvline(
                TRUE[x_parameter] * SCALE[x_parameter], color="0.25", lw=0.65
            )
            ax.axhline(
                TRUE[y_parameter] * SCALE[y_parameter], color="0.25", lw=0.65
            )
            ax.set_xlim(*x_limits)
            ax.set_ylim(*y_limits)
            if row == 0:
                ax.set_title(rf"$h={OBS_DT / a_value:g}$", pad=3)
            show_xlabel = (
                True if PAPER_3X4 else (ALL_PAIRWISE or row == n_rows - 1)
            )
            if show_xlabel:
                label = PAPER_LABELS[x_parameter] if PAPER_3X4 else LABELS[x_parameter]
                ax.set_xlabel(label, labelpad=1)
            else:
                ax.tick_params(labelbottom=False)
            if column == 0:
                label = PAPER_LABELS[y_parameter] if PAPER_3X4 else LABELS[y_parameter]
                ax.set_ylabel(label, labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            if PAPER_3X4:
                ax.tick_params(labelbottom=False, labelleft=False)

    fig.legend(
        handles=(
            Line2D([0], [0], color=COLORS["em"], lw=1.2, label="EuM"),
            Line2D(
                [0], [0], color=COLORS["kickdriftkick"], lw=1.2, label="NDN"
            ),
            Line2D([0], [0], color=REFERENCE_COLOR, lw=1.2, label="Reference"),
        ),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995 if ALL_PAIRWISE else 1.01),
    )

    OUT.mkdir(parents=True, exist_ok=True)
    figure_suffix = (
        "paper_3x4_" if PAPER_3X4 else ("all_pairs_" if ALL_PAIRWISE else "")
    )
    stem = OUT / (
        "nfkb_summary_retrained_eum_ndn_complete_seeds_kde_hpd_"
        f"{figure_suffix}shared_finest_zoom50"
    )
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    reference_sd = {
        parameter: float(np.std(reference[parameter], ddof=1))
        for parameter in PARAMS
    }
    rows = []
    for method in METHODS:
        for a_value in A_VALUES:
            for seed in seeds:
                marginal_w1 = {
                    parameter: float(
                        wasserstein_distance(
                            data[(method, a_value, seed)][parameter],
                            reference[parameter],
                        )
                    )
                    for parameter in PARAMS
                }
                standardized = {
                    parameter: marginal_w1[parameter] / reference_sd[parameter]
                    for parameter in PARAMS
                }
                rows.append(
                    {
                        "method": method,
                        "A": a_value,
                        "h": OBS_DT / a_value,
                        "seed": seed,
                        **{f"w1_{p}": marginal_w1[p] for p in PARAMS},
                        **{f"standardized_w1_{p}": standardized[p] for p in PARAMS},
                        "standardized_w1_norm": float(
                            np.linalg.norm(list(standardized.values()))
                        ),
                    }
                )

    analysis_suffix = (
        "_paper_3x4" if PAPER_3X4 else ("_all_pairs" if ALL_PAIRWISE else "")
    )
    csv_path = OUT / f"nfkb_summary_retrained_eum_ndn_wasserstein{analysis_suffix}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pair_rows = []
    for first, second in combinations(PARAMS, 2):
        for a_value in A_VALUES:
            method_values = {}
            for method in METHODS:
                values = np.asarray(
                    [
                        np.hypot(
                            row[f"standardized_w1_{first}"],
                            row[f"standardized_w1_{second}"],
                        )
                        for row in rows
                        if row["method"] == method and row["A"] == a_value
                    ]
                )
                method_values[method] = values
            em_median = float(np.median(method_values["em"]))
            ndn_median = float(np.median(method_values["kickdriftkick"]))
            pair_rows.append(
                {
                    "parameter_1": first,
                    "parameter_2": second,
                    "A": a_value,
                    "h": OBS_DT / a_value,
                    "em_median_standardized_pair_w1": em_median,
                    "ndn_median_standardized_pair_w1": ndn_median,
                    "em_minus_ndn": em_median - ndn_median,
                    "em_over_ndn": em_median / ndn_median,
                }
            )
    pair_csv_path = OUT / (
        f"nfkb_summary_retrained_pairwise_wasserstein{analysis_suffix}.csv"
    )
    with pair_csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)

    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.20, top=0.97)
    h_values = np.asarray([OBS_DT / value for value in A_VALUES])
    for method in METHODS:
        errors = np.asarray(
            [
                [
                    row["standardized_w1_norm"]
                    for row in rows
                    if row["method"] == method
                    and row["A"] == a_value
                    and row["seed"] == seed
                ][0]
                for seed in seeds
                for a_value in A_VALUES
            ]
        ).reshape(len(seeds), len(A_VALUES))
        median = np.median(errors, axis=0)
        lower, upper = np.quantile(errors, (0.25, 0.75), axis=0)
        ax.fill_between(h_values, lower, upper, color=COLORS[method], alpha=0.16)
        ax.plot(
            h_values,
            median,
            color=COLORS[method],
            marker="o",
            ms=3.2,
            lw=1.25,
            label="EuM" if method == "em" else "NDN",
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"standardized marginal $W_1$ norm")
    ax.legend(frameon=False)
    wasserstein_stem = OUT / (
        f"nfkb_summary_retrained_eum_ndn_wasserstein{analysis_suffix}"
    )
    fig.savefig(
        wasserstein_stem.with_suffix(".png"),
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        wasserstein_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)

    print(f"complete seeds: {', '.join(map(str, seeds))}")
    print(stem.with_suffix(".png"))
    print(wasserstein_stem.with_suffix(".png"))
    print(csv_path)
    print(pair_csv_path)
    coarsest = [row for row in pair_rows if row["A"] == min(A_VALUES)]
    largest = max(coarsest, key=lambda row: row["em_minus_ndn"])
    print(
        "largest coarsest-grid displacement gap: "
        f"({largest['parameter_1']}, {largest['parameter_2']}), "
        f"EuM={largest['em_median_standardized_pair_w1']:.3f}, "
        f"NDN={largest['ndn_median_standardized_pair_w1']:.3f}, "
        f"gap={largest['em_minus_ndn']:.3f}"
    )


if __name__ == "__main__":
    main()

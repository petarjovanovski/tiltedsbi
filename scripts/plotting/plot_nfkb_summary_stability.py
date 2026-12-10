#!/usr/bin/env python3
"""Plot learned NFkB summary distributions across methods and timesteps."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde, wasserstein_distance


SUMMARY_COLUMNS = (
    "summary_kc1a",
    "summary_c5a",
    "summary_kbA20",
    "summary_dose",
)
LABELS = (
    r"$S_{k_{c1a}}$",
    r"$S_{c_{5a}}$",
    r"$S_{k_{b,\mathrm{A20}}}$",
    r"$S_{\mathrm{dose}}$",
)
DISPLAY_COLUMNS = (
    "exp_summary_kc1a",
    "exp_summary_c5a",
    "exp_summary_kbA20",
    "exp_summary_dose",
)
DISPLAY_SCALE = (1.0, 1e4, 1e3, 1.0)
DISPLAY_LABELS = (
    r"$S_{k_{c1a}}$",
    r"$S_{c_{5a}}\;(10^{-4})$",
    r"$S_{k_{b,\mathrm{A20}}}\;(10^{-3})$",
    r"$S_{\mathrm{dose}}$",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def kde_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if np.std(values) <= 1e-12:
        return np.zeros_like(grid)
    return gaussian_kde(values)(grid)


def relative_kde_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    density = kde_curve(values, grid)
    maximum = float(np.max(density))
    return density / maximum if maximum > 0.0 else density


def plot_combined(paths: list[Path], out_dir: Path) -> Path:
    if len(paths) != 2:
        raise ValueError("combined plot requires the truth and selected-prior inputs")
    scenario_rows = [(read_rows(path), path) for path in paths]
    scenario_rows.sort(key=lambda item: item[0][0]["scenario"] != "truth")
    A_values = sorted(
        {
            int(row["A"])
            for rows, _ in scenario_rows
            for row in rows
            if int(row["A"]) != 10000
        },
        reverse=True,
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(A_values)))
    color_by_A = dict(zip(A_values, colors))
    fig, axes = plt.subplots(2, 4, figsize=(6.85, 2.95), squeeze=False)
    fig.subplots_adjust(
        left=0.068, right=0.997, bottom=0.13, top=0.84,
        wspace=0.12, hspace=0.18,
    )

    for row_index, (rows, _) in enumerate(scenario_rows):
        for column_index, (column, scale, label) in enumerate(
            zip(DISPLAY_COLUMNS, DISPLAY_SCALE, DISPLAY_LABELS)
        ):
            ax = axes[row_index, column_index]
            reference = scale * np.asarray([
                float(row[column]) for row in rows
                if row["method"] == "em" and int(row["A"]) == 10000
            ])
            grouped = {
                (method, A): scale * np.asarray([
                    float(row[column]) for row in rows
                    if row["method"] == method and int(row["A"]) == A
                ])
                for method in ("em", "kickdriftkick")
                for A in A_values
            }
            values = [reference, *grouped.values()]
            low = min(float(np.quantile(value, 0.01)) for value in values)
            high = max(float(np.quantile(value, 0.99)) for value in values)
            padding = 0.035 * max(high - low, np.finfo(float).eps)
            grid = np.linspace(low - padding, high + padding, 600)

            ax.plot(
                grid,
                relative_kde_curve(reference, grid),
                color="black",
                lw=1.35,
                zorder=5,
            )
            for A in A_values:
                ax.plot(
                    grid,
                    relative_kde_curve(grouped[("kickdriftkick", A)], grid),
                    color=color_by_A[A],
                    lw=1.05,
                    ls="-",
                )
                ax.plot(
                    grid,
                    relative_kde_curve(grouped[("em", A)], grid),
                    color=color_by_A[A],
                    lw=1.05,
                    ls="--",
                )
            ax.set_xlim(grid[0], grid[-1])
            ax.set_ylim(0.0, 1.02)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(
                direction="in", top=True, right=True, labelleft=False,
                labelsize=7, length=3.0, width=0.8,
            )
            if row_index == 0:
                ax.set_title(label, pad=3, fontsize=8.5)
                ax.tick_params(labelbottom=False)
            if column_index == 0:
                ax.set_ylabel(
                    "True parameter" if row_index == 0 else "Selected prior parameter",
                    labelpad=2,
                    fontsize=7.5,
                )

    color_handles = [
        Line2D([0], [0], color=color_by_A[A], lw=1.2, label=rf"$A={A}$")
        for A in A_values
    ]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=1.2, ls="-", label="NDN"),
        Line2D([0], [0], color="0.2", lw=1.2, ls="--", label="EuM"),
        Line2D([0], [0], color="black", lw=1.4, label=r"Reference ($A=10^4$)"),
    ]
    fig.legend(
        color_handles + style_handles,
        [handle.get_label() for handle in color_handles + style_handles],
        loc="upper center",
        ncol=9,
        frameon=False,
        bbox_to_anchor=(0.53, 0.995),
        fontsize=6.0,
        columnspacing=0.85,
        handlelength=2.1,
    )
    fig.supxlabel("Learned summary", y=0.015, fontsize=8)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "nfkb_summary_stability_truth_and_selected_prior"
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return stem.with_suffix(".png")


def plot_truth_with_error(path: Path, out_dir: Path) -> Path:
    rows = read_rows(path)
    if not rows or rows[0]["scenario"] != "truth":
        raise ValueError("truth-with-error plot requires the truth scenario")

    A_values = sorted(
        {int(row["A"]) for row in rows if int(row["A"]) != 10000},
        reverse=True,
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(A_values)))
    color_by_A = dict(zip(A_values, colors))
    reference_rows = [
        row for row in rows if row["method"] == "em" and int(row["A"]) == 10000
    ]

    fig, axes = plt.subplots(1, 5, figsize=(6.85, 1.85), squeeze=False)
    fig.subplots_adjust(
        left=0.055, right=0.995, bottom=0.22, top=0.73, wspace=0.27
    )

    for column_index, (column, scale, label) in enumerate(
        zip(DISPLAY_COLUMNS, DISPLAY_SCALE, DISPLAY_LABELS)
    ):
        ax = axes[0, column_index]
        reference = scale * np.asarray(
            [float(row[column]) for row in reference_rows]
        )
        grouped = {
            (method, A): scale
            * np.asarray(
                [
                    float(row[column])
                    for row in rows
                    if row["method"] == method and int(row["A"]) == A
                ]
            )
            for method in ("em", "kickdriftkick")
            for A in A_values
        }
        panel_values = [reference, *grouped.values()]
        low = min(float(np.quantile(value, 0.01)) for value in panel_values)
        high = max(float(np.quantile(value, 0.99)) for value in panel_values)
        padding = 0.035 * max(high - low, np.finfo(float).eps)
        grid = np.linspace(low - padding, high + padding, 600)

        ax.plot(
            grid,
            relative_kde_curve(reference, grid),
            color="black",
            lw=1.35,
            zorder=5,
        )
        for A in A_values:
            ax.plot(
                grid,
                relative_kde_curve(grouped[("kickdriftkick", A)], grid),
                color=color_by_A[A],
                lw=1.0,
            )
            ax.plot(
                grid,
                relative_kde_curve(grouped[("em", A)], grid),
                color=color_by_A[A],
                lw=1.0,
                ls="--",
            )
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0.0, 1.02)
        ax.set_title(label, pad=3, fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(
            direction="in", top=True, right=True, labelleft=False,
            labelsize=6.5, length=2.8, width=0.8,
        )
        if column_index == 0:
            ax.set_ylabel("Relative density", labelpad=2, fontsize=7.5)

    reference = {
        column: np.asarray([float(row[column]) for row in reference_rows])
        for column in SUMMARY_COLUMNS
    }
    location = {column: np.mean(values) for column, values in reference.items()}
    spread = {column: np.std(values, ddof=1) for column, values in reference.items()}
    h_values = sorted(
        {
            float(row["h"])
            for row in rows
            if int(row["A"]) != 10000
        }
    )
    aggregate_error: dict[str, list[float]] = {"em": [], "kickdriftkick": []}
    for method in ("em", "kickdriftkick"):
        for h in h_values:
            coordinate_errors = []
            for column in SUMMARY_COLUMNS:
                ref = (reference[column] - location[column]) / spread[column]
                values = np.asarray(
                    [
                        float(row[column])
                        for row in rows
                        if row["method"] == method
                        and int(row["A"]) != 10000
                        and np.isclose(float(row["h"]), h)
                    ]
                )
                standardized = (values - location[column]) / spread[column]
                coordinate_errors.append(wasserstein_distance(ref, standardized))
            aggregate_error[method].append(float(np.linalg.norm(coordinate_errors)))

    error_ax = axes[0, 4]
    error_ax.semilogy(
        h_values,
        aggregate_error["kickdriftkick"],
        color="#d95f45",
        marker="o",
        ms=3.0,
        lw=1.35,
        label="NDN",
    )
    error_ax.semilogy(
        h_values,
        aggregate_error["em"],
        color="#2166ac",
        marker="o",
        ms=3.0,
        lw=1.35,
        ls="--",
        label="EuM",
    )
    error_ax.set_title("Aggregate error", pad=3, fontsize=8.5)
    error_ax.set_xlabel(r"$h$", labelpad=1)
    error_ax.set_ylabel(r"$\mathcal{E}_S$", labelpad=1)
    error_ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    error_ax.tick_params(
        direction="in", top=True, right=True, labelsize=6.5,
        length=2.8, width=0.8,
    )
    error_ax.legend(
        loc="upper left", frameon=False, fontsize=6.2,
        handlelength=2.0, borderaxespad=0.25,
    )

    color_handles = [
        Line2D([0], [0], color=color_by_A[A], lw=1.2, label=rf"$A={A}$")
        for A in A_values
    ]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=1.2, label="NDN"),
        Line2D([0], [0], color="0.2", lw=1.2, ls="--", label="EuM"),
        Line2D([0], [0], color="black", lw=1.4, label=r"Reference ($A=10^4$)"),
    ]
    handles = color_handles + style_handles
    fig.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper center",
        ncol=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
        fontsize=5.7,
        columnspacing=0.72,
        handlelength=1.9,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "nfkb_summary_stability_truth_with_error"
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    metric_path = stem.with_name(stem.name + "_metrics").with_suffix(".csv")
    with metric_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "h", "aggregate_standardized_w1"))
        for method in ("em", "kickdriftkick"):
            for h, error in zip(h_values, aggregate_error[method]):
                writer.writerow((method, h, error))
    return stem.with_suffix(".png")


def plot_timed_accuracy(reference_path: Path, timed_path: Path, out_dir: Path) -> Path:
    reference_rows = [
        row
        for row in read_rows(reference_path)
        if row["method"] == "em" and int(row["A"]) == 10000
    ]
    timed_rows = read_rows(timed_path)
    if not reference_rows:
        raise RuntimeError(f"missing EM A=10000 reference in {reference_path}")
    if not timed_rows or "simulation_seconds" not in timed_rows[0]:
        raise RuntimeError(f"missing simulation timing in {timed_path}")

    reference = {
        column: np.asarray([float(row[column]) for row in reference_rows])
        for column in SUMMARY_COLUMNS
    }
    location = {column: np.mean(values) for column, values in reference.items()}
    spread = {column: np.std(values, ddof=1) for column, values in reference.items()}
    A_values = sorted(
        {int(row["A"]) for row in timed_rows if int(row["A"]) != 10000},
        reverse=True,
    )

    metrics: list[dict[str, float | int | str]] = []
    for method in ("em", "kickdriftkick"):
        for A in A_values:
            rows = [
                row
                for row in timed_rows
                if row["method"] == method and int(row["A"]) == A
            ]
            coordinate_errors = []
            for column in SUMMARY_COLUMNS:
                ref = (reference[column] - location[column]) / spread[column]
                values = np.asarray([float(row[column]) for row in rows])
                standardized = (values - location[column]) / spread[column]
                coordinate_errors.append(wasserstein_distance(ref, standardized))
            metrics.append(
                {
                    "method": method,
                    "A": A,
                    "h": float(rows[0]["h"]),
                    "aggregate_standardized_w1": float(np.linalg.norm(coordinate_errors)),
                    "median_simulation_seconds": float(
                        np.median([float(row["simulation_seconds"]) for row in rows])
                    ),
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.35))
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.2, top=0.94, wspace=0.3)
    method_style = {
        "em": ("#2166ac", "--", "EuM"),
        "kickdriftkick": ("#d95f45", "-", "NDN"),
    }
    for method in ("em", "kickdriftkick"):
        selected = sorted(
            (row for row in metrics if row["method"] == method),
            key=lambda row: float(row["h"]),
        )
        color, linestyle, label = method_style[method]
        error = [float(row["aggregate_standardized_w1"]) for row in selected]
        axes[0].loglog(
            [float(row["h"]) for row in selected], error,
            color=color, ls=linestyle, marker="o", ms=3.3, lw=1.4, label=label,
        )
        axes[1].loglog(
            [float(row["median_simulation_seconds"]) for row in selected], error,
            color=color, ls=linestyle, marker="o", ms=3.3, lw=1.4, label=label,
        )

    axes[0].set_xlabel(r"Timestep $h$")
    axes[0].set_ylabel(r"Aggregate summary error $\mathcal{E}_S$")
    axes[1].set_xlabel("Median solver time per path (s)")
    axes[1].set_ylabel(r"Aggregate summary error $\mathcal{E}_S$")
    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True, labelsize=7)
        ax.grid(which="major", color="0.9", lw=0.5)
    axes[0].legend(frameon=False, fontsize=7, handlelength=2.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "nfkb_summary_stability_timed_accuracy"
    fig.savefig(stem.with_suffix(".png"), dpi=500, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    metric_path = stem.with_name(stem.name + "_metrics").with_suffix(".csv")
    with metric_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    return stem.with_suffix(".png")


def plot_scenario(path: Path, out_dir: Path) -> tuple[Path, Path]:
    rows = read_rows(path)
    if not rows:
        raise RuntimeError(f"empty input: {path}")
    scenario = rows[0]["scenario"]
    reference = [r for r in rows if r["method"] == "em" and int(r["A"]) == 10000]
    if not reference:
        raise RuntimeError(f"missing EM A=10000 reference in {path}")

    ref_values = {
        column: np.array([float(r[column]) for r in reference])
        for column in SUMMARY_COLUMNS
    }
    location = {column: np.mean(values) for column, values in ref_values.items()}
    scale = {column: np.std(values, ddof=1) for column, values in ref_values.items()}
    if any(value <= 0.0 for value in scale.values()):
        raise RuntimeError("reference summary coordinate has zero variance")

    A_values = sorted(
        {int(r["A"]) for r in rows if int(r["A"]) != 10000}, reverse=True
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(A_values)))
    color_by_A = dict(zip(A_values, colors))
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.35), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.12, top=0.88,
                        wspace=0.16, hspace=0.14)

    metrics: list[dict[str, object]] = []
    for column_index, (column, label) in enumerate(zip(SUMMARY_COLUMNS, LABELS)):
        ref = (ref_values[column] - location[column]) / scale[column]
        panel_values = [ref]
        grouped: dict[tuple[str, int], np.ndarray] = {}
        for method in ("em", "kickdriftkick"):
            for A in A_values:
                values = np.array([
                    float(r[column]) for r in rows
                    if r["method"] == method and int(r["A"]) == A
                ])
                standardized = (values - location[column]) / scale[column]
                grouped[(method, A)] = standardized
                panel_values.append(standardized)
                metrics.append({
                    "scenario": scenario,
                    "method": method,
                    "A": A,
                    "h": float(next(r["h"] for r in rows if r["method"] == method and int(r["A"]) == A)),
                    "summary": column,
                    "standardized_w1": wasserstein_distance(ref, standardized),
                    "mean_shift": float(np.mean(standardized)),
                    "sd_ratio": float(np.std(standardized, ddof=1) / np.std(ref, ddof=1)),
                })
        low = min(np.quantile(v, 0.002) for v in panel_values)
        high = max(np.quantile(v, 0.998) for v in panel_values)
        padding = 0.08 * max(high - low, 1.0)
        grid = np.linspace(low - padding, high + padding, 500)
        ref_density = kde_curve(ref, grid)

        for row_index, method in enumerate(("em", "kickdriftkick")):
            ax = axes[row_index, column_index]
            ax.plot(grid, ref_density, color="black", lw=1.5, label="EuM, $A=10^4$")
            for A in A_values:
                ax.plot(grid, kde_curve(grouped[(method, A)], grid),
                        color=color_by_A[A], lw=1.05,
                        label=rf"$A={A}$")
            ax.axvline(0.0, color="0.45", lw=0.65, ls=":")
            ax.set_xlim(grid[0], grid[-1])
            ax.tick_params(labelleft=False)
            if row_index == 0:
                ax.set_title(label, pad=2, fontsize=9)
                ax.tick_params(labelbottom=False)
            if column_index == 0:
                ax.set_ylabel("EuM" if method == "em" else "NDN",
                              labelpad=2, fontsize=9)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.53, 0.995), fontsize=6.5)
    fig.supxlabel("standardized learned summary", y=0.005, fontsize=8)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_path = out_dir / f"nfkb_summary_stability_{scenario}.png"
    fig.savefig(figure_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    metric_path = out_dir / f"nfkb_summary_stability_{scenario}_metrics.csv"
    with metric_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    return figure_path, metric_path


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.facecolor": "white",
        }
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--timed-grid", type=Path)
    args = parser.parse_args()
    for input_path in args.inputs:
        figure, metrics = plot_scenario(input_path, args.out_dir)
        print(figure)
        print(metrics)
        rows = read_rows(input_path)
        if rows and rows[0]["scenario"] == "truth":
            print(plot_truth_with_error(input_path, args.out_dir))
    if len(args.inputs) == 2:
        print(plot_combined(args.inputs, args.out_dir))
    if args.timed_grid is not None:
        truth_input = next(
            path for path in args.inputs if read_rows(path)[0]["scenario"] == "truth"
        )
        print(plot_timed_accuracy(truth_input, args.timed_grid, args.out_dir))


if __name__ == "__main__":
    main()

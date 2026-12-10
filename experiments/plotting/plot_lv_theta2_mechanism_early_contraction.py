#!/usr/bin/env python3
"""LV theta2 mechanism diagnostics and early posterior contraction."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, wasserstein_distance


@dataclass(frozen=True)
class ExperimentConfig:
    scan: Path
    guided_runs: tuple[Path, ...]
    forward_runs: tuple[Path, ...]
    mechanism_output: Path
    contraction_output: Path
    metrics_output: Path
    speed_output: Path


def experiment_config(profile: str) -> ExperimentConfig:
    if profile in ("sigma10", "sigma10-no-resampling"):
        base = Path("data/lv_tilting_experiment_main_sigma10")
        tau_dir = (
            base
            / "gaussian_calibration"
            / "tau_cached_P50_top500_medianR0p5"
        )
        if profile == "sigma10-no-resampling":
            guided_runs = tuple(
                base / f"final_deterministic_controller_seed{seed}"
                for seed in range(71, 76)
            )
            suffix = "_sigma10_no_resampling"
        else:
            guided_runs = tuple(
                base
                / (
                    "lv_theta2_parameter_fe_lambda1_sigma10_"
                    f"N10000_R50_seed{seed}_esshandoff_r0p5_k2"
                )
                for seed in range(60, 65)
            )
            suffix = "_sigma10"
        forward_runs = tuple(
            base / f"lv_theta2_forward_sigma10_N10000_R50_seed{seed}"
            for seed in range(60, 65)
        )
    else:
        base = Path("data/lv_tilting_experiment_main")
        tau_dir = (
            base
            / "gaussian_calibration"
            / "tau_cached_P50_top300_medianR0p5"
        )
        guided_runs = tuple(
            base
            / (
                "lv_theta2_parameter_fe_lambda1_guided_rejection_nocap_"
                f"psamples_N10000_R50_seed{seed}_esshandoff_r0p5_k2"
            )
            for seed in range(60, 65)
        )
        forward_runs = tuple(
            base
            / f"lv_theta2_forward_rejection_nocap_abc_smc_N10000_R50_seed{seed}"
            for seed in range(60, 65)
        )
        suffix = ""

    output = base / "plots"
    return ExperimentConfig(
        scan=tau_dir / "prior_scan_N50000" / "per_theta_tau.csv",
        guided_runs=guided_runs,
        forward_runs=forward_runs,
        mechanism_output=output / f"lv_theta2_prior_mechanism{suffix}",
        contraction_output=output / f"lv_theta2_early_contraction{suffix}",
        metrics_output=output / f"lv_theta2_early_contraction_metrics{suffix}.csv",
        speed_output=output / f"lv_theta2_early_contraction_speed{suffix}.csv",
    )

THETA_TRUE = 0.0025
PRIOR_LIMITS = (0.0005, 0.01)
TARGETS = (
    # target label, tilted path budget, forward path budget
    ("T: 1M, F: 1M", 1_000_000, 1_000_000),
    ("T: 1.5M, F: 2M", 1_500_000, 2_000_000),
    ("T: 2.5M, F: 3M", 2_500_000, 3_000_000),
    ("T: 3.5M, F: 4M", 3_500_000, 4_000_000),
)

BLUE = "#2166ac"
ORANGE = "#e66101"
TEAL = "#7a9e9f"
SUMMARY_RED = "#d73027"
BLACK = "#111111"


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)


def read_csv(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as handle:
        text = handle.read().replace("\r,", ",")
    return np.genfromtxt(io.StringIO(text), delimiter=",", names=True, dtype=float)


def read_particles(run_dir: Path, round_index: int) -> tuple[np.ndarray, np.ndarray]:
    values = read_csv(run_dir / f"round_{round_index:02d}" / "particles.csv")
    theta = np.atleast_1d(np.asarray(values["theta2"], dtype=float))
    weight = np.atleast_1d(np.asarray(values["weight"], dtype=float))
    keep = np.isfinite(theta) & np.isfinite(weight) & (weight > 0)
    theta, weight = theta[keep], weight[keep]
    weight /= weight.sum()
    return theta, weight


def read_round_summary(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "round_summary.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def round_at_budget(run_dir: Path, budget: int) -> tuple[int, int]:
    rows = read_round_summary(run_dir)
    eligible = [row for row in rows if int(float(row.get("cumulative_simulations", row.get("cumulative_paths")))) <= budget]
    if not eligible:
        raise ValueError(f"No completed round in {run_dir} at budget {budget}")
    row = eligible[-1]
    return int(row["round"]), int(float(row.get("cumulative_simulations", row.get("cumulative_paths"))))


def final_round(run_dir: Path) -> int:
    return int(read_round_summary(run_dir)[-1]["round"])


def normalized_wasserstein(
    posterior: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    reference_sd: float,
) -> float:
    theta, weight = posterior
    ref_theta, ref_weight = reference
    return float(
        wasserstein_distance(theta, ref_theta, weight, ref_weight) / reference_sd
    )


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(np.interp(quantile, cumulative, values[order]))


def binned_summary(
    x: np.ndarray, y: np.ndarray, bins: int = 90
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(*PRIOR_LIMITS, bins + 1)
    index = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    quantiles = np.full((3, bins), np.nan)
    for bin_index in range(bins):
        values = y[index == bin_index]
        if values.size:
            quantiles[:, bin_index] = np.quantile(values, (0.25, 0.5, 0.75))
    keep = np.isfinite(quantiles[1])
    return centers[keep], quantiles[:, keep]


def plot_scan(
    ax: plt.Axes,
    scan: np.ndarray,
    field: str,
    ylabel: str,
    *,
    log_y: bool = False,
) -> None:
    theta = np.asarray(scan["theta2"], dtype=float)
    values = np.asarray(scan[field], dtype=float)
    keep = np.isfinite(theta) & np.isfinite(values)
    if log_y:
        keep &= values > 0
    theta, values = theta[keep], values[keep]

    ax.scatter(
        theta,
        values,
        s=2,
        color=TEAL,
        alpha=0.10,
        linewidths=0,
        rasterized=True,
    )
    centers, quantiles = binned_summary(theta, values)
    ax.fill_between(
        centers,
        quantiles[0],
        quantiles[2],
        color=SUMMARY_RED,
        alpha=0.16,
        linewidth=0,
    )
    ax.plot(centers, quantiles[1], color=SUMMARY_RED, lw=1.35)
    ax.axvline(THETA_TRUE, color=BLACK, lw=0.75, ls=":")
    ax.set_xlim(*PRIOR_LIMITS)
    ax.set_xlabel(r"$\theta_2$", labelpad=1)
    ax.set_ylabel(ylabel, labelpad=2)
    if log_y:
        ax.set_yscale("log")


def plot_posterior(
    ax: plt.Axes,
    guided_budget: int,
    forward_budget: int,
    title: str,
    reference: tuple[np.ndarray, np.ndarray],
    guided_runs: tuple[Path, ...],
    forward_runs: tuple[Path, ...],
) -> None:
    guided = [
        read_particles(run, round_at_budget(run, guided_budget)[0])
        for run in guided_runs
    ]
    forward = [
        read_particles(run, round_at_budget(run, forward_budget)[0])
        for run in forward_runs
    ]
    samples = (*guided, *forward, reference)

    low = min(weighted_quantile(x, w, 0.001) for x, w in samples)
    high = max(weighted_quantile(x, w, 0.999) for x, w in samples)
    low, high = min(low, THETA_TRUE), max(high, THETA_TRUE)
    padding = 0.10 * (high - low)
    grid = np.linspace(low - padding, high + padding, 500)

    maxima = []
    for runs, color in ((forward, BLUE), (guided, ORANGE)):
        for theta, weight in runs:
            density = gaussian_kde(theta, weights=weight)(grid)
            ax.plot(grid, density, color=color, lw=0.85)
            maxima.append(float(np.max(density)))
    theta, weight = reference
    density = gaussian_kde(theta, weights=weight)(grid)
    ax.plot(grid, density, color=BLACK, lw=1.1)
    maxima.append(float(np.max(density)))

    ax.axvline(THETA_TRUE, color="0.35", lw=0.65, ls=":")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0, 1.05 * max(maxima))
    ax.set_yticklabels([])
    ax.set_xlabel(r"$\theta_2$", labelpad=1)
    ax.set_title(title, pad=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=("original", "sigma10", "sigma10-no-resampling"),
        default="original",
    )
    args = parser.parse_args()
    config = experiment_config(args.profile)

    scan = read_csv(config.scan)
    reference_run = config.forward_runs[0]
    reference = read_particles(reference_run, final_round(reference_run))
    ref_theta, ref_weight = reference
    ref_mean = float(np.sum(ref_weight * ref_theta))
    reference_sd = float(np.sqrt(np.sum(ref_weight * (ref_theta - ref_mean) ** 2)))

    mechanism_fig, mechanism_axes = plt.subplots(1, 3, figsize=(7.2, 2.15))
    mechanism_fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.21,
        top=0.94,
        wspace=0.34,
    )

    plot_scan(
        mechanism_axes[0],
        scan,
        "free_energy_tau",
        r"$F_{\theta_2}(\hat\tau)$",
        log_y=True,
    )
    mechanism_axes[0].set_ylim(0.45, 1.0e4)
    mechanism_axes[0].set_title("Free energy", pad=3)
    plot_scan(
        mechanism_axes[1],
        scan,
        "r_p_tau",
        r"$R_P(\theta_2;\hat\tau)$",
    )
    mechanism_axes[1].axhline(0.5, color=BLACK, lw=0.65, ls=":")
    mechanism_axes[1].set_ylim(0, 0.78)
    mechanism_axes[1].set_title("Normalized ESS", pad=3)
    plot_scan(
        mechanism_axes[2],
        scan,
        "max_rho_tau",
        r"$\max_j\rho_j(\theta_2;\hat\tau)$",
    )
    mechanism_axes[2].set_ylim(0, 1.02)
    mechanism_axes[2].set_title("Largest tilting weight", pad=3)

    config.mechanism_output.parent.mkdir(parents=True, exist_ok=True)
    mechanism_fig.savefig(
        config.mechanism_output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
    )
    mechanism_fig.savefig(
        config.mechanism_output.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(mechanism_fig)

    contraction_fig, posterior_axes = plt.subplots(1, 4, figsize=(7.2, 1.8))
    contraction_fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.24,
        top=0.84,
        wspace=0.20,
    )

    for ax, (title, guided_budget, forward_budget) in zip(posterior_axes, TARGETS):
        plot_posterior(
            ax,
            guided_budget,
            forward_budget,
            title,
            reference,
            config.guided_runs,
            config.forward_runs,
        )
    posterior_axes[0].set_ylabel("marginal posterior", labelpad=2)

    contraction_fig.savefig(
        config.contraction_output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
    )
    contraction_fig.savefig(
        config.contraction_output.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(contraction_fig)

    metric_rows: list[dict[str, object]] = []
    speed_rows: list[dict[str, object]] = []
    for stage, (title, guided_budget, forward_budget) in enumerate(TARGETS):
        method_errors: dict[str, list[float]] = {"tilted": [], "forward": []}
        method_calls: dict[str, list[int]] = {"tilted": [], "forward": []}
        for method, runs, budget in (
            ("tilted", config.guided_runs, guided_budget),
            ("forward", config.forward_runs, forward_budget),
        ):
            for run in runs:
                round_index, calls = round_at_budget(run, budget)
                error = normalized_wasserstein(
                    read_particles(run, round_index), reference, reference_sd
                )
                seed = int(run.name.split("seed", 1)[1].split("_", 1)[0])
                metric_rows.append(
                    {
                        "stage": stage,
                        "title": title,
                        "method": method,
                        "seed": seed,
                        "target_calls": budget,
                        "round": round_index,
                        "actual_calls": calls,
                        "normalized_w1": error,
                    }
                )
                method_errors[method].append(error)
                method_calls[method].append(calls)

        target_error = float(np.median(method_errors["tilted"]))
        attainment_calls = []
        for run in config.forward_runs:
            attained = np.nan
            for row in read_round_summary(run):
                round_index = int(row["round"])
                error = normalized_wasserstein(
                    read_particles(run, round_index), reference, reference_sd
                )
                if error <= target_error:
                    attained = int(float(row.get("cumulative_simulations", row.get("cumulative_paths"))))
                    break
            attainment_calls.append(attained)

        finite_attainment = np.asarray(attainment_calls, dtype=float)
        finite_attainment = finite_attainment[np.isfinite(finite_attainment)]
        median_attainment = (
            float(np.median(finite_attainment)) if finite_attainment.size else np.nan
        )
        median_guided_calls = float(np.median(method_calls["tilted"]))
        speed_rows.append(
            {
                "stage": stage,
                "title": title,
                "median_tilted_error": target_error,
                "median_forward_error": float(np.median(method_errors["forward"])),
                "median_tilted_calls": median_guided_calls,
                "median_forward_calls_at_tilted_error": median_attainment,
                "call_reduction_factor": median_attainment / median_guided_calls,
                "forward_runs_attaining": int(finite_attainment.size),
            }
        )

    with config.metrics_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_rows[0].keys())
        writer.writeheader()
        writer.writerows(metric_rows)
    with config.speed_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=speed_rows[0].keys())
        writer.writeheader()
        writer.writerows(speed_rows)

    print(config.mechanism_output.with_suffix(".pdf"))
    print(config.mechanism_output.with_suffix(".png"))
    print(config.contraction_output.with_suffix(".pdf"))
    print(config.contraction_output.with_suffix(".png"))
    print(config.metrics_output)
    print(config.speed_output)


if __name__ == "__main__":
    main()

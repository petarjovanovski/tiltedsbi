#!/usr/bin/env python3
"""Three-pair NF-kB HPD figure at matched early simulation budgets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import scienceplots  # noqa: F401

import plot_nfkb_parameter_guidance_2d_selected_budgets as shared


OUT = shared.BASE / "figures/latest_parameter_guidance_3x5_budgets"
TARGETS = (3_000_000, 5_000_000, 7_000_000, 9_000_000, 13_000_000)
LABELS = {
    "kc1a": r"$k_{c1a}$",
    "c5a": r"$c_{5a}\;(\times 10^{-4})$",
    "kbA20": r"$k_{b,A20}\;(\times 10^{-3})$",
}
PAIRS = (
    ("c5a", "kbA20"),
    ("kc1a", "c5a"),
    ("kc1a", "kbA20"),
)
FORWARD_SEEDS = range(61, 66)
KDE_PARTICLES = 2500


def forward_run(seed: int) -> Path:
    return shared.BASE / f"forward_distance_median_seed{seed}"


def systematic_resample(
    particles: dict[str, np.ndarray], size: int = KDE_PARTICLES
) -> dict[str, np.ndarray]:
    """Deterministically bound KDE cost while preserving particle weights."""
    weights = particles["weight"] / particles["weight"].sum()
    positions = (np.arange(size, dtype=float) + 0.5) / size
    indices = np.searchsorted(np.cumsum(weights), positions, side="left")
    sampled = {name: values[indices] for name, values in particles.items()}
    sampled["weight"] = np.full(size, 1.0 / size)
    return sampled


def format_millions(paths: int) -> str:
    return f"{paths / 1e6:g}M"


def round_at_or_below(
    rows: list[dict[str, object]], target: int
) -> dict[str, object]:
    eligible = [row for row in rows if int(row["cum_paths"]) <= target]
    if not eligible:
        raise RuntimeError(f"No completed round at or below {target} calls")
    return max(
        eligible,
        key=lambda row: int(row["cum_paths"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resampling", action="store_true")
    args = parser.parse_args()
    output_dir = (
        shared.BASE / "figures/no_resampling_parameter_guidance_3x5_budgets"
        if args.no_resampling
        else OUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    guided_seeds = range(71, 76) if args.no_resampling else shared.GUIDED_SEEDS
    guided_runs = {
        seed: (
            shared.BASE / f"final_deterministic_controller_seed{seed}"
            if args.no_resampling
            else shared.guided_run(seed)
        )
        for seed in guided_seeds
    }
    forward_runs = {seed: forward_run(seed) for seed in FORWARD_SEEDS}
    guided_rounds = {
        seed: shared.completed_rounds(run_dir) for seed, run_dir in guided_runs.items()
    }
    forward_rounds = {
        seed: shared.completed_rounds(run_dir) for seed, run_dir in forward_runs.items()
    }

    selected: dict[tuple[str, int, int], dict[str, object]] = {}
    selection_rows: list[dict[str, object]] = []
    for target in TARGETS:
        for seed in FORWARD_SEEDS:
            forward_row = round_at_or_below(forward_rounds[seed], target)
            selected[("forward", seed, target)] = forward_row
            selection_rows.append(
                {
                    "method": "forward",
                    "seed": seed,
                    "target_simulations": target,
                    "selected_round": int(forward_row["round_i"]) + 1,
                    "selected_simulations": int(forward_row["cum_paths"]),
                }
            )
        for seed in guided_seeds:
            row = round_at_or_below(guided_rounds[seed], target)
            selected[("guided", seed, target)] = row
            selection_rows.append(
                {
                    "method": "guided",
                    "seed": seed,
                    "target_simulations": target,
                    "selected_round": int(row["round_i"]) + 1,
                    "selected_simulations": int(row["cum_paths"]),
                }
            )

    median_calls = {
        (method, target): float(
            np.median(
                [
                    row["selected_simulations"]
                    for row in selection_rows
                    if row["method"] == method
                    and row["target_simulations"] == target
                ]
            )
        )
        for method in ("guided", "forward")
        for target in TARGETS
    }

    systems: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    for key, row in selected.items():
        method, seed, _ = key
        run_dir = forward_runs[seed] if method == "forward" else guided_runs[seed]
        systems[key] = systematic_resample(
            shared.read_particles(run_dir, int(row["round_i"]))
        )

    reference_rounds = forward_rounds[61]
    reference_row = max(reference_rounds, key=lambda row: int(row["round_i"]))
    reference = systematic_resample(
        shared.read_particles(forward_runs[61], int(reference_row["round_i"]))
    )

    selection_path = output_dir / "nfkb_parameter_guidance_3x5_selected_rounds.csv"
    with selection_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.labelsize": 5.5,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
        }
    )

    guided_color = "#dd6b20"
    forward_color = "#2b6cb0"
    fig, axes = plt.subplots(3, 5, figsize=(6.85, 4.0), constrained_layout=False)
    for col, target in enumerate(TARGETS):
        forward = [
            systems[("forward", seed, target)] for seed in FORWARD_SEEDS
        ]
        guided = [systems[("guided", seed, target)] for seed in guided_seeds]
        for row_i, (x_param, y_param) in enumerate(PAIRS):
            ax = axes[row_i, col]
            compared = [*forward, *guided]
            xlim = shared.parameter_limits(compared, reference, x_param)
            ylim = shared.parameter_limits(compared, reference, y_param)
            xx, yy = np.meshgrid(
                np.linspace(*xlim, 110),
                np.linspace(*ylim, 110),
            )

            for system in forward:
                shared.contour_hpd(
                    ax,
                    xx,
                    yy,
                    shared.kde_grid(system, x_param, y_param, xx, yy),
                    forward_color,
                    min_area_fraction=0.15,
                )
            for system in guided:
                shared.contour_hpd(
                    ax,
                    xx,
                    yy,
                    shared.kde_grid(system, x_param, y_param, xx, yy),
                    guided_color,
                    min_area_fraction=0.15,
                )
            shared.contour_hpd(
                ax,
                xx,
                yy,
                shared.kde_grid(reference, x_param, y_param, xx, yy),
                "black",
            )

            ax.axvline(
                shared.TRUE[x_param] * shared.SCALE[x_param],
                color="black",
                lw=0.5,
                zorder=1,
            )
            ax.axhline(
                shared.TRUE[y_param] * shared.SCALE[y_param],
                color="black",
                lw=0.5,
                zorder=1,
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            ax.set_ylabel(LABELS[y_param] if col == 0 else "", labelpad=-0.5)
            if row_i in (0, 2):
                ax.set_xlabel(LABELS[x_param], labelpad=-2.0)
            else:
                ax.tick_params(labelbottom=False)
            if row_i == 0:
                tilted_calls = format_millions(median_calls[("guided", target)])
                forward_calls = format_millions(median_calls[("forward", target)])
                ax.set_title(f"T: {tilted_calls}, F: {forward_calls}", pad=2.5)

    fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.065,
        top=0.98,
        wspace=0.16,
        hspace=0.20,
    )
    stem = output_dir / "nfkb_parameter_guidance_3x5_3M_13M"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(selection_path)


if __name__ == "__main__":
    main()

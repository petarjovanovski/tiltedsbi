#!/usr/bin/env python3
"""Two-row Repressilator HPD figure at selected simulator budgets."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import scienceplots  # noqa: F401
import contourpy


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/repressilator_tilting_experiment_main"
FORWARD_BASE = ROOT / "data/rep_partial_K20_A10_T10_N1M_wide"
OUT = BASE / "figures/latest_parameter_guidance_2d_budgets"
TARGETS = (3_000_000, 6_000_000, 9_000_000, 12_000_000, 15_000_000)
SEEDS = range(60, 65)
FORWARD_SEEDS = range(53, 58)
TRUE = {"alpha": 1000.0, "beta": 5.0, "n": 2.0}
PRIORS = {"alpha": (0.0, 10_000.0), "beta": (0.0, 40.0), "n": (0.0, 40.0)}


def format_millions(paths: float) -> str:
    return f"{paths / 1e6:g}M"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_dir(seed: int) -> Path:
    return BASE / (
        "rep_parameter_fe_lambda1_guided_rejection_nocap_psamples_"
        f"N10000_R50_seed{seed}_esshandoff_r0p5_k2"
    )


def forward_run_dir(seed: int) -> Path:
    return FORWARD_BASE / (
        f"rep_forward_rejection_nocap_abc_smc_N10000_R50_seed{seed}_fixedh"
    )


def contour_hpd_without_tiny_islands(
    ax: plt.Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray | None,
    hpd,
    color: str,
    min_area_fraction: float = 0.02,
) -> None:
    if z is None:
        return
    generator = contourpy.contour_generator(x=xx[0], y=yy[:, 0], z=z)
    for mass, linewidth, linestyle in ((0.90, 0.6, "--"), (0.50, 1.0, "-")):
        level = hpd.hpd_level(z, mass)
        segments = generator.lines(level)
        areas = [
            0.5
            * abs(
                np.dot(segment[:, 0], np.roll(segment[:, 1], 1))
                - np.dot(segment[:, 1], np.roll(segment[:, 0], 1))
            )
            for segment in segments
        ]
        if not areas:
            continue
        cutoff = min_area_fraction * max(areas)
        for segment, area in zip(segments, areas):
            if area >= cutoff:
                ax.plot(
                    segment[:, 0],
                    segment[:, 1],
                    color=color,
                    lw=linewidth,
                    ls=linestyle,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resampling", action="store_true")
    args = parser.parse_args()
    hpd = load_module("rep_hpd", ROOT / "scripts/plot_rep_R50_jasa_hpd_contours.py")
    rounds_plot = load_module(
        "rep_2d_rounds", ROOT / "scripts/plot_rep_parameter_guidance_2d_all_rounds.py"
    )
    output_dir = (
        BASE / "figures/no_resampling_parameter_guidance_2d_budgets"
        if args.no_resampling
        else OUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    guided_seeds = range(71, 76) if args.no_resampling else SEEDS
    runs = {
        seed: (
            BASE / f"final_deterministic_controller_seed{seed}"
            if args.no_resampling
            else run_dir(seed)
        )
        for seed in guided_seeds
    }
    forward_runs = {seed: forward_run_dir(seed) for seed in FORWARD_SEEDS}
    summaries = {seed: hpd.read_rounds(path) for seed, path in runs.items()}
    forward_summaries = {
        seed: hpd.read_rounds(path) for seed, path in forward_runs.items()
    }
    systems: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    forward_systems: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    selection_rows: list[dict[str, object]] = []
    for target in TARGETS:
        for seed in guided_seeds:
            row = min(
                summaries[seed],
                key=lambda value: abs(float(value["cum_paths"]) - target),
            )
            round_i = int(row["round_i"])
            systems[(seed, target)] = hpd.read_particles(runs[seed], round_i)
            selection_rows.append(
                {
                    "method": "guided",
                    "seed": seed,
                    "target_simulations": target,
                    "selected_round": round_i + 1,
                    "selected_simulations": int(round(float(row["cum_paths"]))),
                }
            )
        for seed in FORWARD_SEEDS:
            row = min(
                forward_summaries[seed],
                key=lambda value: abs(float(value["cum_paths"]) - target),
            )
            round_i = int(row["round_i"])
            forward_systems[(seed, target)] = hpd.read_particles(
                forward_runs[seed], round_i
            )
            selection_rows.append(
                {
                    "method": "forward",
                    "seed": seed,
                    "target_simulations": target,
                    "selected_round": round_i + 1,
                    "selected_simulations": int(round(float(row["cum_paths"]))),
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

    reference_run = (
        FORWARD_BASE
        / "rep_forward_rejection_nocap_abc_smc_N10000_R50_seed53_fixedh"
    )
    reference_round = max(int(row["round_i"]) for row in hpd.read_rounds(reference_run))
    reference = hpd.read_particles(reference_run, reference_round)

    csv_path = output_dir / "repressilator_parameter_guidance_selected_rounds.csv"
    with csv_path.open("w", newline="") as handle:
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
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
        }
    )

    pairs = (("alpha", "beta", r"$\beta$"), ("alpha", "n", r"$n$"))
    fig, axes = plt.subplots(2, 5, figsize=(6.85, 2.95), constrained_layout=False)
    guided_color = "#dd6b20"
    forward_color = "#2b6cb0"
    for col, target in enumerate(TARGETS):
        target_systems = [systems[(seed, target)] for seed in guided_seeds]
        target_forward_systems = [
            forward_systems[(seed, target)] for seed in FORWARD_SEEDS
        ]
        for row_i, (x_param, y_param, y_label) in enumerate(pairs):
            ax = axes[row_i, col]
            all_systems = target_forward_systems + target_systems
            xlim = rounds_plot.parameter_limits(all_systems, reference, x_param)
            ylim = rounds_plot.parameter_limits(all_systems, reference, y_param)
            xx, yy = np.meshgrid(
                np.linspace(*xlim, 120),
                np.linspace(*ylim, 120),
            )

            for particles in target_forward_systems:
                z = hpd.kde_grid(particles, x_param, y_param, xx, yy)
                hpd.contour_hpd(
                    ax,
                    xx,
                    yy,
                    z,
                    forward_color,
                    alpha=1.0,
                    lw50=1.0,
                    lw90=0.6,
                    ls90="--",
                )
            for particles in target_systems:
                z = hpd.kde_grid(particles, x_param, y_param, xx, yy)
                contour_hpd_without_tiny_islands(
                    ax,
                    xx,
                    yy,
                    z,
                    hpd,
                    guided_color,
                )
            z_ref = hpd.kde_grid(reference, x_param, y_param, xx, yy)
            hpd.contour_hpd(
                ax,
                xx,
                yy,
                z_ref,
                "black",
                alpha=1.0,
                lw50=1.3,
                lw90=0.8,
                ls90=":",
            )

            ax.axvline(TRUE[x_param], color="black", lw=0.5, zorder=1)
            ax.axhline(TRUE[y_param], color="black", lw=0.5, zorder=1)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            if row_i == 0 and col >= 3:
                ax.set_ylim(0, 25)
            elif row_i == 1 and col == 1:
                ax.set_ylim(0, 25)
            elif row_i == 1 and col == 2:
                ax.set_ylim(0, 10)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            ax.set_xlabel(r"$\alpha$" if row_i == 1 else "", labelpad=0.5)
            ax.set_ylabel(y_label if col == 0 else "", labelpad=0.5)
            if row_i == 0:
                tilted_calls = format_millions(median_calls[("guided", target)])
                forward_calls = format_millions(median_calls[("forward", target)])
                ax.set_title(f"T: {tilted_calls}, F: {forward_calls}", pad=2.5)
                ax.tick_params(labelbottom=False)

    fig.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.075,
        top=0.97,
        wspace=0.22,
        hspace=0.18,
    )
    stem = output_dir / "repressilator_parameter_guidance_2d_3M_15M"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(csv_path)


if __name__ == "__main__":
    main()

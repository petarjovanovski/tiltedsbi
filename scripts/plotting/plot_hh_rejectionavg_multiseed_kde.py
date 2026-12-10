#!/usr/bin/env python3
"""Plot multiseed HH posterior contours for the rejection-bank experiment."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

BASE = Path(
    "data/hh_inference_stability/"
    "hh_gNa_gK_T150_N200_rejectionavgP50_std_by_method_N100k_M10000"
)
INFERENCE = BASE / "inference"
OUT = BASE / "plots"
REFERENCE_PATH = (
    BASE
    / "reference/em_h0p005_cont_round2_P50_M10000_seed2"
    / "round_00/particles.csv"
)

METHODS = ("em", "ls", "lt")
H_VALUES = (0.01, 0.02, 0.05, 0.075, 0.1)
SEEDS = range(1, 6)
# Replacement runs completed the h=0.01 grid after several original jobs
# stopped before the final retained round.
DEFAULT_METHOD_SEEDS = {
    ("em", 0.01): (2, 3, 4, 6, 7),
    ("ls", 0.01): (4, 6, 7, 8, 9),
    ("lt", 0.01): (1, 2, 3, 4, 5),
    ("milstein", 0.01): (6, 7, 8, 9, 10),
}
TRUE_GNA = 50.0
TRUE_GK = 5.0

COLORS = {
    "em": "#2166ac",
    "ls": "#d6604d",
    "lt": "#1b9e77",
    "milstein": "#7b3294",
}
LABELS = {
    "em": "EuM",
    "ls": "Strang",
    "lt": "Lie--Trotter",
    "milstein": "Split Milstein",
}
GRID_N = 150
BW_SCALE = 1.15

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
    }
)


def h_tag(h: float) -> str:
    return f"{h:g}".replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--h-values",
        default=",".join(f"{value:g}" for value in H_VALUES),
        help="comma-separated timestep values",
    )
    parser.add_argument(
        "--seed-map",
        default="",
        help="optional comma-separated h:seed pairs; otherwise seeds 1--5",
    )
    parser.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated methods: em, ls, lt, milstein",
    )
    parser.add_argument(
        "--method-seed-map",
        default="",
        help="optional method@h:seed+seed overrides, separated by commas",
    )
    parser.add_argument(
        "--output-stem",
        default="hh_rejectionavg_multiseed_kde_hpd_em_strang_lt_h0p02_h0p2",
    )
    return parser.parse_args()


def parse_seed_map(value: str) -> dict[float, tuple[int, ...]]:
    if not value:
        return {}
    result: dict[float, tuple[int, ...]] = {}
    for item in value.split(","):
        h_text, seed_text = item.split(":", maxsplit=1)
        result[float(h_text)] = (int(seed_text),)
    return result


def parse_method_seed_map(value: str) -> dict[tuple[str, float], tuple[int, ...]]:
    if not value:
        return {}
    result: dict[tuple[str, float], tuple[int, ...]] = {}
    for item in value.split(","):
        method_h, seeds_text = item.split(":", maxsplit=1)
        method, h_text = method_h.split("@", maxsplit=1)
        result[(method, float(h_text))] = tuple(
            int(seed) for seed in seeds_text.split("+")
        )
    return result


def final_particle_path(method: str, h: float, seed: int) -> Path:
    run = INFERENCE / f"{method}_h{h_tag(h)}_P50_M10000_seed{seed}"
    paths = list(run.glob("round_*/particles.csv"))
    if not paths:
        raise FileNotFoundError(f"No saved particles under {run}")
    return max(paths, key=lambda path: int(path.parent.name.removeprefix("round_")))


def read_particles(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty particle file: {path}")
    weight = np.array([float(row["weight"]) for row in rows])
    weight = np.where(np.isfinite(weight) & (weight > 0), weight, 0.0)
    weight = weight / weight.sum() if weight.sum() else np.full(len(rows), 1 / len(rows))
    return {
        "gNa": np.array([float(row["gNa"]) for row in rows]),
        "gK": np.array([float(row["gK"]) for row in rows]),
        "weight": weight,
    }


def weighted_quantile(x: np.ndarray, weight: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    cumulative = np.cumsum(weight[order])
    return float(np.interp(q, cumulative, x[order]))


def shared_limits(data: list[dict[str, np.ndarray]]):
    xbounds: list[float] = [TRUE_GNA]
    ybounds: list[float] = [TRUE_GK]
    for item in data:
        for q in (0.001, 0.999):
            xbounds.append(weighted_quantile(item["gNa"], item["weight"], q))
            ybounds.append(weighted_quantile(item["gK"], item["weight"], q))
    xlo, xhi = min(xbounds), max(xbounds)
    ylo, yhi = min(ybounds), max(ybounds)
    return (
        (xlo - 0.10 * (xhi - xlo), xhi + 0.10 * (xhi - xlo)),
        (ylo - 0.12 * (yhi - ylo), yhi + 0.12 * (yhi - ylo)),
    )


def hpd_level(density: np.ndarray, mass: float) -> float:
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    cumulative /= cumulative[-1]
    index = min(int(np.searchsorted(cumulative, mass)), len(ordered) - 1)
    return float(ordered[index])


def segment_length(segment: np.ndarray) -> float:
    if len(segment) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(segment, axis=0), axis=1).sum())


def draw_main_contour(
    ax, xx, yy, density, level, color, linewidth, linestyle, zorder
) -> None:
    contour = ax.contour(xx, yy, density, levels=[level], colors=[color])
    segments = [segment for segment in contour.allsegs[0] if len(segment) >= 3]
    contour.remove()
    if not segments:
        return
    ax.add_collection(
        LineCollection(
            [max(segments, key=segment_length)],
            colors=[color],
            linewidths=[linewidth],
            linestyles=linestyle,
            alpha=1.0,
            zorder=zorder,
        )
    )


def main() -> None:
    args = parse_args()
    h_values = tuple(float(value) for value in args.h_values.split(","))
    methods = tuple(value.strip() for value in args.methods.split(","))
    unknown_methods = set(methods) - set(COLORS)
    if unknown_methods:
        raise ValueError(f"Unknown methods: {sorted(unknown_methods)}")
    seed_map = parse_seed_map(args.seed_map)
    method_seed_map = parse_method_seed_map(args.method_seed_map)
    seeds_by_method_h = {
        (method, h): method_seed_map.get(
            (method, h),
            seed_map.get(h, DEFAULT_METHOD_SEEDS.get((method, h), tuple(SEEDS))),
        )
        for method in methods
        for h in h_values
    }
    data = {
        (method, h, seed): read_particles(final_particle_path(method, h, seed))
        for method in methods
        for h in h_values
        for seed in seeds_by_method_h[(method, h)]
    }
    reference = read_particles(REFERENCE_PATH)
    xlim, ylim = shared_limits([*data.values(), reference])
    xx, yy = np.meshgrid(
        np.linspace(*xlim, GRID_N),
        np.linspace(*ylim, GRID_N),
    )
    evaluation_points = np.vstack([xx.ravel(), yy.ravel()])
    reference_kde = gaussian_kde(
        np.vstack([reference["gNa"], reference["gK"]]),
        weights=reference["weight"],
        bw_method=lambda value: value.scotts_factor() * BW_SCALE,
    )
    reference_density = reference_kde(evaluation_points).reshape(xx.shape)

    fig, axes = plt.subplots(
        1, len(h_values), figsize=(1.71 * len(h_values), 2.15),
        constrained_layout=False, squeeze=False,
    )
    axes = axes[0]
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.17, top=0.84, wspace=0.10)

    for panel, h in enumerate(h_values):
        ax = axes[panel]
        for method_index, method in enumerate(methods):
            for seed in seeds_by_method_h[(method, h)]:
                item = data[(method, h, seed)]
                kde = gaussian_kde(
                    np.vstack([item["gNa"], item["gK"]]),
                    weights=item["weight"],
                    bw_method=lambda value: value.scotts_factor() * BW_SCALE,
                )
                density = kde(evaluation_points).reshape(xx.shape)
                draw_main_contour(
                    ax, xx, yy, density, hpd_level(density, 0.90),
                    COLORS[method], 0.65, "--", 2 + method_index,
                )
                draw_main_contour(
                    ax, xx, yy, density, hpd_level(density, 0.50),
                    COLORS[method], 1.05, "-", 6 + method_index,
                )

        draw_main_contour(
            ax, xx, yy, reference_density, hpd_level(reference_density, 0.90),
            "#111111", 0.85, ":", 12,
        )
        draw_main_contour(
            ax, xx, yy, reference_density, hpd_level(reference_density, 0.50),
            "#111111", 1.35, "-", 13,
        )

        ax.axvline(TRUE_GNA, color="0.25", lw=0.65, zorder=1)
        ax.axhline(TRUE_GK, color="0.25", lw=0.65, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(rf"$h={h:g}$", pad=3)
        ax.set_xlabel(r"$g_{\mathrm{Na}}$", labelpad=1)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=3))
        if panel == 0:
            ax.set_ylabel(r"$g_{\mathrm{K}}$", labelpad=1)
        else:
            ax.tick_params(labelleft=False)

    handles = [
        Line2D([0], [0], color=COLORS[method], lw=1.3, label=LABELS[method])
        for method in methods
    ]
    handles.append(Line2D([0], [0], color="#111111", lw=1.4, label="Reference"))
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.53, 1.015),
        fontsize=5.8,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.75,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / f"{args.output_stem}.pdf"
    fig.savefig(output, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(output)
    print(output.with_suffix(".png"))


if __name__ == "__main__":
    main()

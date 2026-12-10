#!/usr/bin/env python3
"""Two-row NF-kB HPD figure at matched simulator budgets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import contourpy
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import scienceplots  # noqa: F401
from scipy.stats import gaussian_kde


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/nfkb_tilting_experiment_main"
OUT = BASE / "figures/latest_parameter_guidance_2d_budgets"
TARGETS = (5_000_000, 10_000_000, 15_000_000, 20_000_000, 25_000_000)
GUIDED_SEEDS = range(61, 66)
FORWARD = BASE / "forward_distance_median_seed61"
TRUE = {"kc1a": 0.074, "c5a": 2.2e-5, "kbA20": 1.8e-3, "dose": 1.0}
SCALE = {"kc1a": 1.0, "c5a": 1e4, "kbA20": 1e3, "dose": 1.0}
PRIORS = {
    "kc1a": (0.01, 1.0),
    "c5a": (0.1, 6.0),
    "kbA20": (0.5, 8.0),
    "dose": (0.1, 3.0),
}


def guided_run(seed: int) -> Path:
    return BASE / f"guided_parameter_aux_distance_median_cess0_lmax1p0_seed{seed}"


def completed_rounds(run_dir: Path) -> list[dict[str, object]]:
    rounds: list[dict[str, object]] = []
    for path in sorted(run_dir.glob("round_*/summary.json")):
        summary = json.loads(path.read_text().replace(": nan", ": NaN"))
        rounds.append(
            {
                "round_i": int(summary["round"]),
                "cum_paths": int(summary.get("cumulative_simulations", summary.get("cumulative_paths"))),
            }
        )
    if not rounds:
        raise RuntimeError(f"No completed rounds in {run_dir}")
    return rounds


def read_particles(run_dir: Path, round_i: int) -> dict[str, np.ndarray]:
    path = run_dir / f"round_{round_i:02d}" / "particles.csv"
    values = {name: [] for name in (*TRUE, "weight")}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            for name in values:
                values[name].append(float(row[name]))
    arrays = {name: np.asarray(data, dtype=float) for name, data in values.items()}
    weights = arrays["weight"]
    weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    arrays["weight"] = (
        weights / weights.sum()
        if weights.sum() > 0.0
        else np.full_like(weights, 1.0 / len(weights))
    )
    for name, scale in SCALE.items():
        arrays[name] *= scale
    return arrays


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    x, w = x[order], w[order]
    return float(np.interp(q, np.cumsum(w), x))


def parameter_limits(
    systems: list[dict[str, np.ndarray]],
    reference: dict[str, np.ndarray],
    parameter: str,
) -> tuple[float, float]:
    endpoints = [TRUE[parameter] * SCALE[parameter]]
    for particles in (*systems, reference):
        endpoints.extend(
            weighted_quantile(particles[parameter], particles["weight"], q)
            for q in (0.0025, 0.9975)
        )
    low, high = min(endpoints), max(endpoints)
    padding = max(0.08 * (high - low), 1e-12)
    prior_low, prior_high = PRIORS[parameter]
    return max(prior_low, low - padding), min(prior_high, high + padding)


def kde_grid(
    particles: dict[str, np.ndarray],
    x_param: str,
    y_param: str,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray | None:
    x = particles[x_param]
    y = particles[y_param]
    w = particles["weight"]
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w >= 0.0)
    x, y, w = x[mask], y[mask], w[mask]
    if len(x) < 5 or w.sum() <= 0.0:
        return None
    try:
        kde = gaussian_kde(np.vstack([x, y]), weights=w / w.sum())
    except Exception:
        return None
    z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return z if np.all(np.isfinite(z)) and z.max() > 0.0 else None


def hpd_level(z: np.ndarray, mass: float) -> float:
    flat = z.ravel()
    order = np.argsort(flat)[::-1]
    cumulative = np.cumsum(flat[order]) / flat.sum()
    index = np.searchsorted(cumulative, mass)
    return float(flat[order[min(index, len(order) - 1)]])


def contour_hpd(
    ax: plt.Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray | None,
    color: str,
    min_area_fraction: float = 0.02,
) -> None:
    if z is None:
        return
    generator = contourpy.contour_generator(x=xx[0], y=yy[:, 0], z=z)
    for mass, linewidth, linestyle in ((0.90, 0.6, "--"), (0.50, 1.0, "-")):
        segments = generator.lines(hpd_level(z, mass))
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
                ax.plot(segment[:, 0], segment[:, 1], color=color, lw=linewidth, ls=linestyle)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    guided_runs = {seed: guided_run(seed) for seed in GUIDED_SEEDS}
    guided_rounds = {
        seed: completed_rounds(run_dir) for seed, run_dir in guided_runs.items()
    }
    forward_rounds = completed_rounds(FORWARD)
    selected: dict[tuple[str, int, int], dict[str, object]] = {}
    selection_rows: list[dict[str, object]] = []

    for target in TARGETS:
        forward_row = min(
            forward_rounds,
            key=lambda row: abs(int(row["cum_paths"]) - target),
        )
        selected[("forward", 61, target)] = forward_row
        selection_rows.append(
            {
                "method": "forward",
                "seed": 61,
                "target_simulations": target,
                "selected_round": int(forward_row["round_i"]) + 1,
                "selected_simulations": int(forward_row["cum_paths"]),
            }
        )
        for seed in GUIDED_SEEDS:
            row = min(
                guided_rounds[seed],
                key=lambda value: abs(int(value["cum_paths"]) - target),
            )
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

    systems: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    for key, row in selected.items():
        method, seed, _ = key
        run_dir = FORWARD if method == "forward" else guided_runs[seed]
        systems[key] = read_particles(run_dir, int(row["round_i"]))

    reference_round = max(forward_rounds, key=lambda row: int(row["round_i"]))
    reference = read_particles(FORWARD, int(reference_round["round_i"]))

    csv_path = OUT / "nfkb_parameter_guidance_selected_rounds.csv"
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

    pairs = (
        ("kc1a", "c5a", r"$k_{c1a}$", r"$c_{5a}\;(\times 10^{-4})$"),
        ("kbA20", "dose", r"$k_{b,A20}\;(\times 10^{-3})$", r"dose"),
    )
    fig, axes = plt.subplots(2, 5, figsize=(6.85, 3.25), constrained_layout=False)
    guided_color = "#dd6b20"
    forward_color = "#2b6cb0"

    for col, target in enumerate(TARGETS):
        guided_systems = [systems[("guided", seed, target)] for seed in GUIDED_SEEDS]
        forward_system = systems[("forward", 61, target)]
        for row_i, (x_param, y_param, x_label, y_label) in enumerate(pairs):
            ax = axes[row_i, col]
            compared = [forward_system, *guided_systems]
            xlim = parameter_limits(compared, reference, x_param)
            ylim = parameter_limits(compared, reference, y_param)
            xx, yy = np.meshgrid(
                np.linspace(*xlim, 120),
                np.linspace(*ylim, 120),
            )

            contour_hpd(
                ax,
                xx,
                yy,
                kde_grid(forward_system, x_param, y_param, xx, yy),
                forward_color,
            )
            for particles in guided_systems:
                contour_hpd(
                    ax,
                    xx,
                    yy,
                    kde_grid(particles, x_param, y_param, xx, yy),
                    guided_color,
                )
            contour_hpd(
                ax,
                xx,
                yy,
                kde_grid(reference, x_param, y_param, xx, yy),
                "black",
                min_area_fraction=0.0,
            )

            ax.axvline(TRUE[x_param] * SCALE[x_param], color="black", lw=0.5, zorder=1)
            ax.axhline(TRUE[y_param] * SCALE[y_param], color="black", lw=0.5, zorder=1)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            ax.set_xlabel(x_label, labelpad=0.5)
            ax.set_ylabel(y_label if col == 0 else "", labelpad=0.5)
            if row_i == 0:
                ax.set_title(f"{target // 1_000_000}M", pad=2.5)

    fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.075,
        top=0.97,
        wspace=0.22,
        hspace=0.32,
    )
    stem = OUT / "nfkb_parameter_guidance_2d_5M_25M"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(csv_path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Weighted 2D KDE contours for the final NF-kappa-B stability runs."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.stats import gaussian_kde

BASE = Path(
    "data/nfkb_inference_stability/"
    "nfkb_final_full11_fixTNFKB_T200_nobs41_omega10000_sigma0_"
    "goldemAref10000Aprior10000_N300000_P50_M1000"
)
OUT = BASE / "plots_kde_contours"

OBS_DT = 5.0
PAPER_MAIN = os.environ.get("PAPER_MAIN", "0") == "1"
SHOW_A = (32, 25, 20, 16, 10) if PAPER_MAIN else (500, 40, 32, 25, 20, 16, 10, 4)
SEEDS = (42, 43, 44, 45, 46)
ALL_PAIRWISE = os.environ.get("ALL_PAIRWISE", "0") == "1"
PAIRS = (
    (
        ("kc1a", "c5a"),
        ("kc1a", "kbA20"),
        ("kc1a", "dose"),
        ("c5a", "kbA20"),
        ("c5a", "dose"),
        ("kbA20", "dose"),
    )
    if ALL_PAIRWISE
    else (("c5a", "kc1a"), ("c5a", "kbA20"))
)
PARAMS = ("kc1a", "c5a", "kbA20", "dose")
LABELS = {
    "kc1a": r"$k_{c1a}$",
    "c5a": r"$c_{5a}\;(10^{-4})$",
    "kbA20": r"$k_{b,A20}\;(10^{-3})$",
    "dose": r"$\mathrm{dose}$",
}
SCALE = {"kc1a": 1.0, "c5a": 1e4, "kbA20": 1e3, "dose": 1.0}
TRUE = {"kc1a": 0.074, "c5a": 2.2e-5, "kbA20": 0.0018, "dose": 1.0}
COLORS = {"em": "#2166ac", "splitting": "#d6604d"}
REF_COLOR = "#111111"
GRID_N = 190
LEVEL_GRID_N = 180
BW_SCALE = 1.10

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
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


def particle_path(method: str, A: int, seed: int) -> Path:
    if method == "em":
        return (
            BASE
            / "abc_nn_em_P50_nofloor"
            / f"nfkb_em_nn_full11_A{A}_P50_seed{seed}_particles.csv"
        )
    return (
        BASE
        / "abc_nn_kickdriftkick_P50_nofloor"
        / f"nfkb_kickdriftkick_nn_full11_A{A}_P50_seed{seed}_particles.csv"
    )


def reference_path() -> Path:
    return (
        BASE
        / "abc_nn_em_refA10000_P50_p1000_nofloor"
        / "nfkb_em_nn_full11_A10000_P50_seed424242_particles.csv"
    )


def read_final(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty particle file: {path}")
    final_round = max(int(row["round"]) for row in rows)
    rows = [row for row in rows if int(row["round"]) == final_round]
    weights = np.asarray([float(row["weight"]) for row in rows], dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if weights.sum() <= 0:
        raise ValueError(f"invalid final-round weights: {path}")
    result = {"weight": weights / weights.sum()}
    for param in PARAMS:
        result[param] = SCALE[param] * np.asarray(
            [float(row[param]) for row in rows], dtype=float
        )
    return result


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    cdf = np.cumsum(w[order])
    return float(np.interp(q, cdf, x[order]))


def display_limits(
    datasets: list[dict[str, np.ndarray]], param: str
) -> tuple[float, float]:
    lows = [weighted_quantile(data[param], data["weight"], 0.003) for data in datasets]
    highs = [weighted_quantile(data[param], data["weight"], 0.997) for data in datasets]
    low, high = min(lows), max(highs)
    pad = 0.08 * (high - low)
    return low - pad, high + pad


def scaled_scott_factor(kde) -> float:
    return float(kde.scotts_factor() * BW_SCALE)


def fit_kde(data: dict[str, np.ndarray], xparam: str, yparam: str):
    values = np.vstack([data[xparam], data[yparam]])
    return gaussian_kde(
        values,
        weights=data["weight"],
        bw_method=scaled_scott_factor,
    )


def evaluate(kde, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)


def hpd_level(z: np.ndarray, mass: float) -> float:
    ordered = np.sort(z.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    cumulative /= cumulative[-1]
    index = min(int(np.searchsorted(cumulative, mass)), len(ordered) - 1)
    return float(ordered[index])


def kde_with_levels(data: dict[str, np.ndarray], xparam: str, yparam: str):
    kde = fit_kde(data, xparam, yparam)
    xlo, xhi = display_limits([data], xparam)
    ylo, yhi = display_limits([data], yparam)
    xpad = 0.45 * (xhi - xlo)
    ypad = 0.45 * (yhi - ylo)
    xx, yy = np.meshgrid(
        np.linspace(xlo - xpad, xhi + xpad, LEVEL_GRID_N),
        np.linspace(ylo - ypad, yhi + ypad, LEVEL_GRID_N),
    )
    z = evaluate(kde, xx, yy)
    return kde, hpd_level(z, 0.50), hpd_level(z, 0.90)


def segment_length(segment: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(segment, axis=0), axis=1).sum())


def draw_level(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray,
    level: float,
    color: str,
    linewidth: float,
    linestyle: str,
    zorder: int,
) -> None:
    contour = ax.contour(xx, yy, z, levels=[level])
    segments = [segment for segment in contour.allsegs[0] if len(segment) >= 3]
    contour.remove()
    if not segments:
        return
    main_segment = max(segments, key=segment_length)
    ax.add_collection(
        LineCollection(
            [main_segment],
            colors=[color],
            linewidths=[linewidth],
            linestyles=linestyle,
            zorder=zorder,
        )
    )


def draw_hpd(ax, xx, yy, z, level50, level90, color, reference=False):
    draw_level(
        ax,
        xx,
        yy,
        z,
        level90,
        color,
        0.85 if reference else 0.70,
        ":" if reference else "--",
        10 if reference else 2,
    )
    draw_level(
        ax,
        xx,
        yy,
        z,
        level50,
        color,
        1.35 if reference else 1.05,
        "-",
        11 if reference else 3,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reference = read_final(reference_path())
    data: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    for A in SHOW_A:
        for method in ("em", "splitting"):
            for seed in SEEDS:
                path = particle_path(method, A, seed)
                if path.exists():
                    data[(method, A, seed)] = read_final(path)

    all_datasets = [reference, *data.values()]
    limits = {
        param: display_limits(all_datasets, param)
        for param in PARAMS
    }
    if PAPER_MAIN:
        paper_limits = {}
        for param, (low, high) in limits.items():
            extra_pad = 0.12 * (high - low)
            padded_low, padded_high = low - extra_pad, high + extra_pad
            midpoint = TRUE[param] * SCALE[param]
            half_span = 0.384 * (padded_high - padded_low)
            paper_limits[param] = (midpoint - half_span, midpoint + half_span)
    fits = {}
    for xparam, yparam in PAIRS:
        fits[("reference", xparam, yparam)] = kde_with_levels(
            reference, xparam, yparam
        )
        for key, values in data.items():
            fits[(*key, xparam, yparam)] = kde_with_levels(
                values, xparam, yparam
            )

    fig, axes = plt.subplots(
        len(PAIRS),
        len(SHOW_A),
        figsize=(6.85, 1.55 * len(PAIRS) + 0.25),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.06, right=0.995, bottom=0.09, top=0.92, wspace=0.08, hspace=0.16
    )

    for row, (xparam, yparam) in enumerate(PAIRS):
        for column, A in enumerate(SHOW_A):
            ax = axes[row, column]
            xlim = paper_limits[xparam] if PAPER_MAIN else limits[xparam]
            ylim = paper_limits[yparam] if PAPER_MAIN else limits[yparam]
            xx, yy = np.meshgrid(
                np.linspace(*xlim, GRID_N), np.linspace(*ylim, GRID_N)
            )
            for method in ("em", "splitting"):
                for seed in SEEDS:
                    key = (method, A, seed)
                    if key not in data:
                        continue
                    kde, level50, level90 = fits[(*key, xparam, yparam)]
                    draw_hpd(
                        ax,
                        xx,
                        yy,
                        evaluate(kde, xx, yy),
                        level50,
                        level90,
                        COLORS[method],
                    )

            kde, level50, level90 = fits[("reference", xparam, yparam)]
            draw_hpd(
                ax,
                xx,
                yy,
                evaluate(kde, xx, yy),
                level50,
                level90,
                REF_COLOR,
                reference=True,
            )
            ax.axvline(TRUE[xparam] * SCALE[xparam], color="0.25", lw=0.65, zorder=1)
            ax.axhline(TRUE[yparam] * SCALE[yparam], color="0.25", lw=0.65, zorder=1)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.tick_params(labelleft=False, labelbottom=False)
            if row == 0:
                ax.set_title(rf"$h={OBS_DT / A:g}$", pad=4)
            ax.set_xlabel(
                LABELS[xparam] if row == len(PAIRS) - 1 else "",
                labelpad=1,
            )
            if column == 0:
                ax.set_ylabel(LABELS[yparam], labelpad=3)
            if A == 4 and not any(
                ("em", A, seed) in data for seed in SEEDS
            ) and row == 0:
                ax.text(
                    0.97,
                    0.96,
                    "EuM failed",
                    color=COLORS["em"],
                    fontsize=6,
                    ha="right",
                    va="top",
                    transform=ax.transAxes,
                )

    suffix = "_all_pairs" if ALL_PAIRWISE else ""
    if PAPER_MAIN:
        suffix += "_main"
    stem = OUT / f"nfkb_inference_stability_kde_hpd{suffix}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

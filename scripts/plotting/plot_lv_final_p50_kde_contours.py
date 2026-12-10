#!/usr/bin/env python3
"""LV final P=50 numerical-stability KDE HPD contour figure.

This mirrors the final repressilator contour style: one weighted KDE HPD
contour per independent seed, dashed 90% and solid 50%. The display panels are
cropped around the reference plus Strang runs so coarse EuM can visibly leave
the stable posterior region.
"""
from __future__ import annotations

import csv
import os
import zlib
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

BASE = Path(os.environ.get("LV_FINAL_BASE", "data/lv_inference_stability_final"))
OUT = BASE / "plots"
OUT.mkdir(parents=True, exist_ok=True)

OBS_DT = 2.0
SHOW_A = [int(x) for x in os.environ.get("SHOW_A", "200,10,4,2").split(",") if x.strip()]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "42,43,44,45,46").split(",") if x.strip()]
METHODS = [x.strip() for x in os.environ.get("METHODS", "em,stranglt").split(",") if x.strip()]

PARAMS = ["theta1", "theta2", "theta3"]
TRUE = {"theta1": 0.5, "theta2": 0.0025, "theta3": 0.3}
SCALE = {"theta1": 1.0, "theta2": 1.0, "theta3": 1.0}
PLABELS = {"theta1": r"$\theta_1$", "theta2": r"$\theta_2$", "theta3": r"$\theta_3$"}
PAIRS = [("theta2", "theta1"), ("theta2", "theta3")]

REF_METHOD = "em"
REF_A = 10000
REF_SEED = 424242
REF_PARTICLES = 1000

COLORS = {
    "em": "#2166ac",
    "stranglt": "#d6604d",
    "ltlt": "#1b9e77",
    "kickdriftkick": "#7b3294",
}
LABELS = {
    "em": "EuM",
    "stranglt": "Strang",
    "ltlt": "Lie--Trotter",
    "kickdriftkick": "KDK",
}
REF_COLOR = "#111111"

GRID_N = int(os.environ.get("GRID_N", "145"))
LEVEL_GRID_N = int(os.environ.get("LEVEL_GRID_N", "125"))
BW_SCALE = float(os.environ.get("BW_SCALE", "1.10"))
KDE_MAX_POINTS = int(os.environ.get("KDE_MAX_POINTS", "2200"))
LIMIT_QLO = float(os.environ.get("LIMIT_QLO", "0.006"))
LIMIT_QHI = float(os.environ.get("LIMIT_QHI", "0.994"))
LIMIT_PAD_FRAC = float(os.environ.get("LIMIT_PAD_FRAC", "0.24"))
ZOOM_OUT = float(os.environ.get("ZOOM_OUT", "1.0"))
PAD_INCHES = float(os.environ.get("PAD_INCHES", "0.02"))
SHARE_LEFT_LIMITS = os.environ.get("SHARE_LEFT_LIMITS", "1") != "0"
SHOW_LEGEND = os.environ.get("SHOW_LEGEND", "0") != "0"
HIDE_TICK_LABELS = os.environ.get("HIDE_TICK_LABELS", "1") != "0"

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


def particle_path(method: str, A: int, seed: int) -> Path:
    return BASE / f"abc_nn_{method}_P50" / f"{method}_nn_A{A}_P50_seed{seed}_particles.csv"


def reference_path() -> Path:
    return (
        BASE
        / f"abc_nn_{REF_METHOD}_refA{REF_A}_P50_p{REF_PARTICLES}"
        / f"{REF_METHOD}_nn_A{REF_A}_P50_seed{REF_SEED}_particles.csv"
    )


def read_final(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty particle file: {path}")
    rmax = max(int(r["round"]) for r in rows)
    rows = [r for r in rows if int(r["round"]) == rmax]
    w = np.array([float(r["weight"]) for r in rows], dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    out: dict[str, np.ndarray] = {"weight": w, "round": np.array([rmax])}
    for p in PARAMS:
        out[p] = SCALE[p] * np.array([float(r[p]) for r in rows], dtype=float)
    return out


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    mask = np.isfinite(x) & np.isfinite(w) & (w >= 0)
    x = x[mask]
    w = w[mask]
    if len(x) == 0:
        raise ValueError("cannot take quantile of empty array")
    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    order = np.argsort(x)
    xs = x[order]
    cdf = np.cumsum(w[order])
    return float(np.interp(q, cdf, xs))


def make_grid_from_data(
    datasets: list[dict[str, np.ndarray]],
    p1: str,
    p2: str,
    qlo: float,
    qhi: float,
    pad_frac: float,
    n_grid: int,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = []
    ys: list[float] = []
    for data in datasets:
        w = data["weight"]
        xs.extend([weighted_quantile(data[p1], w, qlo), weighted_quantile(data[p1], w, qhi)])
        ys.extend([weighted_quantile(data[p2], w, qlo), weighted_quantile(data[p2], w, qhi)])
    xlo, xhi = min(xs), max(xs)
    ylo, yhi = min(ys), max(ys)
    xpad = pad_frac * (xhi - xlo if xhi > xlo else 1.0)
    ypad = pad_frac * (yhi - ylo if yhi > ylo else 1.0)
    if ZOOM_OUT > 1.0:
        xmid = 0.5 * (xlo + xhi)
        ymid = 0.5 * (ylo + yhi)
        xhalf = 0.5 * (xhi - xlo + 2 * xpad) * ZOOM_OUT
        yhalf = 0.5 * (yhi - ylo + 2 * ypad) * ZOOM_OUT
        xlo, xhi = xmid - xhalf, xmid + xhalf
        ylo, yhi = ymid - yhalf, ymid + yhalf
    else:
        xlo, xhi = xlo - xpad, xhi + xpad
        ylo, yhi = ylo - ypad, yhi + ypad
    x = np.linspace(xlo, xhi, n_grid)
    y = np.linspace(ylo, yhi, n_grid)
    return np.meshgrid(x, y)


def stable_seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def fit_kde(data: dict[str, np.ndarray], p1: str, p2: str, key: tuple[object, ...]):
    x = data[p1]
    y = data[p2]
    w = data["weight"]
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w >= 0)
    x = x[mask]
    y = y[mask]
    w = w[mask]
    if len(x) < 5:
        raise ValueError("too few finite particles for KDE")
    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    if KDE_MAX_POINTS > 0 and len(x) > KDE_MAX_POINTS:
        rng = np.random.default_rng(stable_seed(*key))
        idx = rng.choice(len(x), size=KDE_MAX_POINTS, replace=True, p=w)
        x = x[idx]
        y = y[idx]
        w = np.ones(len(x), dtype=float) / len(x)
    return gaussian_kde(np.vstack([x, y]), weights=w, bw_method=lambda kde: kde.scotts_factor() * BW_SCALE)


def eval_kde(kde, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)


def hpd_level(z: np.ndarray, mass: float) -> float:
    flat = z.ravel()
    order = np.argsort(flat)[::-1]
    cumulative = np.cumsum(flat[order])
    cumulative /= cumulative[-1]
    idx = np.searchsorted(cumulative, mass)
    return float(flat[order[min(idx, len(order) - 1)]])


def segment_length(segment: np.ndarray) -> float:
    if len(segment) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(segment, axis=0), axis=1).sum())


def draw_main_component(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray,
    level: float,
    *,
    color: str,
    linewidth: float,
    linestyle: str,
    zorder: int,
) -> None:
    cs = ax.contour(xx, yy, z, levels=[level], colors=[color], linewidths=[linewidth])
    segments = [seg for seg in cs.allsegs[0] if len(seg) >= 3]
    try:
        cs.remove()
    except Exception:
        for collection in getattr(cs, "collections", []):
            collection.remove()
    if not segments:
        return
    lengths = np.array([segment_length(seg) for seg in segments])
    keep = [segments[int(np.argmax(lengths))]]
    ax.add_collection(
        LineCollection(
            keep,
            colors=[color],
            linewidths=[linewidth],
            linestyles=linestyle,
            alpha=1.0,
            zorder=zorder,
        )
    )


def contour_hpd(ax, xx, yy, z, lv50, lv90, color, lw50, lw90, ls90="--", zorder=2):
    if z.max() <= lv90 or z.max() <= lv50:
        return
    draw_main_component(ax, xx, yy, z, lv90, color=color, linewidth=lw90, linestyle=ls90, zorder=zorder)
    draw_main_component(ax, xx, yy, z, lv50, color=color, linewidth=lw50, linestyle="-", zorder=zorder + 1)


def kde_levels(data: dict[str, np.ndarray], p1: str, p2: str, key: tuple[object, ...]):
    kde = fit_kde(data, p1, p2, key)
    lxx, lyy = make_grid_from_data([data], p1, p2, 0.002, 0.998, 0.55, LEVEL_GRID_N)
    z_level = eval_kde(kde, lxx, lyy)
    return kde, hpd_level(z_level, 0.50), hpd_level(z_level, 0.90)


def main() -> None:
    ref_data = read_final(reference_path())
    data: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    for method in METHODS:
        for A in SHOW_A:
            for seed in SEEDS:
                path = particle_path(method, A, seed)
                if not path.exists():
                    raise FileNotFoundError(path)
                data[(method, A, seed)] = read_final(path)

    kde_cache = {}
    for p1, p2 in PAIRS:
        kde_cache[("ref", REF_A, REF_SEED, p1, p2)] = kde_levels(ref_data, p1, p2, ("ref", p1, p2))
        for method in METHODS:
            for A in SHOW_A:
                for seed in SEEDS:
                    kde_cache[(method, A, seed, p1, p2)] = kde_levels(
                        data[(method, A, seed)], p1, p2, (method, A, seed, p1, p2)
                    )

    fig_height = 1.68 * len(PAIRS) + (0.15 if SHOW_LEGEND else 0.0)
    fig, axes = plt.subplots(
        len(PAIRS),
        len(SHOW_A),
        figsize=(6.85, fig_height),
        constrained_layout=False,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.075, top=0.84, wspace=0.08, hspace=0.10)

    left_limits: dict[tuple[str, str], tuple[tuple[float, float], tuple[float, float]]] = {}
    if SHARE_LEFT_LIMITS:
        left_A = SHOW_A[0]
        stable_method = "stranglt" if "stranglt" in METHODS else METHODS[-1]
        for p1, p2 in PAIRS:
            crop_data = [ref_data] + [data[(stable_method, left_A, seed)] for seed in SEEDS]
            xx, yy = make_grid_from_data(crop_data, p1, p2, LIMIT_QLO, LIMIT_QHI, LIMIT_PAD_FRAC, GRID_N)
            left_limits[(p1, p2)] = ((float(xx.min()), float(xx.max())), (float(yy.min()), float(yy.max())))

    for row, (p1, p2) in enumerate(PAIRS):
        for col, A in enumerate(SHOW_A):
            ax = axes[row, col]
            stable_method = "stranglt" if "stranglt" in METHODS else METHODS[-1]
            if SHARE_LEFT_LIMITS:
                xlim_display, ylim_display = left_limits[(p1, p2)]
                xx, yy = np.meshgrid(
                    np.linspace(xlim_display[0], xlim_display[1], GRID_N),
                    np.linspace(ylim_display[0], ylim_display[1], GRID_N),
                )
            else:
                crop_data = [ref_data] + [data[(stable_method, A, seed)] for seed in SEEDS]
                xx, yy = make_grid_from_data(crop_data, p1, p2, LIMIT_QLO, LIMIT_QHI, LIMIT_PAD_FRAC, GRID_N)
                xlim_display = (float(xx.min()), float(xx.max()))
                ylim_display = (float(yy.min()), float(yy.max()))

            for method in METHODS:
                for seed in SEEDS:
                    kde, lv50, lv90 = kde_cache[(method, A, seed, p1, p2)]
                    z = eval_kde(kde, xx, yy)
                    contour_hpd(
                        ax,
                        xx,
                        yy,
                        z,
                        lv50,
                        lv90,
                        COLORS[method],
                        lw50=0.95,
                        lw90=0.62,
                        zorder=2 if method == "em" else 3,
                    )

            kde, lv50, lv90 = kde_cache[("ref", REF_A, REF_SEED, p1, p2)]
            z = eval_kde(kde, xx, yy)
            contour_hpd(ax, xx, yy, z, lv50, lv90, REF_COLOR, lw50=1.35, lw90=0.85, ls90=":", zorder=10)

            ax.axvline(TRUE[p1] * SCALE[p1], color="0.25", lw=0.65, zorder=1)
            ax.axhline(TRUE[p2] * SCALE[p2], color="0.25", lw=0.65, zorder=1)
            ax.set_xlim(*xlim_display)
            ax.set_ylim(*ylim_display)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))
            if p2 == "theta2":
                ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))

            if row == 0:
                ax.set_title(rf"$h={OBS_DT / A:g}$", pad=4)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(PLABELS[p1], labelpad=1)
            if col == 0:
                ax.set_ylabel(PLABELS[p2], labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            if HIDE_TICK_LABELS:
                ax.tick_params(labelleft=False, labelbottom=False)

    if SHOW_LEGEND:
        legend_order = [m for m in ("stranglt", "ltlt", "kickdriftkick", "em") if m in METHODS]
        handles = [
            Line2D([0], [0], color=COLORS[m], ls="-", lw=1.35, label=LABELS[m])
            for m in legend_order
        ]
        handles.append(Line2D([0], [0], color=REF_COLOR, ls="-", lw=1.35, label=rf"Ref (EuM, $A={REF_A}$)"))
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=min(len(handles), 5),
            bbox_to_anchor=(0.5, 0.985),
            columnspacing=1.25,
        )

    a_tag = "_".join(f"A{A}" for A in SHOW_A)
    method_tag = "_vs_".join(METHODS)
    limit_tag = "_leftlimits" if SHARE_LEFT_LIMITS else ""
    legend_tag = "" if SHOW_LEGEND else "_nolegend"
    tick_tag = "_noticklabels" if HIDE_TICK_LABELS else ""
    stem = OUT / f"lv_final_p50_kde_hpd_{method_tag}_{a_tag}_theta2x_raw{limit_tag}_honly{legend_tag}{tick_tag}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=PAD_INCHES)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

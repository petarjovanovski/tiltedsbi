#!/usr/bin/env python3
"""P=50 repressilator numerical-stability KDE HPD contour figure.

This mirrors the tilting figure style: one weighted KDE HPD contour per
independent run, dashed 90% and solid 50%. HPD levels are computed on wide
per-run grids, while the displayed panels are cropped around the EuM A=10000
reference and Lamperti runs so coarse EuM can leave the frame.
"""
from __future__ import annotations

import csv
import os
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
    "data/repressilator_inference_stability/"
    "repressilator_full4_k20_x0_40_20_60_T100_obs2_sigma0_"
    "goldemAref10000Aprior10000_N300000"
)
OUT = BASE / "plots"
OUT.mkdir(parents=True, exist_ok=True)

OBS_DT = 2.0
SHOW_A = [int(x) for x in os.environ.get("SHOW_A", "200,100,40,20").split(",") if x.strip()]
SEEDS = [42, 43, 44, 45, 46]
PARTICLES = int(os.environ.get("PARTICLES", "10000"))
REF_METHOD = "em"
REF_A = 10000
REF_SEED = 42
REF_PARTICLES = int(os.environ.get("REF_PARTICLES", "1000"))

PARAMS = ["alpha0", "alpha", "n", "beta"]
PLABELS = {
    "alpha0": r"$\alpha_0$",
    "alpha": r"$\alpha$",
    "n": r"$n$",
    "beta": r"$\beta$",
}
TRUE = {"alpha0": 1.0, "alpha": 1000.0, "n": 2.0, "beta": 5.0}
ALL_PAIRWISE = os.environ.get("ALL_PAIRWISE", "0") == "1"
PAIRS = (
    [
        ("alpha0", "alpha"),
        ("alpha0", "n"),
        ("alpha0", "beta"),
        ("alpha", "n"),
        ("alpha", "beta"),
        ("n", "beta"),
    ]
    if ALL_PAIRWISE
    else [("alpha0", "alpha"), ("alpha0", "n")]
)
XLIMS = {
    200: (-1.15, 5.20),
    100: (-1.25, 6.10),
    40: (-1.35, 6.70),
    20: (-1.35, 5.30),
}
YLIMS = {
    ("alpha", 200): (865.0, 1220.0),
    ("alpha", 100): (860.0, 1225.0),
    ("alpha", 40): (880.0, 1215.0),
    ("alpha", 20): (875.0, 1225.0),
    ("n", 200): (1.72, 2.42),
    ("n", 100): (1.72, 2.45),
    ("n", 40): (1.72, 2.36),
    ("n", 20): (1.70, 2.36),
}

COLORS = {"split": "#d6604d", "em": "#2166ac"}
LABELS = {"split": "Lamperti", "em": "EuM"}
REF_COLOR = "#111111"
GRID_N = int(os.environ.get("GRID_N", "190"))
LEVEL_GRID_N = int(os.environ.get("LEVEL_GRID_N", "180"))
BW_SCALE = 1.10
KDE_MAX_POINTS = int(os.environ.get("KDE_MAX_POINTS", "0"))
KDE_RNG = np.random.default_rng(20260707)
ZOOM_OUT = float(os.environ.get("ZOOM_OUT", "1.65"))
OPAQUE = os.environ.get("OPAQUE", "1") == "1"
SHOW_LEGEND = os.environ.get("SHOW_LEGEND", "0") != "0"
PAD_INCHES = float(os.environ.get("PAD_INCHES", "0.02"))
SHARE_AXES = os.environ.get("SHARE_AXES", "1") == "1"
TIGHT_LAYOUT = os.environ.get("TIGHT_LAYOUT", "1") == "1"
LIMIT_QLO = float(os.environ.get("LIMIT_QLO", "0.003"))
LIMIT_QHI = float(os.environ.get("LIMIT_QHI", "0.997"))
LIMIT_PAD_FRAC = float(os.environ.get("LIMIT_PAD_FRAC", "0.08"))
LIMIT_STABLE_ONLY = os.environ.get("LIMIT_STABLE_ONLY", "0") == "1"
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


def particle_path(method: str, A: int, seed: int, particles: int = PARTICLES) -> Path:
    return (
        BASE
        / f"abc_direct_bank_{method}_A{A}_P50_N{particles}_R20_seed{seed}"
        / f"repressilator_{method}_nn_full_full4_A{A}_P50_seed{seed}_particles.csv"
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
    out: dict[str, np.ndarray] = {"weight": w}
    for p in PARAMS:
        out[p] = np.array([float(r[p]) for r in rows], dtype=float)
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
    x = np.linspace(xlo - xpad, xhi + xpad, n_grid)
    y = np.linspace(ylo - ypad, yhi + ypad, n_grid)
    return np.meshgrid(x, y)


def fit_kde(data: dict[str, np.ndarray], p1: str, p2: str):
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
        idx = KDE_RNG.choice(len(x), size=KDE_MAX_POINTS, replace=True, p=w)
        x = x[idx]
        y = y[idx]
        w = np.ones(len(x), dtype=float) / len(x)
    return gaussian_kde(np.vstack([x, y]), weights=w, bw_method=lambda kde: kde.scotts_factor() * BW_SCALE)


def eval_kde(kde, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)


def expand_limits(lims: tuple[float, float], factor: float) -> tuple[float, float]:
    if factor <= 1.0:
        return lims
    lo, hi = lims
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * factor
    return mid - half, mid + half


def union_limits(limits: list[tuple[float, float]]) -> tuple[float, float]:
    return min(lo for lo, _ in limits), max(hi for _, hi in limits)


def padded_limits(lims: tuple[float, float], pad_frac: float) -> tuple[float, float]:
    lo, hi = lims
    pad = pad_frac * (hi - lo if hi > lo else 1.0)
    return lo - pad, hi + pad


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


def draw_main_components(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray,
    level: float,
    *,
    color: str,
    alpha: float,
    linewidth: float,
    linestyle: str,
    zorder: int,
) -> None:
    # Matplotlib already computes contour components robustly. We immediately
    # remove the temporary artist and redraw only the dominant components, which
    # suppresses tiny detached KDE islands without imposing a Gaussian shape.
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
    collection = LineCollection(
        keep,
        colors=[color],
        linewidths=[linewidth],
        linestyles=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_collection(collection)


def contour_hpd(ax, xx, yy, z, lv50, lv90, color, alpha, lw50, lw90, ls90="--", zorder=2):
    if z.max() <= lv90 or z.max() <= lv50:
        return
    draw_main_components(ax, xx, yy, z, lv90, color=color, alpha=alpha, linewidth=lw90, linestyle=ls90, zorder=zorder)
    draw_main_components(ax, xx, yy, z, lv50, color=color, alpha=alpha, linewidth=lw50, linestyle="-", zorder=zorder + 1)


def kde_levels(data: dict[str, np.ndarray], p1: str, p2: str) -> tuple[object, float, float]:
    kde = fit_kde(data, p1, p2)
    lxx, lyy = make_grid_from_data([data], p1, p2, 0.002, 0.998, 0.55, LEVEL_GRID_N)
    z_level = eval_kde(kde, lxx, lyy)
    return kde, hpd_level(z_level, 0.50), hpd_level(z_level, 0.90)


def main() -> None:
    data: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    ref_data = read_final(particle_path(REF_METHOD, REF_A, REF_SEED, REF_PARTICLES))
    data[("ref", REF_A, REF_SEED)] = ref_data
    for method in ("split", "em"):
        for A in SHOW_A:
            for seed in SEEDS:
                path = particle_path(method, A, seed)
                if not path.exists():
                    raise FileNotFoundError(path)
                data[(method, A, seed)] = read_final(path)

    kde_cache = {}
    for p1, p2 in PAIRS:
        kde_cache[("ref", REF_A, REF_SEED, p1, p2)] = kde_levels(ref_data, p1, p2)
        for method in ("split", "em"):
            for A in SHOW_A:
                for seed in SEEDS:
                    kde_cache[(method, A, seed, p1, p2)] = kde_levels(data[(method, A, seed)], p1, p2)

    fig_width = 2.8 if len(SHOW_A) == 1 else 6.85
    fig_height = 1.68 * len(PAIRS) + (0.15 if SHOW_LEGEND else 0.0)
    fig, axes = plt.subplots(len(PAIRS), len(SHOW_A), figsize=(fig_width, fig_height), constrained_layout=False, squeeze=False)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.075, top=0.84, wspace=0.08, hspace=0.16)
    shared_xlim = union_limits([expand_limits(XLIMS[A], ZOOM_OUT) for A in SHOW_A])
    shared_ylim = {
        p2: union_limits([expand_limits(YLIMS[(p2, A)], ZOOM_OUT) for A in SHOW_A])
        for _, p2 in PAIRS
        if (p2, SHOW_A[0]) in YLIMS
    }
    param_limits: dict[str, tuple[float, float]] = {}
    if ALL_PAIRWISE:
        if LIMIT_STABLE_ONLY:
            coarsest_A = min(SHOW_A)
            all_data = [ref_data]
            all_data += [data[("split", A, seed)] for A in SHOW_A for seed in SEEDS]
            all_data += [data[("em", A, seed)] for A in SHOW_A if A != coarsest_A for seed in SEEDS]
        else:
            all_data = list(data.values())
        for p in PARAMS:
            lo = min(weighted_quantile(d[p], d["weight"], LIMIT_QLO) for d in all_data)
            hi = max(weighted_quantile(d[p], d["weight"], LIMIT_QHI) for d in all_data)
            param_limits[p] = expand_limits(padded_limits((lo, hi), LIMIT_PAD_FRAC), ZOOM_OUT)

    for row, (p1, p2) in enumerate(PAIRS):
        for col, A in enumerate(SHOW_A):
            ax = axes[row, col]
            if ALL_PAIRWISE:
                xlim_display = param_limits[p1]
                ylim_display = param_limits[p2]
            elif SHARE_AXES:
                xlim_display = shared_xlim
                ylim_display = shared_ylim[p2]
            else:
                xlim_display = expand_limits(XLIMS[A], ZOOM_OUT)
                ylim_display = expand_limits(YLIMS[(p2, A)], ZOOM_OUT)

            if SHARE_AXES or ALL_PAIRWISE:
                xx, yy = np.meshgrid(
                    np.linspace(xlim_display[0], xlim_display[1], GRID_N),
                    np.linspace(ylim_display[0], ylim_display[1], GRID_N),
                )
            else:
                # Crop around the stable posterior region. Coarse EuM is allowed to be partially clipped.
                crop_data = [ref_data] + [data[("split", A, seed)] for seed in SEEDS]
                xx, yy = make_grid_from_data(crop_data, p1, p2, 0.006, 0.994, 0.22, GRID_N)

            for seed in SEEDS:
                kde, lv50, lv90 = kde_cache[("em", A, seed, p1, p2)]
                z = eval_kde(kde, xx, yy)
                contour_hpd(ax, xx, yy, z, lv50, lv90, COLORS["em"], alpha=1.0 if OPAQUE else 0.38, lw50=1.0, lw90=0.65, zorder=2)

            for seed in SEEDS:
                kde, lv50, lv90 = kde_cache[("split", A, seed, p1, p2)]
                z = eval_kde(kde, xx, yy)
                contour_hpd(ax, xx, yy, z, lv50, lv90, COLORS["split"], alpha=1.0 if OPAQUE else 0.50, lw50=1.0, lw90=0.65, zorder=3)

            kde, lv50, lv90 = kde_cache[("ref", REF_A, REF_SEED, p1, p2)]
            z = eval_kde(kde, xx, yy)
            contour_hpd(ax, xx, yy, z, lv50, lv90, REF_COLOR, alpha=1.0, lw50=1.35, lw90=0.85, ls90=":", zorder=10)

            ax.axvline(TRUE[p1], color="0.25", lw=0.65, alpha=1.0, zorder=1)
            ax.axhline(TRUE[p2], color="0.25", lw=0.65, alpha=1.0, zorder=1)
            ax.set_xlim(*xlim_display)
            ax.set_ylim(*ylim_display)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))

            if row == 0:
                ax.set_title(rf"$h={OBS_DT / A:g}$", pad=4)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(PLABELS[p1], labelpad=1)
            if col == 0:
                ax.set_ylabel(PLABELS[p2])
            else:
                ax.tick_params(labelleft=False)
            if HIDE_TICK_LABELS:
                ax.tick_params(labelleft=False, labelbottom=False)

    if SHOW_LEGEND:
        handles = [
            Line2D([0], [0], color=COLORS["split"], ls="-", lw=1.35, label=LABELS["split"]),
            Line2D([0], [0], color=COLORS["em"], ls="-", lw=1.35, label=LABELS["em"]),
            Line2D([0], [0], color=REF_COLOR, ls="-", lw=1.35, label=rf"Ref (EuM, $A={REF_A}$)"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.985), columnspacing=1.5)

    a_tag = "_".join(f"A{A}" for A in SHOW_A)
    zoom_value = f"{ZOOM_OUT:g}".replace(".", "p")
    zoom_tag = "" if ZOOM_OUT <= 1.0 else f"_zoom{zoom_value}"
    opaque_tag = "_opaque" if OPAQUE else ""
    legend_tag = "" if SHOW_LEGEND else "_nolegend"
    tick_tag = "_noticklabels" if HIDE_TICK_LABELS else ""
    share_tag = "_sharedaxes" if SHARE_AXES else ""
    tight_tag = "_tightlayout" if TIGHT_LAYOUT else ""
    pairs_tag = "_allpairs" if ALL_PAIRWISE else ""
    limit_tag = "_stablelimits" if LIMIT_STABLE_ONLY else ""
    stem = OUT / f"repressilator_p50_N{PARTICLES}_kde_hpd_emrefA10000_{a_tag}_cropped{zoom_tag}{opaque_tag}{legend_tag}{tick_tag}{share_tag}{tight_tag}{pairs_tag}{limit_tag}"
    if TIGHT_LAYOUT:
        fig.tight_layout(pad=0.35, h_pad=0.8, w_pad=0.6)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=PAD_INCHES)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

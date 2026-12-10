#!/usr/bin/env python3
"""Median paired absolute HH summary errors versus timestep h.

Reference is the fine EM path (h_ref = 0.0001) shared per seed.
All 4 methods (EM, LS, LT, Milstein) plotted on each panel.

Input:
    data/compare_sweep/hh_compare_summary_emref_hgrid_true_theta_1000paths/hh_compare_summary_all.csv

Output (same directory):
    hh_summary_rmse_pub.{pdf,png}

Run from repo root:
    MPLCONFIGDIR=/tmp/mplconfig .venv/bin/python experiments/plotting/plot_hodgkin_huxley_summary_accuracy.py
"""
from pathlib import Path
import csv
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ── JASA rcParams ──────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":          "STIXGeneral",
    "mathtext.fontset":     "stix",
    "font.size":            9,
    "axes.titlesize":       9,
    "axes.labelsize":       9,
    "xtick.labelsize":      8,
    "ytick.labelsize":      8,
    "legend.fontsize":      8,
    "legend.frameon":       False,
    "legend.handlelength":  2.0,
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "xtick.major.size":     3.5,
    "ytick.major.size":     3.5,
    "axes.linewidth":       0.8,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "lines.linewidth":      1.3,
})

# ── Paths ──────────────────────────────────────────────────────────────────
DATA = Path(os.environ.get(
    "HH_SUMMARY_CSV",
    "data/compare_sweep/hh_compare_summary_native_gNa50_gK5_N200_10000paths/hh_compare_summary_all.csv",
))
OUT  = DATA.parent

# ── Method styles ──────────────────────────────────────────────────────────
METHOD_ORDER = ["em", "split", "lt", "milstein"]
METHOD_STYLE = {
    "em":       dict(color="#2166ac", marker="o", ls="-",  label="EuM"),
    "split":    dict(color="#d6604d", marker="o", ls="-",  label="Strang"),
    "lt":       dict(color="#1a9641", marker="o", ls="-",  label="Lie-Trotter"),
    "milstein": dict(color="#762a83", marker="o", ls="-",  label="Split Milstein"),
}

# ── Summary statistics ─────────────────────────────────────────────────────
STATS = [
    ("spike_count", r"$|\Delta\,\#\mathrm{spikes}|$"),
    ("rest_mean",   r"$|\Delta\bar{V}_{\mathrm{rest}}|$ (mV)"),
    ("rest_std",    r"$|\Delta\sigma_{V_{\mathrm{rest}}}|$ (mV)"),
    ("mean_v",      r"$|\Delta\bar{V}|$ (mV)"),
    ("std_v",       r"$|\Delta\sigma_V|$ (mV)"),
    ("skew_v",      r"$|\Delta\,\mathrm{skew}(V)|$"),
    ("kurt_v",      r"$|\Delta\,\mathrm{kurt}(V)|$"),
]

# ── Load data ──────────────────────────────────────────────────────────────
print("Loading data ...")
rows = []
with DATA.open("r", newline="") as f:
    for r in csv.DictReader(f):
        rows.append({
            "seed":   int(r["seed"]),
            "method": r["method"],
            "h":      float(r["h"]),
            **{k: float(r[k])          for k, _ in STATS},
            **{f"ref_{k}": float(r[f"ref_{k}"]) for k, _ in STATS},
        })
print(f"  {len(rows)} rows loaded.")

# ── Compute per-seed absolute errors, then median + IQR ───────────────────
H_ALL    = sorted({r["h"]    for r in rows})
SEEDS_ALL = sorted({r["seed"] for r in rows})

# Per-seed absolute error |stat - ref_stat|
per_seed = {}   # (method, h, seed, stat_key) -> float
for r in rows:
    for k, _ in STATS:
        per_seed[(r["method"], r["h"], r["seed"], k)] = abs(r[k] - r[f"ref_{k}"])

# Aggregate: median + IQR across seeds
rmse_med = {}; rmse_q25 = {}; rmse_q75 = {}
for m in METHOD_ORDER:
    for h in H_ALL:
        for k, _ in STATS:
            vals = [per_seed[(m, h, s, k)] for s in SEEDS_ALL
                    if (m, h, s, k) in per_seed]
            if vals:
                a = np.array(vals)
                rmse_med[(m, h, k)] = float(np.median(a))
                rmse_q25[(m, h, k)] = float(np.percentile(a, 25))
                rmse_q75[(m, h, k)] = float(np.percentile(a, 75))

# ── Figure: 2 rows × 4 cols (7 RMSE panels + 1 legend) ───────────────────
NCOLS, NROWS = 4, 2
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(7.0, 3.8), constrained_layout=False)
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.12, top=0.90,
                    hspace=0.58, wspace=0.48)
axes_flat = axes.ravel()

for idx, (k, ylabel) in enumerate(STATS):
    ax = axes_flat[idx]

    for m in METHOD_ORDER:
        sty  = METHOD_STYLE[m]
        col  = sty["color"]
        h_arr = [h for h in H_ALL if (m, h, k) in rmse_med]
        y_med = [rmse_med[(m, h, k)] for h in h_arr]
        y_q25 = [rmse_q25[(m, h, k)] for h in h_arr]
        y_q75 = [rmse_q75[(m, h, k)] for h in h_arr]

        ax.fill_between(h_arr, y_q25, y_q75, color=col, alpha=0.18)
        ax.plot(h_arr, y_med,
                color=col, marker=sty["marker"], ls=sty["ls"],
                ms=3.5, lw=1.3, label=sty["label"])

    ax.set_xscale("log")
    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xlabel(r"$h$", labelpad=1)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.tick_params(axis="x", which="major", labelrotation=35)
    plt.setp(ax.xaxis.get_majorticklabels(), ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Auto log y-scale when range is large
    vals = [rmse_med[(m, h, k)] for m in METHOD_ORDER for h in H_ALL if (m, h, k) in rmse_med]
    vmax = max(vals)
    vmin_pos = min((v for v in vals if v > 0), default=1e-9)
    if vmax / max(vmin_pos, 1e-9) > 50:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())

# ── Legend panel ───────────────────────────────────────────────────────────
leg_ax = axes_flat[len(STATS)]
leg_ax.set_axis_off()
handles = [
    Line2D([0], [0], color=METHOD_STYLE[m]["color"],
           ls="-", lw=1.8, label=METHOD_STYLE[m]["label"])
    for m in METHOD_ORDER
]
leg_ax.legend(handles=handles, loc="center", fontsize=8.5,
              frameon=False, handlelength=2.0, labelspacing=0.6)

# ── Hide unused panels ─────────────────────────────────────────────────────
for idx in range(len(STATS) + 1, NCOLS * NROWS):
    axes_flat[idx].set_axis_off()

fig.suptitle(
    r"Summary statistics error vs. timestep $h$",
    fontsize=9, y=0.97,
)

for fmt in ("pdf", "png"):
    kw = dict(bbox_inches="tight")
    if fmt == "png":
        kw["dpi"] = 300
    fig.savefig(OUT / f"hh_summary_rmse_pub.{fmt}", **kw)
plt.close(fig)
print(f"saved → {OUT}/hh_summary_rmse_pub.{{pdf,png}}")

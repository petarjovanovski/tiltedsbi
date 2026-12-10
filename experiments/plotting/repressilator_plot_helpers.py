"""Particle readers and weighted KDEs used by the Repressilator paper figure."""
from __future__ import annotations

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

BANK_SIZE = 50
TRUE = {"alpha": 1000.0, "beta": 5.0, "n": 2.0}
PRIORS = {"alpha": (0.0, 10000.0), "beta": (0.0, 40.0), "n": (0.0, 40.0)}

def read_rounds(run_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cumulative_paths = 0.0
    with (run_dir / "round_summary.csv").open() as f:
        for row in csv.DictReader(f):
            proposals = row.get("number_of_proposals", row.get("n_proposed"))
            n_proposed = float(proposals) if proposals not in ("", "nan") else 0.0
            if "cumulative_simulations" in row:
                cumulative_paths = float(row["cumulative_simulations"])
            else:
                cumulative_paths += n_proposed * BANK_SIZE
            row["round_i"] = int(row["round"])
            row["cum_paths"] = cumulative_paths
            rows.append(row)
    return rows


def read_particles(run_dir: Path, round_i: int) -> dict[str, np.ndarray]:
    path = run_dir / f"round_{round_i:02d}" / "particles.csv"
    values = {"alpha": [], "beta": [], "n": [], "weight": []}
    with path.open() as f:
        for row in csv.DictReader(f):
            for key in values:
                values[key].append(float(row[key]))
    arrays = {key: np.asarray(value, dtype=float) for key, value in values.items()}
    weights = np.where(np.isfinite(arrays["weight"]) & (arrays["weight"] > 0), arrays["weight"], 0.0)
    arrays["weight"] = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights) / len(weights)
    return arrays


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
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w >= 0)
    x, y, w = x[mask], y[mask], w[mask]
    if len(x) < 5 or w.sum() <= 0:
        return None
    try:
        kde = gaussian_kde(np.vstack([x, y]), weights=w / w.sum())
    except Exception:
        return None
    z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return z if np.all(np.isfinite(z)) and z.max() > 0 else None


def hpd_level(z: np.ndarray, mass: float) -> float:
    flat = z.ravel()
    order = np.argsort(flat)[::-1]
    cumulative = np.cumsum(flat[order]) / flat.sum()
    idx = np.searchsorted(cumulative, mass)
    return float(flat[order[min(idx, len(order) - 1)]])


def contour_hpd(
    ax: plt.Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray | None,
    color: str,
    alpha: float,
    lw50: float,
    lw90: float,
    ls50: str = "-",
    ls90: str = "-",
) -> None:
    if z is None:
        return
    level90 = hpd_level(z, 0.90)
    level50 = hpd_level(z, 0.50)
    if not (z.min() < level90 < z.max() and z.min() < level50 < z.max()):
        return
    ax.contour(xx, yy, z, levels=[level90], colors=[color], linewidths=[lw90], linestyles=[ls90], alpha=alpha)
    ax.contour(xx, yy, z, levels=[level50], colors=[color], linewidths=[lw50], linestyles=[ls50], alpha=alpha)


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    x, w = x[order], w[order]
    return float(np.interp(q, np.cumsum(w), x))


def parameter_limits(
    systems: list[dict[str, np.ndarray]],
    reference: dict[str, np.ndarray],
    parameter: str,
) -> tuple[float, float]:
    endpoints = [TRUE[parameter]]
    for particles in systems:
        endpoints.extend(
            weighted_quantile(particles[parameter], particles["weight"], q)
            for q in (0.0025, 0.9975)
        )
    endpoints.extend(
        weighted_quantile(reference[parameter], reference["weight"], q)
        for q in (0.0025, 0.9975)
    )
    low, high = min(endpoints), max(endpoints)
    padding = max(0.08 * (high - low), 1e-12)
    prior_low, prior_high = PRIORS[parameter]
    return max(prior_low, low - padding), min(prior_high, high + padding)

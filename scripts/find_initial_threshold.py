#!/usr/bin/env python3
"""
Compute h0 = sqrt(quantile(||z_i - z_obs||^2)) over prior predictive samples.

Plain squared Euclidean distance in whitened summary space:
  z_i = chol^{-1}(s_i - mu),  mu and chol from prior summaries.
No R matrix, no elite fitting.
"""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import torch


def load_prior_x(path, n, d, t):
    """Load (N, D, T) float32 from binary with uint64 header (N, D, T)."""
    with open(path, "rb") as f:
        f.seek(3 * 8)  # skip header
        data = np.fromfile(f, dtype=np.float32).reshape(n, d, t)
    return data


def load_obs_csv(path, obs_dim=3):
    cols3 = ["yP1", "yP2", "yP3"]
    cols6 = ["yM1", "yP1", "yM2", "yP2", "yM3", "yP3"]
    cols = cols6 if obs_dim == 6 else cols3
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"obs CSV missing columns: {missing}")
    # shape (D, T) → (T, D) then transposed
    T = len(df)
    obs = np.stack([df[c].values for c in cols], axis=0).astype(np.float32)  # (D, T)
    return obs  # (D, T)


def preprocess(x, log_input, clip_max):
    if log_input:
        x = np.log1p(np.maximum(x, 0.0))
    if clip_max > 0:
        x = np.clip(x, None, clip_max)
    return x


@torch.no_grad()
def run_nn(model, x_np, batch_size, device):
    """x_np: (N, D, T) float32 → summaries (N, S) float32."""
    N = x_np.shape[0]
    out = []
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(x_np[i:i + batch_size]).to(device)
        sb = model(xb).cpu().numpy()
        out.append(sb)
        if (i // batch_size) % 10 == 0:
            print(f"  NN inference {i}/{N}", flush=True)
    return np.concatenate(out, axis=0)  # (N, S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--obs-csv",  default="")
    ap.add_argument("--obs-dim",  type=int, default=3)
    ap.add_argument("--quantile", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=10000)
    ap.add_argument("--out", default="",
                    help="path to write result JSON (default: <data-dir>/initial_threshold.json)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "lightning" / "metadata.json").read_text())

    n      = meta["n"]
    d      = meta["state_dim"]
    t      = meta["data_length"]
    log_in = meta.get("log_input", False)
    clip   = meta.get("clip_input_max", 0.0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = torch.jit.load(meta["torchscript"], map_location=device)
    model.eval()

    # --- prior predictive summaries ---
    # x_bin in metadata is stored relative to the project root, not data_dir.
    x_bin = Path(meta["x_bin"])
    print(f"Loading prior trajectories from {x_bin} (N={n}, D={d}, T={t})")
    x_prior = load_prior_x(x_bin, n, d, t)
    x_prior = preprocess(x_prior, log_in, clip)
    print("Running NN on prior samples...")
    s_prior = run_nn(model, x_prior, args.batch_size, device)  # (N, S)
    del x_prior

    # --- whitening: fit mu and chol from prior summaries ---
    mu   = s_prior.mean(axis=0)                   # (S,)
    cov  = np.cov(s_prior.T)                      # (S, S)
    chol = np.linalg.cholesky(cov)                # lower triangular

    # --- observed summary ---
    if args.obs_csv:
        obs_csv = Path(args.obs_csv)
    else:
        cal_summary = data_dir / "gaussian_calibration" / "summary.json"
        obs_csv = Path(json.loads(cal_summary.read_text())["obs_csv"])
    print(f"Loading obs from {obs_csv}")
    obs_traj = load_obs_csv(obs_csv, args.obs_dim)          # (D, T)
    obs_traj = preprocess(obs_traj[None], log_in, clip)[0]  # still (D, T)
    obs_tensor = torch.from_numpy(obs_traj[None]).to(device)
    with torch.no_grad():
        s_obs = model(obs_tensor).cpu().numpy()[0]          # (S,)

    # --- whitened distances (plain Euclidean, no R) ---
    z_prior = np.linalg.solve(chol, (s_prior - mu).T).T    # (N, S)
    z_obs   = np.linalg.solve(chol, s_obs - mu)             # (S,)
    dist2   = ((z_prior - z_obs) ** 2).sum(axis=1)          # (N,)

    h0 = float(np.sqrt(np.quantile(dist2, args.quantile)))

    print(f"\nh0 = {h0:.6f}  (q={args.quantile}, N={n})")
    print(f"dist2 stats: min={dist2.min():.4f}  median={np.median(dist2):.4f}  max={dist2.max():.4f}")

    out_path = Path(args.out) if args.out else data_dir / "initial_threshold.json"
    result = {
        "h0": h0,
        "quantile": args.quantile,
        "n": n,
        "dist2_min":    float(dist2.min()),
        "dist2_median": float(np.median(dist2)),
        "dist2_max":    float(dist2.max()),
        "obs_csv":      str(obs_csv),
    }
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

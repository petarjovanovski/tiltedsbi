#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 8:00:00
#SBATCH -J rep_data_K20_wide
#SBATCH -o logs/rep_data_K20_wide_%j.out
#SBATCH -e logs/rep_data_K20_wide_%j.err

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

module load SoftwareTree/Milan
module load GCC/12.3.0

./build/rep_prepare_data_K20 \
  --out_dir       data/rep_partial_K20_A10_T10_N1M_wide \
  --N_prior       1000000 \
  --A             10 \
  --T             10 \
  --obs_dt        0.2 \
  --sigma_obs     5.0 \
  --prior_alpha_lo 0 \
  --prior_alpha_hi 10000 \
  --prior_n_lo    0 \
  --prior_n_hi    40 \
  --prior_beta_lo 0 \
  --prior_beta_hi 40 \
  --threads       48

echo "done"

#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 1:00:00
#SBATCH -J rep_thresh_K20_wide
#SBATCH -o logs/rep_thresh_K20_wide_%j.out
#SBATCH -e logs/rep_thresh_K20_wide_%j.err

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

module load SoftwareTree/Milan
module load GCC/12.3.0
module load bioconda/bio-suite-py3.12-torch

DATA_DIR="data/rep_partial_K20_A10_T10_N1M_wide"

python experiments/calibration/find_initial_threshold.py \
  --data-dir  "${DATA_DIR}" \
  --obs-dim   3 \
  --quantile  0.5 \
  --batch-size 10000

echo "done"

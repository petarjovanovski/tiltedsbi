#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 1:00:00
#SBATCH -J rep_cal_gauss_K20_wide
#SBATCH -o logs/rep_cal_gauss_K20_wide_%j.out
#SBATCH -e logs/rep_cal_gauss_K20_wide_%j.err

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

module load SoftwareTree/Milan
module load GCC/12.3.0
module load bioconda/bio-suite-py3.12-torch

DATA_DIR="data/rep_partial_K20_A10_T10_N1M_wide"

# Training writes the metadata, including its actual preprocessing settings.
test -f "${DATA_DIR}/lightning/metadata.json"

./build_torch/rep_calibrate_gaussian \
  --data-dir "${DATA_DIR}"

echo "done"

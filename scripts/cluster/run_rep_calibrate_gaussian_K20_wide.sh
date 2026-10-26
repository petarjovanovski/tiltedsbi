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
cd ~/CASRProject
mkdir -p logs

module load SoftwareTree/Milan
module load GCC/12.3.0
module load bioconda/bio-suite-py3.12-torch

DATA_DIR="data/rep_partial_K20_A10_T10_N1M_wide"

python scripts/write_lightning_metadata.py \
  --x-bin        "${DATA_DIR}/prior_x_N1000000_D3_T51.bin" \
  --theta-bin    "${DATA_DIR}/prior_theta_N1000000_P3.bin" \
  --out-dir      "${DATA_DIR}/lightning" \
  --torchscript-name rep_regressor_K20_wide.pt \
  --log-target

./build_torch/rep_calibrate_gaussian \
  --data-dir "${DATA_DIR}"

echo "done"

#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p gpua40
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:a40:1
#SBATCH -t 48:00:00
#SBATCH -J train_rep_K20_wide
#SBATCH -o logs/train_rep_K20_wide_%j.out
#SBATCH -e logs/train_rep_K20_wide_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
mkdir -p "$PROJECT/logs"

module --force purge
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

source "$HOME/venvs/tiltedsbi/bin/activate"
cd "$PROJECT"

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

DATA_DIR="$PROJECT/data/rep_partial_K20_A10_T10_N1M_wide"
X_BIN="${DATA_DIR}/prior_x_N1000000_D3_T51.bin"
THETA_BIN="${DATA_DIR}/prior_theta_N1000000_P3.bin"
OUT_DIR="${DATA_DIR}/lightning"

python "$PROJECT/scripts/training/train_summary_network.py" \
  --x-bin        "$X_BIN" \
  --theta-bin    "$THETA_BIN" \
  --out-dir      "$OUT_DIR" \
  --epochs       1000 \
  --patience     30 \
  --batch-size-train 1024 \
  --batch-size-val   256 \
  --num-workers  4 \
  --accelerator  gpu \
  --devices      1 \
  --log-target \
  --torchscript-name rep_regressor_K20_wide.pt

echo "done — model at ${OUT_DIR}/rep_regressor_K20_wide.pt"

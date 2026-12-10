#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p gpua40i
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:a40:1
#SBATCH -t 2:00:00
#SBATCH -J train_lv_obsdt5
#SBATCH -o logs/train_lv_obsdt5_%j.out
#SBATCH -e logs/train_lv_obsdt5_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_MODULE_TREE="${CASR_MODULE_TREE:-}"
CASR_GCC_MODULE="${CASR_GCC_MODULE:-}"
CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

python -c "import torch; print(torch.__file__); print(torch.__version__); print(torch.cuda.is_available())"
python -c "import pytorch_lightning as pl; print(pl.__version__)"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
N_PRIOR="${N_PRIOR:-300000}"
TIMEPOINTS="${TIMEPOINTS:-21}"
DATA_DIR="${DATA_DIR:-data/lv_inference_stability/lv_full3_x0_100_100_T100_obs5_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"
if [[ "${DATA_DIR}" != /* ]]; then
  DATA_DIR="${PROJECT}/${DATA_DIR}"
fi

X_BIN="${X_BIN:-${DATA_DIR}/prior_x_N${N_PRIOR}_D2_T${TIMEPOINTS}.bin}"
THETA_BIN="${THETA_BIN:-${DATA_DIR}/prior_theta_N${N_PRIOR}_P3.bin}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/lightning}"

python "$PROJECT/scripts/training/train_summary_network.py" \
  --x-bin             "$X_BIN" \
  --theta-bin         "$THETA_BIN" \
  --out-dir           "$OUT_DIR" \
  --torchscript-name  lv_regressor.pt \
  --epochs            "${NN_EPOCHS:-250}" \
  --patience          "${NN_PATIENCE:-20}" \
  --seed              "${SEED:-42}" \
  --batch-size-train  "${NN_BATCH_TRAIN:-1024}" \
  --batch-size-val    "${NN_BATCH_VAL:-256}" \
  --num-workers       "${NN_WORKERS:-6}" \
  --accelerator       gpu \
  --devices           1 \
  --precision         "${NN_PRECISION:-16-mixed}" \
  --log-input \
  --clip-input-max    1e20

echo "done"
echo "model=${OUT_DIR}/lv_regressor.pt"
echo "data_dir=${DATA_DIR}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "N_prior=${N_PRIOR}"

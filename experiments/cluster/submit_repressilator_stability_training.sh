#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

N_PRIOR=1000000
A_PRIOR=10000
A_REF=10000
DATA_SEED=42
TRAIN_SEED=42
A_LIST="4:5:8:10:20:25:40:50:100:125:200"

DATA_DIR="data/repressilator_inference_stability/repressilator_summary_retrain_full4_k20_x0_40_20_60_T100_obs2_sigma0_goldemAref10000Aprior10000_N1000000"
STABILITY_DIR="data/repressilator_inference_stability/repressilator_summary_stability_Aref10000_N5000_NN1M"
BUILD_DIR="build-repressilator-summary-torch-cpu"

mkdir -p "$DATA_DIR" "$STABILITY_DIR"
cat > "$DATA_DIR/experiment_config.txt" <<EOF
experiment=repressilator_summary_retrain
method_data=em
observation=full
inference=full4
T=100
obs_dt=2
sigma_obs=0
A_ref=${A_REF}
A_prior=${A_PRIOR}
N_prior=${N_PRIOR}
data_seed=${DATA_SEED}
training_seed=${TRAIN_SEED}
nn_epochs=1000
nn_patience=30
stability_paths=5000
stability_A=${A_LIST//:/,}
EOF

build_id=$(sbatch --parsable \
  --export="ALL,BUILD_DIR=${BUILD_DIR}" \
  experiments/cluster/build_repressilator_stability.sh)

prepare_id=$(sbatch --parsable \
  --dependency="afterok:${build_id}" \
  --time=08:00:00 \
  --job-name=rep1m_prep \
  --output=logs/rep1m_prep_%j.out \
  --error=logs/rep1m_prep_%j.err \
  --export="ALL,A_PRIOR=${A_PRIOR},A_REF=${A_REF},METHOD_DATA=em,N_PRIOR=${N_PRIOR},T=100,OBS_DT=2,SEED=${DATA_SEED},THREADS=48,DATA_DIR=${DATA_DIR}" \
  experiments/cluster/prepare_repressilator_stability_data.sh)

train_id=$(sbatch --parsable \
  --dependency="afterok:${prepare_id}" \
  --time=04:00:00 \
  --job-name=rep1m_train \
  --output=logs/rep1m_train_%j.out \
  --error=logs/rep1m_train_%j.err \
  --export="ALL,A_PRIOR=${A_PRIOR},A_REF=${A_REF},METHOD_DATA=em,N_PRIOR=${N_PRIOR},TIMEPOINTS=51,DATA_DIR=${DATA_DIR},NN_EPOCHS=1000,NN_PATIENCE=30,SEED=${TRAIN_SEED}" \
  experiments/cluster/train_repressilator_stability_summary.sh)

stability_id=$(sbatch --parsable \
  --dependency="afterok:${train_id}" \
  --time=01:00:00 \
  --export="ALL,BUILD_DIR=${BUILD_DIR},DATA_DIR=${DATA_DIR},N_PATHS=5000,A_LIST=${A_LIST},OUT_DIR=${STABILITY_DIR},OUT_FILE=truth_summaries_timed_full_grid.csv" \
  experiments/cluster/run_repressilator_summary_accuracy.sh)

echo "build=${build_id}"
echo "prepare=${prepare_id}"
echo "train=${train_id}"
echo "stability=${stability_id}"
echo "data_dir=${DATA_DIR}"
echo "stability_dir=${STABILITY_DIR}"

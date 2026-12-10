#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

N_PRIOR=1000000
A_PRIOR=10000
A_REF=10000
T=200
N_OBS=41
OMEGA=10000
DATA_SEED=42
TRAIN_SEED=42
A_LIST="200:160:125:100:80:64:50:40:32:25:20:16:10"

DATA_DIR="data/nfkb_inference_stability/nfkb_summary_retrain_full11_fixTNFKB_T200_nobs41_omega10000_goldemAref10000Aprior10000_N1000000"
STABILITY_DIR="data/nfkb_inference_stability/nfkb_summary_stability_Aref10000_N5000_NN1M"
BUILD_DIR="build-stability-bankavg-torch-cpu"

mkdir -p "$DATA_DIR" "$STABILITY_DIR"
cat > "$DATA_DIR/experiment_config.txt" <<EOF
experiment=nfkb_summary_retrain
method_data=em
fix_TNFKB=1
T=${T}
n_obs=${N_OBS}
omega=${OMEGA}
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
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=16G --time=00:15:00 \
  --job-name=nfkb1m_build \
  --output=logs/nfkb1m_build_%j.out \
  --error=logs/nfkb1m_build_%j.err \
  --wrap="cd $PROJECT && source experiments/cluster/cluster_environment.sh && cmake --build build --target nfkb_prepare_full11_data -- -j16")

prepare_id=$(sbatch --parsable \
  --dependency="afterok:${build_id}" \
  --time=05:00:00 \
  --job-name=nfkb1m_prep \
  --output=logs/nfkb1m_prep_%j.out \
  --error=logs/nfkb1m_prep_%j.err \
  --export="ALL,A_PRIOR=${A_PRIOR},A_REF=${A_REF},METHOD_DATA=em,N_PRIOR=${N_PRIOR},T=${T},N_OBS=${N_OBS},OMEGA=${OMEGA},DATA_SEED=${DATA_SEED},THREADS=48,DATA_DIR=${DATA_DIR}" \
  experiments/cluster/prepare_nfkb_stability_data.sh)

train_id=$(sbatch --parsable \
  --dependency="afterok:${prepare_id}" \
  --time=04:00:00 \
  --job-name=nfkb1m_train \
  --output=logs/nfkb1m_train_%j.out \
  --error=logs/nfkb1m_train_%j.err \
  --export="ALL,A_PRIOR=${A_PRIOR},A_REF=${A_REF},METHOD_DATA=em,N_PRIOR=${N_PRIOR},N_OBS=${N_OBS},DATA_DIR=${DATA_DIR},NN_EPOCHS=1000,NN_PATIENCE=30,SEED=${TRAIN_SEED}" \
  experiments/cluster/train_nfkb_summary.sh)

stability_id=$(sbatch --parsable \
  --dependency="afterok:${train_id}" \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G --time=00:15:00 \
  --job-name=nfkb1m_stab \
  --output=logs/nfkb1m_stab_%j.out \
  --error=logs/nfkb1m_stab_%j.err \
  --export="ALL,BUILD_DIR=${BUILD_DIR},DATA_DIR=${DATA_DIR},SCENARIO=truth,N_PATHS=5000,A_LIST=${A_LIST},SKIP_REFERENCE=0,OUT_DIR=${STABILITY_DIR},OUT_FILE=truth_summaries_timed_full_grid.csv" \
  experiments/cluster/run_nfkb_summary_accuracy.sh)

echo "build=${build_id}"
echo "prepare=${prepare_id}"
echo "train=${train_id}"
echo "stability=${stability_id}"
echo "data_dir=${DATA_DIR}"
echo "stability_dir=${STABILITY_DIR}"

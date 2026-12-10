#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

DATA_DIR="data/nfkb_tilting_experiment_main"
COMMON_EXPORT="ALL,DATA_DIR=${DATA_DIR}"

JID_PREP=$(sbatch --parsable \
  --export="$COMMON_EXPORT" \
  experiments/cluster/prepare_nfkb_tilting_data.sh)

JID_TRAIN=$(sbatch --parsable \
  --time=12:00:00 \
  --dependency="afterok:${JID_PREP}" \
  --export="${COMMON_EXPORT},A_REF=40,A_PRIOR=40,METHOD_DATA=kickdriftkick,N_PRIOR=1000000,N_OBS=41,NN_EPOCHS=1000,NN_PATIENCE=30,SEED=42" \
  experiments/cluster/train_nfkb_summary.sh)

JID_CAL=$(sbatch --parsable \
  --dependency="afterok:${JID_TRAIN}" \
  --export="$COMMON_EXPORT" \
  experiments/cluster/calibrate_nfkb_tilting.sh)

# Data, network and calibration for the NF-kB tilted experiment. The ABC-SMC
# runs themselves are submitted by submit_tilting_comparisons.sh.
echo "prepare=${JID_PREP}"
echo "train=${JID_TRAIN}"
echo "calibrate=${JID_CAL}"

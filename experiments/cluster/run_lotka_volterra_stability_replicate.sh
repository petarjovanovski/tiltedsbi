#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"

GLOBAL_TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array task}"
A_INDEX="${A_INDEX:?A_INDEX must select one LV discretization}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"

SEEDS=(43 44 45 46)
A_VALUES=(200 10 4 2)
METHODS=(em stranglt ltlt kickdriftkick)
n_methods=${#METHODS[@]}
SEED=${SEEDS[$((GLOBAL_TASK_ID / n_methods))]}
METHOD_INDEX=$((GLOBAL_TASK_ID % n_methods))
A_INFER=${A_VALUES[$A_INDEX]}
METHOD_INFER=${METHODS[$METHOD_INDEX]}
TASK_ID=$((A_INDEX * n_methods + METHOD_INDEX))

DATA_DIR="data/lv_inference_stability/lv_final_obsdt2_T100_sigma0_goldemAref10000Aprior10000_N300000_P50_M10000"
OUT_ROOT="${DATA_DIR}/bankavg_target_preserving_M10000_seed${SEED}"
OUT_DIR="${OUT_ROOT}/abc_nn_${METHOD_INFER}_P50"
SUMMARY="${OUT_DIR}/${METHOD_INFER}_nn_A${A_INFER}_P50_seed${SEED}_summary.csv"

if [[ -f "$SUMMARY" ]]; then
  echo "Completed output already exists: $SUMMARY"
  exit 0
fi

mkdir -p "$OUT_DIR"
cat > "${OUT_DIR}/RUN_CONFIG_A${A_INFER}_seed${SEED}.txt" <<EOF
likelihood_estimator=indicator_bank_average
tolerance_distance=mean_passing_bank_distance
epsilon_rule=previous_distance_quantile
epsilon_quantile=0.50
epsilon_multiplier=none
minimum_acceptance=0.015
particles=10000
bank_size=50
proposal_cap_factor=200
method=${METHOD_INFER}
A=${A_INFER}
seed=${SEED}
EOF

unset SLURM_ARRAY_TASK_ID
export TASK_ID SEED BUILD_DIR
export MODEL=lv
export PROPOSAL_CAP_FACTOR=200
bash experiments/cluster/run_inferential_stability_task.sh
